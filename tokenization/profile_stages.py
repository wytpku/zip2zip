"""Synchronized per-forward host wall times for the Zip2Zip++ B=1 generation path."""

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import argparse
from collections import Counter
from contextlib import ExitStack
import json
import os
from time import perf_counter_ns
from unittest.mock import patch

import torch
from transformers import AutoTokenizer
from tokenization.paths import DATA_DIR, OUTPUT_DIR, require_file, require_model
from tokenization.run_model_eval import ARMS, DEFAULT_MODEL_DIR, diagnostic_cases, load_model, run_case, set_arm, synchronize


def tensor_shapes(args, kwargs):
    shapes = {f"arg{i}": list(arg.shape) for i, arg in enumerate(args) if isinstance(arg, torch.Tensor)}
    shapes.update({k: list(v.shape) for k, v in kwargs.items() if isinstance(v, torch.Tensor)})
    return shapes


class StageTrace:
    def __init__(self, model):
        self.model = model
        self.device = model.base_model.get_input_embeddings().weight.device
        self.steps = []

    def wrap(self, name, method):
        def observed(*args, **kwargs):
            if name == "prepare_input_ids":
                self.steps.append(dict(step=len(self.steps), phase="decode" if self.steps else "prefill", events=[]))
            step = self.steps[-1]
            inputs = tensor_shapes(args, kwargs)
            synchronize(self.device)
            start = perf_counter_ns()
            result = method(*args, **kwargs)
            synchronize(self.device)
            stop = perf_counter_ns()
            output = result if isinstance(result, torch.Tensor) else getattr(result, "last_hidden_state", None)
            event = dict(stage=name, start_ms=(start-self.origin)/1e6, wall_ms=(stop-start)/1e6,
                         inputs=inputs, output_shape=list(output.shape) if output is not None else None)
            if name in ("input_encoder", "output_encoder"):
                batch, rows, width = args[0].shape
                event.update(instances=batch*rows, subtokens_width=width)
            if name == "prepare_input_ids":
                mgr = self.model.codebook_manager
                step["real_updates"] = sum(len(x) for x in mgr.updates_indices)
                step["prepared_updates_shape"] = list(mgr.updates.shape)
            step["events"].append(event)
            return result
        return observed

    def install(self, stack):
        base = self.model.base_model
        for obj, method, name in (
            (self.model.codebook_manager, "prepare_input_ids", "prepare_input_ids"),
            (base.model, "forward", "phi3_model_inclusive"),
            (self.model.input_encoder, "forward", "input_encoder"),
            (self.model.output_encoder, "forward", "output_encoder"),
            (base.get_output_embeddings(), "forward", "hyperlinear_inclusive"),
        ):
            stack.enter_context(patch.object(obj, method, self.wrap(name, getattr(obj, method))))
        self.origin = perf_counter_ns()

    def validate(self, row):
        updates = row["actual_updates_by_forward"]
        widths = row["encoder_rows_per_side_by_forward"]
        if len(self.steps) != len(updates) or len(self.steps) != len(row["output_units"]):
            raise ValueError("Missing or duplicated generation step in stage trace")
        for step, u, width in zip(self.steps, updates, widths):
            events = step["events"]
            events.sort(key=lambda e: e["start_ms"])
            def stage_events(name):
                return [event for event in events if event["stage"] == name]
            if step["real_updates"] != u:
                raise ValueError(f"Observed update count disagrees with generation at step {step['step']}")
            for name in ("prepare_input_ids", "phi3_model_inclusive", "hyperlinear_inclusive"):
                if len(stage_events(name)) != 1:
                    raise ValueError(f"Unexpected call count for {name} at step {step['step']}")
            for name in ("input_encoder", "output_encoder"):
                calls = stage_events(name)
                if len(calls) != int(u > 0) or sum(e["instances"] for e in calls) != width:
                    raise ValueError(f"Measured {name} instances disagree with live rows at step {step['step']}")
            step["stage_call_counts"] = {name: len(stage_events(name)) for name in
                                         ("prepare_input_ids", "phi3_model_inclusive", "hyperlinear_inclusive",
                                          "input_encoder", "output_encoder")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--dtype", default="bfloat16", choices=("auto", "float16", "bfloat16", "float32"))
    parser.add_argument("--lengths", type=int, nargs="+", default=[512, 2048])
    parser.add_argument("--domains", nargs="+", choices=("en-repeat", "en-varied", "zh-hex", "code-number"),
                        default=["en-repeat", "zh-hex"])
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=["native", "trim"])
    parser.add_argument("--budget", type=int, default=4)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--output", type=Path, required=True, help="new JSONL file")
    args = parser.parse_args()
    require_model(parser, args.model_dir)
    if min(*args.lengths, args.repeats, args.budget) <= 0 or len(set(args.arms)) != len(args.arms):
        parser.error("Use positive lengths, budget and repeats, and distinct arms.")
    path = args.model_dir.resolve()
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True, use_fast=True)
    cfg = json.loads((path / "zip2zip_config.json").read_text())["compression"]
    cases = [c for c in diagnostic_cases(tok, args.lengths) if c["id"].rsplit("-", 1)[0] in args.domains]
    compared = ("input_base_sha256", "input_units_sha256", "output_units", "expanded_output_ids", "stop",
                "actual_updates_by_forward", "encoder_rows_per_side_by_forward")
    with args.output.open("x", encoding="utf-8") as file:
        def record(kind, **fields):
            print(json.dumps(dict(kind=kind, **fields), ensure_ascii=False, allow_nan=False), file=file, flush=True)
        model, env = load_model(path, device=args.device, dtype=args.dtype)
        placements = Counter()
        for param in model.parameters():
            placements[f"{param.device}/{param.dtype}"] += param.numel()
        record("config", environment=env, expanded_budget=args.budget, repeats=args.repeats, arms=args.arms,
               parameter_elements_by_device_dtype=dict(placements),
               case_ids=[case["id"] for case in cases], batch=1, mps_fallback=os.getenv("PYTORCH_ENABLE_MPS_FALLBACK"),
               timing="Synchronized host wall time. Synchronizations perturb overlap and scheduling.",
               inclusions={"phi3_model_inclusive": ["input_encoder"], "hyperlinear_inclusive": ["output_encoder"]})
        for i, case in enumerate(cases):
            refs = {}
            for arm in args.arms:
                ref = run_case(model, set_arm(model, cfg, arm), tok, case, args.budget)
                refs[arm] = {k: ref[k] for k in compared}
                record("unhooked_warmup", case=case["id"], arm=arm, input_base=ref["input_base"],
                       input_units=ref["input_units"], input_entries=ref["input_entries"], **refs[arm])
            for rep in range(args.repeats):
                shift = (i+rep) % len(args.arms)
                for arm in args.arms[shift:] + args.arms[:shift]:
                    codec = set_arm(model, cfg, arm)
                    trace = StageTrace(model)
                    with ExitStack() as hooks:
                        trace.install(hooks)
                        row = run_case(model, codec, tok, case, args.budget)
                    checks = {k: row[k] == refs[arm][k] for k in compared}
                    trace.validate(row)
                    record("profile", case=case["id"], arm=arm, repeat=rep, checks=checks, steps=trace.steps,
                           greedy_matches_native_warmup=(row["output_units"] == refs["native"]["output_units"]
                                                        if "native" in refs else None),
                           input_base=row["input_base"], input_units=row["input_units"], input_entries=row["input_entries"],
                           output_units=row["output_units"], expanded_output_ids=row["expanded_output_ids"],
                           overshoot=row["overshoot"], stop=row["stop"], stage_counts_verified=True)
                    if not all(checks.values()):
                        raise ValueError(f"Hooked request changed generation for {case['id']}/{arm}: {checks}")
    print(args.output.resolve())


if __name__ == "__main__":
    main()
