"""Load the local, self-contained Zip2Zip++ HF export for the state probes."""

import json
import os
import platform
from importlib.metadata import version
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parent.parent
PROJECT_MODEL_DIR = REPO_ROOT / "models/epfl-dlab/zip2zip-pp-Phi-3.5-mini-instruct"
DEFAULT_MODEL_DIR = Path(os.environ.get("ZIP2ZIP_MODEL_DIR") or PROJECT_MODEL_DIR).expanduser()


def require_model_dir(model_dir):
    """Validate the local export before reading its configuration."""
    path = Path(model_dir).expanduser().resolve()
    if not (path / "zip2zip_config.json").is_file():
        raise FileNotFoundError(
            f"No Zip2Zip++ model export found at {path}. Download the "
            "epfl-dlab/zip2zip-pp-Phi-3.5-mini-instruct model there, set "
            "ZIP2ZIP_MODEL_DIR, or pass --model-dir with the local export path."
        )
    return path


def _device_and_dtype(device, dtype):
    import torch

    if device == "auto":
        if torch.cuda.is_available():
            device = "cuda"
        elif torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"
    target = torch.device(device)
    if target.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable in this Python environment")
        with torch.cuda.device(target):
            supports_bf16 = torch.cuda.is_bf16_supported(including_emulation=False)
        default_dtype = "bfloat16" if supports_bf16 else "float16"
    elif target.type == "mps":
        if not torch.backends.mps.is_available():
            raise RuntimeError("Metal (MPS) is unavailable in this Python environment")
        supports_bf16 = torch.backends.mps.is_macos_or_newer(14, 0)
        default_dtype = "bfloat16" if supports_bf16 else "float16"
    elif target.type == "cpu":
        default_dtype = "float32"
    else:
        raise ValueError(f"Unsupported device: {device}")

    dtypes = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}
    chosen = default_dtype if dtype == "auto" else dtype
    if chosen not in dtypes:
        raise ValueError(f"Unknown dtype: {chosen}")
    if target.type == "mps" and chosen == "bfloat16" and not supports_bf16:
        raise ValueError("MPS bfloat16 requires macOS 14 or newer")
    return target, dtypes[chosen]


def load_model(model_dir=DEFAULT_MODEL_DIR, device="auto", dtype="auto"):
    """Return the upstream model in eval mode and JSON-serializable run metadata."""
    import torch
    from zip2zip import Zip2ZipModel

    path = require_model_dir(model_dir)
    config = json.loads((path / "zip2zip_config.json").read_text(encoding="utf-8"))
    if config.get("base_model_name_or_path") != "." or config.get("position_mode") != "base_token_end":
        raise ValueError(f"Expected a self-contained Zip2Zip++ HF export at {path}")

    target, weight_dtype = _device_and_dtype(device, dtype)
    model = Zip2ZipModel.from_pretrained(
        str(path),
        local_files_only=True,
        device_map={"": str(target)},
        dtype=weight_dtype,
        attn_implementation="eager",
    ).eval()
    weight = model.base_model.get_input_embeddings().weight
    hardware = {
        "cpu": platform.machine(),
        "mps": f"Apple {platform.machine()}",
    }
    metadata = {
        "model_dir": str(path),
        "device": str(weight.device),
        "device_name": torch.cuda.get_device_name(weight.device) if target.type == "cuda" else hardware[target.type],
        "dtype": str(weight.dtype).removeprefix("torch."),
        "attention_backend": model.base_model.config._attn_implementation,
        "position_mode": model.zip2zip_config.position_mode,
        "platform": platform.platform(),
        "python": platform.python_version(),
        "packages": {name: version(name) for name in (
            "zip2zip", "zip2zip-compression", "torch", "transformers", "accelerate", "peft"
        )},
    }
    if path == PROJECT_MODEL_DIR.resolve():
        metadata["project_model_id"] = "epfl-dlab/zip2zip-pp-Phi-3.5-mini-instruct"
        metadata["project_model_revision"] = "6531c3c9490e4510c6fc9101d806e4ffa945f5bb"
    return model, metadata
