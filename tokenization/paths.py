"""Paths and input checks shared by tokenization experiment entry points."""

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"
OUTPUT_DIR = REPO_ROOT / "outputs"


def require_file(parser, path, hint):
    if not path.is_file():
        parser.error(f"Required file not found: {path}. {hint}")


def require_model(parser, path):
    for name in ("tokenizer.json", "zip2zip_config.json"):
        require_file(parser, path / name,
                     "Download the Zip2Zip++ model and pass --model-dir or set ZIP2ZIP_MODEL_DIR.")
