"""Direct Google Colab CLI entry point for `name2demo-v1` (`NameTransformer`) GPU training.

Can be executed directly via `colab exec -s name2demo-train --timeout 0 -f training/colab_train_entry.py`
after uploading `name2demo_training.tar.gz` (or invoked automatically by `training/colab_runner.py`).
Supports environment-variable overrides (`PRESET`, `VOCAB_SIZE`, `OPTIMIZER`, `TOTAL_STEPS`, `BATCH_SIZE`, `LR`, `WEIGHT_DECAY`, `SEED`).
"""

from __future__ import annotations

import os
import sys
import tarfile
from pathlib import Path

WORK_DIR = Path(os.environ.get("WORK_DIR", "/content/name2demo"))
WORK_DIR.mkdir(parents=True, exist_ok=True)

# Unpack uploaded tarball if present in /content
TAR_PATH = Path("/content/name2demo_training.tar.gz")
if TAR_PATH.is_file():
    with tarfile.open(TAR_PATH, "r:gz") as tf:
        tf.extractall(WORK_DIR)
    print(f"[colab_entry] Unpacked {TAR_PATH} into {WORK_DIR}", flush=True)

if str(WORK_DIR) not in sys.path:
    sys.path.insert(0, str(WORK_DIR))

os.environ.setdefault("COLAB_CLI_HEADLESS", "1")


def main() -> int:
    from training import train as train_mod

    argv = [
        "--work-dir",
        str(WORK_DIR),
        "--preset",
        os.environ.get("PRESET", "v1"),
        "--vocab-size",
        os.environ.get("VOCAB_SIZE", "4096"),
        "--optimizer",
        os.environ.get("OPTIMIZER", "muon"),
        "--total-steps",
        os.environ.get("TOTAL_STEPS", "24000"),
        "--batch-size",
        os.environ.get("BATCH_SIZE", "2048"),
        "--lr",
        os.environ.get("LR", "1.2e-3"),
        "--weight-decay",
        os.environ.get("WEIGHT_DECAY", "0.04"),
        "--seed",
        os.environ.get("SEED", "42"),
    ]
    if os.environ.get("NO_RESUME", "0") == "1":
        argv.append("--no-resume")
    if os.environ.get("NO_NCSBE", "0") == "1":
        argv.append("--no-ncsbe")

    print(f"[colab_entry] Launching training.train.main({argv})", flush=True)
    return train_mod.main(argv)


if __name__ == "__main__":
    raise SystemExit(main())
