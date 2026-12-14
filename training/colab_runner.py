"""Safe Google Colab CLI runner (`google-colab-cli`) for `name2demo` training.

Wraps `/home/xiyan/.local/bin/colab` so Phase 2 GPU training executes cleanly
from the terminal without manual browser clicks, with guaranteed `colab stop`
cleanup in a `finally:` block so compute units are never leaked on error.

Usage examples:
    # Preview commands without allocating a VM:
    python3 training/colab_runner.py --gpu A100 --dry-run

    # Execute Phase 2 training script on Colab A100 and download artifacts:
    python3 training/colab_runner.py --gpu A100 --session name2demo-train --epochs 12

    # Execute the generated .ipynb notebook directly via `colab exec`:
    python3 training/colab_runner.py --gpu A100 --mode notebook
"""

from __future__ import annotations

import argparse
import os
import shlex
import shutil
import subprocess
import tarfile
import tempfile
from pathlib import Path
from typing import Sequence

DEFAULT_COLAB_BIN = "/home/xiyan/.local/bin/colab"
REMOTE_WORK_DIR = "/content/name2demo"
REMOTE_BUNDLE_PATH = "/content/name2demo/artifacts/name2demo_artifacts.zip"

DEFAULT_PIP_DEPS: tuple[str, ...] = (
    "onnx>=1.16",
    "onnxruntime>=1.18",
    "openpyxl>=3.1",
    "polars>=1.0",
    "tqdm>=4.66",
    "requests>=2.31",
)


def resolve_colab_bin(explicit: str | None = None, *, dry_run: bool = False) -> str:
    if explicit:
        return explicit
    found = shutil.which("colab")
    if found:
        return found
    if Path(DEFAULT_COLAB_BIN).is_file():
        return DEFAULT_COLAB_BIN
    if dry_run:
        return "colab"
    raise FileNotFoundError(
        "Could not find `colab` CLI (`google-colab-cli`). Install via `uv tool install google-colab-cli`."
    )


def pack_training_tarball(training_dir: Path, tar_path: Path) -> Path:
    """Create a minimal tarball containing `training/*.py` (excluding caches/artifacts)."""
    skip_dirs = {"__pycache__", ".venv", "artifacts", "checkpoints", "data", ".pytest_cache"}
    with tarfile.open(tar_path, "w:gz") as tf:
        for p in sorted(training_dir.rglob("*.py")):
            if any(part in skip_dirs for part in p.parts):
                continue
            arcname = Path("training") / p.relative_to(training_dir)
            tf.add(p, arcname=str(arcname))
    return tar_path


def _run_cmd(cmd: Sequence[str], *, dry_run: bool = False, check: bool = True) -> int:
    printable = " ".join(shlex.quote(c) for c in cmd)
    print(f"[colab_runner] $ {printable}", flush=True)
    if dry_run:
        return 0
    proc = subprocess.run(list(cmd), check=check)
    return int(proc.returncode)


def build_remote_driver_script(
    *,
    epochs: int,
    batch_size: int,
    extra_args: Sequence[str] = (),
) -> str:
    """Generate the small remote driver script executed via `colab exec -f`."""
    extra_repr = repr(list(extra_args))
    return f'''import os
import sys
import tarfile
from pathlib import Path

work_dir = Path({REMOTE_WORK_DIR!r})
work_dir.mkdir(parents=True, exist_ok=True)
tar_path = Path("/content/name2demo_training.tar.gz")
if tar_path.exists():
    with tarfile.open(tar_path, "r:gz") as tf:
        tf.extractall(work_dir)
    print(f"Unpacked {{tar_path}} into {{work_dir}}", flush=True)

if str(work_dir) not in sys.path:
    sys.path.insert(0, str(work_dir))

os.environ["COLAB_CLI_HEADLESS"] = "1"

from training import train as train_mod

argv = [
    "--work-dir", str(work_dir),
    "--epochs", str({int(epochs)}),
    "--batch-size", str({int(batch_size)}),
    *{extra_repr},
]
rc = train_mod.main(argv)
if rc:
    raise SystemExit(rc)
'''


def run_colab_job(
    *,
    training_dir: Path,
    local_artifact_dir: Path,
    session: str = "name2demo-train",
    gpu: str = "A100",
    high_mem: bool = False,
    mode: str = "script",
    epochs: int = 12,
    batch_size: int = 2048,
    extra_args: Sequence[str] = (),
    keep_session: bool = False,
    dry_run: bool = False,
    colab_bin: str | None = None,
) -> Path:
    """Provision Colab GPU VM, run training, download artifacts, and stop VM."""
    colab = resolve_colab_bin(colab_bin, dry_run=dry_run)
    if not dry_run:
        local_artifact_dir.mkdir(parents=True, exist_ok=True)
    local_zip = local_artifact_dir / "name2demo_artifacts.zip"

    # Allocate VM
    new_cmd = [colab, "new", "-s", session]
    if gpu and gpu.upper() != "CPU":
        new_cmd.extend(["--gpu", gpu.upper()])
    if high_mem:
        new_cmd.append("--high-mem")

    session_started = False
    try:
        _run_cmd(new_cmd, dry_run=dry_run)
        session_started = True

        # Install minimal missing deps quickly
        _run_cmd(
            [colab, "install", "-s", session, *DEFAULT_PIP_DEPS],
            dry_run=dry_run,
        )

        with tempfile.TemporaryDirectory(prefix="name2demo_colab_") as tmp:
            tmp_dir = Path(tmp)
            if mode == "notebook":
                nb_path = training_dir / "name2demo_colab.ipynb"
                if not nb_path.exists() and not dry_run:
                    raise FileNotFoundError(
                        f"Notebook {nb_path} not found. Run `python3 training/build_notebook.py` first."
                    )
                _run_cmd(
                    [
                        colab,
                        "exec",
                        "-s",
                        session,
                        "--timeout",
                        "0",
                        "--env",
                        "COLAB_CLI_HEADLESS=1",
                        "--env",
                        f"EPOCHS={epochs}",
                        "--env",
                        f"BATCH_SIZE={batch_size}",
                        "-f",
                        str(nb_path),
                    ],
                    dry_run=dry_run,
                )
            elif mode == "script":
                tar_path = pack_training_tarball(
                    training_dir, tmp_dir / "name2demo_training.tar.gz"
                )
                driver_path = tmp_dir / "run_remote.py"
                driver_path.write_text(
                    build_remote_driver_script(
                        epochs=epochs,
                        batch_size=batch_size,
                        extra_args=extra_args,
                    ),
                    encoding="utf-8",
                )
                _run_cmd(
                    [
                        colab,
                        "upload",
                        "-s",
                        session,
                        str(tar_path),
                        "/content/name2demo_training.tar.gz",
                    ],
                    dry_run=dry_run,
                )
                _run_cmd(
                    [
                        colab,
                        "exec",
                        "-s",
                        session,
                        "--timeout",
                        "0",
                        "-f",
                        str(driver_path),
                    ],
                    dry_run=dry_run,
                )
            else:
                raise ValueError(f"Unsupported mode: {mode!r}")

        # Download artifact bundle back to local workspace
        _run_cmd(
            [colab, "download", "-s", session, REMOTE_BUNDLE_PATH, str(local_zip)],
            dry_run=dry_run,
        )
        return local_zip
    finally:
        if session_started and not keep_session:
            try:
                _run_cmd([colab, "stop", "-s", session], dry_run=dry_run, check=False)
            except Exception as exc:
                print(
                    f"[colab_runner] WARNING: failed to stop session {session!r}: {exc}",
                    flush=True,
                )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run name2demo GPU training on Google Colab via `colab` CLI."
    )
    parser.add_argument(
        "--training-dir",
        type=Path,
        default=Path(__file__).resolve().parent,
    )
    parser.add_argument(
        "--artifact-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "artifacts",
    )
    parser.add_argument("--session", default="name2demo-train")
    parser.add_argument(
        "--gpu",
        default="A100",
        choices=["CPU", "T4", "L4", "G4", "A100", "H100"],
    )
    parser.add_argument("--high-mem", action="store_true")
    parser.add_argument(
        "--mode",
        default="script",
        choices=["script", "notebook"],
        help="Run bundled training scripts directly or execute name2demo_colab.ipynb.",
    )
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument(
        "--keep",
        action="store_true",
        help="Keep Colab VM alive after completion (default: always stop VM).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print exact `colab` CLI commands without allocating a VM.",
    )
    parser.add_argument(
        "--colab-bin",
        default=None,
        help="Explicit path to `colab` CLI executable.",
    )
    args, extra = parser.parse_known_args(argv)

    run_colab_job(
        training_dir=args.training_dir,
        local_artifact_dir=args.artifact_dir,
        session=args.session,
        gpu=args.gpu,
        high_mem=args.high_mem,
        mode=args.mode,
        epochs=args.epochs,
        batch_size=args.batch_size,
        extra_args=extra,
        keep_session=args.keep,
        dry_run=args.dry_run,
        colab_bin=args.colab_bin,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
