"""Programmatic Google Colab `.ipynb` generator for `name2demo`.

Packs all Python modules under `training/` into a single self-contained,
resumable Google Colab notebook (nbformat v4.5) that works identically in:
  1. Google Colab Web UI (with collapsible `# @title` sections & file download)
  2. `google-colab-cli` (`colab exec -s <name> --timeout 0 -f name2demo_colab.ipynb`)

Zero external dependencies (pure Python stdlib). Includes strict nbformat +
`ast.parse` validation of every generated code cell.
"""

from __future__ import annotations

import argparse
import ast
import base64
import json
import textwrap
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

DEFAULT_MODULE_ORDER: tuple[str, ...] = (
    "__init__.py",
    "tokenizer.py",
    "metrics.py",
    "export_onnx.py",
    "data.py",
    "model.py",
    "train.py",
)

REQUIRED_PHASE2_MODULES: tuple[str, ...] = (
    "tokenizer.py",
    "metrics.py",
    "export_onnx.py",
    "data.py",
    "model.py",
    "train.py",
)


@dataclass
class NotebookConfig:
    """Default configuration embedded in the generated Colab notebook."""

    project_name: str = "name2demo"
    recommended_gpu: str = "A100"
    preset: str = "v1"
    vocab_size: int = 4096
    optimizer: str = "muon"
    seed: int = 42
    total_steps: int = 24000
    batch_size: int = 2048
    learning_rate: float = 1.2e-3
    weight_decay: float = 0.04
    ema_decay: float = 0.999
    use_amp: bool = True
    resume: bool = True
    work_dir: str = "/content/name2demo"
    drive_backup_dir: str = "/content/drive/MyDrive/name2demo_runs"
    pip_packages: list[str] = field(
        default_factory=lambda: [
            "onnx>=1.16",
            "onnxruntime>=1.18",
            "openpyxl>=3.1",
            "polars>=1.0",
            "tqdm>=4.66",
            "requests>=2.31",
        ]
    )


def _md_cell(text: str, cell_id: str) -> dict[str, Any]:
    cleaned = textwrap.dedent(text).strip("\n") + "\n"
    return {
        "cell_type": "markdown",
        "id": cell_id,
        "metadata": {},
        "source": [line + "\n" for line in cleaned.splitlines()[:-1]]
        + ([cleaned.splitlines()[-1]] if cleaned.splitlines() else []),
    }


def _code_cell(code: str, cell_id: str) -> dict[str, Any]:
    cleaned = textwrap.dedent(code).strip("\n")
    lines = cleaned.splitlines()
    source = [line + "\n" for line in lines[:-1]] + ([lines[-1]] if lines else [])
    return {
        "cell_type": "code",
        "id": cell_id,
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": source,
    }


def _collect_training_modules(
    training_dir: Path,
    include_modules: Sequence[str] | None = None,
    *,
    require_complete: bool = False,
) -> dict[str, str]:
    """Read `training/*.py` files in deterministic order."""
    names = list(include_modules) if include_modules is not None else list(DEFAULT_MODULE_ORDER)
    collected: dict[str, str] = {}
    missing_required: list[str] = []

    for name in names:
        path = training_dir / name
        if path.is_file():
            collected[name] = path.read_text(encoding="utf-8")
        elif require_complete and name in REQUIRED_PHASE2_MODULES:
            missing_required.append(name)

    if missing_required:
        raise FileNotFoundError(
            f"Missing required Phase 2 training modules in {training_dir}: {missing_required}"
        )
    return collected


def _build_unpack_cell_source(modules: dict[str, str]) -> str:
    """Create a pure-Python cell that unpacks bundled `training/` modules cleanly."""
    payload = {
        name: base64.b64encode(src.encode("utf-8")).decode("ascii")
        for name, src in modules.items()
    }
    payload_json = json.dumps(payload, indent=2)
    return f'''# @title 4. Unpack training/ Modules
import base64
import sys
from pathlib import Path

_WORK_DIR = Path(CONFIG["work_dir"])
_PKG_DIR = _WORK_DIR / "training"
_PKG_DIR.mkdir(parents=True, exist_ok=True)

_BUNDLED_MODULES = {payload_json}

for _filename, _b64_src in _BUNDLED_MODULES.items():
    _dest = _PKG_DIR / _filename
    _dest.write_bytes(base64.b64decode(_b64_src.encode("ascii")))
    print(f"Wrote {{_dest}} ({{_dest.stat().st_size:,}} bytes)")

if str(_WORK_DIR) not in sys.path:
    sys.path.insert(0, str(_WORK_DIR))

print("Bundled modules:", sorted(_BUNDLED_MODULES.keys()))
'''


def build_notebook_dict(
    training_dir: str | Path,
    *,
    config: NotebookConfig | None = None,
    include_modules: Sequence[str] | None = None,
    require_complete: bool = False,
) -> dict[str, Any]:
    """Construct an nbformat v4.5 Colab notebook dict packing `training/` code."""
    cfg = config or NotebookConfig()
    t_dir = Path(training_dir)
    modules = _collect_training_modules(
        t_dir, include_modules=include_modules, require_complete=require_complete
    )
    has_pipeline = all(m in modules for m in ("tokenizer.py", "data.py", "model.py", "train.py"))

    config_json = json.dumps(
        {
            "project_name": cfg.project_name,
            "recommended_gpu": cfg.recommended_gpu,
            "preset": cfg.preset,
            "vocab_size": cfg.vocab_size,
            "optimizer": cfg.optimizer,
            "seed": cfg.seed,
            "total_steps": cfg.total_steps,
            "batch_size": cfg.batch_size,
            "learning_rate": cfg.learning_rate,
            "weight_decay": cfg.weight_decay,
            "ema_decay": cfg.ema_decay,
            "use_amp": cfg.use_amp,
            "resume": cfg.resume,
            "work_dir": cfg.work_dir,
            "drive_backup_dir": cfg.drive_backup_dir,
            "pip_packages": cfg.pip_packages,
        },
        indent=2,
    )

    cells: list[dict[str, Any]] = [
        _md_cell(
            f"""
            # `{cfg.project_name}` — Frontier Neural Name-to-Demographics Training (Google Colab)

            Self-contained, resumable GPU training, post-hoc calibration, evaluation, and ONNX (~7.05 MB) export pipeline.

            - **Recommended Runtime**: Colab `{cfg.recommended_gpu}` (BF16 Tensor Cores) or `L4` / `T4`.
            - **Bundled modules**: `{", ".join(sorted(modules.keys()))}`
            - **CLI Execution**: `colab exec -s name2demo-train --timeout 0 -f name2demo_colab.ipynb`
            """,
            "cell-00-header",
        ),
        _code_cell(
            textwrap.dedent(
                """
                # @title 1. Configuration & Hyperparameters
                import json
                import os

                CONFIG = __CONFIG_JSON__

                # Allow non-interactive overrides via environment variables (e.g. `colab exec --env TOTAL_STEPS=24000`).
                _ENV_INT = {"SEED": "seed", "TOTAL_STEPS": "total_steps", "BATCH_SIZE": "batch_size", "VOCAB_SIZE": "vocab_size"}
                _ENV_FLOAT = {"LR": "learning_rate", "WEIGHT_DECAY": "weight_decay", "EMA_DECAY": "ema_decay"}
                _ENV_BOOL = {"USE_AMP": "use_amp", "RESUME": "resume"}
                _ENV_STR = {"PRESET": "preset", "OPTIMIZER": "optimizer", "WORK_DIR": "work_dir", "DRIVE_BACKUP_DIR": "drive_backup_dir"}

                for env_k, cfg_k in _ENV_INT.items():
                    if env_k in os.environ:
                        CONFIG[cfg_k] = int(os.environ[env_k])
                if "EPOCHS" in os.environ and "TOTAL_STEPS" not in os.environ:
                    CONFIG["total_steps"] = max(1000, int(os.environ["EPOCHS"]) * 2000)
                for env_k, cfg_k in _ENV_FLOAT.items():
                    if env_k in os.environ:
                        CONFIG[cfg_k] = float(os.environ[env_k])
                for env_k, cfg_k in _ENV_BOOL.items():
                    if env_k in os.environ:
                        CONFIG[cfg_k] = os.environ[env_k].strip().lower() in ("1", "true", "yes")
                for env_k, cfg_k in _ENV_STR.items():
                    if env_k in os.environ:
                        CONFIG[cfg_k] = os.environ[env_k]

                print(json.dumps(CONFIG, indent=2))
                """
            ).replace("__CONFIG_JSON__", config_json),
            "cell-01-config",
        ),
        _code_cell(
            """
            # @title 2. GPU Check & Dependencies
            import importlib
            import shutil
            import subprocess
            import sys
            import torch

            print(f"Python: {sys.version.split()[0]} | PyTorch: {torch.__version__}")
            if shutil.which("nvidia-smi"):
                proc = subprocess.run(
                    [
                        "nvidia-smi",
                        "--query-gpu=name,memory.total,driver_version",
                        "--format=csv,noheader",
                    ],
                    check=False,
                    capture_output=True,
                    text=True,
                )
                print("nvidia-smi:", proc.stdout.strip() or proc.stderr.strip())

            HAS_CUDA = torch.cuda.is_available()
            DEVICE = torch.device("cuda" if HAS_CUDA else "cpu")
            if HAS_CUDA:
                gpu_name = torch.cuda.get_device_name(0)
                vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
                bf16_ok = torch.cuda.is_bf16_supported()
                AMP_DTYPE = torch.bfloat16 if bf16_ok else torch.float16
                torch.backends.cuda.matmul.allow_tf32 = True
                torch.backends.cudnn.allow_tf32 = True
                print(f"Active GPU: {gpu_name} ({vram_gb:.1f} GB VRAM) | AMP dtype: {AMP_DTYPE}")
            else:
                AMP_DTYPE = torch.float32
                print("WARNING: No CUDA GPU detected; running on CPU.")

            # Install only missing packages cleanly via pip (propagates non-zero exit codes).
            _IMPORT_CHECK = {
                "onnx": "onnx",
                "onnxruntime": "onnxruntime",
                "openpyxl": "openpyxl",
                "polars": "polars",
                "tqdm": "tqdm",
                "requests": "requests",
            }
            missing_pkgs = []
            for spec in CONFIG["pip_packages"]:
                base = spec.split(">=")[0].split("==")[0].split("<")[0].strip()
                mod_name = _IMPORT_CHECK.get(base, base.replace("-", "_"))
                try:
                    importlib.import_module(mod_name)
                except ImportError:
                    missing_pkgs.append(spec)

            if missing_pkgs:
                print("Installing missing packages:", missing_pkgs)
                subprocess.run(
                    [sys.executable, "-m", "pip", "install", "-q", *missing_pkgs],
                    check=True,
                )
            else:
                print("All required Python dependencies are already installed.")
            """,
            "cell-02-gpu-env",
        ),
        _code_cell(
            """
            # @title 3. Workspace, Caching & Optional Drive Mirror Setup
            import os
            from pathlib import Path

            WORK_DIR = Path(CONFIG["work_dir"])
            DATA_DIR = WORK_DIR / "data"
            CKPT_DIR = WORK_DIR / "checkpoints"
            ARTIFACT_DIR = WORK_DIR / "artifacts"

            for d in (WORK_DIR, DATA_DIR, CKPT_DIR, ARTIFACT_DIR):
                d.mkdir(parents=True, exist_ok=True)

            DRIVE_BACKUP_DIR = None
            drive_root = Path("/content/drive/MyDrive")
            if drive_root.exists():
                DRIVE_BACKUP_DIR = Path(CONFIG["drive_backup_dir"])
                DRIVE_BACKUP_DIR.mkdir(parents=True, exist_ok=True)
                print(f"Google Drive mounted; mirroring checkpoints/artifacts to {DRIVE_BACKUP_DIR}")
            else:
                print(f"Local workspace ready at {WORK_DIR} (Drive not mounted; CLI download supported).")
            """,
            "cell-03-workspace",
        ),
        _code_cell(_build_unpack_cell_source(modules), "cell-04-unpack"),
        _code_cell(
            """
            # @title 5. Download & Cache Open US Datasets
            import importlib.util

            if importlib.util.find_spec("training.data") is None:
                print(
                    "[Phase 1 Template] `training/data.py` is not bundled yet. "
                    "Rebuild notebook after Phase 2 data pipeline is implemented."
                )
                DATA_BUNDLE = None
            else:
                from training import data as data_mod

                DATA_BUNDLE = data_mod.prepare_datasets(
                    data_dir=DATA_DIR,
                    config=CONFIG,
                )
                print("Dataset preparation complete:", DATA_BUNDLE.summary())
            """,
            "cell-05-datasets",
        ),
        _code_cell(
            """
            # @title 6. Train Model (Mixed Precision AMP + EMA + Resumable Checkpoints)
            import importlib.util

            if importlib.util.find_spec("training.train") is None:
                print(
                    "[Phase 1 Template] `training/train.py` is not bundled yet. "
                    "Rebuild notebook after Phase 2 model & trainer are implemented."
                )
                TRAIN_STATE = None
            else:
                from training import train as train_mod

                TRAIN_STATE = train_mod.run_training(
                    data_bundle=DATA_BUNDLE,
                    ckpt_dir=CKPT_DIR,
                    artifact_dir=ARTIFACT_DIR,
                    config=CONFIG,
                    device=DEVICE,
                    amp_dtype=AMP_DTYPE,
                    drive_backup_dir=DRIVE_BACKUP_DIR,
                )
                print("Training finished. Best checkpoint:", TRAIN_STATE.get("best_ckpt_path"))
            """,
            "cell-06-train",
        ),
        _code_cell(
            """
            # @title 7. Post-Hoc Temperature Scaling & Full Evaluation Report
            import importlib.util
            from training import metrics as metrics_mod

            if TRAIN_STATE is None or importlib.util.find_spec("training.train") is None:
                print("[Phase 1 Template] Skipping evaluation until Phase 2 training runs.")
                EVAL_SUMMARY = None
            else:
                from training import train as train_mod

                EVAL_SUMMARY = train_mod.run_calibration_and_eval(
                    train_state=TRAIN_STATE,
                    data_bundle=DATA_BUNDLE,
                    artifact_dir=ARTIFACT_DIR,
                    device=DEVICE,
                )
                if "markdown_report" in EVAL_SUMMARY:
                    print(EVAL_SUMMARY["markdown_report"])
                metrics_mod.save_json_report(EVAL_SUMMARY, str(ARTIFACT_DIR / "metrics_report.json"))
                print("Saved metrics report:", ARTIFACT_DIR / "metrics_report.json")
            """,
            "cell-07-calibrate-eval",
        ),
        _code_cell(
            """
            # @title 8. ONNX Export (~7.05 MB Target), Op Audit & Numerical Parity Test
            import importlib.util
            import json

            if TRAIN_STATE is None or importlib.util.find_spec("training.train") is None:
                print("[Phase 1 Template] Skipping ONNX export until Phase 2 model is trained.")
                EXPORT_SUMMARY = None
            else:
                from training import train as train_mod

                EXPORT_SUMMARY = train_mod.run_onnx_export_and_verify(
                    train_state=TRAIN_STATE,
                    eval_summary=EVAL_SUMMARY,
                    artifact_dir=ARTIFACT_DIR,
                )
                from training import tokenizer as tok_mod

                tok_mod.write_tokenizer_golden(
                    TRAIN_STATE["tokenizer"], ARTIFACT_DIR / "tokenizer_golden.json"
                )
                print(json.dumps(EXPORT_SUMMARY, indent=2))
            """,
            "cell-08-export-onnx",
        ),
        _code_cell(
            """
            # @title 9. Bundle Artifacts & Download
            import hashlib
            import shutil
            import zipfile
            from pathlib import Path

            bundle_path = ARTIFACT_DIR / "name2demo_artifacts.zip"
            files_to_pack = sorted(
                p for p in ARTIFACT_DIR.rglob("*")
                if p.is_file() and p.name != bundle_path.name and not p.name.endswith("_fp32.onnx")
            )

            with zipfile.ZipFile(bundle_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
                for fp in files_to_pack:
                    rel = fp.relative_to(ARTIFACT_DIR)
                    zf.write(fp, arcname=str(rel))

            print(f"Packed {len(files_to_pack)} artifact file(s) into {bundle_path} ({bundle_path.stat().st_size / (1024 * 1024):.3f} MB):")
            for fp in files_to_pack:
                sha = hashlib.sha256(fp.read_bytes()).hexdigest()[:12]
                print(f"  - {fp.relative_to(ARTIFACT_DIR)}: {fp.stat().st_size / (1024 * 1024):.3f} MB (sha256:{sha})")

            if DRIVE_BACKUP_DIR is not None:
                dst = DRIVE_BACKUP_DIR / bundle_path.name
                shutil.copy2(bundle_path, dst)
                print(f"Copied bundle to Google Drive: {dst}")

            # Trigger interactive download only inside Colab web UI; print CLI hint otherwise.
            try:
                from google.colab import files as colab_files  # type: ignore
                import os as _os

                if _os.environ.get("COLAB_CLI_HEADLESS", "0") != "1":
                    colab_files.download(str(bundle_path))
            except Exception:
                print(
                    "Headless / CLI execution detected. Download artifacts with:\\n"
                    f"  colab download -s name2demo-train {bundle_path} ./training/artifacts/name2demo_artifacts.zip"
                )
            """,
            "cell-09-download",
        ),
    ]

    notebook: dict[str, Any] = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
                "version": "3.11.0",
            },
            "accelerator": "GPU",
            "colab": {
                "name": f"{cfg.project_name}_colab.ipynb",
                "provenance": [],
                "gpuType": cfg.recommended_gpu,
                "machine_shape": "hm",
            },
            "name2demo_bundle_complete": has_pipeline,
        },
        "cells": cells,
    }
    return notebook


def validate_notebook(notebook_or_path: dict[str, Any] | str | Path) -> dict[str, Any]:
    """Validate nbformat v4.5 schema and AST-parse every Python code cell."""
    if isinstance(notebook_or_path, (str, Path)):
        nb = json.loads(Path(notebook_or_path).read_text(encoding="utf-8"))
    else:
        nb = notebook_or_path

    if nb.get("nbformat") != 4:
        raise ValueError(f"Expected nbformat=4, got {nb.get('nbformat')!r}")
    cells = nb.get("cells")
    if not isinstance(cells, list) or not cells:
        raise ValueError("Notebook must contain a non-empty `cells` list")

    code_cells = 0
    md_cells = 0
    titled_cells = 0
    for idx, cell in enumerate(cells):
        ctype = cell.get("cell_type")
        source = cell.get("source", [])
        text = "".join(source) if isinstance(source, list) else str(source)
        if ctype == "code":
            code_cells += 1
            if text.lstrip().startswith("# @title"):
                titled_cells += 1
            try:
                ast.parse(text, filename=f"cell_{idx}.py")
            except SyntaxError as exc:
                raise SyntaxError(
                    f"Syntax error in code cell {idx} ({cell.get('id')}): {exc}"
                ) from exc
        elif ctype == "markdown":
            md_cells += 1
        else:
            raise ValueError(f"Unsupported cell_type {ctype!r} at cell {idx}")

    return {
        "valid": True,
        "total_cells": len(cells),
        "code_cells": code_cells,
        "markdown_cells": md_cells,
        "titled_code_cells": titled_cells,
        "bundle_complete": bool(nb.get("metadata", {}).get("name2demo_bundle_complete")),
    }


def write_notebook(
    training_dir: str | Path,
    output_path: str | Path,
    *,
    config: NotebookConfig | None = None,
    include_modules: Sequence[str] | None = None,
    require_complete: bool = False,
) -> tuple[Path, dict[str, Any]]:
    """Generate, validate, and write the Colab `.ipynb` file."""
    nb = build_notebook_dict(
        training_dir,
        config=config,
        include_modules=include_modules,
        require_complete=require_complete,
    )
    validation = validate_notebook(nb)
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(nb, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return out, validation


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build a self-contained Google Colab training notebook for name2demo."
    )
    parser.add_argument(
        "--training-dir",
        type=Path,
        default=Path(__file__).resolve().parent,
        help="Directory containing training/*.py modules.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parent / "name2demo_colab.ipynb",
        help="Destination .ipynb path.",
    )
    parser.add_argument(
        "--gpu",
        default="A100",
        choices=["T4", "L4", "G4", "A100", "H100"],
        help="Recommended Colab GPU metadata.",
    )
    parser.add_argument(
        "--total-steps",
        type=int,
        default=24000,
        help="Default total training steps embedded in CONFIG.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=2048,
        help="Default batch size embedded in CONFIG.",
    )
    parser.add_argument(
        "--require-complete",
        action="store_true",
        help="Fail if Phase 2 modules (tokenizer.py, data.py, model.py, train.py) are missing.",
    )
    args = parser.parse_args(argv)

    cfg = NotebookConfig(
        recommended_gpu=args.gpu,
        total_steps=args.total_steps,
        batch_size=args.batch_size,
    )
    out_path, summary = write_notebook(
        args.training_dir,
        args.output,
        config=cfg,
        require_complete=args.require_complete,
    )
    print(f"Generated {out_path} ({out_path.stat().st_size:,} bytes): {json.dumps(summary)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
