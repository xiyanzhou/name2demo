"""Local verification suite for the Phase 1 `training/` harness.

Tests:
1. `training/metrics.py`:
   - Hard-label metrics (Macro/Weighted-F1, exact tie-aware AUROC, Brier, ECE/MCE/Classwise-ECE,
     selective confidence thresholds, Markdown & JSON formatting).
   - Soft-label metrics (Census-style KL, JS, TV, MAE, Soft Brier, weighted vs unweighted R^2).
   - Temperature scaling recovery on overconfident (`T > 1`) & underconfident (`T < 1`) logits
     for both hard labels and soft distributions, plus `MultiHeadCalibrator` JSON round-trip.
2. `training/export_onnx.py`:
   - End-to-end PyTorch -> ONNX opset 17 export using a frontier mini Hybrid Conformer /
     Micro-Transformer (RMSNorm, precomputed RoPE, QK-Norm MHA, SwiGLU, Depthwise Conv1d,
     Task-specific Multi-Query Attentive Pooling for Gender + US Race heads).
   - Calibrated temperature baking via `build_calibrated_export_wrapper`.
   - Strict `audit_onnx_ops` asserting ZERO disallowed/custom ops (`ort_compatible` & `tract_friendly`).
   - Compression variants (`fp32`, `fp16_weights`, `int8_weights`, `int8_dynamic`), metadata
     round-trip, and multi-batch + field-dropout `[MASK]` parity (`max_abs_diff < 1e-4` for FP32).
3. `training/build_notebook.py` & `training/colab_runner.py`:
   - Generates `.ipynb`, validates nbformat v4.5 + `ast.parse` on all cells, verifies tarball & dry-run.
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path
from unittest import mock

import numpy as np

# Ensure repo root is importable when executed directly as `python training/test_harness.py`.
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from training import build_notebook, colab_runner, export_onnx, metrics, tokenizer


def test_metrics_hard_and_soft() -> None:
    rng = np.random.default_rng(12345)

    # --- 1. Binary AUROC with ties ---
    y_bin = np.array([0, 0, 1, 1, 0, 1])
    s_perfect = np.array([0.1, 0.2, 0.8, 0.9, 0.3, 0.7])
    assert abs((metrics.compute_auroc_binary(y_bin, s_perfect) or 0.0) - 1.0) < 1e-12
    s_tied = np.array([0.5, 0.5, 0.5, 0.5, 0.5, 0.5])
    assert abs((metrics.compute_auroc_binary(y_bin, s_tied) or 0.0) - 0.5) < 1e-12

    # --- 2. Multi-class US Race hard-label evaluation ---
    race_classes = ["white", "black", "hispanic", "api", "other"]
    n = 2000
    y_true = rng.choice(len(race_classes), size=n, p=[0.55, 0.15, 0.18, 0.08, 0.04])
    logits = rng.normal(0.0, 0.8, size=(n, len(race_classes)))
    logits[np.arange(n), y_true] += 2.2

    rep = metrics.evaluate_hard_labels(
        logits,
        y_true,
        race_classes,
        from_logits=True,
        confidence_thresholds=[0.5, 0.7, 0.9],
    )
    assert rep["n_samples"] == n
    assert 0.5 < rep["accuracy"] < 1.0
    assert rep["top2_accuracy"] >= rep["accuracy"]
    assert 0.0 <= rep["ece"] <= 1.0
    assert 0.0 <= rep["ece_classwise"] <= 1.0
    assert rep["auroc_macro"] is not None and rep["auroc_macro"] > 0.85
    assert "0.70" in rep["selective_prediction"]
    assert (
        rep["selective_prediction"]["0.90"]["accuracy"]
        >= rep["selective_prediction"]["0.50"]["accuracy"] - 0.05
    )

    md = metrics.format_hard_report_markdown(rep, title="US Race Test")
    assert "Macro-F1" in md and "hispanic" in md

    # --- 3. Soft-label Census-style evaluation ---
    q_raw = rng.dirichlet(np.array([2.5, 0.8, 1.0, 0.6, 0.3]), size=500)
    # Exact match must give 0 KL, 0 JS, 0 TV, 0 MAE, R^2 = 1.0
    soft_exact = metrics.evaluate_soft_labels(q_raw, q_raw, race_classes)
    assert soft_exact["kl_divergence"] < 1e-9
    assert soft_exact["js_divergence"] < 1e-9
    assert soft_exact["tv_distance"] < 1e-9
    assert soft_exact["top1_agreement"] == 1.0
    for c in race_classes:
        assert abs(soft_exact["per_class"][c]["r2"] - 1.0) < 1e-9

    # Perturbed predictions with Census-like population weights
    counts = rng.integers(100, 100_000, size=500)
    noisy_p = np.clip(q_raw + rng.normal(0.0, 0.05, size=q_raw.shape), 1e-4, 1.0)
    noisy_p /= noisy_p.sum(axis=-1, keepdims=True)
    soft_rep = metrics.evaluate_soft_labels(
        noisy_p, q_raw, race_classes, sample_weights=counts
    )
    assert soft_rep["weighted"] is True
    assert soft_rep["kl_divergence"] > 0.0
    assert abs(soft_rep["cross_entropy"] - soft_rep["target_entropy"] - soft_rep["kl_divergence"]) < 1e-9
    md_soft = metrics.format_soft_report_markdown(soft_rep, title="Census 2010 Surnames")
    assert "KL Divergence" in md_soft

    # --- 4. Post-hoc Temperature Scaling (overconfident & underconfident recovery) ---
    # Construct calibrated logits z*, draw y ~ Categorical(softmax(z*)), then scale by T_true = 2.5
    n_cal = 10_000
    z_star = rng.normal(0.0, 1.4, size=(n_cal, 5))
    p_star = metrics.softmax_np(z_star)
    cdf = np.cumsum(p_star, axis=-1)
    u = rng.uniform(0.0, 1.0, size=(n_cal, 1))
    y_cal = np.argmax(u < cdf, axis=-1)

    z_overconfident = z_star * 2.5
    calibrator = metrics.MultiHeadCalibrator()
    res_race = calibrator.fit_head("race:first_last", z_overconfident, y_cal)
    assert res_race.converged
    assert 2.25 <= res_race.temperature <= 2.75, f"Expected T~2.5, got {res_race.temperature}"
    assert res_race.loss_after < res_race.loss_before
    assert (res_race.ece_after or 1.0) < (res_race.ece_before or 0.0)

    # Soft-label temperature recovery (exact noiseless recovery!)
    z_underconfident = z_star * 0.4
    res_soft = calibrator.fit_head(
        "race:census_soft", z_underconfident, p_star, soft_targets=True
    )
    assert res_soft.converged
    assert abs(res_soft.temperature - 0.4) < 1e-5, f"Expected T=0.4, got {res_soft.temperature}"

    # Binary 1D logits calibration
    z_bin_star = rng.normal(0.0, 1.8, size=(n_cal,))
    p_bin = 1.0 / (1.0 + np.exp(-z_bin_star))
    y_bin_cal = (rng.uniform(0.0, 1.0, size=n_cal) < p_bin).astype(np.int64)
    res_gender = calibrator.fit_head("gender:first_only", z_bin_star * 1.8, y_bin_cal)
    assert res_gender.converged
    assert 1.55 <= res_gender.temperature <= 2.05

    # Serialization round-trip & Markdown table
    ser = metrics.to_json_serializable(calibrator.to_dict())
    reloaded = metrics.MultiHeadCalibrator.from_dict(json.loads(json.dumps(ser)))
    assert abs(reloaded.get_temperature("race:first_last") - res_race.temperature) < 1e-12
    cal_md = metrics.format_calibration_summary(reloaded.results)
    assert "race:first_last" in cal_md and "gender:first_only" in cal_md
    print("[PASS] metrics.py (hard, soft, temperature scaling, serialization, markdown)")


def test_onnx_export_modern_primitives() -> None:
    """Test ONNX export + op audit + compression + parity on #7's modern primitives."""
    import torch
    import torch.nn as nn

    torch.manual_seed(42)

    class RMSNorm(nn.Module):
        """Pure opset-17 RMSNorm (Pow/ReduceMean/Add/Sqrt/Div/Mul — zero opset-23 ops)."""

        def __init__(self, dim: int, eps: float = 1e-6) -> None:
            super().__init__()
            self.eps = eps
            self.weight = nn.Parameter(torch.ones(dim))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            rms = torch.sqrt(torch.mean(x * x, dim=-1, keepdim=True) + self.eps)
            return (x / rms) * self.weight

    class MiniConformerBlock(nn.Module):
        """Mini frontier block: RMSNorm + RoPE + QK-Norm MHA + Depthwise Gated Conv + SwiGLU."""

        def __init__(self, dim: int, num_heads: int, max_len: int) -> None:
            super().__init__()
            assert dim % num_heads == 0
            self.dim = dim
            self.num_heads = num_heads
            self.head_dim = dim // num_heads

            self.norm_attn = RMSNorm(dim)
            self.qkv = nn.Linear(dim, 3 * dim, bias=False)
            self.q_norm = RMSNorm(self.head_dim)
            self.k_norm = RMSNorm(self.head_dim)
            self.proj = nn.Linear(dim, dim, bias=False)

            # Precomputed RoPE sin/cos tables (pure standard Mul/Add/Slice in ONNX)
            half = self.head_dim // 2
            inv_freq = 1.0 / (10000.0 ** (torch.arange(0, half, dtype=torch.float32) / half))
            pos = torch.arange(max_len, dtype=torch.float32)
            angles = torch.outer(pos, inv_freq)
            self.register_buffer("rope_cos", torch.cos(angles)[None, None, :, :])
            self.register_buffer("rope_sin", torch.sin(angles)[None, None, :, :])

            # Local depthwise gated convolution (Conformer-style)
            self.norm_conv = RMSNorm(dim)
            self.conv_pw1 = nn.Linear(dim, 2 * dim, bias=False)
            self.conv_dw = nn.Conv1d(
                dim, dim, kernel_size=3, padding=1, groups=dim, bias=True
            )
            self.conv_pw2 = nn.Linear(dim, dim, bias=False)

            # SwiGLU FFN
            self.norm_ffn = RMSNorm(dim)
            hidden = int(dim * 8 / 3)
            self.w_gate_up = nn.Linear(dim, 2 * hidden, bias=False)
            self.w_down = nn.Linear(hidden, dim, bias=False)

        def _apply_rope(self, x: torch.Tensor) -> torch.Tensor:
            # x: (B, H, L, D)
            seq_len = x.shape[2]
            cos = self.rope_cos[:, :, :seq_len, :]
            sin = self.rope_sin[:, :, :seq_len, :]
            half = self.head_dim // 2
            x1 = x[..., :half]
            x2 = x[..., half:]
            return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)

        def forward(self, x: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
            b, l, d = x.shape
            h_in = self.norm_attn(x)
            qkv = self.qkv(h_in).reshape(b, l, 3, self.num_heads, self.head_dim)
            q = self.q_norm(qkv[:, :, 0].transpose(1, 2))
            k = self.k_norm(qkv[:, :, 1].transpose(1, 2))
            v = qkv[:, :, 2].transpose(1, 2)
            q = self._apply_rope(q)
            k = self._apply_rope(k)

            # Explicit MatMul + Softmax attention (standard opset 17, no SDPA fusion)
            scale = float(self.head_dim) ** -0.5
            scores = torch.matmul(q, k.transpose(-2, -1)) * scale
            # attn_mask: (B, L) float 1.0 for valid tokens, 0.0 for pad
            mask_bias = (1.0 - attn_mask[:, None, None, :]) * (-1e4)
            attn = torch.softmax(scores + mask_bias, dim=-1)
            ctx = torch.matmul(attn, v).transpose(1, 2).reshape(b, l, d)
            x = x + self.proj(ctx)

            # Depthwise gated conv module
            c_in = self.conv_pw1(self.norm_conv(x))
            c_val, c_gate = torch.split(c_in, d, dim=-1)
            c = c_val * torch.sigmoid(c_gate) * attn_mask.unsqueeze(-1)
            c = self.conv_dw(c.transpose(1, 2)).transpose(1, 2)
            c = c * torch.sigmoid(c)  # SiLU via Sigmoid + Mul
            x = x + self.conv_pw2(c)

            # SwiGLU FFN
            f_in = self.w_gate_up(self.norm_ffn(x))
            hidden = f_in.shape[-1] // 2
            f_gate = f_in[..., :hidden]
            f_up = f_in[..., hidden:]
            x = x + self.w_down((f_gate * torch.sigmoid(f_gate)) * f_up)
            return x

    class MiniFrontierNameModel(nn.Module):
        """Miniature unified multi-head model verifying all #7 primitives in ONNX."""

        def __init__(self, vocab_size: int = 96, dim: int = 64, max_len: int = 48) -> None:
            super().__init__()
            self.emb = nn.Embedding(vocab_size, dim, padding_idx=0)
            self.stem_dw = nn.Conv1d(dim, dim, kernel_size=5, padding=2, groups=dim)
            self.stem_pw = nn.Linear(dim, dim, bias=False)
            self.blocks = nn.ModuleList(
                [MiniConformerBlock(dim, num_heads=4, max_len=max_len) for _ in range(2)]
            )
            self.final_norm = RMSNorm(dim)
            # Task-specific learned pooling queries (gender vs US race)
            self.gender_query = nn.Parameter(torch.randn(1, 1, dim) * 0.02)
            self.race_query = nn.Parameter(torch.randn(1, 1, dim) * 0.02)
            self.gender_head = nn.Linear(dim, 2)
            self.race_head = nn.Linear(dim, 5)
            self.scale = float(dim) ** -0.5

        def _pool(self, h: torch.Tensor, query: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
            # Cross-attention pooling: query (1, 1, D) attending over h (B, L, D)
            scores = torch.matmul(query, h.transpose(-2, -1)) * self.scale  # (B, 1, L)
            mask_bias = (1.0 - attn_mask[:, None, :]) * (-1e4)
            weights = torch.softmax(scores + mask_bias, dim=-1)
            return torch.matmul(weights, h).squeeze(1)

        def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> dict[str, torch.Tensor]:
            mask_f = attention_mask.to(torch.float32)
            x = self.emb(input_ids)
            x = x + self.stem_pw(self.stem_dw(x.transpose(1, 2)).transpose(1, 2))
            for blk in self.blocks:
                x = blk(x, mask_f)
            h = self.final_norm(x)
            g_vec = self._pool(h, self.gender_query, mask_f)
            r_vec = self._pool(h, self.race_query, mask_f)
            return {
                "gender_logits": self.gender_head(g_vec),
                "race_logits": self.race_head(r_vec),
            }

    base_model = MiniFrontierNameModel().eval()
    calibrated = export_onnx.build_calibrated_export_wrapper(
        base_model,
        output_keys=("gender_logits", "race_logits"),
        temperatures={"gender_logits": 1.15, "race_logits": 1.32},
        apply_softmax=True,
    )

    spec = export_onnx.ExportSpec(
        input_names=["input_ids", "attention_mask"],
        output_names=["gender_probs", "race_probs"],
        dynamic_axes={
            "input_ids": {0: "batch"},
            "attention_mask": {0: "batch"},
            "gender_probs": {0: "batch"},
            "race_probs": {0: "batch"},
        },
        opset_version=17,
        simplify=True,
        metadata={
            "name2demo.version": "0.1.0-phase1-test",
            "name2demo.race_labels": ["white", "black", "hispanic", "api", "other"],
            "name2demo.gender_labels": ["female", "male"],
            "name2demo.temperatures": {"gender": 1.15, "race": 1.32},
        },
    )

    def _make_batch(bs: int, seq_len: int = 48, seed: int = 0) -> dict[str, np.ndarray]:
        g = np.random.default_rng(seed)
        ids = g.integers(1, 95, size=(bs, seq_len), dtype=np.int64)
        lengths = g.integers(4, seq_len + 1, size=bs)
        mask = np.zeros((bs, seq_len), dtype=np.int64)
        for i, l in enumerate(lengths):
            mask[i, :l] = 1
            ids[i, l:] = 0
        return {"input_ids": ids, "attention_mask": mask}

    # Edge-case batch: minimal 3-token `[CLS][MASK][EOS]` + full length
    edge_ids = np.zeros((2, 48), dtype=np.int64)
    edge_mask = np.zeros((2, 48), dtype=np.int64)
    edge_ids[0, :3] = [1, 3, 2]
    edge_mask[0, :3] = 1
    edge_ids[1, :] = np.arange(1, 49, dtype=np.int64)
    edge_mask[1, :] = 1

    sample_b = _make_batch(4, seed=1)
    sample_inputs = (
        torch.from_numpy(sample_b["input_ids"]),
        torch.from_numpy(sample_b["attention_mask"]),
    )
    test_batches = [
        _make_batch(1, seed=10),
        _make_batch(7, seed=11),
        _make_batch(32, seed=12),
        {"input_ids": edge_ids, "attention_mask": edge_mask},
    ]

    with tempfile.TemporaryDirectory(prefix="name2demo_onnx_test_") as tmp:
        results = export_onnx.export_and_verify_variants(
            calibrated,
            sample_inputs,
            test_batches,
            tmp,
            "mini_frontier",
            spec,
            variants=("fp32", "fp16_weights", "int8_weights", "int8_dynamic"),
            outputs_are_probs=True,
        )

        # Verify FP32 strict parity (< 1e-4) and pure standard opset 17 ops
        fp32 = results["fp32"]
        assert fp32["audit"]["ort_compatible"] is True
        assert fp32["audit"]["tract_friendly"] is True, (
            f"Unexpected non-tract ops: {fp32['audit']}"
        )
        assert fp32["parity"]["all_passed"] is True
        for name, m in fp32["parity"]["outputs"].items():
            assert m["max_abs_diff"] < 1e-4, f"FP32 diff too high for {name}: {m}"

        # Verify metadata round-trip
        meta = export_onnx.read_metadata(fp32["path"])
        assert meta["name2demo.race_labels"] == ["white", "black", "hispanic", "api", "other"]
        assert meta["name2demo.temperatures"] == {"gender": 1.15, "race": 1.32}

        # Verify fp16_weights shrinks file cleanly & stays tract_friendly with tiny error
        fp16 = results["fp16_weights"]
        assert "error" not in fp16, fp16
        assert fp16["audit"]["tract_friendly"] is True
        assert fp16["parity"]["file_size_bytes"] < fp32["parity"]["file_size_bytes"]
        for name, m in fp16["parity"]["outputs"].items():
            assert m["max_abs_diff"] < 5e-3, f"FP16 diff too high for {name}: {m}"

        # Verify int8_weights shrinks even further & stays tract_friendly
        i8w = results["int8_weights"]
        assert "error" not in i8w, i8w
        assert i8w["audit"]["tract_friendly"] is True
        assert i8w["parity"]["file_size_bytes"] < fp16["parity"]["file_size_bytes"]

        print("[PASS] export_onnx.py (opset 17 frontier model audit, compression & parity):")
        for k, v in results.items():
            if "error" in v:
                print(f"   - {k}: SKIPPED/ERR ({v['error']})")
            else:
                p = v["parity"]
                a = v["audit"]
                g_d = p["outputs"]["gender_probs"]["max_abs_diff"]
                r_d = p["outputs"]["race_probs"]["max_abs_diff"]
                print(
                    f"   - {k:12s}: {p['file_size_bytes']/1024:6.1f} KB | "
                    f"tract_ok={a['tract_friendly']} | ort_ok={a['ort_compatible']} | "
                    f"max_diff(g={g_d:.2e}, r={r_d:.2e}) | "
                    f"ort_b1={p['ort_latency_ms_b1']}ms b64={p['ort_latency_ms_b64']}ms"
                )


def test_notebook_and_colab_runner() -> None:
    assert tokenizer.DEFAULT_VOCAB_SIZE == 4096
    nb_cfg = build_notebook.NotebookConfig(recommended_gpu="A100")
    assert nb_cfg.preset == "v1"
    assert nb_cfg.vocab_size == 4096
    assert nb_cfg.optimizer == "muon"

    training_dir = Path(__file__).resolve().parent
    with tempfile.TemporaryDirectory(prefix="name2demo_nb_test_") as tmp:
        out_nb = Path(tmp) / "test_colab.ipynb"
        nb_path, summary = build_notebook.write_notebook(
            training_dir,
            out_nb,
            config=nb_cfg,
            require_complete=True,
        )
        assert nb_path.is_file()
        assert summary["valid"] is True
        assert summary["bundle_complete"] is True
        assert summary["code_cells"] >= 8
        assert summary["titled_code_cells"] == summary["code_cells"]

        # Verify colab_runner tarball packing and dry-run flow
        tar_path = colab_runner.pack_training_tarball(
            training_dir, Path(tmp) / "bundle.tar.gz"
        )
        assert tar_path.is_file() and tar_path.stat().st_size > 0
        rc = colab_runner.main(["--gpu", "A100", "--dry-run", "--mode", "script"])
        assert rc == 0

        # Verify CI behavior when `colab` CLI is absent from PATH and DEFAULT_COLAB_BIN
        missing_bin = str(Path(tmp) / "nonexistent_colab_bin")
        with (
            mock.patch.object(colab_runner.shutil, "which", return_value=None),
            mock.patch.object(colab_runner, "DEFAULT_COLAB_BIN", missing_bin),
        ):
            assert colab_runner.resolve_colab_bin(dry_run=True) == "colab"
            assert (
                colab_runner.resolve_colab_bin("/custom/colab", dry_run=False)
                == "/custom/colab"
            )
            assert (
                colab_runner.main(["--gpu", "A100", "--dry-run", "--mode", "script"])
                == 0
            )
            assert (
                colab_runner.main(["--gpu", "A100", "--dry-run", "--mode", "notebook"])
                == 0
            )
            for fn in (
                lambda: colab_runner.resolve_colab_bin(dry_run=False),
                lambda: colab_runner.run_colab_job(
                    training_dir=training_dir,
                    local_artifact_dir=Path(tmp) / "arts",
                    dry_run=False,
                ),
            ):
                try:
                    fn()
                except FileNotFoundError:
                    pass
                else:
                    raise AssertionError(
                        "Expected FileNotFoundError when `colab` is missing and dry_run=False"
                    )
    print(f"[PASS] build_notebook.py & colab_runner.py ({summary})")


def main() -> int:
    test_metrics_hard_and_soft()
    test_notebook_and_colab_runner()
    try:
        import torch  # noqa: F401
        import onnx  # noqa: F401
        import onnxruntime  # noqa: F401
    except ImportError as exc:
        print(f"[SKIP] ONNX parity test skipped (missing dep: {exc})")
        return 0
    test_onnx_export_modern_primitives()
    print("ALL PHASE 1 HARNESS TESTS PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
