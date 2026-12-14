"""Mainstream Modern `NameTransformer` (`name2demo-v1`) — 100% Zero-Conv Transformer Encoder.

Exact specification (`name2demo-v1`, Qwen3 / Gemma-3 / ModernBERT standard):
- Token Embedding (`4096 x 192`) + Segment Embedding (`4 x 192`) + Embedding RMSNorm
- 6 Standard Modern Transformer Blocks (`d_model=192, n_heads=6, head_dim=32, d_ff=512`):
  1. Pre-RMSNorm -> Standard Multi-Head Self-Attention with QK-RMSNorm + Half-Rotation RoPE (`theta=1000`, `L<=24`) -> LayerScale + Residual
  2. Pre-RMSNorm -> SwiGLU FFN (`SiLU(W_gate x) * (W_up x) -> W_down`) -> LayerScale + Residual
- Final RMSNorm -> Dual-Query Multi-Head Cross-Attention Pooling (separate learned `q_gender` and `q_race`)
  concatenated with `[CLS]` -> SiLU MLP Heads (`head_hidden=96`) -> Baked Post-Hoc Temperature Scaling + Softmax

ONNX Opset 17 Guarantee:
- 100% ZERO Conv1d, ZERO LSTM/GRU, ZERO custom SDPA/RMSNormalization/RotaryEmbedding ops.
- Pure elementary opset 17 ops (`tract_ok=True`, `ort_ok=True`) with dynamic `[batch, seq_len]`
  supporting all three Rust `tract-onnx` length buckets (`L = 10, 16, 24`).
- ~3.63M trainable params -> ~7.05 MB `fp16_weights` ONNX (`max_abs_diff < 5e-4` vs FP32).
"""

from __future__ import annotations

import copy
from dataclasses import asdict, dataclass
from typing import Any

import torch
import torch.nn as nn

from .tokenizer import DEFAULT_VOCAB_SIZE, MAX_SEQ_LEN, NUM_SEGMENTS


@dataclass
class NameTransformerConfig:
    """Configuration for `NameTransformer` (`name2demo-v1`)."""

    model_version: str = "name2demo-v1"
    preset: str = "v1"
    vocab_size: int = DEFAULT_VOCAB_SIZE
    num_segments: int = NUM_SEGMENTS
    max_seq_len: int = MAX_SEQ_LEN
    d_model: int = 192
    n_layers: int = 6
    n_heads: int = 6
    d_ff: int = 512
    head_hidden: int = 96
    num_gender_classes: int = 2
    num_race_classes: int = 5
    rope_theta: float = 1000.0
    rms_eps: float = 1e-6
    layerscale_init: float = 0.1
    dropout: float = 0.10

    @classmethod
    def from_preset(cls, preset: str = "v1", **overrides: Any) -> "NameTransformerConfig":
        presets: dict[str, dict[str, Any]] = {
            # Production v1 spec: 6 layers, d=192, h=6 (hd=32), ff=512 -> ~3.63M params w/ 4096 vocab (~7.05 MB fp16_weights)
            "v1": dict(
                preset="v1",
                model_version="name2demo-v1",
                d_model=192,
                n_layers=6,
                n_heads=6,
                d_ff=512,
                head_hidden=96,
                dropout=0.10,
            ),
            # Compact variant: 4 layers, d=128, h=4, ff=320
            "small": dict(
                preset="small",
                model_version="name2demo-small",
                d_model=128,
                n_layers=4,
                n_heads=4,
                d_ff=320,
                head_hidden=64,
                dropout=0.08,
            ),
        }
        if preset not in presets:
            raise ValueError(f"Unknown preset {preset!r}; expected one of {list(presets)}")
        kwargs = dict(presets[preset])
        kwargs.update(overrides)
        return cls(**kwargs)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _silu(x: torch.Tensor) -> torch.Tensor:
    """Explicit SiLU via `x * sigmoid(x)` -> pure ONNX `Sigmoid` + `Mul`."""
    return x * torch.sigmoid(x)


def _linear_matmul(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """Linear projection via `MatMul` (+ `Add`), avoiding `Gemm` for pure opset-17 graphs."""
    out = torch.matmul(x, weight.transpose(0, 1))
    if bias is not None:
        out = out + bias
    return out


class RMSNorm(nn.Module):
    """Pure opset-17 RMSNorm (`Mul`, `ReduceMean`, `Add`, `Sqrt`, `Div`, `Mul`)."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Upcast under FP16/BF16 AMP to prevent x*x overflow (e.g., on T4 FP16),
        # while emitting ZERO extra Cast nodes when exporting in FP32 to ONNX.
        orig_dtype = x.dtype
        if orig_dtype != torch.float32:
            x_f = x.float()
            mean_sq = torch.mean(x_f * x_f, dim=-1, keepdim=True)
            rms = torch.sqrt(mean_sq + self.eps)
            return ((x_f / rms) * self.weight.float()).to(orig_dtype)
        mean_sq = torch.mean(x * x, dim=-1, keepdim=True)
        rms = torch.sqrt(mean_sq + self.eps)
        return (x / rms) * self.weight


class MultiHeadRoPEAttention(nn.Module):
    """Standard Multi-Head Self-Attention with QK-RMSNorm and Half-Rotation RoPE."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        rms_eps: float = 1e-6,
        layerscale_init: float = 0.1,
        dropout: float = 0.08,
    ) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model={d_model} not divisible by n_heads={n_heads}")
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        if self.head_dim % 2 != 0:
            raise ValueError(f"head_dim={self.head_dim} must be even for RoPE")
        self.scale = float(self.head_dim) ** -0.5

        self.norm = RMSNorm(d_model, eps=rms_eps)
        self.wq = nn.Parameter(torch.empty(d_model, d_model))
        self.wk = nn.Parameter(torch.empty(d_model, d_model))
        self.wv = nn.Parameter(torch.empty(d_model, d_model))
        self.wo = nn.Parameter(torch.empty(d_model, d_model))
        for w in (self.wq, self.wk, self.wv, self.wo):
            nn.init.xavier_uniform_(w)

        self.q_norm = RMSNorm(self.head_dim, eps=rms_eps)
        self.k_norm = RMSNorm(self.head_dim, eps=rms_eps)
        self.layerscale = nn.Parameter(torch.full((d_model,), float(layerscale_init)))
        self.attn_drop = nn.Dropout(dropout)
        self.resid_drop = nn.Dropout(dropout)

    def _apply_rope(
        self,
        x: torch.Tensor,
        rope_cos: torch.Tensor,
        rope_sin: torch.Tensor,
    ) -> torch.Tensor:
        half = self.head_dim // 2
        x1 = x[:, :, :, :half]
        x2 = x[:, :, :, half:]
        r1 = x1 * rope_cos - x2 * rope_sin
        r2 = x1 * rope_sin + x2 * rope_cos
        return torch.cat([r1, r2], dim=-1)

    def forward(
        self,
        x: torch.Tensor,
        mask_bias_4d: torch.Tensor,
        rope_cos: torch.Tensor,
        rope_sin: torch.Tensor,
    ) -> torch.Tensor:
        b, l, d = x.shape
        u = self.norm(x)

        q = _linear_matmul(u, self.wq).reshape(b, l, self.n_heads, self.head_dim).transpose(1, 2)
        k = _linear_matmul(u, self.wk).reshape(b, l, self.n_heads, self.head_dim).transpose(1, 2)
        v = _linear_matmul(u, self.wv).reshape(b, l, self.n_heads, self.head_dim).transpose(1, 2)

        q = self._apply_rope(self.q_norm(q), rope_cos, rope_sin)
        k = self._apply_rope(self.k_norm(k), rope_cos, rope_sin)

        scores = torch.matmul(q, k.transpose(2, 3)) * self.scale + mask_bias_4d
        attn = self.attn_drop(torch.softmax(scores, dim=-1))

        ctx = torch.matmul(attn, v).transpose(1, 2).reshape(b, l, d)
        out = _linear_matmul(ctx, self.wo)
        return x + self.resid_drop(out * self.layerscale)


class SwiGLUFFN(nn.Module):
    """Bias-free SwiGLU feed-forward network with LayerScale."""

    def __init__(
        self,
        d_model: int,
        d_ff: int,
        rms_eps: float = 1e-6,
        layerscale_init: float = 0.1,
        dropout: float = 0.08,
    ) -> None:
        super().__init__()
        self.norm = RMSNorm(d_model, eps=rms_eps)
        self.w_gate = nn.Parameter(torch.empty(d_ff, d_model))
        self.w_up = nn.Parameter(torch.empty(d_ff, d_model))
        self.w_down = nn.Parameter(torch.empty(d_model, d_ff))
        nn.init.xavier_uniform_(self.w_gate)
        nn.init.xavier_uniform_(self.w_up)
        nn.init.xavier_uniform_(self.w_down)
        self.layerscale = nn.Parameter(torch.full((d_model,), float(layerscale_init)))
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        u = self.norm(x)
        h = _silu(_linear_matmul(u, self.w_gate)) * _linear_matmul(u, self.w_up)
        y = _linear_matmul(self.drop(h), self.w_down)
        return x + self.drop(y * self.layerscale)


class TransformerBlock(nn.Module):
    """Mainstream Modern Transformer block: Pre-RMSNorm + RoPE QK-Norm MHA + SwiGLU FFN."""

    def __init__(self, cfg: NameTransformerConfig) -> None:
        super().__init__()
        self.attn = MultiHeadRoPEAttention(
            d_model=cfg.d_model,
            n_heads=cfg.n_heads,
            rms_eps=cfg.rms_eps,
            layerscale_init=cfg.layerscale_init,
            dropout=cfg.dropout,
        )
        self.ffn = SwiGLUFFN(
            d_model=cfg.d_model,
            d_ff=cfg.d_ff,
            rms_eps=cfg.rms_eps,
            layerscale_init=cfg.layerscale_init,
            dropout=cfg.dropout,
        )

    def forward(
        self,
        x: torch.Tensor,
        mask_bias_4d: torch.Tensor,
        rope_cos: torch.Tensor,
        rope_sin: torch.Tensor,
    ) -> torch.Tensor:
        x = self.attn(x, mask_bias_4d, rope_cos, rope_sin)
        x = self.ffn(x)
        return x


class TaskAttentionPooling(nn.Module):
    """Multi-head cross-attention pooling with separate learned Gender & US Race queries."""

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.08) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.scale = float(self.head_dim) ** -0.5

        # Query 0 = Gender, Query 1 = US Race; broadcasts directly in MatMul (no ONNX Expand!)
        self.task_queries = nn.Parameter(torch.randn(1, 2, d_model) * 0.02)
        self.wk = nn.Parameter(torch.empty(d_model, d_model))
        self.wv = nn.Parameter(torch.empty(d_model, d_model))
        self.wo = nn.Parameter(torch.empty(d_model, d_model))
        for w in (self.wk, self.wv, self.wo):
            nn.init.xavier_uniform_(w)
        self.drop = nn.Dropout(dropout)

    def forward(
        self,
        h: torch.Tensor,
        mask_bias_4d: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        b, l, d = h.shape
        q = self.task_queries.reshape(1, 2, self.n_heads, self.head_dim).transpose(1, 2)
        k = _linear_matmul(h, self.wk).reshape(b, l, self.n_heads, self.head_dim).transpose(1, 2)
        v = _linear_matmul(h, self.wv).reshape(b, l, self.n_heads, self.head_dim).transpose(1, 2)

        scores = torch.matmul(q, k.transpose(2, 3)) * self.scale + mask_bias_4d
        attn = self.drop(torch.softmax(scores, dim=-1))
        pooled = torch.matmul(attn, v).transpose(1, 2).reshape(b, 2, d)
        pooled = _linear_matmul(pooled, self.wo)
        return pooled[:, 0, :], pooled[:, 1, :]


class ClassificationHead(nn.Module):
    """2-layer SiLU MLP head using `MatMul` + `Add`."""

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int,
        num_classes: int,
        dropout: float = 0.08,
    ) -> None:
        super().__init__()
        self.w1 = nn.Parameter(torch.empty(hidden_dim, in_dim))
        self.b1 = nn.Parameter(torch.zeros(hidden_dim))
        self.w2 = nn.Parameter(torch.empty(num_classes, hidden_dim))
        self.b2 = nn.Parameter(torch.zeros(num_classes))
        nn.init.xavier_uniform_(self.w1)
        nn.init.xavier_uniform_(self.w2)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.drop(_silu(_linear_matmul(x, self.w1, self.b1)))
        return _linear_matmul(h, self.w2, self.b2)


class NameTransformer(nn.Module):
    """Unified multi-task `NameTransformer` (`name2demo-v1`) for Gender + 5-class US Race."""

    def __init__(self, config: NameTransformerConfig | None = None) -> None:
        super().__init__()
        cfg = config or NameTransformerConfig.from_preset("v1")
        self.config = cfg

        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.seg_emb = nn.Embedding(cfg.num_segments, cfg.d_model)
        nn.init.normal_(self.tok_emb.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.seg_emb.weight, mean=0.0, std=0.02)

        self.embed_norm = RMSNorm(cfg.d_model, eps=cfg.rms_eps)
        self.embed_drop = nn.Dropout(cfg.dropout)

        self.blocks = nn.ModuleList(
            [TransformerBlock(cfg) for _ in range(cfg.n_layers)]
        )
        self.final_norm = RMSNorm(cfg.d_model, eps=cfg.rms_eps)
        self.task_pool = TaskAttentionPooling(
            d_model=cfg.d_model,
            n_heads=cfg.n_heads,
            dropout=cfg.dropout,
        )

        self.gender_head = ClassificationHead(
            in_dim=2 * cfg.d_model,
            hidden_dim=cfg.head_hidden,
            num_classes=cfg.num_gender_classes,
            dropout=cfg.dropout,
        )
        self.race_head = ClassificationHead(
            in_dim=2 * cfg.d_model,
            hidden_dim=cfg.head_hidden,
            num_classes=cfg.num_race_classes,
            dropout=cfg.dropout,
        )

        # Precomputed Half-Rotation RoPE tables (1, 1, MAX_SEQ_LEN, head_dim // 2)
        head_dim = cfg.d_model // cfg.n_heads
        half = head_dim // 2
        inv_freq = 1.0 / (
            float(cfg.rope_theta) ** (torch.arange(0, half, dtype=torch.float32) / float(half))
        )
        positions = torch.arange(cfg.max_seq_len, dtype=torch.float32)
        angles = torch.outer(positions, inv_freq)
        self.register_buffer("rope_cos", torch.cos(angles).reshape(1, 1, cfg.max_seq_len, half))
        self.register_buffer("rope_sin", torch.sin(angles).reshape(1, 1, cfg.max_seq_len, half))

        # Post-hoc inverse calibration temperatures baked into ONNX
        self.register_buffer("inv_temp_gender", torch.tensor(1.0, dtype=torch.float32))
        self.register_buffer("inv_temp_race", torch.tensor(1.0, dtype=torch.float32))

    def set_temperatures(self, *, gender_temp: float = 1.0, race_temp: float = 1.0) -> None:
        if gender_temp <= 0.0 or race_temp <= 0.0:
            raise ValueError(f"Temperatures must be > 0, got gender={gender_temp}, race={race_temp}")
        self.inv_temp_gender.fill_(1.0 / float(gender_temp))
        self.inv_temp_race.fill_(1.0 / float(race_temp))

    def count_parameters(self) -> dict[str, int]:
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        buffers = sum(b.numel() for b in self.buffers())
        return {
            "trainable_params": int(trainable),
            "buffer_elements": int(buffers),
            "total_params": int(trainable + 2),
        }

    def forward_logits(
        self,
        input_ids: torch.Tensor,
        segment_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return uncalibrated `(gender_logits, race_logits)` for training & calibration."""
        b, l = input_ids.shape
        mask_bias_4d = (1.0 - attention_mask.reshape(b, 1, 1, l)) * (-1e4)

        rope_cos = self.rope_cos[:, :, :l, :]
        rope_sin = self.rope_sin[:, :, :l, :]

        x = self.tok_emb(input_ids) + self.seg_emb(segment_ids)
        x = self.embed_drop(self.embed_norm(x))

        for blk in self.blocks:
            x = blk(x, mask_bias_4d, rope_cos, rope_sin)

        h = self.final_norm(x)
        cls_vec = h[:, 0, :]
        g_pool, r_pool = self.task_pool(h, mask_bias_4d)

        gender_logits = self.gender_head(torch.cat([g_pool, cls_vec], dim=-1))
        race_logits = self.race_head(torch.cat([r_pool, cls_vec], dim=-1))
        return gender_logits, race_logits

    def forward(
        self,
        input_ids: torch.Tensor,
        segment_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Production ONNX forward: returns calibrated `(gender_probs, race_probs)`."""
        gender_logits, race_logits = self.forward_logits(input_ids, segment_ids, attention_mask)
        gender_probs = torch.softmax(gender_logits * self.inv_temp_gender, dim=-1)
        race_probs = torch.softmax(race_logits * self.inv_temp_race, dim=-1)
        return gender_probs, race_probs


class ModelEMA:
    """Exponential Moving Average (EMA) shadow weights for stronger calibration & generalization."""

    def __init__(self, model: nn.Module, decay: float = 0.999) -> None:
        self.decay = float(decay)
        self.ema = copy.deepcopy(model).eval()
        for p in self.ema.parameters():
            p.requires_grad_(False)
        self.num_updates = 0

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        self.num_updates += 1
        d = min(self.decay, (1.0 + self.num_updates) / (10.0 + self.num_updates))
        # EMA-average ONLY trainable parameters; copy buffers (e.g. rope_cos/rope_sin) verbatim!
        for (_, ema_p), (_, src_p) in zip(
            self.ema.named_parameters(), model.named_parameters()
        ):
            if src_p.dtype.is_floating_point:
                ema_p.data.mul_(d).add_(src_p.detach().data, alpha=1.0 - d)
            else:
                ema_p.data.copy_(src_p.detach().data)
        for (_, ema_b), (_, src_b) in zip(
            self.ema.named_buffers(), model.named_buffers()
        ):
            ema_b.copy_(src_b)

    def state_dict(self) -> dict[str, Any]:
        return {
            "decay": self.decay,
            "num_updates": self.num_updates,
            "model": self.ema.state_dict(),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.decay = float(state["decay"])
        self.num_updates = int(state["num_updates"])
        self.ema.load_state_dict(state["model"])


def build_optimizer_param_groups(
    model: nn.Module,
    *,
    weight_decay: float = 0.02,
) -> list[dict[str, Any]]:
    """Apply AdamW weight decay ONLY to 2D+ hidden projection weights (exclude emb, norm, LS, bias)."""
    decay_params: list[nn.Parameter] = []
    no_decay_params: list[nn.Parameter] = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if (
            param.ndim < 2
            or "emb" in name
            or "norm" in name
            or "layerscale" in name
            or "task_queries" in name
            or name.endswith(".bias")
            or name.endswith(".b1")
            or name.endswith(".b2")
        ):
            no_decay_params.append(param)
        else:
            decay_params.append(param)
    return [
        {"params": decay_params, "weight_decay": float(weight_decay)},
        {"params": no_decay_params, "weight_decay": 0.0},
    ]


def zeropower_via_newtonschulz5(g: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """5-step quintic Newton-Schulz orthogonalization (Jordan 2024 / Kimi K2 Muon).

    Computes an approximate nearest semi-orthogonal matrix to `g` in float32 for
    numerical stability across both Turing (T4) and Ampere/Hopper GPUs.
    """
    assert g.ndim == 2
    a, b, c = (3.4445, -4.7750, 2.0315)
    x = g.float()
    transposed = x.size(0) > x.size(1)
    if transposed:
        x = x.T
    x = x / (x.norm() + 1e-7)
    for _ in range(steps):
        a_mat = x @ x.T
        b_mat = b * a_mat + c * (a_mat @ a_mat)
        x = a * x + b_mat @ x
    if transposed:
        x = x.T
    return x


class MuonAdamW(torch.optim.Optimizer):
    """Unified SOTA hybrid Muon + AdamW optimizer (compatible with AMP GradScaler).

    - Hidden 2D Transformer projection matrices (`use_muon=True`) use Muon:
      Nesterov momentum -> 5-step Newton-Schulz orthogonalization -> Kimi-K2 RMS
      matching scale `0.2 * sqrt(max(m, n))` + decoupled weight decay.
    - Embeddings, RMSNorm, LayerScale, task queries, biases, and classification heads
      (`use_muon=False`) use standard decoupled AdamW.
    """

    def __init__(
        self,
        model: nn.Module,
        *,
        adamw_lr: float = 1.2e-3,
        muon_lr: float | None = None,
        weight_decay: float = 0.04,
        muon_momentum: float = 0.95,
        adamw_betas: tuple[float, float] = (0.9, 0.95),
        adamw_eps: float = 1e-8,
        ns_steps: int = 5,
    ) -> None:
        eff_muon_lr = float(muon_lr) if muon_lr is not None else float(adamw_lr) * 4.0

        muon_params: list[nn.Parameter] = []
        adamw_decay: list[nn.Parameter] = []
        adamw_no_decay: list[nn.Parameter] = []

        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue
            is_hidden_2d = (
                param.ndim == 2
                and (name.startswith("blocks.") or name.startswith("task_pool."))
                and "norm" not in name
                and "emb" not in name
                and "task_queries" not in name
            )
            if is_hidden_2d:
                muon_params.append(param)
            elif (
                param.ndim < 2
                or "emb" in name
                or "norm" in name
                or "layerscale" in name
                or "task_queries" in name
                or name.endswith(".bias")
                or name.endswith(".b1")
                or name.endswith(".b2")
            ):
                adamw_no_decay.append(param)
            else:
                adamw_decay.append(param)

        param_groups: list[dict[str, Any]] = []
        if muon_params:
            param_groups.append(
                {
                    "params": muon_params,
                    "use_muon": True,
                    "lr": eff_muon_lr,
                    "base_lr": eff_muon_lr,
                    "momentum": float(muon_momentum),
                    "weight_decay": float(weight_decay),
                    "ns_steps": int(ns_steps),
                }
            )
        if adamw_decay:
            param_groups.append(
                {
                    "params": adamw_decay,
                    "use_muon": False,
                    "lr": float(adamw_lr),
                    "base_lr": float(adamw_lr),
                    "betas": adamw_betas,
                    "eps": float(adamw_eps),
                    "weight_decay": float(weight_decay),
                }
            )
        if adamw_no_decay:
            param_groups.append(
                {
                    "params": adamw_no_decay,
                    "use_muon": False,
                    "lr": float(adamw_lr),
                    "base_lr": float(adamw_lr),
                    "betas": adamw_betas,
                    "eps": float(adamw_eps),
                    "weight_decay": 0.0,
                }
            )
        super().__init__(param_groups, defaults={})

    @torch.no_grad()
    def step(self, closure: Any = None) -> Any:
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = float(group["lr"])
            wd = float(group["weight_decay"])

            if group["use_muon"]:
                mu = float(group["momentum"])
                ns_steps = int(group["ns_steps"])
                for p in group["params"]:
                    if p.grad is None:
                        continue
                    g = p.grad
                    state = self.state[p]
                    buf = state.get("momentum_buffer")
                    if buf is None:
                        buf = torch.zeros_like(g)
                        state["momentum_buffer"] = buf
                    buf.mul_(mu).add_(g)
                    # Nesterov lookahead gradient -> 5-step Newton-Schulz orthogonalization
                    g_nesterov = g.add(buf, alpha=mu)
                    orth = zeropower_via_newtonschulz5(g_nesterov, steps=ns_steps)
                    # Kimi-K2 RMS-matched update scaling: 0.2 * sqrt(max(m, n))
                    rms_scale = 0.2 * (float(max(p.shape[0], p.shape[1])) ** 0.5)
                    if wd > 0.0:
                        p.mul_(1.0 - lr * wd)
                    p.add_(orth.to(p.dtype), alpha=-lr * rms_scale)
            else:
                beta1, beta2 = group["betas"]
                eps = float(group["eps"])
                for p in group["params"]:
                    if p.grad is None:
                        continue
                    g = p.grad
                    state = self.state[p]
                    if len(state) == 0:
                        state["step"] = 0
                        state["exp_avg"] = torch.zeros_like(p)
                        state["exp_avg_sq"] = torch.zeros_like(p)
                    state["step"] += 1
                    step_t = state["step"]
                    exp_avg = state["exp_avg"]
                    exp_avg_sq = state["exp_avg_sq"]

                    exp_avg.mul_(beta1).add_(g, alpha=1.0 - beta1)
                    exp_avg_sq.mul_(beta2).addcmul_(g, g, value=1.0 - beta2)

                    bias_c1 = 1.0 - beta1 ** step_t
                    bias_c2 = 1.0 - beta2 ** step_t
                    step_size = lr / bias_c1
                    denom = (exp_avg_sq.sqrt() / (bias_c2 ** 0.5)).add_(eps)

                    if wd > 0.0:
                        p.mul_(1.0 - lr * wd)
                    p.addcdiv_(exp_avg, denom, value=-step_size)
        return loss
