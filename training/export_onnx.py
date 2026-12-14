"""PyTorch -> ONNX export, op auditing, weight compression, and parity verification.

Designed for embedded Rust ONNX inference (`ort` and/or `tract-onnx`) with:
- Standard ONNX opset 17/18 export (single self-contained `.onnx` file, zero external `.data`).
- Built-in operator audit flagging non-standard / fused / opset-23 ops (e.g. `RMSNormalization`,
  `RotaryEmbedding`, `com.microsoft.*`).
- Embedded JSON metadata in ONNX `metadata_props` (labels, vocab, temperatures, version).
- Weight compression modes targeting ~2–4 MB embedded model size:
  * `fp32`: folded FP32 baseline.
  * `fp16_weights`: converts large FP32 initializers to FLOAT16 + standard `Cast(FLOAT)`
    (50% smaller, pure opset 17, runs at full FP32 SIMD speed in both `ort` and `tract-onnx`).
  * `int8_weights`: per-channel symmetric INT8 initializers + `Cast(FLOAT)` + `Mul(scale)`
    (~72% smaller, pure opset 17, compatible with both `ort` and `tract-onnx`).
  * `int8_dynamic`: ONNX Runtime dynamic INT8 quantization (`DynamicQuantizeLinear`/`MatMulInteger`).
- Strict PyTorch-vs-ONNX numerical parity tests across multiple batch sizes & edge cases.
"""

from __future__ import annotations

import inspect
import json
import os
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

# Standard ONNX opset 17/18 core operators well-supported by both `ort` and `tract-onnx`.
STANDARD_RUST_SAFE_OPS: frozenset[str] = frozenset(
    {
        # Elementwise arithmetic & math
        "Add",
        "Sub",
        "Mul",
        "Div",
        "Pow",
        "Sqrt",
        "Reciprocal",
        "Neg",
        "Abs",
        "Exp",
        "Log",
        "Erf",
        "Sigmoid",
        "Tanh",
        "Relu",
        "Clip",
        "Floor",
        "Ceil",
        "Min",
        "Max",
        "Sin",
        "Cos",
        # Activations / normalization / linear / conv
        "Softmax",
        "LogSoftmax",
        "MatMul",
        "Gemm",
        "Conv",
        "GlobalAveragePool",
        "AveragePool",
        "MaxPool",
        "ReduceMean",
        "ReduceSum",
        "ReduceMax",
        "ReduceMin",
        "LayerNormalization",
        # Indexing / shape / layout
        "Gather",
        "GatherElements",
        "GatherND",
        "Slice",
        "Concat",
        "Split",
        "Reshape",
        "Transpose",
        "Unsqueeze",
        "Squeeze",
        "Flatten",
        "Expand",
        "Tile",
        "Pad",
        "Cast",
        "Constant",
        "ConstantOfShape",
        "Shape",
        "Range",
        "Size",
        # Comparisons & control / identity
        "Equal",
        "Greater",
        "GreaterOrEqual",
        "Less",
        "LessOrEqual",
        "Not",
        "And",
        "Or",
        "Where",
        "Identity",
        "Dropout",
        "Trilu",
    }
)

# Quantized ONNX ops supported cleanly by `ort` (may need verification on `tract-onnx`).
ORT_QUANT_OPS: frozenset[str] = frozenset(
    {
        "DynamicQuantizeLinear",
        "QuantizeLinear",
        "DequantizeLinear",
        "MatMulInteger",
        "ConvInteger",
        "QLinearMatMul",
        "QLinearConv",
    }
)

# Known problematic / opset-23+ / vendor-fused ops we explicitly flag.
DISALLOWED_FUSED_OPS: frozenset[str] = frozenset(
    {
        "RMSNormalization",
        "RotaryEmbedding",
        "MultiHeadAttention",
        "ScaledDotProductAttention",
        "SimplifiedLayerNormalization",
        "SkipLayerNormalization",
        "FastGelu",
        "BiasGelu",
    }
)


@dataclass
class ExportSpec:
    """Configuration for exporting a PyTorch model to ONNX."""

    input_names: list[str]
    output_names: list[str]
    dynamic_axes: dict[str, dict[int, str]]
    opset_version: int = 17
    simplify: bool = True
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class OpAuditResult:
    """Result of auditing an ONNX model's operator inventory."""

    opset_imports: dict[str, int]
    op_counts: dict[str, int]
    custom_domain_ops: list[str]
    disallowed_ops: list[str]
    quant_ops: list[str]
    unknown_ops: list[str]
    ort_compatible: bool
    tract_friendly: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class OutputParityMetrics:
    """Per-output numerical parity between PyTorch and ONNX Runtime."""

    name: str
    max_abs_diff: float
    mean_abs_diff: float
    p99_abs_diff: float
    max_prob_diff: float | None
    argmax_agreement: float | None
    passed: bool


@dataclass
class ParityReport:
    """Aggregated numerical parity report across test batches."""

    onnx_path: str
    file_size_bytes: int
    file_size_mb: float
    atol: float
    num_batches_tested: int
    total_samples_tested: int
    all_passed: bool
    outputs: dict[str, OutputParityMetrics]
    ort_latency_ms_b1: float | None = None
    ort_latency_ms_b64: float | None = None

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        return d


def _require_torch():
    try:
        import torch  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "PyTorch is required for ONNX export. Install `torch`."
        ) from exc
    return torch


def _require_onnx():
    try:
        import onnx  # type: ignore
        from onnx import TensorProto, helper, numpy_helper  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "The `onnx` package is required for ONNX export/audit. Install `onnx`."
        ) from exc
    return onnx, TensorProto, helper, numpy_helper


def _require_ort():
    try:
        import onnxruntime as ort  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "`onnxruntime` is required for ONNX parity verification. Install `onnxruntime`."
        ) from exc
    return ort


def build_calibrated_export_wrapper(
    model: Any,
    *,
    output_keys: Sequence[str] | None = None,
    temperatures: Mapping[str, float] | None = None,
    apply_softmax: bool = False,
) -> Any:
    """Wrap a PyTorch model to apply fixed inverse temperatures cleanly in ONNX.

    Args:
        model: Base `torch.nn.Module`.
        output_keys: Ordered keys to extract if `model(*inputs)` returns a dict.
            If `None`, handles Tensor or tuple/list of Tensors directly.
        temperatures: Optional mapping `{head_name: T}` (or `{"out_0": T}` for tuple outputs).
            Divides logits by `T` via `logits * (1.0 / T)` (standard ONNX `Mul`).
        apply_softmax: If True, appends `torch.softmax(..., dim=-1)` per head so
            ONNX directly outputs calibrated probabilities; if False, outputs calibrated logits.
    """
    torch = _require_torch()
    temps = dict(temperatures or {})
    keys_tuple = tuple(output_keys) if output_keys is not None else None

    class CalibratedExportWrapper(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.model = model
            self.apply_softmax = bool(apply_softmax)
            self.output_keys = keys_tuple
            # Store inverse temperatures as explicit FP32 buffers for clean constant folding.
            self._inv_temp_names: list[str] = []
            if keys_tuple is not None:
                for idx, key in enumerate(keys_tuple):
                    t = float(temps.get(key, 1.0))
                    if t <= 0.0:
                        raise ValueError(f"Temperature for {key!r} must be > 0, got {t}")
                    buf_name = f"inv_temp_{idx}"
                    self.register_buffer(
                        buf_name, torch.tensor(1.0 / t, dtype=torch.float32)
                    )
                    self._inv_temp_names.append(buf_name)
            else:
                # Support single or multi-tensor tuple outputs keyed by index or head name.
                for idx in range(max(len(temps), 1)):
                    key = f"out_{idx}"
                    t = float(temps.get(key, 1.0))
                    if t <= 0.0:
                        raise ValueError(f"Temperature must be > 0, got {t}")
                    buf_name = f"inv_temp_{idx}"
                    self.register_buffer(
                        buf_name, torch.tensor(1.0 / t, dtype=torch.float32)
                    )
                    self._inv_temp_names.append(buf_name)

        def _postprocess(self, tensor: Any, idx: int) -> Any:
            x = tensor.to(torch.float32)
            if idx < len(self._inv_temp_names):
                inv_t = getattr(self, self._inv_temp_names[idx])
                x = x * inv_t
            if self.apply_softmax:
                x = torch.softmax(x, dim=-1)
            return x

        def forward(self, *args: Any) -> Any:
            raw = self.model(*args)
            if self.output_keys is not None:
                if not isinstance(raw, Mapping):
                    raise TypeError(
                        f"Expected mapping output for output_keys={self.output_keys}, got {type(raw)}"
                    )
                outs = tuple(
                    self._postprocess(raw[k], i) for i, k in enumerate(self.output_keys)
                )
                return outs[0] if len(outs) == 1 else outs
            if isinstance(raw, (tuple, list)):
                return tuple(self._postprocess(t, i) for i, t in enumerate(raw))
            return self._postprocess(raw, 0)

    wrapper = CalibratedExportWrapper()
    wrapper.eval()
    return wrapper


def audit_onnx_ops(onnx_path_or_proto: str | Path | Any) -> OpAuditResult:
    """Audit all operator types and domains in an ONNX model for Rust compatibility."""
    onnx, _, _, _ = _require_onnx()
    if isinstance(onnx_path_or_proto, (str, Path)):
        model_proto = onnx.load(str(onnx_path_or_proto))
    else:
        model_proto = onnx_path_or_proto

    opset_imports = {
        (imp.domain or "ai.onnx"): int(imp.version)
        for imp in model_proto.opset_import
    }
    op_counts: dict[str, int] = {}
    custom_domain_ops: set[str] = set()
    disallowed_ops: set[str] = set()
    quant_ops: set[str] = set()
    unknown_ops: set[str] = set()

    def _visit_graph(graph: Any) -> None:
        for node in graph.node:
            domain = node.domain or ""
            op_type = node.op_type
            full_name = f"{domain}:{op_type}" if domain else op_type
            op_counts[full_name] = op_counts.get(full_name, 0) + 1

            if domain and domain != "ai.onnx":
                custom_domain_ops.add(full_name)
            elif op_type in DISALLOWED_FUSED_OPS:
                disallowed_ops.add(op_type)
            elif op_type in ORT_QUANT_OPS:
                quant_ops.add(op_type)
            elif op_type not in STANDARD_RUST_SAFE_OPS:
                unknown_ops.add(op_type)

            for attr in node.attribute:
                if attr.HasField("g"):
                    _visit_graph(attr.g)
                for g in attr.graphs:
                    _visit_graph(g)

    _visit_graph(model_proto.graph)

    ort_ok = len(custom_domain_ops) == 0 and len(disallowed_ops) == 0
    tract_ok = ort_ok and len(quant_ops) == 0 and len(unknown_ops) == 0

    return OpAuditResult(
        opset_imports=opset_imports,
        op_counts=dict(sorted(op_counts.items())),
        custom_domain_ops=sorted(custom_domain_ops),
        disallowed_ops=sorted(disallowed_ops),
        quant_ops=sorted(quant_ops),
        unknown_ops=sorted(unknown_ops),
        ort_compatible=ort_ok,
        tract_friendly=tract_ok,
    )


def embed_metadata(model_proto: Any, metadata: Mapping[str, Any]) -> Any:
    """Embed JSON-encoded key/value metadata into ONNX `metadata_props`."""
    existing = {p.key: p for p in model_proto.metadata_props}
    for key, val in metadata.items():
        str_val = val if isinstance(val, str) else json.dumps(val, ensure_ascii=False)
        if key in existing:
            existing[key].value = str_val
        else:
            prop = model_proto.metadata_props.add()
            prop.key = str(key)
            prop.value = str_val
    return model_proto


def read_metadata(onnx_path: str | Path) -> dict[str, Any]:
    """Read metadata_props from an ONNX file, JSON-decoding values where valid."""
    onnx, _, _, _ = _require_onnx()
    model_proto = onnx.load(str(onnx_path), load_external_data=False)
    out: dict[str, Any] = {}
    for prop in model_proto.metadata_props:
        try:
            out[prop.key] = json.loads(prop.value)
        except json.JSONDecodeError:
            out[prop.key] = prop.value
    return out


def export_to_onnx(
    model: Any,
    sample_inputs: tuple[Any, ...],
    output_path: str | Path,
    spec: ExportSpec,
) -> tuple[Path, OpAuditResult]:
    """Export a PyTorch model to a single self-contained ONNX file and audit ops."""
    torch = _require_torch()
    onnx, _, _, _ = _require_onnx()

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Always export on CPU in FP32 eval mode for deterministic, clean graphs.
    model_cpu = model.to("cpu").eval()
    inputs_cpu = tuple(
        t.detach().to("cpu") if hasattr(t, "detach") else t for t in sample_inputs
    )

    export_kwargs: dict[str, Any] = {
        "export_params": True,
        "opset_version": int(spec.opset_version),
        "do_constant_folding": True,
        "input_names": list(spec.input_names),
        "output_names": list(spec.output_names),
        "dynamic_axes": spec.dynamic_axes,
    }
    sig = inspect.signature(torch.onnx.export)
    if "dynamo" in sig.parameters:
        # Legacy TorchScript exporter guarantees opset 17/18 standard primitive ops
        # without opset-23/custom dynamo decompositions.
        export_kwargs["dynamo"] = False

    with torch.no_grad():
        torch.onnx.export(
            model_cpu,
            inputs_cpu,
            str(out_path),
            **export_kwargs,
        )

    # Reload with external data (if any) and enforce single inline `.onnx` file.
    model_proto = onnx.load(str(out_path), load_external_data=True)
    onnx.checker.check_model(model_proto)

    if spec.simplify:
        try:
            import onnxsim  # type: ignore

            simplified, ok = onnxsim.simplify(model_proto)
            if ok:
                onnx.checker.check_model(simplified)
                model_proto = simplified
        except ImportError:
            pass
        except Exception:
            # Never fail export just because onnxsim disliked a dynamic shape.
            pass

    meta = dict(spec.metadata)
    meta.setdefault("name2demo.opset_version", int(spec.opset_version))
    meta.setdefault("name2demo.quantization", "fp32")
    embed_metadata(model_proto, meta)

    # Clean any stray `.onnx.data` if torch created one, then save single file.
    ext_data = Path(f"{out_path}.data")
    if ext_data.exists():
        ext_data.unlink()
    onnx.save_model(model_proto, str(out_path), save_as_external_data=False)

    audit = audit_onnx_ops(model_proto)
    return out_path, audit


def compress_fp16_weights(
    input_onnx_path: str | Path,
    output_onnx_path: str | Path,
    *,
    min_elements: int = 64,
) -> tuple[Path, OpAuditResult]:
    """Store large FP32 initializers as FLOAT16 + standard `Cast(FLOAT)` nodes.

    Benefits:
    - ~50% smaller `.onnx` binary on disk / embedded in Rust wheel.
    - Uses ONLY standard ONNX `Cast` + `FLOAT16` tensor initializers (100% compatible
      with both `ort` and `tract-onnx`).
    - All activations, RMSNorm, RoPE, Softmax, and Attention stay in pure FP32 on CPU.
    - Small tensors (`< min_elements`, e.g., biases/norm scales) stay FP32 for precision.
    """
    onnx, TensorProto, helper, numpy_helper = _require_onnx()

    model = onnx.load(str(input_onnx_path), load_external_data=True)
    graph = model.graph

    # Collect graph input names so we never touch graph inputs.
    graph_input_names = {inp.name for inp in graph.input}
    converted_map: dict[str, str] = {}
    new_initializers = []

    for init in graph.initializer:
        if init.data_type == TensorProto.FLOAT and init.name not in graph_input_names:
            arr = numpy_helper.to_array(init)
            if arr.size >= min_elements and np.all(np.isfinite(arr)):
                max_abs = float(np.max(np.abs(arr))) if arr.size > 0 else 0.0
                if max_abs < 65000.0:
                    fp16_name = f"{init.name}__fp16"
                    arr_fp16 = arr.astype(np.float16)
                    new_init = numpy_helper.from_array(arr_fp16, name=fp16_name)
                    new_initializers.append(new_init)
                    converted_map[init.name] = fp16_name
                    continue
        new_initializers.append(init)

    if converted_map:
        del graph.initializer[:]
        graph.initializer.extend(new_initializers)

        # Prepend Cast(FLOAT16 -> FLOAT) nodes restoring original tensor names.
        cast_nodes = [
            helper.make_node(
                "Cast",
                inputs=[fp16_name],
                outputs=[orig_name],
                name=f"dequant_fp16_{idx}",
                to=TensorProto.FLOAT,
            )
            for idx, (orig_name, fp16_name) in enumerate(converted_map.items())
        ]
        existing_nodes = list(graph.node)
        del graph.node[:]
        graph.node.extend(cast_nodes)
        graph.node.extend(existing_nodes)

    embed_metadata(
        model,
        {
            "name2demo.quantization": "fp16_weights",
            "name2demo.fp16_tensors_converted": len(converted_map),
        },
    )
    onnx.checker.check_model(model)

    out_path = Path(output_onnx_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save_model(model, str(out_path), save_as_external_data=False)
    return out_path, audit_onnx_ops(model)


def compress_int8_weights(
    input_onnx_path: str | Path,
    output_onnx_path: str | Path,
    *,
    min_elements: int = 256,
    min_ndim: int = 2,
) -> tuple[Path, OpAuditResult]:
    """Per-channel symmetric INT8 weight storage using pure standard `Cast` + `Mul`.

    Compresses 2D+ weight matrices by ~72–75% while staying 100% standard opset 17
    ONNX (compatible with both `ort` and `tract-onnx`, folding cleanly on load).
    """
    onnx, TensorProto, helper, numpy_helper = _require_onnx()

    model = onnx.load(str(input_onnx_path), load_external_data=True)
    graph = model.graph
    graph_input_names = {inp.name for inp in graph.input}

    new_initializers = []
    dequant_nodes = []
    n_converted = 0

    for idx, init in enumerate(graph.initializer):
        if init.data_type == TensorProto.FLOAT and init.name not in graph_input_names:
            arr = numpy_helper.to_array(init)
            if (
                arr.ndim >= min_ndim
                and arr.size >= min_elements
                and np.all(np.isfinite(arr))
            ):
                # Per-row (axis=0) symmetric quantization into [-127, 127].
                reduce_axes = tuple(range(1, arr.ndim))
                max_abs = np.max(np.abs(arr), axis=reduce_axes, keepdims=True)
                scale = np.where(max_abs > 1e-12, max_abs / 127.0, 1.0).astype(
                    np.float32
                )
                q = np.clip(np.round(arr / scale), -127, 127).astype(np.int8)

                q_name = f"{init.name}__int8"
                s_name = f"{init.name}__scale"
                f_name = f"{init.name}__cast_f32"

                new_initializers.append(numpy_helper.from_array(q, name=q_name))
                new_initializers.append(numpy_helper.from_array(scale, name=s_name))
                dequant_nodes.append(
                    helper.make_node(
                        "Cast",
                        inputs=[q_name],
                        outputs=[f_name],
                        name=f"dequant_int8_cast_{idx}",
                        to=TensorProto.FLOAT,
                    )
                )
                dequant_nodes.append(
                    helper.make_node(
                        "Mul",
                        inputs=[f_name, s_name],
                        outputs=[init.name],
                        name=f"dequant_int8_mul_{idx}",
                    )
                )
                n_converted += 1
                continue
        new_initializers.append(init)

    if n_converted > 0:
        del graph.initializer[:]
        graph.initializer.extend(new_initializers)
        existing_nodes = list(graph.node)
        del graph.node[:]
        graph.node.extend(dequant_nodes)
        graph.node.extend(existing_nodes)

    embed_metadata(
        model,
        {
            "name2demo.quantization": "int8_weights",
            "name2demo.int8_tensors_converted": n_converted,
        },
    )
    onnx.checker.check_model(model)

    out_path = Path(output_onnx_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save_model(model, str(out_path), save_as_external_data=False)
    return out_path, audit_onnx_ops(model)


def quantize_int8_dynamic(
    input_onnx_path: str | Path,
    output_onnx_path: str | Path,
    *,
    op_types_to_quantize: Sequence[str] = ("MatMul", "Gemm"),
) -> tuple[Path, OpAuditResult]:
    """Apply ONNX Runtime dynamic INT8 quantization (best for `ort` CPU throughput)."""
    onnx, _, _, _ = _require_onnx()
    try:
        from onnxruntime.quantization import (  # type: ignore
            QuantType,
            quantize_dynamic,
        )
    except ImportError as exc:
        raise RuntimeError(
            "`onnxruntime` quantization utilities are required for `int8_dynamic`."
        ) from exc

    out_path = Path(output_onnx_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    quantize_dynamic(
        model_input=str(input_onnx_path),
        model_output=str(out_path),
        weight_type=QuantType.QUInt8,
        op_types_to_quantize=list(op_types_to_quantize),
    )

    model = onnx.load(str(out_path), load_external_data=True)
    embed_metadata(model, {"name2demo.quantization": "int8_dynamic"})
    onnx.checker.check_model(model)
    onnx.save_model(model, str(out_path), save_as_external_data=False)
    return out_path, audit_onnx_ops(model)


def _softmax_2d(x: np.ndarray) -> np.ndarray:
    z = x.astype(np.float64)
    z = z - np.max(z, axis=-1, keepdims=True)
    e = np.exp(z)
    return e / np.sum(e, axis=-1, keepdims=True)


def verify_onnx_parity(
    torch_model: Any,
    onnx_path: str | Path,
    test_batches: Sequence[Mapping[str, Any]],
    *,
    input_names: Sequence[str],
    output_names: Sequence[str],
    atol: float = 1e-4,
    outputs_are_probs: bool = False,
    benchmark_latency: bool = True,
    raise_on_fail: bool = True,
) -> ParityReport:
    """Strictly verify PyTorch vs ONNX Runtime numerical parity across test batches.

    Args:
        torch_model: Reference PyTorch model (in eval mode, matching ONNX outputs).
        onnx_path: Path to exported `.onnx` model.
        test_batches: Sequence of dicts `{input_name: torch.Tensor | np.ndarray}`
            covering batch=1, odd batch sizes, edge cases (masks/empty/max-len), etc.
        input_names: Ordered model input names matching `torch_model(*inputs)`.
        output_names: Ordered ONNX output names.
        atol: Maximum allowed absolute difference per output tensor.
        outputs_are_probs: Set True if outputs are already probabilities (skip softmax).
        benchmark_latency: Measure quick CPU ORT latency for batch=1 and batch=64.
        raise_on_fail: Raise `AssertionError` if any output exceeds `atol`.
    """
    torch = _require_torch()
    ort = _require_ort()

    path = Path(onnx_path)
    file_size = path.stat().st_size

    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = max(1, min(4, os.cpu_count() or 1))
    sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    session = ort.InferenceSession(
        str(path), sess_options=sess_opts, providers=["CPUExecutionProvider"]
    )

    model_cpu = torch_model.to("cpu").eval()

    per_output_diffs: dict[str, list[np.ndarray]] = {n: [] for n in output_names}
    per_output_prob_diffs: dict[str, list[np.ndarray]] = {n: [] for n in output_names}
    per_output_agree: dict[str, list[np.ndarray]] = {n: [] for n in output_names}
    total_samples = 0

    for batch in test_batches:
        torch_inputs = []
        ort_inputs = {}
        batch_size = None
        for name in input_names:
            val = batch[name]
            if hasattr(val, "detach"):
                t = val.detach().to("cpu")
                arr = t.numpy()
            else:
                arr = np.asarray(val)
                t = torch.from_numpy(arr)
            torch_inputs.append(t)
            ort_inputs[name] = arr
            if batch_size is None:
                batch_size = int(arr.shape[0])
        total_samples += batch_size or 0

        with torch.no_grad():
            pt_raw = model_cpu(*torch_inputs)
        if isinstance(pt_raw, Mapping):
            pt_outs = [pt_raw[k].detach().to("cpu").numpy() for k in output_names]
        elif isinstance(pt_raw, (tuple, list)):
            pt_outs = [t.detach().to("cpu").numpy() for t in pt_raw]
        else:
            pt_outs = [pt_raw.detach().to("cpu").numpy()]

        ort_outs = session.run(list(output_names), ort_inputs)

        if len(pt_outs) != len(ort_outs):
            raise ValueError(
                f"Output count mismatch: PyTorch returned {len(pt_outs)}, ONNX returned {len(ort_outs)}"
            )

        for name, pt_arr, ort_arr in zip(output_names, pt_outs, ort_outs):
            pt_f = np.asarray(pt_arr, dtype=np.float64)
            ort_f = np.asarray(ort_arr, dtype=np.float64)
            if pt_f.shape != ort_f.shape:
                raise AssertionError(
                    f"Shape mismatch for output {name!r}: PyTorch {pt_f.shape} vs ONNX {ort_f.shape}"
                )
            if not np.all(np.isfinite(ort_f)):
                raise AssertionError(f"Non-finite values detected in ONNX output {name!r}")

            per_output_diffs[name].append(np.abs(pt_f - ort_f).reshape(-1))
            if pt_f.ndim == 2 and pt_f.shape[-1] >= 2:
                if outputs_are_probs:
                    p_pt, p_ort = pt_f, ort_f
                else:
                    p_pt, p_ort = _softmax_2d(pt_f), _softmax_2d(ort_f)
                per_output_prob_diffs[name].append(np.abs(p_pt - p_ort).reshape(-1))
                per_output_agree[name].append(
                    (np.argmax(pt_f, axis=-1) == np.argmax(ort_f, axis=-1)).astype(
                        np.float64
                    )
                )

    out_metrics: dict[str, OutputParityMetrics] = {}
    all_passed = True
    for name in output_names:
        all_d = np.concatenate(per_output_diffs[name])
        max_d = float(np.max(all_d))
        mean_d = float(np.mean(all_d))
        p99_d = float(np.percentile(all_d, 99.0))
        max_pd = (
            float(np.max(np.concatenate(per_output_prob_diffs[name])))
            if per_output_prob_diffs[name]
            else None
        )
        agree = (
            float(np.mean(np.concatenate(per_output_agree[name])))
            if per_output_agree[name]
            else None
        )
        passed = max_d <= atol
        if not passed:
            all_passed = False
        out_metrics[name] = OutputParityMetrics(
            name=name,
            max_abs_diff=max_d,
            mean_abs_diff=mean_d,
            p99_abs_diff=p99_d,
            max_prob_diff=max_pd,
            argmax_agreement=agree,
            passed=passed,
        )

    lat_b1: float | None = None
    lat_b64: float | None = None
    if benchmark_latency and test_batches:
        sample0 = {
            k: (
                v.detach().to("cpu").numpy()[:1]
                if hasattr(v, "detach")
                else np.asarray(v)[:1]
            )
            for k, v in test_batches[0].items()
            if k in input_names
        }
        # Warmup
        for _ in range(3):
            session.run(list(output_names), sample0)
        t0 = time.perf_counter()
        iters = 20
        for _ in range(iters):
            session.run(list(output_names), sample0)
        lat_b1 = (time.perf_counter() - t0) * 1000.0 / iters

        sample64 = {
            k: np.repeat(v, 64, axis=0) for k, v in sample0.items()
        }
        for _ in range(2):
            session.run(list(output_names), sample64)
        t0 = time.perf_counter()
        iters64 = 10
        for _ in range(iters64):
            session.run(list(output_names), sample64)
        lat_b64 = (time.perf_counter() - t0) * 1000.0 / iters64

    report = ParityReport(
        onnx_path=str(path),
        file_size_bytes=file_size,
        file_size_mb=round(file_size / (1024 * 1024), 4),
        atol=float(atol),
        num_batches_tested=len(test_batches),
        total_samples_tested=total_samples,
        all_passed=all_passed,
        outputs=out_metrics,
        ort_latency_ms_b1=round(lat_b1, 3) if lat_b1 is not None else None,
        ort_latency_ms_b64=round(lat_b64, 3) if lat_b64 is not None else None,
    )

    if raise_on_fail and not all_passed:
        summary = ", ".join(
            f"{m.name}: max_abs_diff={m.max_abs_diff:.3e} (atol={atol:.1e})"
            for m in out_metrics.values()
            if not m.passed
        )
        raise AssertionError(f"ONNX parity check failed for {path.name}: {summary}")

    return report


def export_and_verify_variants(
    model: Any,
    sample_inputs: tuple[Any, ...],
    test_batches: Sequence[Mapping[str, Any]],
    output_dir: str | Path,
    base_name: str,
    spec: ExportSpec,
    *,
    variants: Sequence[str] = ("fp32", "fp16_weights", "int8_weights", "int8_dynamic"),
    atol_map: Mapping[str, float] | None = None,
    outputs_are_probs: bool = False,
) -> dict[str, dict[str, Any]]:
    """Export FP32 + compressed ONNX variants, audit ops, and verify parity for each."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    default_atol = {
        "fp32": 1e-4,
        "fp16_weights": 5e-3,
        "int8_weights": 5e-2,
        "int8_dynamic": 1e-1,
    }
    if atol_map:
        default_atol.update(atol_map)

    fp32_path = out_dir / f"{base_name}_fp32.onnx"
    fp32_path, fp32_audit = export_to_onnx(model, sample_inputs, fp32_path, spec)

    results: dict[str, dict[str, Any]] = {}

    if "fp32" in variants:
        parity = verify_onnx_parity(
            model,
            fp32_path,
            test_batches,
            input_names=spec.input_names,
            output_names=spec.output_names,
            atol=default_atol["fp32"],
            outputs_are_probs=outputs_are_probs,
            raise_on_fail=True,
        )
        results["fp32"] = {
            "path": str(fp32_path),
            "audit": fp32_audit.to_dict(),
            "parity": parity.to_dict(),
        }

    variant_builders: dict[str, Callable[[Path, Path], tuple[Path, OpAuditResult]]] = {
        "fp16_weights": compress_fp16_weights,
        "int8_weights": compress_int8_weights,
        "int8_dynamic": quantize_int8_dynamic,
    }

    for v in variants:
        if v == "fp32":
            continue
        builder = variant_builders.get(v)
        if builder is None:
            raise ValueError(f"Unknown ONNX compression variant: {v!r}")
        v_path = out_dir / f"{base_name}_{v}.onnx"
        try:
            v_path, v_audit = builder(fp32_path, v_path)
            parity = verify_onnx_parity(
                model,
                v_path,
                test_batches,
                input_names=spec.input_names,
                output_names=spec.output_names,
                atol=default_atol.get(v, 5e-2),
                outputs_are_probs=outputs_are_probs,
                raise_on_fail=False,
            )
            results[v] = {
                "path": str(v_path),
                "audit": v_audit.to_dict(),
                "parity": parity.to_dict(),
            }
        except Exception as exc:
            results[v] = {"error": f"{type(exc).__name__}: {exc}"}

    return results
