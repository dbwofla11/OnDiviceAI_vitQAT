"""TensorRT throughput (images/s) of the evaluated model at fixed batch sizes, for metrics.json.

Same export and engine timing as utils.tensorrt.deployment_latency, with one engine per batch size
(ONNX shapes are fixed). Throughput = batch size / median GPU forward time, so it is comparable with
integer_latency_ms. The input is one image repeated; token counts are fixed by the pruning schedule, so the
compute does not depend on its content.
"""
import copy
from pathlib import Path
from types import SimpleNamespace

import torch

from .int8 import export_onnx
from .tensorrt import benchmark_engine, compare_logits, evaluate_fixed_batch, require_tensorrt


def _error_text(error):
    return f"{type(error).__name__}: {(str(error).splitlines() or [''])[0]}"


def deployment_throughput(model, args, *, int8_export=None, name="engine"):
    """Fields for metrics.json; they stay None with a note when disabled, without CUDA/TensorRT or on failure.

    int8_export: callable returning the INT8 Q/DQ export copy (QAT experiments); fields are integer_throughput_*.
    Without it the model itself is timed as an FP32 engine (A1); fields are tensorrt_fp32_throughput_*.
    Batch sizes come from args.throughput_batch_sizes (missing or empty = disabled). A failing batch size
    (for example out of memory) is None in *_by_batch and does not stop the others.
    """
    prefix = "integer_throughput" if int8_export is not None else "tensorrt_fp32_throughput"
    fields = {f"{prefix}_ips": None, f"{prefix}_best_batch": None, f"{prefix}_by_batch": None, f"{prefix}_note": None}
    note = f"{prefix}_note"
    batch_sizes = list(getattr(args, "throughput_batch_sizes", None) or ())
    if any(size < 1 for size in batch_sizes):
        raise ValueError("--throughput-batch-sizes must be positive")
    if not batch_sizes:
        fields[note] = "disabled: pass --throughput-batch-sizes to measure"
        return fields
    if not str(args.device).startswith("cuda"):
        fields[note] = "TensorRT needs a CUDA GPU: evaluate with --device cuda"
        return fields
    try:
        trt = require_tensorrt(args.device)
        import onnx  # noqa: F401  (export dependency)
        net = int8_export() if int8_export is not None else copy.deepcopy(model).cpu().float().eval()
        image = torch.zeros(1, 3, args.image_size, args.image_size)
        with torch.inference_mode():
            reference = net(image)
        directory = Path(args.output) / "tensorrt"
        directory.mkdir(parents=True, exist_ok=True)
    except Exception as error:  # Keep the evaluation; report why nothing could be measured.
        fields[note] = f"TensorRT measurement failed: {_error_text(error)}"
        return fields
    options = SimpleNamespace(device=args.device, warmup=args.latency_warmup, iterations=args.latency_repeats)
    by_batch, errors = {}, []
    for size in batch_sizes:
        label = f"{name}_throughput_b{size}"
        try:
            x = image.expand(size, *image.shape[1:]).contiguous()
            export_onnx(net, x, directory / f"{label}.onnx")
            result = benchmark_engine(trt, directory, label, x, reference.expand(size, -1), options,
                                      evaluate_batches=evaluate_fixed_batch, compare_outputs=compare_logits,
                                      allow_tf32=False, int8=int8_export is not None)
            by_batch[str(size)] = 1000 * size / result["gpu_compute_ms_median"]
        except Exception as error:
            by_batch[str(size)] = None
            errors.append(f"b{size}: {_error_text(error)}")
        finally:  # Engines and ONNX copies of the weights are large; the layers/times reports stay.
            for suffix in (".engine", ".onnx", ".outputs.json"):
                (directory / f"{label}{suffix}").unlink(missing_ok=True)
    measured = {size: ips for size, ips in by_batch.items() if ips is not None}
    best = max(measured, key=measured.get, default=None)  # *_ips alone would not say which batch size it is.
    fields.update({
        f"{prefix}_ips": measured.get(best),
        f"{prefix}_best_batch": int(best) if best else None,
        f"{prefix}_by_batch": by_batch,
        note: ("images/s = batch / median GPU compute (CUDA events), TF32 off, one image repeated"
               + (f"; failed: {'; '.join(errors)}" if errors else "")),
    })
    return fields
