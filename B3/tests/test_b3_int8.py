"""B3 as a TensorRT model: the export computes what the model computes, and measure_model reports TensorRT timing."""
import io
import types

import pytest
import torch
from timm.models.vision_transformer import VisionTransformer

from B3 import config, metrics, model as b3model, ptq
from B3.int8 import convert_for_tensorrt, fp32_export
from utils.int8 import int8_products


@pytest.fixture(autouse=True)
def small_vit(monkeypatch):
    torch.set_num_threads(2)
    monkeypatch.setattr(b3model, "create_model",
                        lambda name, pretrained, **kwargs: VisionTransformer(embed_dim=12, depth=4, num_heads=3, **kwargs))


def build(mode, scope="all"):
    args = config.parser().parse_args(["--output", "unused", "--image-size", "64", "--cropr-pruning-rate", "1",
                                       "--device", "cpu", "--drop-path", "0", "--latency-warmup", "0",
                                       "--latency-repeats", "1"])
    args.mode, args.weight_bits, args.activation_bits, args.ptq_scope = mode, 4, 8, scope
    torch.manual_seed(0)
    model = b3model.build_model(args).eval()
    if mode == "ptq":
        ptq.calibrate(model, [(torch.randn(8, 3, 64, 64), None)], "cpu")
    return model, args


@pytest.mark.parametrize("mode,scope", [("fp32", "all"), ("ptq", "all"), ("ptq", "backbone")])
def test_export_computes_what_the_model_computes(mode, scope):
    model, _ = build(mode, scope)
    images = torch.randn(4, 3, 64, 64)
    before = {key: value.clone() for key, value in model.state_dict().items() if torch.is_tensor(value)}
    exported = fp32_export(model) if mode == "fp32" else convert_for_tensorrt(model)
    with torch.inference_mode():
        expected, got = model(images), exported(images)
    assert (got - expected).abs().max() <= 1e-5 * expected.abs().max() + 1e-6
    assert (int8_products(exported) > 0) == (mode == "ptq")
    if mode == "ptq" and scope == "all":  # The scorer is an INT8 product; no fake quantizer stays in the export.
        assert not any(type(m).__name__ == "Quantizer" for m in exported.modules())
    assert all(torch.equal(value, model.state_dict()[key]) for key, value in before.items())  # Only a copy is exported.


def test_exported_graph_runs_in_onnxruntime():
    pytest.importorskip("onnx")
    ort = pytest.importorskip("onnxruntime")
    model, _ = build("ptq")
    exported = convert_for_tensorrt(model)
    images = torch.randn(2, 3, 64, 64)  # A batch larger than 1 is exported too (throughput).
    buffer = io.BytesIO()
    torch.onnx.export(exported, images, buffer, opset_version=17, input_names=["images"], output_names=["logits"],
                      do_constant_folding=False)
    session = ort.InferenceSession(buffer.getvalue(), providers=["CPUExecutionProvider"])
    with torch.inference_mode():
        expected = exported(images)
    assert (torch.from_numpy(session.run(None, {"images": images.numpy()})[0]) - expected).abs().max() <= 1e-4


@pytest.mark.parametrize("mode,prefix", [("fp32", "tensorrt_fp32"), ("ptq", "integer")])
def test_measure_model_times_the_matching_engine(mode, prefix, monkeypatch, tmp_path):
    model, args = build(mode)
    args.output, args.throughput_batch_sizes = str(tmp_path), [8]
    calls = {}
    monkeypatch.setattr(metrics, "deployment_latency", lambda target, **kw: calls.setdefault("latency", (target, kw)) and
                        {f"{prefix}_latency_ms": 1.0})
    monkeypatch.setattr(metrics, "deployment_throughput", lambda target, a, **kw: calls.setdefault("throughput", (target, kw)) and
                        {f"{prefix}_throughput_ips": 2.0})
    result = metrics.measure_model(model, args)
    assert result[f"{prefix}_latency_ms"] == 1.0 and result[f"{prefix}_throughput_ips"] == 2.0
    for target, kw in calls.values():
        assert (kw["name"], "int8_export" in kw) == (("int8", True) if mode == "ptq" else ("b3_fp32", False))
        if mode == "ptq":
            assert int8_products(kw["int8_export"]()) > 0 and target is model
        else:
            assert target is not model and type(target.cropr[0]).__name__ == "ExportCropr"
    assert calls["latency"][1].get("int8_export") is calls["throughput"][1].get("int8_export")  # One shared conversion.
