"""utils.throughput: images/s from the shared TensorRT engine timing. The engine runner is replaced by a recorder."""
from types import SimpleNamespace

import pytest
from torch import nn

from utils import throughput

MEDIAN_MS = {1: 4.0, 8: 8.0, 32: 16.0}


def TinyNet():  # 8x8 images -> 3 logits
    return nn.Sequential(nn.Conv2d(3, 4, 4, stride=4), nn.Flatten(), nn.Linear(16, 3))


def args(tmp_path, sizes, device="cuda"):
    return SimpleNamespace(device=device, image_size=8, latency_warmup=3, latency_repeats=7, output=str(tmp_path),
                           throughput_batch_sizes=sizes)


@pytest.fixture
def engines(monkeypatch):
    pytest.importorskip("onnx")
    calls = []

    def fake_engine(trt, output, name, x, reference, options, batches=None, *, evaluate_batches, compare_outputs,
                    allow_tf32, measure=True, int8=False):
        calls.append((name, int8, tuple(x.shape), tuple(reference.shape), options.warmup, options.iterations, allow_tf32))
        assert (output / f"{name}.onnx").is_file()
        (output / f"{name}.engine").write_bytes(b"engine")
        (output / f"{name}.layers.json").write_text("{}")
        if x.shape[0] == 99:
            raise RuntimeError("out of memory\nlong log")
        return dict(gpu_compute_ms_median=MEDIAN_MS.get(x.shape[0], 1.0))

    monkeypatch.setattr(throughput, "require_tensorrt", lambda device: SimpleNamespace(__version__="10"))
    monkeypatch.setattr(throughput, "benchmark_engine", fake_engine)
    return calls


def test_images_per_second_is_batch_over_median_time(tmp_path, engines):
    fields = throughput.deployment_throughput(TinyNet().eval(), args(tmp_path, [1, 8, 32]), name="fp32")
    assert fields["tensorrt_fp32_throughput_by_batch"] == {"1": 250.0, "8": 1000.0, "32": 2000.0}
    assert fields["tensorrt_fp32_throughput_ips"] == 2000.0 and fields["tensorrt_fp32_throughput_best_batch"] == 32
    assert [call[:4] for call in engines] == [("fp32_throughput_b1", False, (1, 3, 8, 8), (1, 3)),
                                              ("fp32_throughput_b8", False, (8, 3, 8, 8), (8, 3)),
                                              ("fp32_throughput_b32", False, (32, 3, 8, 8), (32, 3))]
    assert all(call[4:] == (3, 7, False) for call in engines)
    directory = tmp_path / "tensorrt"  # Large files are removed, the layer reports stay.
    assert not list(directory.glob("*.engine")) and not list(directory.glob("*.onnx"))
    assert (directory / "fp32_throughput_b32.layers.json").is_file()


def test_int8_export_uses_the_integer_fields_and_the_int8_builder_flag(tmp_path, engines):
    fields = throughput.deployment_throughput(TinyNet().eval(), args(tmp_path, [8]), int8_export=lambda: TinyNet().eval(),
                                              name="int8")
    assert fields["integer_throughput_ips"] == 1000.0 and "tensorrt_fp32_throughput_ips" not in fields
    assert engines[0][1] is True


def test_a_failing_batch_size_does_not_stop_the_others(tmp_path, engines):
    fields = throughput.deployment_throughput(TinyNet().eval(), args(tmp_path, [99, 8]))
    assert fields["tensorrt_fp32_throughput_by_batch"] == {"99": None, "8": 1000.0}
    assert fields["tensorrt_fp32_throughput_ips"] == 1000.0 and fields["tensorrt_fp32_throughput_best_batch"] == 8
    assert "b99: RuntimeError: out of memory" in fields["tensorrt_fp32_throughput_note"]
    assert not list((tmp_path / "tensorrt").glob("*.engine"))


def test_nothing_is_measured_with_a_reason_when_disabled_on_cpu_or_without_tensorrt(tmp_path, monkeypatch):
    net = TinyNet().eval()
    for sizes, device, expected in (([], "cuda", "disabled"), (None, "cuda", "disabled"), ([8], "cpu", "CUDA")):
        fields = throughput.deployment_throughput(net, args(tmp_path, sizes, device))
        assert fields["tensorrt_fp32_throughput_ips"] is None and expected in fields["tensorrt_fp32_throughput_note"]
    assert "disabled" in throughput.deployment_throughput(net, SimpleNamespace(device="cuda"))["tensorrt_fp32_throughput_note"]

    def missing(device):
        raise RuntimeError("Install TensorRT")

    monkeypatch.setattr(throughput, "require_tensorrt", missing)
    fields = throughput.deployment_throughput(net, args(tmp_path, [8]))
    assert fields["tensorrt_fp32_throughput_ips"] is None and "Install TensorRT" in fields["tensorrt_fp32_throughput_note"]
    with pytest.raises(ValueError, match="positive"):
        throughput.deployment_throughput(net, args(tmp_path, [0]))


def test_option_is_on_by_default_and_checkpoints_do_not_pin_it(tmp_path):
    import torch
    from utils.checkpoint import read_checkpoint
    from utils.cli import parser
    assert parser().parse_args(["--output", "x"]).throughput_batch_sizes == [32]
    assert parser().parse_args(["--output", "x", "--throughput-batch-sizes"]).throughput_batch_sizes == []
    with pytest.raises(SystemExit):  # Rejected when parsing, before any training starts.
        parser().parse_args(["--output", "x", "--throughput-batch-sizes", "0"])
    model, path = TinyNet(), tmp_path / "best.pt"
    torch.save({"config": {"throughput_batch_sizes": [8]}, "split_hash": "h", "model": model.state_dict()}, path)
    read_checkpoint(path, model, SimpleNamespace(throughput_batch_sizes=[32]), "h")  # No config mismatch error.
