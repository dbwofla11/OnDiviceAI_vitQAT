import json

import pytest
import torch

from utils.data import make_food101_data as make_data
from A3.eval_pruning import (inherited_args, parser, run,
                                 sha256_file, validate_qat_state)
from A3.inference_pruning import PruningConfig
from utils.checkpoint import save_checkpoint
from A3.tests.test_inference_pruning import fixture_queries, settings, small_fixture_model


@pytest.fixture
def inputs(food_fixture):
    torch.set_num_threads(2)
    args = settings(food_fixture)
    args.data_root = str(food_fixture)
    args.experiment = "upstream-owned-name"
    # Deliberately non-default inherited settings must survive evaluation.
    args.lr, args.epochs, args.label_smoothing = 0.000123, 50, 0.2
    args.weight_bits, args.activation_bits = 2, 8
    model = small_fixture_model(args)
    with torch.no_grad():
        model(torch.randn(2, 3, 224, 224))
    _, _, _, manifest = make_data(args)
    checkpoint = food_fixture / "best.pt"
    save_checkpoint(checkpoint, model, torch.optim.AdamW(model.parameters()), 17, 42., args, manifest["sha256"])
    options = parser().parse_args(["--checkpoint", str(checkpoint),
                                  "--output", str(food_fixture / "pair"), "--device", "cpu",
                                  "--workers", "0", "--threads", "2", "--eval-batch-size", "32",
                                  "--latency-warmup", "0", "--latency-repeats", "1"])
    bundle = None
    return args, model, manifest, bundle, options


def test_paired_pipeline_inherits_config_and_preserves_inputs(inputs):
    args, model, manifest, bundle, options = inputs
    before = sha256_file(options.checkpoint)
    result = run(options, model_factory=small_fixture_model)
    assert result["backbone_state_unchanged"]
    from pathlib import Path
    output = Path(options.output)
    config = json.loads((output / "evaluation_config.json").read_text())
    assert config["training_config"]["lr"] == args.lr
    assert config["effective_config"]["epochs"] == 50
    assert config["effective_config"]["label_smoothing"] == 0.2
    assert config["effective_config"]["experiment"] == "upstream-owned-name"
    assert config["effective_config"]["weight_bits"] == 2
    assert config["effective_config"]["batch_size"] == 32
    dense = json.loads((output / "dense_metrics.json").read_text())
    pruned = json.loads((output / "pruned_metrics.json").read_text())
    assert dense["checkpoint_sha256"] == pruned["checkpoint_sha256"] == before
    assert dense["split_hash"] == pruned["split_hash"] == manifest["sha256"]
    assert dense["test_samples"] == pruned["test_samples"] == 101
    assert dense["token_pruning_ratio"] == 0
    assert pruned["tokens_per_block"] == [197,180,164,148,132,116,100,84,68,52,36,197]
    assert pruned["params"] - dense["params"] == 0
    assert result["top1_loss_pp"] == dense["top1_acc"] - pruned["top1_acc"]
    assert (output / "comparison.csv").exists()
    assert before == sha256_file(options.checkpoint)
    with pytest.raises(ValueError, match="empty"):
        run(options, model_factory=small_fixture_model)


def test_checkpoint_contract_and_observer_validation(inputs):
    args, model, manifest, bundle, options = inputs
    checkpoint = torch.load(options.checkpoint, weights_only=True)
    checkpoint["config"]["use_cropr"] = True
    with pytest.raises(ValueError, match="QAT-only"):
        inherited_args(checkpoint, options)
    uncalibrated = small_fixture_model(args)
    with pytest.raises(ValueError, match="observers"):
        validate_qat_state(uncalibrated)
    from A3.quantization import Quantizer
    next(m for m in model.modules() if isinstance(m, Quantizer)).fake_quant.disable_fake_quant()
    with pytest.raises(ValueError, match="fake quantization"):
        validate_qat_state(model)


def test_split_mismatch_fails_before_outputs(inputs):
    from pathlib import Path
    _, _, _, _, options = inputs
    checkpoint = torch.load(options.checkpoint, weights_only=True)
    checkpoint["split_hash"] = "different"
    torch.save(checkpoint, options.checkpoint)
    with pytest.raises(ValueError, match="split"):
        run(options, model_factory=small_fixture_model)
    assert not Path(options.output).exists()


def test_integer_latency_uses_the_shared_tensorrt_measurement(inputs, monkeypatch):
    """Both conditions hand utils.tensorrt an INT8 copy; engine files land in the output after the documents."""
    from pathlib import Path
    from A3 import eval_pruning
    from utils.int8 import int8_products

    args, model, manifest, bundle, options = inputs
    calls = []

    def fake_deployment_latency(evaluated, *, device, image_size, warmup, repeats, output, int8_export=None,
                                sample=None, name="engine"):
        net = int8_export()
        assert int8_products(net) > 0
        with torch.inference_mode():
            net(sample.cpu())  # The INT8 copy runs, including the router hooks of the pruned model.
        layers = Path(output) / "tensorrt" / f"{name}.layers.json"
        layers.parent.mkdir(parents=True, exist_ok=True)
        layers.write_text("{}", encoding="utf-8")
        calls.append(name)
        return dict(integer_latency_ms={"dense": 4.0, "pruned": 2.0}[name], integer_latency_layers_file=str(layers))

    monkeypatch.setattr(eval_pruning, "deployment_latency", fake_deployment_latency)
    result = run(options, model_factory=small_fixture_model)
    output = Path(options.output)
    assert calls == ["dense", "pruned"] and result["integer_latency_speedup"] == 2.0
    dense = json.loads((output / "dense_metrics.json").read_text())
    assert dense["integer_latency_ms"] == 4.0
    assert dense["integer_latency_layers_file"] == str(output / "tensorrt" / "dense.layers.json")
    assert all((output / "tensorrt" / f"{name}.layers.json").is_file() for name in ("dense", "pruned"))


def test_throughput_is_measured_in_the_temporary_directory_and_compared_per_batch(inputs, monkeypatch):
    """The output stays empty until the documents are written, so engines go to the temporary directory."""
    from pathlib import Path
    from A3 import eval_pruning

    args, model, manifest, bundle, options = inputs
    seen = []

    def fake_deployment_throughput(evaluated, measured_args, *, int8_export=None, name="engine"):
        seen.append((name, measured_args.throughput_batch_sizes, measured_args.output, callable(int8_export)))
        ips = {"dense": 1000.0, "pruned": 2500.0}[name]
        return dict(integer_throughput_ips=ips, integer_throughput_best_batch=32,
                    integer_throughput_by_batch={"8": ips / 2, "32": ips})

    monkeypatch.setattr(eval_pruning, "deployment_throughput", fake_deployment_throughput)
    options.throughput_batch_sizes = [8, 32]
    result = run(options, model_factory=small_fixture_model)
    assert [call[0] for call in seen] == ["dense", "pruned"] and all(call[1] == [8, 32] and call[3] for call in seen)
    assert all("a3_tensorrt_" in call[2] and call[2] != options.output for call in seen)
    assert result["integer_throughput_speedup_by_batch"] == {"8": 2.5, "32": 2.5}
    assert json.loads((Path(options.output) / "pruned_metrics.json").read_text())["integer_throughput_ips"] == 2500.0
