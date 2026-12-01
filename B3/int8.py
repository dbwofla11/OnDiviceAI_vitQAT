"""B3 (FP32 Cropr or affine PTQ Cropr) as a TensorRT model, built from the shared utils.int8 blocks.

PTQ checkpoints become INT8 Q/DQ graphs (convert_for_tensorrt); FP32 checkpoints stay FP32 (fp32_export). Both
replace the upstream Cropr operations the ONNX exporter cannot trace. Only a copy is exported; the model is unchanged.
B3's Quantizer is a FakeQuantize itself, while utils.int8 reads `.fake_quant`, so QuantizerView exposes it that way.
"""
import copy

import torch
from torch import nn

from utils.int8 import Int8Linear, affine_grid, convert_affine_qat, weight_codes
from .cropr_adapter import Cropr
from .quantization import PTQCrossAttention, Quantizer


class QuantizerView(nn.Module):
    """A calibrated PTQ Quantizer in the form utils.int8 reads."""

    def __init__(self, quantizer):
        super().__init__()
        self.fake_quant = quantizer

    def forward(self, x):
        return self.fake_quant(x)


class ExportCrossAttention(PTQCrossAttention):
    """Scorer of one quantized Cropr module: scores[b, n] = sum over queries of k_hat_n . q_hat_m."""

    def forward_scorer(self, x):
        return self.scorer(self.k(self.attn_norm(x))).sum(-1)

    def forward(self, x):
        raise RuntimeError("An export model is for inference only")


class ExportCropr(Cropr):
    """Upstream Cropr inference without operations the ONNX exporter or TensorRT cannot handle."""

    def prune(self, x, scores):
        # The exporter has no argsort overload with stable=False; the default is already False.
        index = torch.argsort(scores, dim=1, descending=True)
        reordered = torch.gather(x, 1, index.unsqueeze(-1).expand(-1, -1, x.shape[-1]))
        keep = x.shape[1] - self.pruning_rate
        return reordered[:, :keep], reordered[:, keep:]

    def forward(self, x, inference=False):
        if not inference:
            raise RuntimeError("An export model is for inference only")
        scores = self.cross_attn.forward_scorer(x)
        # Equivalent to scores[:, 0] = inf (keep CLS), an in-place update the exporter cannot trace.
        keep_cls = torch.full_like(scores[:, :1], float("inf"))
        kept, pruned = self.prune(x, torch.cat([keep_cls, scores[:, 1:]], dim=1))
        return kept, pruned, None


def fp32_export(model):
    """Copy of an FP32 or PTQ model with the Cropr stages exportable; arithmetic stays FP32."""
    model = copy.deepcopy(model).cpu().float().eval().requires_grad_(False)
    for module in model.modules():
        if type(module) is Cropr:
            module.__class__ = ExportCropr
    return model


def convert_for_tensorrt(model):
    """Copy of a calibrated PTQ model with every quantized product in INT8 form (utils.int8)."""
    model = fp32_export(model)
    for module in list(model.modules()):
        if isinstance(module, PTQCrossAttention) and hasattr(module, "query_quant"):
            with torch.no_grad():  # q_hat = q_quant(q(query_quant(queries))) does not depend on the image.
                queries = module.q_quant(module.q(module.query_quant(module.queries)))[0]
            module.scorer = Int8Linear(affine_grid(module.k_quant),
                                       weight_codes(queries, module.q_quant.scale, module.q_quant.zero_point))
            for name in ("query_quant", "q_quant", "k_quant"):
                delattr(module, name)  # Replaced by the INT8 scorer; no fake quantizer stays in the export.
            module.__class__ = ExportCrossAttention
    for module in list(model.modules()):
        for name, child in list(module.named_children()):
            if isinstance(child, Quantizer):
                setattr(module, name, QuantizerView(child))
    return convert_affine_qat(model)
