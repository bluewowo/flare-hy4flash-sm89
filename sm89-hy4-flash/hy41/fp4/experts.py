"""Pack only routed experts, with no FP8 intermediate."""

import torch
import convert_hy4_to_mxfp4 as q

META = {"format": "pt", "expert_format": "fp4_e8m0_k32"}


def signature(layer, e=512):
    return {
        f"model.layers.{layer}.mlp.experts.{name}_proj.weight{suffix}": (dtype, [e, 1536, cols])
        for name in ("gate", "up", "down")
        for suffix, dtype, cols in [("", "U8", 768), ("_scale", "F8_E8M0", 48)]
    }


def convert(layer, gu, dn):
    e = len(gu)
    assert gu.shape == (e, 3072, 1536) and dn.shape == (e, 1536, 1536)
    assert gu.dtype == dn.dtype == torch.bfloat16
    tensors, metrics = {}, {}
    for name, x in zip(("gate", "up", "down"), (*gu.split(1536, dim=1), dn)):
        values = torch.empty(e, 1536, 768, dtype=torch.uint8)
        scales = torch.empty(e, 1536, 48, dtype=torch.uint8)
        for j in range(0, e, 8):
            a = x[j : j + 8].float().contiguous()
            assert torch.isfinite(a).all()
            val, sc = q.quantize_mxfp4_cuda(a, q._POS_GRID_CPU)
            values[j : j + 8].copy_(val)
            scales[j : j + 8].copy_(sc)
            for idx in (0, e // 2, e - 1):
                i = idx - j
                if 0 <= i < len(a):
                    recon = q.dequant_mxfp4_cuda(val[i], sc[i], q._SIGNED_GRID_CPU)
                    cos = q.cos_cuda(a[i], recon)
                    assert cos > 0.98, (layer, name, idx, cos)
                    metrics[f"{name}.{idx}"] = cos
        key = f"model.layers.{layer}.mlp.experts.{name}_proj.weight"
        tensors[key] = values
        tensors[key + "_scale"] = scales.view(torch.float8_e8m0fnu)
    return tensors, metrics
