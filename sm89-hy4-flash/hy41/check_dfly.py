import os

"""CPU parity test for the 4.1-specific path, with real auxiliary weights and controlled states."""
from types import SimpleNamespace as NS
from pathlib import Path

import torch
import torch.nn.functional as F
from hyperflare_recipes.recipes.hy4_flash.config import ModelConfig
from hyperflare_recipes.recipes.hy4_flash.weights import Hy4WeightLoader
from hyperflare_recipes.recipes.hy4_flash.dfly import PreparedDFlyDraft as Draft

torch.set_num_threads(8)
torch.manual_seed(7319)
config = ModelConfig.load(Path(os.environ["CKPT"]))
assert config.draft.logit_rank == 128 and config.draft.correction_slots == 7
from safetensors import safe_open

with safe_open(
    str(Path(os.environ["CKPT"]) / "model-00132-of-00132.safetensors"), framework="pt", device="cpu"
) as f:
    weights = {
        k: f.get_tensor(k).clone()
        for k in f.keys()
        if k.startswith("model.dfly_layers.") and not k.split(".")[2].isdigit()
    }
assert len(weights) == 16
prefix = "model.dfly_layers."


def raw(k):
    return weights[prefix + k]


def tensor(k):
    if k.startswith(prefix) and k[len(prefix)].isdigit():
        return None
    return weights[k]


def single(k, allow):
    if k[len(prefix)].isdigit():
        return None
    assert not allow
    return tensor(k + ".weight")


def group(keys, allow):
    if keys[0][len(prefix)].isdigit():
        return None
    return torch.cat([single(k, allow) for k in keys])


ld = NS(
    config=config,
    _sources=weights,
    _quantize_draft_dense=True,
    _load_attention=lambda *a, **kw: None,
    _load_opt_mxfp8=single,
    _load_opt_mxfp8_group=group,
    load_tensor=tensor,
)
draft = Hy4WeightLoader.load_dfly(ld)
d = Draft.__new__(Draft)
d.lc = True
d.mtp_gate = draft.mtp_gate
d.mtp_gate1 = draft.mtp_gate1
d.mtp_gate2 = draft.mtp_gate2
d.lc_scale = draft.lc_scale
d.conf_w = draft.confidence_weight
d.conf_b = draft.confidence_bias


def norm(a, w):
    return (a.float() * torch.rsqrt(a.float().pow(2).mean(-1, keepdim=True) + 1e-5) * w.float()).bfloat16()


d.hc_embed_norm = lambda x: norm(x, draft.hc_embed_norm)
d.hc_hidden_norm = lambda x: norm(x, draft.hc_hidden_norm)
d.hc_gate_up = lambda x: F.linear(x, draft.hc_gate_up)
d.hc_down = lambda x: F.linear(x, draft.hc_down)
d.lc_out = lambda x: F.linear(x, draft.lc_out)


def rand(*shape):
    return torch.randn(*shape, dtype=torch.bfloat16)


embedding = rand(256, 3072)
d.step_embed = lambda token_ids: embedding[token_ids]
max_diff = 0
cases = 0
for batch, width in [(1, 2), (1, 3), (2, 3), (4, 3), (6, 3), (8, 3), (2, 8)] + [
    (b, w) for b in (1, 2, 4, 6, 8) for w in (2, 3, 4, 5)
]:
    d.width = width
    block = rand(batch, width, 3072)
    target = rand(batch, 3072)
    fused = F.linear(
        torch.cat((norm(block[:, 0], draft.mtp_enorm), norm(target, draft.mtp_hnorm)), dim=-1),
        draft.mtp_eh_proj,
    )
    x = d.fuse_slots(block, fused)
    expected = block.clone()
    for i in range(min(3, width)):
        expected[:, i] += raw("mtp_fusion.gate" + (str(i) if i else "")) * fused
    assert torch.equal(x, expected)
    hidden = rand(batch, width, 3072)
    tok = torch.arange(batch).long() + 5
    for i in range(width - 1):
        h = hidden[:, i].contiguous()
        assert torch.equal(h, d.proposal_hidden(hidden, i))
        base = rand(batch, 120832).float()
        d.head = lambda v: base
        actual, confidence = d.step_logits(h, tok, i)

        def lc(n):
            return raw("logit_correction." + n)

        z = torch.cat((norm(h, lc("hidden_norm.weight")), norm(embedding[tok], lc("embed_norm.weight"))), -1)
        u = F.linear(z, lc("up_proj.weight"))
        g = F.linear(z, lc("gate_proj.weight"))
        low = F.linear(F.silu(g) * u, lc("down_proj.weight")) * lc("slot_scale")[i]
        logits = base + F.linear(low, lc("out_proj.weight")).float()
        conf = (
            F.linear(
                torch.cat([h, low], -1), raw("confidence_head.proj.weight"), raw("confidence_head.proj.bias")
            )
            .squeeze(-1)
            .float()
            .sigmoid()
        )
        torch.testing.assert_close(actual, logits, atol=0, rtol=0)
        torch.testing.assert_close(confidence, conf, atol=0.002, rtol=0)
        max_diff = max(max_diff, (confidence - conf).abs().max().item())
        cases += batch
        tok = actual.argmax(-1) % 256
d.lc = False
assert torch.equal(d.proposal_hidden(hidden, 0), hidden[:, 1])
print(
    "DFly2.1 CPU: real auxiliary tensors, synthetic hidden/embeddings/base logits;",
    cases,
    "row/slots; corrected logits exact; max confidence error",
    max_diff,
)
