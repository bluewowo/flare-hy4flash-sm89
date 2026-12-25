"""One pass from the pinned BF16 model. No intermediate expert quantization."""

from pathlib import Path
import json, os, shutil, sys, torch
from safetensors import safe_open
from safetensors.torch import save_file
from source import SIZES, source, REV
from convert_hy4_to_mxfp4 import stream_engram_table_cuda

meta = {"format": "pt", "expert_format": "sm89_fp8_e4m3_k128_f32", "scale_rule": "absmax_448", "source": REV}
torch.set_num_threads(int(os.getenv("OMP_NUM_THREADS", "10")))


def encode(x):
    x = x.float().reshape(*x.shape[:-1], -1, 128)
    s = (x.abs().amax(-1) / 448.0).clamp_min(1e-12)
    if not torch.isfinite(s).all():
        raise ValueError("invalid BF16 input")
    return (x / s.unsqueeze(-1)).clamp(-448, 448).to(torch.float8_e4m3fn).flatten(-2), s


def decode(v, s):
    return (v.float().unflatten(-1, (-1, 128)) * s[..., None]).flatten(-2)


def error(a, b):
    x = a.flatten().double()
    y = b.flatten().double()
    return {"cos": float(x.dot(y) / (x.norm() * y.norm())), "relative_l2": float((x - y).norm() / x.norm())}


def signature(l, e=512):
    return {
        f"model.layers.{l}.mlp.experts._e{i}.{name}_proj.weight{suffix}": (dtype, [1536, width])
        for i in range(e)
        for name in ("gate", "up", "down")
        for suffix, dtype, width in [("", "F8_E4M3", 1536), ("_scale", "F32", 12)]
    }


def validate(p, keys, metadata=meta):
    with safe_open(str(p), framework="pt", device="cpu") as f:
        assert f.metadata() == metadata and set(f.keys()) == set(keys)
        for k, (d, shape) in keys.items():
            t = f.get_slice(k)
            assert t.get_shape() == shape and t.get_dtype() == d, k


def convert(l, gu, dn, old=None):
    e = len(gu)
    assert (
        gu.shape == (e, 3072, 1536) and dn.shape == (e, 1536, 1536) and gu.dtype == dn.dtype == torch.bfloat16
    )
    tensors = {}
    metrics = {}
    for name, x in zip(("gate", "up", "down"), (*gu.split(1536, dim=1), dn)):
        v = torch.empty(e, 1536, 1536, dtype=torch.float8_e4m3fn)
        s = torch.empty(e, 1536, 12, dtype=torch.float32)
        for b in range(0, e, 8):
            q, t = encode(x[b : b + 8])
            v[b : b + 8].copy_(q)
            s[b : b + 8].copy_(t)
        for i in range(e):
            k = f"model.layers.{l}.mlp.experts._e{i}.{name}_proj.weight"
            tensors[k] = v[i]
            tensors[k + "_scale"] = s[i]
            if i in (0, e // 2, e - 1):
                metrics[k] = error(x[i], decode(v[i], s[i]))
                assert metrics[k]["cos"] > 0.998 and metrics[k]["relative_l2"] < 0.045, k
    return tensors, metrics


def atomic(path, data):
    tmp = path.with_suffix(".part")
    tmp.write_text(json.dumps(data, indent=1))
    tmp.replace(path)


def layer(src, wm, l, path, codec, metadata):
    prefix = f"model.layers.{l}.mlp.experts."
    gu, dn = prefix + "gate_up_proj", prefix + "down_proj"
    tmp = path.with_suffix(".partial")
    with (
        safe_open(src / wm[gu], framework="pt", device="cpu") as a,
        safe_open(src / wm[dn], framework="pt", device="cpu") as b,
    ):
        assert a.keys() == [gu] and b.keys() == [dn]
        tensors, metrics = codec.convert(l, a.get_tensor(gu), b.get_tensor(dn))
        save_file(tensors, tmp, metadata=metadata)
        del tensors
    validate(tmp, codec.signature(l), metadata)
    tmp.replace(path)
    return metrics


def engram(src, wm, l, path):
    prefix = f"model.layers.{l}.engram_layer.multi_head_embedding."
    name = prefix + "embedding.weight"
    with safe_open(src / wm[name], framework="pt", device="cpu") as a:
        assert a.keys() == [name] and a.get_slice(name).get_dtype() == "BF16"
        rows, cols = a.get_slice(name).get_shape()
    assert cols == 96
    if not path.exists():
        tmp = path.with_suffix(".partial")
        count, cos = stream_engram_table_cuda(
            src / wm[name],
            name,
            tmp,
            prefix + "weight",
            prefix + "scale",
            torch.device("cpu"),
            chunk_rows=200000,
        )
        assert rows == count and cos > 0.998
        tmp.replace(path)
    with safe_open(path, framework="pt", device="cpu") as f:
        assert set(f.keys()) == {prefix + "weight", prefix + "scale"}
        for suffix, dtype, n in [("weight", "F8_E4M3", 96), ("scale", "F8_E8M0", 3)]:
            s = f.get_slice(prefix + suffix)
            assert s.get_shape() == [rows, n] and s.get_dtype() == dtype
    return {prefix + k: path.name for k in ("weight", "scale")}


def prepare(src, dst, fp4=False):
    if fp4:
        from fp4 import experts as codec

        metadata = dict(codec.META, source=REV)
    else:
        codec = sys.modules[__name__]
        metadata = meta
    assert src != dst and not src.is_relative_to(dst) and not dst.is_relative_to(src)
    wm = source(src)
    assert len(wm) == 1968
    dst.mkdir(parents=True, exist_ok=True)
    ready = dst.parent / "ready.json"
    marker = dst.parent / "origin.json"
    spec = {"source": REV, "src": str(src), "checkpoint": str(dst), "format": metadata["expert_format"]}
    if marker.exists():
        assert json.loads(marker.read_text()) == spec
    else:
        assert not any(dst.iterdir()), "Choose an empty checkpoint directory"
        atomic(marker, spec)
    if ready.exists():
        from verify_input import check_ready

        check_ready(dst, fp4)
        return
    out = {}
    converted = set()
    for l in range(1, 42):
        p = dst / f"model-experts-L{l:02}.safetensors"
        proof = dst.parent / (f"L{l:02}.json" if fp4 else f"experts-{l:02}.json")
        if not (p.exists() and proof.exists()):
            atomic(proof, layer(src, wm, l, p, codec, metadata))
        validate(p, codec.signature(l), metadata)
        out.update({k: p.name for k in codec.signature(l)})
        converted.update(f"model.layers.{l}.mlp.experts." + k for k in ("gate_up_proj", "down_proj"))
        print(metadata["expert_format"], l, "/ 41", flush=True)
    for l in (1, 11, 21, 31):
        out.update(engram(src, wm, l, dst / f"model-engram-L{l:02}.safetensors"))
        converted.add(f"model.layers.{l}.engram_layer.multi_head_embedding.embedding.weight")
        print("Engram", l, flush=True)
    dense = {k: n for k, n in wm.items() if k not in converted}
    assert len(dense) == 1882 and len(set(dense.values())) == 46
    out.update(dense)
    idx = "model.safetensors.index.json"
    for n in sorted(
        set(dense.values())
        | {n for n in SIZES if "/" not in n and not n.endswith(".safetensors") and n != idx}
    ):
        p = dst / n
        if not p.exists():
            tmp = p.with_name(n + ".partial")
            shutil.copyfile(src / n, tmp)
            assert tmp.stat().st_size == SIZES[n]
            tmp.replace(p)
        assert p.stat().st_size == SIZES[n]
    assert (
        len(out) == (2136 if fp4 else 127842)
        and len(set(out.values())) == 91
        and set(out.values()) == {p.name for p in dst.glob("*.safetensors")}
    )
    total = sum((dst / n).stat().st_size for n in set(out.values()))
    atomic(dst / idx, {"metadata": {"total_size": total}, "weight_map": out})
    atomic(ready, dict(source=REV, mode=metadata["expert_format"], checkpoint=str(dst), bytes=total))
    print(metadata["expert_format"], "checkpoint", total, flush=True)


if __name__ == "__main__":
    prepare(Path(sys.argv[1]).resolve(), Path(os.environ["CKPT"]).resolve(), "--fp4" in sys.argv[2:])
