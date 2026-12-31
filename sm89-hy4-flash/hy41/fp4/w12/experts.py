import sys, os, importlib, importlib.util
from pathlib import Path
import b12x.moe._shared.kernels.w4a8_sm89 as orig

sys.path.insert(0, str(Path.cwd()))
s = Path(orig.__file__).read_text()


def build(typ, d):
    a = s.index("class _Sm89PrefillFc" + str(typ) + "V2Kernel:")
    b = s.index("class _Sm89PrefillFc", a + 18)
    old = [
        "",
        "block = Int32(cute.arch.block_idx()[0])\n            group = Int32(cute.arch.block_idx()[1])",
        "group = Int32(cute.arch.block_idx()[0])\n            block = Int32(cute.arch.block_idx()[1])",
    ][typ]
    new = f"""linear = Int32(cute.arch.block_idx()[0]) + Int32(cute.arch.block_idx()[1])*Int32(12)
            group = (linear // Int32({d*12}))*Int32({d}) + linear % Int32({d})
            block = (linear // Int32({d})) % Int32(12)"""
    assert old in s[a:b]
    f = Path(f"sw{typ}d{d}.py")
    f.write_text(s[:a] + s[a:b].replace(old, new) + s[b:])
    m = importlib.import_module(f.stem)

    def get(fn, *args, **kw):
        kw.pop("compile_spec", None)
        k = m.cute.compile(fn, *args, options="--keep-cubin")
        print(typ, d, fn.total_smem_bytes, flush=True)
        return k.artifacts.CUBIN

    m.b12x_compile = get
    cfg = dict(
        num_experts=512,
        csf_inline=True,
        w12c=True,
        w13c_pipe=m.sm89_w13c_prefill_pipe_enabled(),
    )
    if typ == 1:
        c = m._compile_fc1(
            0, True, 1536, 768, 16, "silu", 10.0, False, True, "fp8", **cfg
        )
    else:
        c = m._compile_fc2(0, True, 1536, 768, 16, "fp8", "atomic_f32", **cfg)
    f.with_suffix(".cubin").write_bytes(c)


if __name__ == "__main__":
    build(1, 4)
    build(2, 1)
