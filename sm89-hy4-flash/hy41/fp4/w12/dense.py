from pathlib import Path
import triton
import triton.language as tl
from triton.compiler import ASTSource
from triton.backends.compiler import GPUTarget


def emit(file, fn, types, constants, aligned, warps, shared):
    if not __debug__:
        raise RuntimeError("Enable Python assertions")
    sig = types.split()
    assert len(fn.arg_names) == len(sig) + len(constants)
    src = ASTSource(
        fn,
        signature=dict(zip(fn.arg_names, sig + ["constexpr"] * len(constants))),
        constexprs=dict(zip(fn.arg_names[len(sig) :], constants)),
        attrs={(i,): [["tt.divisibility", 16]] for i in aligned},
    )
    obj = triton.compile(
        src,
        target=GPUTarget("cuda", 89, 32),
        options={"num_warps": warps, "num_stages": 3},
    )
    assert obj.metadata.shared <= shared, (file, obj.metadata.shared)
    assert (
        not obj.metadata.global_scratch_size and not obj.metadata.profile_scratch_size
    )
    Path(file).write_bytes(obj.asm["cubin"])


@triton.jit
def hy_bf12(
    A,
    B,
    C,
    N: tl.constexpr,
    K: tl.constexpr,
    X: tl.constexpr,
    Y: tl.constexpr,
    Z: tl.constexpr,
    G: tl.constexpr,
):
    p = tl.program_id(0)
    m = (p // ((N // Y) * G) * G + p % G) * X + tl.arange(0, X)
    n = ((p // G) % (N // Y)) * Y + tl.arange(0, Y)
    q = tl.arange(0, Z)
    acc = tl.full((X, Y), 0.0, tl.float32)
    for i in range(K // Z):
        a = tl.load(A + m[:, None] * K + q[None, :] + i * Z)
        b = tl.load(B + n[None, :] * K + q[:, None] + i * Z)
        acc = tl.dot(a, b, acc)
    tl.store(C + m[:, None] * N + n[None, :], acc.to(tl.bfloat16))


@triton.jit
def triton_poi_fused_mul_sigmoid_view_87(
    G, Y, Q, S, REV: tl.constexpr, ROUND: tl.constexpr, K: tl.constexpr
):
    row = tl.program_id(0)
    offs = row * K + tl.arange(0, K)
    a = tl.load(G + offs).to(tl.float32)
    b = tl.load(Y + offs).to(tl.float32)
    if REV:
        gate = tl.sigmoid(b)
        val = a
    else:
        gate = tl.sigmoid(a)
        val = b
    if ROUND:
        gate = gate.to(tl.bfloat16).to(tl.float32)
    x = (val * gate).to(tl.bfloat16).to(tl.float32)
    am = tl.max(tl.abs(x), axis=0)
    sc = tl.maximum(am / 448.0, 1e-12)
    tl.store(S + row, sc)
    tl.store(Q + offs, (x * (1.0 / sc)).to(tl.float8e4nv))


if __name__ == "__main__":
    emit(
        "bf12-4096-256-128-32-8-3.cubin",
        hy_bf12,
        "*bf16 *bf16 *bf16",
        [4096, 1024, 256, 128, 32, 4],
        range(3),
        8,
        65536,
    )
    emit(
        "bf12-3072-128-128-32-4-3.cubin",
        hy_bf12,
        "*bf16 *bf16 *bf16",
        [3072, 768, 128, 128, 32, 4],
        range(3),
        4,
        32768,
    )
    emit(
        "widefuse-8.cubin",
        triton_poi_fused_mul_sigmoid_view_87,
        "*bf16 *bf16 *fp8e4nv *fp32",
        [True, True, 8192],
        range(4),
        8,
        32,
    )
