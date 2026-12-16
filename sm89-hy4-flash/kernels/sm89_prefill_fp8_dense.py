# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""SM89 (Ada / RTX 4090 unlocked) Prefill-only FP8 Dense GEMM fast path (V2).

Gated by ``SM89_PREFILL_FP8_DENSE=1`` (default off).
Targets large-M prefill dense projections (M >= 256, K >= 512, K % 128 == 0)
without altering permanent weight storage or decode/verify execution:

V2 upgrades over V1:
1. Single-pass vectorized rowwise FP8 quantizers (BF16 & MXFP8 -> FP8e4m3fn),
   eliminating the second DRAM read on K <= 8192.
2. Expanded hybrid cuBLASLt FP8 (use_fast_accum=True, out=out) to K >= 3072,
   N >= 1536 for BOTH BF16 (o_proj, gate_proj) and MXFP8 (qkv_a, down_proj,
   shared_gate_up), while keeping K < 3072 (q_b, shared_down, up_proj) on
   full-FP32-acc Triton K=128 FP8.
3. Lowered BF16 prefill threshold (14G -> 9G) to capture all 41 shared_down
   layers (4096x3072x768 = 9.66G, 1.26x faster than BF16).
4. Zero-leak traced scratch buffers: temporary aq/as_/wq/ws/out tensors are
   allocated outside custom_op and passed via mutates_args so TorchInductor
   reuses them across all layers (reclaiming ~334 MiB/GPU of graph pool VRAM).
"""

from __future__ import annotations

import os
import torch
import triton
import triton.language as tl

from b12x.gemm.blockscaled._quantize import _scale_offset


def sm89_prefill_fp8_dense_enabled() -> bool:
    raw = os.environ.get("SM89_PREFILL_FP8_DENSE", "0").strip().lower()
    return raw in ("1", "true", "yes", "on")


def sm89_prefill_fp8_min_m() -> int:
    raw = os.environ.get("SM89_PREFILL_FP8_MIN_M", "256").strip()
    return max(64, int(raw)) if raw else 256


def sm89_prefill_fp8_mode() -> str:
    """hybrid (default, cuBLASLt rowwise fast_accum for K>=3072) or k128 (full FP32 acc)."""
    raw = os.environ.get("SM89_PREFILL_FP8_DENSE_MODE", "hybrid").strip().lower()
    return raw if raw in ("k128", "hybrid") else "hybrid"


def sm89_bf16_prefill_eligible(
    source: torch.Tensor,
    weight: torch.Tensor,
    output: torch.Tensor,
) -> bool:
    if not sm89_prefill_fp8_dense_enabled():
        return False
    if source.device.type != "cuda":
        return False
    if torch.cuda.get_device_capability(source.device) != (8, 9):
        return False
    if source.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16 or output.dtype != torch.bfloat16:
        return False
    if not (source.is_contiguous() and weight.is_contiguous()):
        return False
    if weight.ndim != 2:
        return False
    rows = source.numel() // source.shape[-1]
    n, k = int(weight.shape[0]), int(weight.shape[1])
    if rows < sm89_prefill_fp8_min_m():
        return False
    if k < 512 or (k % 128) != 0 or n < 256:
        return False
    if rows * n * k < 9_000_000_000:
        return False
    return True


def sm89_mxfp8_prefill_eligible(
    source: torch.Tensor,
    in_features: int,
    padded_in_features: int,
    out_features: int,
    output: torch.Tensor,
) -> bool:
    if not sm89_prefill_fp8_dense_enabled():
        return False
    if source.device.type != "cuda":
        return False
    if torch.cuda.get_device_capability(source.device) != (8, 9):
        return False
    if source.dtype != torch.bfloat16 or output.dtype != torch.bfloat16:
        return False
    if not source.is_contiguous():
        return False
    rows = source.numel() // source.shape[-1]
    if rows < sm89_prefill_fp8_min_m():
        return False
    if in_features < 512 or (in_features % 128) != 0 or out_features < 256:
        return False
    if padded_in_features < in_features or (padded_in_features % 32) != 0:
        return False
    if rows * out_features * in_features < 6_000_000_000:
        return False
    return True


@triton.jit
def _quant_k128_bf16_kernel(
    x_ptr,
    q_ptr,
    s_ptr,
    M,
    K: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_k = tl.program_id(1)
    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rk = pid_k * 128 + tl.arange(0, 128)
    mask = rm[:, None] < M
    x = tl.load(x_ptr + rm[:, None].to(tl.int64) * K + rk[None, :], mask=mask, other=0.0).to(tl.float32)
    amax = tl.max(tl.abs(x), axis=1)
    scale = tl.maximum(amax / 448.0, 1e-12)
    q = (x / scale[:, None]).to(tl.float8e4nv)
    tl.store(q_ptr + rm[:, None].to(tl.int64) * K + rk[None, :], q, mask=mask)
    tl.store(s_ptr + rm.to(tl.int64) * (K // 128) + pid_k, scale, mask=rm < M)


@triton.jit
def _mxfp8_to_k128_kernel(
    w_ptr,
    s_ptr,
    out_q_ptr,
    out_s_ptr,
    N,
    linear_scales,
    K: tl.constexpr,
    W_K: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_k128 = tl.program_id(1)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    r_mask = rn < N
    g = pid_k128 * 4 + tl.arange(0, 4)
    stride_sf_k: tl.constexpr = W_K // 32
    s_off = tl.where(
        linear_scales != 0,
        rn[:, None].to(tl.int64) * stride_sf_k + g[None, :],
        _scale_offset(rn[:, None].to(tl.int64), g[None, :], stride_sf_k),
    )
    e_u8 = tl.load(s_ptr + s_off, mask=r_mask[:, None], other=127).to(tl.uint32)
    sc32 = tl.where(
        e_u8 == 0,
        tl.full(e_u8.shape, 2.0**-127, tl.float32),
        (e_u8 << 23).to(tl.float32, bitcast=True),
    )
    k_offs = pid_k128 * 128 + tl.arange(0, 4)[None, :, None] * 32 + tl.arange(0, 32)[None, None, :]
    w_f32 = tl.load(
        w_ptr + rn[:, None, None].to(tl.int64) * W_K + k_offs,
        mask=r_mask[:, None, None],
        other=0.0,
    ).to(tl.float32)
    val = tl.reshape(w_f32 * sc32[:, :, None], (BLOCK_N, 128))
    amax = tl.max(tl.abs(val), axis=1)
    sc128 = tl.maximum(amax / 448.0, 1e-12)
    q128 = (val / sc128[:, None]).to(tl.float8e4nv)
    tl.store(
        out_q_ptr + rn[:, None].to(tl.int64) * K + pid_k128 * 128 + tl.arange(0, 128)[None, :],
        q128,
        mask=r_mask[:, None],
    )
    tl.store(
        out_s_ptr + rn.to(tl.int64) * (K // 128) + pid_k128,
        sc128,
        mask=r_mask,
    )


@triton.jit
def _mxfp8_to_rowwise_1pass_kernel(
    w_ptr,
    s_ptr,
    out_q_ptr,
    out_s_ptr,
    N,
    linear_scales,
    K: tl.constexpr,
    W_K: tl.constexpr,
    NG_PAD: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    stride_sf_k: tl.constexpr = W_K // 32
    ng_real: tl.constexpr = K // 32
    g = tl.arange(0, NG_PAD)
    g_mask = g < ng_real
    s_off = tl.where(
        linear_scales != 0,
        row * stride_sf_k + g,
        _scale_offset(row, g, stride_sf_k),
    )
    e_u8 = tl.load(s_ptr + s_off, mask=g_mask, other=127).to(tl.uint32)
    sc32 = tl.where(
        e_u8 == 0,
        tl.full(e_u8.shape, 2.0**-127, tl.float32),
        (e_u8 << 23).to(tl.float32, bitcast=True),
    )
    k_offs = g[:, None] * 32 + tl.arange(0, 32)[None, :]
    wf = tl.load(w_ptr + row * W_K + k_offs, mask=g_mask[:, None], other=0.0).to(tl.float32)
    val = wf * sc32[:, None]
    amax = tl.max(tl.abs(val))
    sc = tl.maximum(amax / 448.0, 1e-12)
    tl.store(out_s_ptr + row, sc)
    q = (val * (1.0 / sc)).to(tl.float8e4nv)
    tl.store(out_q_ptr + row * K + k_offs, q, mask=g_mask[:, None])


@triton.jit
def _gemm_k128_fp8_kernel(
    a_ptr,
    sa_ptr,
    b_ptr,
    sb_ptr,
    c_ptr,
    M,
    N: tl.constexpr,
    K: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    GROUP_M: tl.constexpr = 8,
):
    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(M, BLOCK_M)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    num_pid_in_group = GROUP_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_M)
    pid_m = first_pid_m + (pid % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    rk = tl.arange(0, 128)
    KS: tl.constexpr = K // 128

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k_idx in tl.range(0, KS, num_stages=3):
        k0 = k_idx * 128
        a = tl.load(a_ptr + rm[:, None].to(tl.int64) * K + k0 + rk[None, :], mask=rm[:, None] < M, other=0.0)
        b = tl.load(b_ptr + rn[:, None].to(tl.int64) * K + k0 + rk[None, :], mask=rn[:, None] < N, other=0.0)
        sa = tl.load(sa_ptr + rm.to(tl.int64) * KS + k_idx, mask=rm < M, other=0.0)
        sb = tl.load(sb_ptr + rn.to(tl.int64) * KS + k_idx, mask=rn < N, other=0.0)
        acc += tl.dot(a, tl.trans(b), out_dtype=tl.float32) * (sa[:, None] * sb[None, :])

    tl.store(
        c_ptr + rm[:, None].to(tl.int64) * N + rn[None, :],
        acc.to(tl.bfloat16),
        mask=(rm[:, None] < M) & (rn[None, :] < N),
    )


@triton.jit
def _quant_rowwise_bf16_1pass_kernel(
    x_ptr,
    q_ptr,
    s_ptr,
    M,
    K: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    rk = tl.arange(0, BLOCK_K)
    mask = rk < K
    x = tl.load(x_ptr + row * K + rk, mask=mask, other=0.0).to(tl.float32)
    amax = tl.max(tl.abs(x), axis=0)
    scale = tl.maximum(amax / 448.0, 1e-12)
    tl.store(s_ptr + row, scale)
    tl.store(q_ptr + row * K + rk, (x * (1.0 / scale)).to(tl.float8e4nv), mask=mask)


@triton.jit
def _quant_rowwise_bf16_2pass_kernel(
    x_ptr,
    q_ptr,
    s_ptr,
    M,
    K: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    amax = 0.0
    for k0 in range(0, K, BLOCK_K):
        rk = k0 + tl.arange(0, BLOCK_K)
        x = tl.load(x_ptr + row * K + rk, mask=rk < K, other=0.0).to(tl.float32)
        amax = tl.maximum(amax, tl.max(tl.abs(x), axis=0))
    scale = tl.maximum(amax / 448.0, 1e-12)
    inv_s = 1.0 / scale
    tl.store(s_ptr + row, scale)
    for k0 in range(0, K, BLOCK_K):
        rk = k0 + tl.arange(0, BLOCK_K)
        x = tl.load(x_ptr + row * K + rk, mask=rk < K, other=0.0).to(tl.float32)
        tl.store(q_ptr + row * K + rk, (x * inv_s).to(tl.float8e4nv), mask=rk < K)


def _launch_quant_rowwise_bf16(x: torch.Tensor, q: torch.Tensor, s: torch.Tensor) -> None:
    M, K = int(x.shape[0]), int(x.shape[1])
    if K <= 8192:
        bk = triton.next_power_of_2(K)
        nw = 8 if bk >= 4096 else 4
        _quant_rowwise_bf16_1pass_kernel[(M,)](x, q, s, M, K=K, BLOCK_K=bk, num_warps=nw)
    else:
        _quant_rowwise_bf16_2pass_kernel[(M,)](x, q, s, M, K=K, BLOCK_K=4096, num_warps=8)


def _launch_gemm_k128(
    aq: torch.Tensor,
    as_: torch.Tensor,
    wq: torch.Tensor,
    ws: torch.Tensor,
    out: torch.Tensor,
) -> None:
    M, K = int(aq.shape[0]), int(aq.shape[1])
    N = int(wq.shape[0])
    if M >= 1024 and N >= 1024:
        bm, bn, nw = 128, 128, 8
    else:
        bm, bn, nw = 64, 128, 4
    grid = (triton.cdiv(M, bm) * triton.cdiv(N, bn),)
    _gemm_k128_fp8_kernel[grid](
        aq, as_, wq, ws, out,
        M, N=N, K=K, BLOCK_M=bm, BLOCK_N=bn, num_warps=nw,
    )


def _use_rowwise_cublas(K: int, N: int, *, is_mxfp8: bool = False) -> bool:
    if sm89_prefill_fp8_mode() != "hybrid":
        return False
    if (N % 16) != 0 or N < 1536:
        return False
    if is_mxfp8:
        return 3072 <= K <= 8192
    return K >= 3072


@torch.library.custom_op(
    "flare::sm89_bf16_linear_fp8_v2",
    mutates_args=("aq", "as_", "wq", "ws", "out"),
)
def _sm89_bf16_linear_fp8_v2_op(
    x2d: torch.Tensor,
    weight: torch.Tensor,
    aq: torch.Tensor,
    as_: torch.Tensor,
    wq: torch.Tensor,
    ws: torch.Tensor,
    out: torch.Tensor,
    use_rowwise: bool,
) -> None:
    M, K = int(x2d.shape[0]), int(x2d.shape[1])
    N = int(weight.shape[0])
    if use_rowwise:
        _launch_quant_rowwise_bf16(x2d, aq, as_)
        _launch_quant_rowwise_bf16(weight, wq, ws)
        torch._scaled_mm(
            aq, wq.T, scale_a=as_, scale_b=ws,
            out_dtype=torch.bfloat16, use_fast_accum=True, out=out,
        )
    else:
        _quant_k128_bf16_kernel[(triton.cdiv(M, 32), K // 128)](
            x2d, aq, as_, M, K=K, BLOCK_M=32, num_warps=4
        )
        _quant_k128_bf16_kernel[(triton.cdiv(N, 32), K // 128)](
            weight, wq, ws, N, K=K, BLOCK_M=32, num_warps=4
        )
        _launch_gemm_k128(aq, as_, wq, ws, out)


@_sm89_bf16_linear_fp8_v2_op.register_fake
def _fake_sm89_bf16_linear_fp8_v2_op(x2d, weight, aq, as_, wq, ws, out, use_rowwise):
    pass


def sm89_bf16_linear_fp8(
    source: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    orig_shape = source.shape
    K = int(weight.shape[1])
    N = int(weight.shape[0])
    x2d = source.reshape(-1, K).contiguous()
    M = int(x2d.shape[0])
    dev = source.device
    use_rowwise = _use_rowwise_cublas(K, N, is_mxfp8=False)

    aq = torch.empty((M, K), dtype=torch.float8_e4m3fn, device=dev)
    wq = torch.empty((N, K), dtype=torch.float8_e4m3fn, device=dev)
    if use_rowwise:
        as_ = torch.empty((M, 1), dtype=torch.float32, device=dev)
        ws = torch.empty((1, N), dtype=torch.float32, device=dev)
    else:
        as_ = torch.empty((M, K // 128), dtype=torch.float32, device=dev)
        ws = torch.empty((N, K // 128), dtype=torch.float32, device=dev)
    out2d = torch.empty((M, N), dtype=torch.bfloat16, device=dev)

    torch.ops.flare.sm89_bf16_linear_fp8_v2(x2d, weight, aq, as_, wq, ws, out2d, use_rowwise)
    if bias is not None:
        out2d = out2d + bias
    return out2d.view(*orig_shape[:-1], N)


@torch.library.custom_op(
    "flare::sm89_mxfp8_linear_fp8_v2",
    mutates_args=("aq", "as_", "wq", "ws", "out"),
)
def _sm89_mxfp8_linear_fp8_v2_op(
    x2d: torch.Tensor,
    w_fp8_u8: torch.Tensor,
    s_u8: torch.Tensor,
    linear_scales: int,
    in_features: int,
    padded_k: int,
    aq: torch.Tensor,
    as_: torch.Tensor,
    wq: torch.Tensor,
    ws: torch.Tensor,
    out: torch.Tensor,
    use_rowwise: bool,
) -> None:
    M = int(x2d.shape[0])
    K = int(in_features)
    N = int(w_fp8_u8.shape[0])
    w_fp8 = w_fp8_u8.view(torch.float8_e4m3fn)

    if use_rowwise:
        _launch_quant_rowwise_bf16(x2d, aq, as_)
        ng_pad = triton.next_power_of_2(K // 32)
        nw = 8 if K >= 4096 else 4
        _mxfp8_to_rowwise_1pass_kernel[(N,)](
            w_fp8, s_u8, wq, ws, N, int(linear_scales),
            K=K, W_K=int(padded_k), NG_PAD=ng_pad, num_warps=nw,
        )
        torch._scaled_mm(
            aq, wq.T, scale_a=as_, scale_b=ws,
            out_dtype=torch.bfloat16, use_fast_accum=True, out=out,
        )
    else:
        _quant_k128_bf16_kernel[(triton.cdiv(M, 32), K // 128)](
            x2d, aq, as_, M, K=K, BLOCK_M=32, num_warps=4
        )
        _mxfp8_to_k128_kernel[(triton.cdiv(N, 16), K // 128)](
            w_fp8, s_u8, wq, ws, N, int(linear_scales),
            K=K, W_K=int(padded_k), BLOCK_N=16, num_warps=4,
        )
        _launch_gemm_k128(aq, as_, wq, ws, out)


@_sm89_mxfp8_linear_fp8_v2_op.register_fake
def _fake_sm89_mxfp8_linear_fp8_v2_op(
    x2d, w_fp8_u8, s_u8, linear_scales, in_features, padded_k, aq, as_, wq, ws, out, use_rowwise
):
    pass


def sm89_mxfp8_linear_fp8(
    source: torch.Tensor,
    w_fp8_u8: torch.Tensor,
    s_u8: torch.Tensor,
    linear_scales: int,
    in_features: int,
    padded_k: int,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    orig_shape = source.shape
    K = int(in_features)
    N = int(w_fp8_u8.shape[0])
    x2d = source.reshape(-1, K).contiguous()
    M = int(x2d.shape[0])
    dev = source.device
    use_rowwise = _use_rowwise_cublas(K, N, is_mxfp8=True)

    aq = torch.empty((M, K), dtype=torch.float8_e4m3fn, device=dev)
    wq = torch.empty((N, K), dtype=torch.float8_e4m3fn, device=dev)
    if use_rowwise:
        as_ = torch.empty((M, 1), dtype=torch.float32, device=dev)
        ws = torch.empty((1, N), dtype=torch.float32, device=dev)
    else:
        as_ = torch.empty((M, K // 128), dtype=torch.float32, device=dev)
        ws = torch.empty((N, K // 128), dtype=torch.float32, device=dev)
    out2d = torch.empty((M, N), dtype=torch.bfloat16, device=dev)

    torch.ops.flare.sm89_mxfp8_linear_fp8_v2(
        x2d, w_fp8_u8, s_u8, int(linear_scales), K, int(padded_k),
        aq, as_, wq, ws, out2d, use_rowwise,
    )
    if bias is not None:
        out2d = out2d + bias
    return out2d.view(*orig_shape[:-1], N)
