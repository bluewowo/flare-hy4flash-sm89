# SPDX-License-Identifier: Apache-2.0
"""High-performance SM89 (Ada / RTX 4090) W8A16 / W8A8 FP8 routed-expert MoE kernels.

Default mode (SM89_PREFILL_FP8_MOE=0):
  Consumes row-major FP8 E4M3 weights ([E, 2*I, H] with up=[:I], gate=[I:2*I],
  and [E, H, I]) plus unswizzled row-major UE8M0 K/32 block scales ([E, 2*I, H//32]
  and [E, H, I//32]) with lossless BF16 activations and exact clamped SwiGLU:
  * M <= 32       : Direct-route W8A16 decode
  * 33 <= M <= 64 : Expert-grouped W8A16 decode
  * M > 64        : Expert-grouped W8A16 BF16 Tensor-Core prefill

Fast K=128 W8A8 NoAtomic mode (SM89_PREFILL_FP8_MOE=1, requires H % 128 == 0 and I % 128 == 0):
  Repacks (w13, s13) and (w2, s2) IN-PLACE at load time into K=128 FP8 E4M3 weights
  with K=128 FP32 scales occupying the EXACT SAME byte count as UE8M0 K/32 scales
  (zero extra weight VRAM; matches upstream 128x128 FP8 checkpoint precision):
  * M <= 32       : Direct-route W8A16 K=128 decode (faster, zero UE8M0 bitcast)
  * 33 <= M <= 64 : Expert-grouped W8A16 K=128 decode
  * M > 64        : Expert-grouped W8A8 K=128 FP8 Tensor-Core + NoAtomic y_route prefill
                    (2.03x faster at M=8192, 1.54-1.66x at M=128..4096, zero-leak traced scratch)
"""
from __future__ import annotations

import os
import torch
import triton
import triton.language as tl

from ignition.preparation.tensor_metadata import record_numeric_tensor


def sm89_prefill_fp8_moe_enabled() -> bool:
    raw = os.environ.get("SM89_PREFILL_FP8_MOE", "0").strip().lower()
    return raw in ("1", "true", "yes", "on")


_K128_REPACKED_PTRS: set[tuple[int, int]] = set()


def repack_mxfp8_experts_to_k128_inplace(prepared) -> bool:
    """Repack MXFP8 (K/32 UE8M0) expert weights in-place into K=128 FP8 + FP32 scales.

    Byte-identical storage: [E, R, K//32] uint8 == [E, R, K//128] float32.
    Runs once per layer at weight-load time on CUDA SM89 when SM89_PREFILL_FP8_MOE=1.
    """
    if not sm89_prefill_fp8_moe_enabled():
        return False
    impl = getattr(prepared, "_impl", None)
    if impl is None:
        return False
    w13 = getattr(impl, "w1_fp4", None)
    s13 = getattr(impl, "w1_blockscale", None)
    w2 = getattr(impl, "w2_fp4", None)
    s2 = getattr(impl, "w2_blockscale", None)
    if any(t is None or t.device.type != "cuda" for t in (w13, s13, w2, s2)):
        return False
    ptr_key = (int(w13.data_ptr()), int(s13.data_ptr()))
    if ptr_key in _K128_REPACKED_PTRS:
        return True
    if torch.cuda.get_device_capability(w13.device) != (8, 9):
        return False
    E, two_I, H = int(w13.shape[0]), int(w13.shape[1]), int(w13.shape[2])
    I = int(w2.shape[2])
    if (H % 128) != 0 or (I % 128) != 0:
        return False
    if (
        tuple(s13.shape) != (E, two_I, H // 32)
        or tuple(s2.shape) != (E, H, I // 32)
        or not (w13.is_contiguous() and s13.is_contiguous() and w2.is_contiguous() and s2.is_contiguous())
    ):
        return False

    def _repack_pair(w_u8: torch.Tensor, s_u8: torch.Tensor):
        num_e, rows, K = int(w_u8.shape[0]), int(w_u8.shape[1]), int(w_u8.shape[2])
        w_fp8 = w_u8.view(torch.float8_e4m3fn)
        s_f32_out = s_u8.view(torch.uint8).view(torch.float32)
        chunk = 64
        for e0 in range(0, num_e, chunk):
            e1 = min(e0 + chunk, num_e)
            wc = w_fp8[e0:e1].float().reshape(-1, K // 32, 32)
            s_slice = s_u8[e0:e1].view(torch.uint8)
            sc = torch.ldexp(
                torch.ones(s_slice.shape, dtype=torch.float32, device=w_u8.device),
                s_slice.to(torch.int32) - 127,
            )
            w_deq = (wc * sc.reshape(-1, K // 32, 1)).reshape(e1 - e0, rows, K // 128, 128)
            new_s = (w_deq.abs().amax(dim=-1) / 448.0).clamp(min=1e-12)
            new_q = (
                (w_deq / new_s.unsqueeze(-1))
                .clamp(-448.0, 448.0)
                .to(torch.float8_e4m3fn)
                .reshape(e1 - e0, rows, K)
            )
            w_fp8[e0:e1].copy_(new_q)
            s_f32_out[e0:e1].copy_(new_s)

    with torch.no_grad():
        _repack_pair(w13, s13)
        _repack_pair(w2, s2)
    _K128_REPACKED_PTRS.add(ptr_key)
    return True


# ==============================================================================
# Stage 0: Zero-sync CUDA-Graph-safe route grouping
# ==============================================================================
@triton.jit
def _route_count_kernel(topk_ids_ptr, counts_ptr, R: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < R
    e = tl.load(topk_ids_ptr + offs, mask=mask, other=0).to(tl.int32)
    tl.atomic_add(counts_ptr + e, 1, mask=mask)


@triton.jit
def _route_prefix_kernel(
    counts_ptr,
    offsets_ptr,
    cursor_ptr,
    tile_offsets_ptr,
    num_tiles_ptr,
    NUM_EXPERTS: tl.constexpr,
    BLOCK_E: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    e = tl.arange(0, BLOCK_E)
    mask = e < NUM_EXPERTS
    c = tl.load(counts_ptr + e, mask=mask, other=0)
    off = tl.cumsum(c, axis=0) - c
    tl.store(offsets_ptr + e, off, mask=mask)
    tl.store(cursor_ptr + e, off, mask=mask)
    nt = (c + BLOCK_M - 1) // BLOCK_M
    toff = tl.cumsum(nt, axis=0) - nt
    tl.store(tile_offsets_ptr + e, toff, mask=mask)
    tl.store(num_tiles_ptr, tl.sum(nt, axis=0))


@triton.jit
def _route_prefix_emit_small_kernel(
    counts_ptr,
    offsets_ptr,
    cursor_ptr,
    tile_expert_ptr,
    tile_start_ptr,
    tile_len_ptr,
    num_tiles_ptr,
    NUM_EXPERTS: tl.constexpr,
    BLOCK_E: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    """Fused prefix-sum + tile-emission for small M <= 64 (max 4 tiles/expert)."""
    e = tl.arange(0, BLOCK_E)
    mask = e < NUM_EXPERTS
    c = tl.load(counts_ptr + e, mask=mask, other=0)
    off = tl.cumsum(c, axis=0) - c
    tl.store(offsets_ptr + e, off, mask=mask)
    tl.store(cursor_ptr + e, off, mask=mask)
    nt = (c + BLOCK_M - 1) // BLOCK_M
    toff = tl.cumsum(nt, axis=0) - nt
    tl.store(num_tiles_ptr, tl.sum(nt, axis=0))
    for t in tl.static_range(0, 4):
        st = t * BLOCK_M
        has_t = mask & (c > st)
        tl.store(tile_expert_ptr + toff + t, e, mask=has_t)
        tl.store(tile_start_ptr + toff + t, off + st, mask=has_t)
        tl.store(tile_len_ptr + toff + t, tl.minimum(BLOCK_M, c - st), mask=has_t)


@triton.jit
def _route_emit_tiles_kernel(
    counts_ptr,
    offsets_ptr,
    tile_offsets_ptr,
    tile_expert_ptr,
    tile_start_ptr,
    tile_len_ptr,
    BLOCK_M: tl.constexpr,
):
    e = tl.program_id(0)
    c = tl.load(counts_ptr + e)
    if c == 0:
        return
    base_off = tl.load(offsets_ptr + e)
    base_tile = tl.load(tile_offsets_ptr + e)
    nt = (c + BLOCK_M - 1) // BLOCK_M
    for t in range(nt):
        start = t * BLOCK_M
        tlen = tl.minimum(BLOCK_M, c - start)
        tl.store(tile_expert_ptr + base_tile + t, e)
        tl.store(tile_start_ptr + base_tile + t, base_off + start)
        tl.store(tile_len_ptr + base_tile + t, tlen)


@triton.jit
def _route_scatter_kernel(
    topk_ids_ptr,
    topk_weights_ptr,
    cursor_ptr,
    sorted_token_ptr,
    sorted_route_ptr,
    sorted_weight_ptr,
    R: tl.constexpr,
    TOPK: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < R
    e = tl.load(topk_ids_ptr + offs, mask=mask, other=0).to(tl.int32)
    w = tl.load(topk_weights_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    pos = tl.atomic_add(cursor_ptr + e, 1, mask=mask)
    tl.store(sorted_token_ptr + pos, offs // TOPK, mask=mask)
    tl.store(sorted_route_ptr + pos, offs, mask=mask)
    tl.store(sorted_weight_ptr + pos, w, mask=mask)


def _route_group_into(
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    num_experts: int,
    block_m: int,
    counts: torch.Tensor,
    offsets: torch.Tensor,
    cursor: torch.Tensor,
    tile_offsets: torch.Tensor,
    num_tiles: torch.Tensor,
    tile_expert: torch.Tensor,
    tile_start: torch.Tensor,
    tile_len: torch.Tensor,
    sorted_tok: torch.Tensor,
    sorted_route: torch.Tensor,
    sorted_weight: torch.Tensor,
):
    M, topk = int(topk_ids.shape[0]), int(topk_ids.shape[1])
    R = M * topk
    counts.zero_()
    blk = 256
    block_e = triton.next_power_of_2(num_experts)
    _route_count_kernel[(triton.cdiv(R, blk),)](topk_ids, counts, R=R, BLOCK=blk, num_warps=4)
    if M <= 4 * block_m:
        _route_prefix_emit_small_kernel[(1,)](
            counts, offsets, cursor, tile_expert, tile_start, tile_len, num_tiles,
            NUM_EXPERTS=num_experts, BLOCK_E=block_e, BLOCK_M=block_m, num_warps=4,
        )
    else:
        _route_prefix_kernel[(1,)](
            counts, offsets, cursor, tile_offsets, num_tiles,
            NUM_EXPERTS=num_experts, BLOCK_E=block_e, BLOCK_M=block_m, num_warps=4,
        )
        _route_emit_tiles_kernel[(num_experts,)](
            counts, offsets, tile_offsets, tile_expert, tile_start, tile_len,
            BLOCK_M=block_m, num_warps=1,
        )
    _route_scatter_kernel[(triton.cdiv(R, blk),)](
        topk_ids, topk_weights, cursor, sorted_tok, sorted_route, sorted_weight,
        R=R, TOPK=topk, BLOCK=blk, num_warps=4,
    )


def _route_group(topk_ids: torch.Tensor, topk_weights: torch.Tensor, num_experts: int, block_m: int):
    M, topk = int(topk_ids.shape[0]), int(topk_ids.shape[1])
    R = M * topk
    max_tiles = min(R, num_experts) + R // block_m + 1
    dev = topk_ids.device
    counts = torch.empty((num_experts,), dtype=torch.int32, device=dev)
    offsets = torch.empty((num_experts,), dtype=torch.int32, device=dev)
    cursor = torch.empty((num_experts,), dtype=torch.int32, device=dev)
    tile_offsets = torch.empty((num_experts,), dtype=torch.int32, device=dev)
    num_tiles = torch.empty((1,), dtype=torch.int32, device=dev)
    tile_expert = torch.empty((max_tiles,), dtype=torch.int32, device=dev)
    tile_start = torch.empty((max_tiles,), dtype=torch.int32, device=dev)
    tile_len = torch.empty((max_tiles,), dtype=torch.int32, device=dev)
    sorted_tok = torch.empty((R,), dtype=torch.int32, device=dev)
    sorted_route = torch.empty((R,), dtype=torch.int32, device=dev)
    sorted_weight = torch.empty((R,), dtype=torch.float32, device=dev)
    _route_group_into(
        topk_ids, topk_weights, num_experts, block_m,
        counts, offsets, cursor, tile_offsets, num_tiles,
        tile_expert, tile_start, tile_len, sorted_tok, sorted_route, sorted_weight,
    )
    return tile_expert, tile_start, tile_len, num_tiles, sorted_tok, sorted_route, sorted_weight, max_tiles


# ==============================================================================
# Default MXFP8 (K/32 UE8M0) kernels (unchanged)
# ==============================================================================
@triton.jit
def _decode_direct_fc1_kernel(
    x_ptr, topk_ids_ptr, w13_ptr, s13_ptr, hid_ptr,
    stride_xm, stride_we, stride_wn, stride_se, stride_sn, stride_hm,
    H: tl.constexpr, I: tl.constexpr, TOPK: tl.constexpr,
    HAS_LIMIT: tl.constexpr, SWIGLU_LIMIT: tl.constexpr,
    BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
    NUM_STAGES: tl.constexpr, EVICT_FIRST: tl.constexpr,
):
    r = tl.program_id(0)
    nid = tl.program_id(1)
    tok = r // TOPK
    e = tl.load(topk_ids_ptr + r).to(tl.int64)
    n_offs = nid * BLOCK_N + tl.arange(0, BLOCK_N)
    k_sub = tl.arange(0, BLOCK_K)
    kb_sub = tl.arange(0, BLOCK_K // 32)
    x_base = x_ptr + tok.to(tl.int64) * stride_xm
    w_up = w13_ptr + e * stride_we + n_offs[:, None].to(tl.int64) * stride_wn
    w_gt = w_up + I * stride_wn
    s_up = s13_ptr + e * stride_se + n_offs[:, None].to(tl.int64) * stride_sn
    s_gt = s_up + I * stride_sn

    acc_up = tl.zeros((BLOCK_N,), dtype=tl.float32)
    acc_gt = tl.zeros((BLOCK_N,), dtype=tl.float32)
    for k0 in tl.range(0, H, BLOCK_K, num_stages=NUM_STAGES):
        xv = tl.load(x_base + k0 + k_sub).to(tl.float32)
        xv_g = tl.reshape(xv, (1, BLOCK_K // 32, 32))

        if EVICT_FIRST:
            wu = tl.load(w_up + k0 + k_sub[None, :], eviction_policy="evict_first").to(tl.float32)
            su = (tl.load(s_up + (k0 // 32) + kb_sub[None, :], eviction_policy="evict_first").to(tl.uint32) << 23).to(tl.float32, bitcast=True)
            wg = tl.load(w_gt + k0 + k_sub[None, :], eviction_policy="evict_first").to(tl.float32)
            sg = (tl.load(s_gt + (k0 // 32) + kb_sub[None, :], eviction_policy="evict_first").to(tl.uint32) << 23).to(tl.float32, bitcast=True)
        else:
            wu = tl.load(w_up + k0 + k_sub[None, :]).to(tl.float32)
            su = (tl.load(s_up + (k0 // 32) + kb_sub[None, :]).to(tl.uint32) << 23).to(tl.float32, bitcast=True)
            wg = tl.load(w_gt + k0 + k_sub[None, :]).to(tl.float32)
            sg = (tl.load(s_gt + (k0 // 32) + kb_sub[None, :]).to(tl.uint32) << 23).to(tl.float32, bitcast=True)

        acc_up += tl.sum(tl.sum(tl.reshape(wu, (BLOCK_N, BLOCK_K // 32, 32)) * xv_g, axis=2) * su, axis=1)
        acc_gt += tl.sum(tl.sum(tl.reshape(wg, (BLOCK_N, BLOCK_K // 32, 32)) * xv_g, axis=2) * sg, axis=1)

    gv = tl.minimum(acc_gt, SWIGLU_LIMIT) if HAS_LIMIT else acc_gt
    uv = tl.minimum(tl.maximum(acc_up, -SWIGLU_LIMIT), SWIGLU_LIMIT) if HAS_LIMIT else acc_up
    tl.store(hid_ptr + r.to(tl.int64) * stride_hm + n_offs, (gv * tl.sigmoid(gv) * uv).to(tl.bfloat16))


@triton.jit
def _decode_direct_fc2_kernel(
    hid_ptr, topk_ids_ptr, w2_ptr, s2_ptr, route_out_ptr,
    stride_hm, stride_we, stride_wn, stride_se, stride_sn, stride_rm,
    H: tl.constexpr, I: tl.constexpr,
    BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
    NUM_STAGES: tl.constexpr, EVICT_FIRST: tl.constexpr,
):
    r = tl.program_id(0)
    nid = tl.program_id(1)
    e = tl.load(topk_ids_ptr + r).to(tl.int64)
    n_offs = nid * BLOCK_N + tl.arange(0, BLOCK_N)
    k_sub = tl.arange(0, BLOCK_K)
    kb_sub = tl.arange(0, BLOCK_K // 32)
    h_base = hid_ptr + r.to(tl.int64) * stride_hm
    w_base = w2_ptr + e * stride_we + n_offs[:, None].to(tl.int64) * stride_wn
    s_base = s2_ptr + e * stride_se + n_offs[:, None].to(tl.int64) * stride_sn

    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    for k0 in tl.range(0, I, BLOCK_K, num_stages=NUM_STAGES):
        hv = tl.load(h_base + k0 + k_sub).to(tl.float32)
        hv_g = tl.reshape(hv, (1, BLOCK_K // 32, 32))
        if EVICT_FIRST:
            w = tl.load(w_base + k0 + k_sub[None, :], eviction_policy="evict_first").to(tl.float32)
            sc = (tl.load(s_base + (k0 // 32) + kb_sub[None, :], eviction_policy="evict_first").to(tl.uint32) << 23).to(tl.float32, bitcast=True)
        else:
            w = tl.load(w_base + k0 + k_sub[None, :]).to(tl.float32)
            sc = (tl.load(s_base + (k0 // 32) + kb_sub[None, :]).to(tl.uint32) << 23).to(tl.float32, bitcast=True)
        acc += tl.sum(tl.sum(tl.reshape(w, (BLOCK_N, BLOCK_K // 32, 32)) * hv_g, axis=2) * sc, axis=1)
    tl.store(route_out_ptr + r.to(tl.int64) * stride_rm + n_offs, acc.to(tl.bfloat16))


@triton.jit
def _decode_grouped_fc1_kernel(
    x_ptr, w13_ptr, s13_ptr, hid_ptr,
    tile_expert_ptr, tile_start_ptr, tile_len_ptr, num_tiles_ptr, sorted_tok_ptr,
    stride_xm, stride_we, stride_wn, stride_se, stride_sn, stride_hm,
    H: tl.constexpr, I: tl.constexpr,
    HAS_LIMIT: tl.constexpr, SWIGLU_LIMIT: tl.constexpr,
    BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr, MAX_M: tl.constexpr,
):
    tid = tl.program_id(0)
    nid = tl.program_id(1)
    if tid >= tl.load(num_tiles_ptr):
        return
    e = tl.load(tile_expert_ptr + tid).to(tl.int64)
    tstart = tl.load(tile_start_ptr + tid)
    tlen = tl.load(tile_len_ptr + tid)

    n_offs = nid * BLOCK_N + tl.arange(0, BLOCK_N)
    k_sub = tl.arange(0, BLOCK_K)
    kb_sub = tl.arange(0, BLOCK_K // 32)
    w_up = w13_ptr + e * stride_we + n_offs[:, None].to(tl.int64) * stride_wn
    w_gt = w_up + I * stride_wn
    s_up = s13_ptr + e * stride_se + n_offs[:, None].to(tl.int64) * stride_sn
    s_gt = s_up + I * stride_sn

    m_offs = tl.arange(0, MAX_M)
    m_mask = m_offs < tlen
    toks = tl.load(sorted_tok_ptr + tstart + m_offs, mask=m_mask, other=0).to(tl.int64)
    acc_up = tl.zeros((MAX_M, BLOCK_N), dtype=tl.float32)
    acc_gt = tl.zeros((MAX_M, BLOCK_N), dtype=tl.float32)
    for k0 in tl.range(0, H, BLOCK_K, num_stages=2):
        xm = tl.load(x_ptr + toks[:, None] * stride_xm + k0 + k_sub[None, :], mask=m_mask[:, None], other=0.0).to(tl.bfloat16)
        wu = tl.load(w_up + k0 + k_sub[None, :]).to(tl.float32)
        su = (tl.load(s_up + (k0 // 32) + kb_sub[None, :]).to(tl.uint32) << 23).to(tl.float32, bitcast=True)
        wu_b = tl.reshape(tl.reshape(wu, (BLOCK_N, BLOCK_K // 32, 32)) * su[:, :, None], (BLOCK_N, BLOCK_K)).to(tl.bfloat16)
        acc_up += tl.dot(xm, tl.trans(wu_b), out_dtype=tl.float32)
        wg = tl.load(w_gt + k0 + k_sub[None, :]).to(tl.float32)
        sg = (tl.load(s_gt + (k0 // 32) + kb_sub[None, :]).to(tl.uint32) << 23).to(tl.float32, bitcast=True)
        wg_b = tl.reshape(tl.reshape(wg, (BLOCK_N, BLOCK_K // 32, 32)) * sg[:, :, None], (BLOCK_N, BLOCK_K)).to(tl.bfloat16)
        acc_gt += tl.dot(xm, tl.trans(wg_b), out_dtype=tl.float32)
    gv = tl.minimum(acc_gt, SWIGLU_LIMIT) if HAS_LIMIT else acc_gt
    uv = tl.minimum(tl.maximum(acc_up, -SWIGLU_LIMIT), SWIGLU_LIMIT) if HAS_LIMIT else acc_up
    tl.store(hid_ptr + (tstart + m_offs[:, None]).to(tl.int64) * stride_hm + n_offs[None, :], (gv * tl.sigmoid(gv) * uv).to(tl.bfloat16), mask=m_mask[:, None])


@triton.jit
def _decode_grouped_fc2_kernel(
    hid_ptr, w2_ptr, s2_ptr, route_out_ptr,
    tile_expert_ptr, tile_start_ptr, tile_len_ptr, num_tiles_ptr, sorted_route_ptr,
    stride_hm, stride_we, stride_wn, stride_se, stride_sn, stride_rm,
    H: tl.constexpr, I: tl.constexpr,
    BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr, MAX_M: tl.constexpr,
):
    tid = tl.program_id(0)
    nid = tl.program_id(1)
    if tid >= tl.load(num_tiles_ptr):
        return
    e = tl.load(tile_expert_ptr + tid).to(tl.int64)
    tstart = tl.load(tile_start_ptr + tid)
    tlen = tl.load(tile_len_ptr + tid)

    n_offs = nid * BLOCK_N + tl.arange(0, BLOCK_N)
    k_sub = tl.arange(0, BLOCK_K)
    kb_sub = tl.arange(0, BLOCK_K // 32)
    w_base = w2_ptr + e * stride_we + n_offs[:, None].to(tl.int64) * stride_wn
    s_base = s2_ptr + e * stride_se + n_offs[:, None].to(tl.int64) * stride_sn

    m_offs = tl.arange(0, MAX_M)
    m_mask = m_offs < tlen
    routes = tl.load(sorted_route_ptr + tstart + m_offs, mask=m_mask, other=0).to(tl.int64)
    accm = tl.zeros((MAX_M, BLOCK_N), dtype=tl.float32)
    for k0 in tl.range(0, I, BLOCK_K, num_stages=2):
        hm = tl.load(hid_ptr + (tstart + m_offs[:, None]).to(tl.int64) * stride_hm + k0 + k_sub[None, :], mask=m_mask[:, None], other=0.0).to(tl.bfloat16)
        w = tl.load(w_base + k0 + k_sub[None, :]).to(tl.float32)
        sc = (tl.load(s_base + (k0 // 32) + kb_sub[None, :]).to(tl.uint32) << 23).to(tl.float32, bitcast=True)
        w_b = tl.reshape(tl.reshape(w, (BLOCK_N, BLOCK_K // 32, 32)) * sc[:, :, None], (BLOCK_N, BLOCK_K)).to(tl.bfloat16)
        accm += tl.dot(hm, tl.trans(w_b), out_dtype=tl.float32)
    tl.store(route_out_ptr + routes[:, None] * stride_rm + n_offs[None, :], accm.to(tl.bfloat16), mask=m_mask[:, None])


@triton.jit
def _topk_reduce_kernel(
    route_out_ptr, topk_weights_ptr, out_ptr,
    stride_rm, stride_wm, stride_om,
    H: tl.constexpr, TOPK: tl.constexpr, BLOCK_H: tl.constexpr,
):
    m = tl.program_id(0)
    hb = tl.program_id(1)
    h_offs = hb * BLOCK_H + tl.arange(0, BLOCK_H)
    acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
    base_r = m * TOPK
    for k in range(TOPK):
        rw = tl.load(topk_weights_ptr + m * stride_wm + k).to(tl.float32)
        v = tl.load(route_out_ptr + (base_r + k).to(tl.int64) * stride_rm + h_offs).to(tl.float32)
        acc += rw * v
    tl.store(out_ptr + m.to(tl.int64) * stride_om + h_offs, acc.to(tl.bfloat16))


@triton.jit
def _prefill_fc1_bf16_kernel(
    x_ptr, w13_ptr, s13_ptr, hid_ptr,
    tile_expert_ptr, tile_start_ptr, tile_len_ptr, num_tiles_ptr, sorted_tok_ptr,
    stride_xm, stride_we, stride_wn, stride_se, stride_sn, stride_hm,
    H: tl.constexpr, I: tl.constexpr,
    HAS_LIMIT: tl.constexpr, SWIGLU_LIMIT: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    tid = tl.program_id(0)
    nid = tl.program_id(1)
    if tid >= tl.load(num_tiles_ptr):
        return
    e = tl.load(tile_expert_ptr + tid).to(tl.int64)
    tstart = tl.load(tile_start_ptr + tid)
    tlen = tl.load(tile_len_ptr + tid)

    m_offs = tl.arange(0, BLOCK_M)
    m_mask = m_offs < tlen
    toks = tl.load(sorted_tok_ptr + tstart + m_offs, mask=m_mask, other=0).to(tl.int64)
    n_offs = nid * BLOCK_N + tl.arange(0, BLOCK_N)
    k_offs = tl.arange(0, BLOCK_K)
    kb_sub = tl.arange(0, BLOCK_K // 32)

    w_up = w13_ptr + e * stride_we + n_offs[:, None].to(tl.int64) * stride_wn
    w_gt = w_up + I * stride_wn
    s_up = s13_ptr + e * stride_se + n_offs[:, None].to(tl.int64) * stride_sn
    s_gt = s_up + I * stride_sn

    acc_up = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    acc_gt = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in tl.range(0, H, BLOCK_K, num_stages=2):
        xm = tl.load(x_ptr + toks[:, None] * stride_xm + k0 + k_offs[None, :], mask=m_mask[:, None], other=0.0).to(tl.bfloat16)
        wu = tl.load(w_up + k0 + k_offs[None, :]).to(tl.float32)
        su = (tl.load(s_up + (k0 // 32) + kb_sub[None, :]).to(tl.uint32) << 23).to(tl.float32, bitcast=True)
        wu_b = tl.reshape(tl.reshape(wu, (BLOCK_N, BLOCK_K // 32, 32)) * su[:, :, None], (BLOCK_N, BLOCK_K)).to(tl.bfloat16)
        acc_up += tl.dot(xm, tl.trans(wu_b), out_dtype=tl.float32)

        wg = tl.load(w_gt + k0 + k_offs[None, :]).to(tl.float32)
        sg = (tl.load(s_gt + (k0 // 32) + kb_sub[None, :]).to(tl.uint32) << 23).to(tl.float32, bitcast=True)
        wg_b = tl.reshape(tl.reshape(wg, (BLOCK_N, BLOCK_K // 32, 32)) * sg[:, :, None], (BLOCK_N, BLOCK_K)).to(tl.bfloat16)
        acc_gt += tl.dot(xm, tl.trans(wg_b), out_dtype=tl.float32)

    gv = tl.minimum(acc_gt, SWIGLU_LIMIT) if HAS_LIMIT else acc_gt
    uv = tl.minimum(tl.maximum(acc_up, -SWIGLU_LIMIT), SWIGLU_LIMIT) if HAS_LIMIT else acc_up
    tl.store(hid_ptr + (tstart + m_offs[:, None]).to(tl.int64) * stride_hm + n_offs[None, :], (gv * tl.sigmoid(gv) * uv).to(tl.bfloat16), mask=m_mask[:, None])


@triton.jit
def _prefill_fc2_bf16_kernel(
    hid_ptr, w2_ptr, s2_ptr, out_f32_ptr,
    tile_expert_ptr, tile_start_ptr, tile_len_ptr, num_tiles_ptr, sorted_tok_ptr, sorted_weight_ptr,
    stride_hm, stride_we, stride_wn, stride_se, stride_sn, stride_om,
    H: tl.constexpr, I: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    tid = tl.program_id(0)
    nid = tl.program_id(1)
    if tid >= tl.load(num_tiles_ptr):
        return
    e = tl.load(tile_expert_ptr + tid).to(tl.int64)
    tstart = tl.load(tile_start_ptr + tid)
    tlen = tl.load(tile_len_ptr + tid)

    m_offs = tl.arange(0, BLOCK_M)
    m_mask = m_offs < tlen
    toks = tl.load(sorted_tok_ptr + tstart + m_offs, mask=m_mask, other=0).to(tl.int64)
    rws = tl.load(sorted_weight_ptr + tstart + m_offs, mask=m_mask, other=0.0)
    n_offs = nid * BLOCK_N + tl.arange(0, BLOCK_N)
    k_offs = tl.arange(0, BLOCK_K)
    kb_sub = tl.arange(0, BLOCK_K // 32)

    w_base = w2_ptr + e * stride_we + n_offs[:, None].to(tl.int64) * stride_wn
    s_base = s2_ptr + e * stride_se + n_offs[:, None].to(tl.int64) * stride_sn
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in tl.range(0, I, BLOCK_K, num_stages=2):
        hm = tl.load(hid_ptr + (tstart + m_offs[:, None]).to(tl.int64) * stride_hm + k0 + k_offs[None, :], mask=m_mask[:, None], other=0.0).to(tl.bfloat16)
        w = tl.load(w_base + k0 + k_offs[None, :]).to(tl.float32)
        sc = (tl.load(s_base + (k0 // 32) + kb_sub[None, :]).to(tl.uint32) << 23).to(tl.float32, bitcast=True)
        w_b = tl.reshape(tl.reshape(w, (BLOCK_N, BLOCK_K // 32, 32)) * sc[:, :, None], (BLOCK_N, BLOCK_K)).to(tl.bfloat16)
        acc += tl.dot(hm, tl.trans(w_b), out_dtype=tl.float32)
    acc = acc * rws[:, None]
    tl.atomic_add(out_f32_ptr + toks[:, None] * stride_om + n_offs[None, :], acc, mask=m_mask[:, None])


# ==============================================================================
# K=128 FP8 + FP32-scale kernels (SM89_PREFILL_FP8_MOE=1)
# ==============================================================================
@triton.jit
def _decode_direct_fc1_k128_kernel(
    x_ptr, topk_ids_ptr, w13_ptr, s13_ptr, hid_ptr,
    stride_xm, stride_we, stride_wn, stride_se, stride_sn, stride_hm,
    H: tl.constexpr, I: tl.constexpr, TOPK: tl.constexpr,
    HAS_LIMIT: tl.constexpr, SWIGLU_LIMIT: tl.constexpr,
    BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
    NUM_STAGES: tl.constexpr, EVICT_FIRST: tl.constexpr,
):
    r = tl.program_id(0)
    nid = tl.program_id(1)
    tok = r // TOPK
    e = tl.load(topk_ids_ptr + r).to(tl.int64)
    n_offs = nid * BLOCK_N + tl.arange(0, BLOCK_N)
    k_sub = tl.arange(0, BLOCK_K)
    kb_sub = tl.arange(0, BLOCK_K // 128)
    x_base = x_ptr + tok.to(tl.int64) * stride_xm
    w_up = w13_ptr + e * stride_we + n_offs[:, None].to(tl.int64) * stride_wn
    w_gt = w_up + I * stride_wn
    s_up = s13_ptr + e * stride_se + n_offs[:, None].to(tl.int64) * stride_sn
    s_gt = s_up + I * stride_sn

    acc_up = tl.zeros((BLOCK_N,), dtype=tl.float32)
    acc_gt = tl.zeros((BLOCK_N,), dtype=tl.float32)
    for k0 in tl.range(0, H, BLOCK_K, num_stages=NUM_STAGES):
        xv = tl.load(x_base + k0 + k_sub).to(tl.float32)
        xv_g = tl.reshape(xv, (1, BLOCK_K // 128, 128))
        if EVICT_FIRST:
            wu = tl.load(w_up + k0 + k_sub[None, :], eviction_policy="evict_first").to(tl.float32)
            su = tl.load(s_up + (k0 // 128) + kb_sub[None, :], eviction_policy="evict_first")
            wg = tl.load(w_gt + k0 + k_sub[None, :], eviction_policy="evict_first").to(tl.float32)
            sg = tl.load(s_gt + (k0 // 128) + kb_sub[None, :], eviction_policy="evict_first")
        else:
            wu = tl.load(w_up + k0 + k_sub[None, :]).to(tl.float32)
            su = tl.load(s_up + (k0 // 128) + kb_sub[None, :])
            wg = tl.load(w_gt + k0 + k_sub[None, :]).to(tl.float32)
            sg = tl.load(s_gt + (k0 // 128) + kb_sub[None, :])
        acc_up += tl.sum(tl.sum(tl.reshape(wu, (BLOCK_N, BLOCK_K // 128, 128)) * xv_g, axis=2) * su, axis=1)
        acc_gt += tl.sum(tl.sum(tl.reshape(wg, (BLOCK_N, BLOCK_K // 128, 128)) * xv_g, axis=2) * sg, axis=1)

    gv = tl.minimum(acc_gt, SWIGLU_LIMIT) if HAS_LIMIT else acc_gt
    uv = tl.minimum(tl.maximum(acc_up, -SWIGLU_LIMIT), SWIGLU_LIMIT) if HAS_LIMIT else acc_up
    tl.store(hid_ptr + r.to(tl.int64) * stride_hm + n_offs, (gv * tl.sigmoid(gv) * uv).to(tl.bfloat16))


@triton.jit
def _decode_direct_fc2_k128_kernel(
    hid_ptr, topk_ids_ptr, w2_ptr, s2_ptr, route_out_ptr,
    stride_hm, stride_we, stride_wn, stride_se, stride_sn, stride_rm,
    H: tl.constexpr, I: tl.constexpr,
    BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
    NUM_STAGES: tl.constexpr, EVICT_FIRST: tl.constexpr,
):
    r = tl.program_id(0)
    nid = tl.program_id(1)
    e = tl.load(topk_ids_ptr + r).to(tl.int64)
    n_offs = nid * BLOCK_N + tl.arange(0, BLOCK_N)
    k_sub = tl.arange(0, BLOCK_K)
    kb_sub = tl.arange(0, BLOCK_K // 128)
    h_base = hid_ptr + r.to(tl.int64) * stride_hm
    w_base = w2_ptr + e * stride_we + n_offs[:, None].to(tl.int64) * stride_wn
    s_base = s2_ptr + e * stride_se + n_offs[:, None].to(tl.int64) * stride_sn

    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    for k0 in tl.range(0, I, BLOCK_K, num_stages=NUM_STAGES):
        hv = tl.load(h_base + k0 + k_sub).to(tl.float32)
        hv_g = tl.reshape(hv, (1, BLOCK_K // 128, 128))
        if EVICT_FIRST:
            w = tl.load(w_base + k0 + k_sub[None, :], eviction_policy="evict_first").to(tl.float32)
            sc = tl.load(s_base + (k0 // 128) + kb_sub[None, :], eviction_policy="evict_first")
        else:
            w = tl.load(w_base + k0 + k_sub[None, :]).to(tl.float32)
            sc = tl.load(s_base + (k0 // 128) + kb_sub[None, :])
        acc += tl.sum(tl.sum(tl.reshape(w, (BLOCK_N, BLOCK_K // 128, 128)) * hv_g, axis=2) * sc, axis=1)
    tl.store(route_out_ptr + r.to(tl.int64) * stride_rm + n_offs, acc.to(tl.bfloat16))


@triton.jit
def _decode_grouped_fc1_k128_kernel(
    x_ptr, w13_ptr, s13_ptr, hid_ptr,
    tile_expert_ptr, tile_start_ptr, tile_len_ptr, num_tiles_ptr, sorted_tok_ptr,
    stride_xm, stride_we, stride_wn, stride_se, stride_sn, stride_hm,
    H: tl.constexpr, I: tl.constexpr,
    HAS_LIMIT: tl.constexpr, SWIGLU_LIMIT: tl.constexpr,
    BLOCK_N: tl.constexpr, MAX_M: tl.constexpr,
):
    tid = tl.program_id(0)
    nid = tl.program_id(1)
    if tid >= tl.load(num_tiles_ptr):
        return
    e = tl.load(tile_expert_ptr + tid).to(tl.int64)
    tstart = tl.load(tile_start_ptr + tid)
    tlen = tl.load(tile_len_ptr + tid)
    n_offs = nid * BLOCK_N + tl.arange(0, BLOCK_N)
    k_sub = tl.arange(0, 128)
    w_up = w13_ptr + e * stride_we + n_offs[:, None].to(tl.int64) * stride_wn
    w_gt = w_up + I * stride_wn
    s_up = s13_ptr + e * stride_se + n_offs.to(tl.int64) * stride_sn
    s_gt = s_up + I * stride_sn

    m_offs = tl.arange(0, MAX_M)
    m_mask = m_offs < tlen
    toks = tl.load(sorted_tok_ptr + tstart + m_offs, mask=m_mask, other=0).to(tl.int64)
    acc_up = tl.zeros((MAX_M, BLOCK_N), dtype=tl.float32)
    acc_gt = tl.zeros((MAX_M, BLOCK_N), dtype=tl.float32)
    for k0 in tl.range(0, H, 128, num_stages=2):
        kb = k0 // 128
        xm = tl.load(x_ptr + toks[:, None] * stride_xm + k0 + k_sub[None, :], mask=m_mask[:, None], other=0.0).to(tl.bfloat16)
        wu = tl.load(w_up + k0 + k_sub[None, :]).to(tl.bfloat16)
        su = tl.load(s_up + kb)
        acc_up += tl.dot(xm, tl.trans(wu), out_dtype=tl.float32) * su[None, :]
        wg = tl.load(w_gt + k0 + k_sub[None, :]).to(tl.bfloat16)
        sg = tl.load(s_gt + kb)
        acc_gt += tl.dot(xm, tl.trans(wg), out_dtype=tl.float32) * sg[None, :]
    gv = tl.minimum(acc_gt, SWIGLU_LIMIT) if HAS_LIMIT else acc_gt
    uv = tl.minimum(tl.maximum(acc_up, -SWIGLU_LIMIT), SWIGLU_LIMIT) if HAS_LIMIT else acc_up
    tl.store(hid_ptr + (tstart + m_offs[:, None]).to(tl.int64) * stride_hm + n_offs[None, :], (gv * tl.sigmoid(gv) * uv).to(tl.bfloat16), mask=m_mask[:, None])


@triton.jit
def _decode_grouped_fc2_k128_kernel(
    hid_ptr, w2_ptr, s2_ptr, route_out_ptr,
    tile_expert_ptr, tile_start_ptr, tile_len_ptr, num_tiles_ptr, sorted_route_ptr,
    stride_hm, stride_we, stride_wn, stride_se, stride_sn, stride_rm,
    H: tl.constexpr, I: tl.constexpr,
    BLOCK_N: tl.constexpr, MAX_M: tl.constexpr,
):
    tid = tl.program_id(0)
    nid = tl.program_id(1)
    if tid >= tl.load(num_tiles_ptr):
        return
    e = tl.load(tile_expert_ptr + tid).to(tl.int64)
    tstart = tl.load(tile_start_ptr + tid)
    tlen = tl.load(tile_len_ptr + tid)
    n_offs = nid * BLOCK_N + tl.arange(0, BLOCK_N)
    k_sub = tl.arange(0, 128)
    w_base = w2_ptr + e * stride_we + n_offs[:, None].to(tl.int64) * stride_wn
    s_base = s2_ptr + e * stride_se + n_offs.to(tl.int64) * stride_sn

    m_offs = tl.arange(0, MAX_M)
    m_mask = m_offs < tlen
    routes = tl.load(sorted_route_ptr + tstart + m_offs, mask=m_mask, other=0).to(tl.int64)
    accm = tl.zeros((MAX_M, BLOCK_N), dtype=tl.float32)
    for k0 in tl.range(0, I, 128, num_stages=2):
        kb = k0 // 128
        hm = tl.load(hid_ptr + (tstart + m_offs[:, None]).to(tl.int64) * stride_hm + k0 + k_sub[None, :], mask=m_mask[:, None], other=0.0).to(tl.bfloat16)
        w = tl.load(w_base + k0 + k_sub[None, :]).to(tl.bfloat16)
        sc = tl.load(s_base + kb)
        accm += tl.dot(hm, tl.trans(w), out_dtype=tl.float32) * sc[None, :]
    tl.store(route_out_ptr + routes[:, None] * stride_rm + n_offs[None, :], accm.to(tl.bfloat16), mask=m_mask[:, None])


@triton.jit
def _quant_act_k128_1pass_kernel(
    x_ptr, q_ptr, s_ptr,
    stride_xm, stride_qm, stride_sm,
    K: tl.constexpr, BLOCK_K: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    rk = tl.arange(0, BLOCK_K)
    mask = rk < K
    x = tl.load(x_ptr + row * stride_xm + rk, mask=mask, other=0.0).to(tl.float32)
    x_g = tl.reshape(x, (BLOCK_K // 128, 128))
    amax = tl.max(tl.abs(x_g), axis=1)
    scale = tl.maximum(amax / 448.0, 1e-12)
    q = tl.reshape((x_g / scale[:, None]).to(tl.float8e4nv), (BLOCK_K,))
    tl.store(q_ptr + row * stride_qm + rk, q, mask=mask)
    rg = tl.arange(0, BLOCK_K // 128)
    tl.store(s_ptr + row * stride_sm + rg, scale, mask=rg < (K // 128))


@triton.jit
def _quant_act_k128_tiled_kernel(
    x_ptr, q_ptr, s_ptr,
    M, stride_xm, stride_qm, stride_sm,
    BLOCK_M: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_k = tl.program_id(1)
    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rk = pid_k * 128 + tl.arange(0, 128)
    m_mask = rm < M
    x = tl.load(x_ptr + rm[:, None].to(tl.int64) * stride_xm + rk[None, :], mask=m_mask[:, None], other=0.0).to(tl.float32)
    amax = tl.max(tl.abs(x), axis=1)
    scale = tl.maximum(amax / 448.0, 1e-12)
    q = (x / scale[:, None]).to(tl.float8e4nv)
    tl.store(q_ptr + rm[:, None].to(tl.int64) * stride_qm + rk[None, :], q, mask=m_mask[:, None])
    tl.store(s_ptr + rm.to(tl.int64) * stride_sm + pid_k, scale, mask=m_mask)


@triton.jit
def _prefill_fc1_w8a8_k128_kernel(
    xq_ptr, xs_ptr, w13_ptr, s13_ptr, hid_q_ptr, hid_s_ptr,
    tile_expert_ptr, tile_start_ptr, tile_len_ptr, num_tiles_ptr, sorted_tok_ptr,
    stride_xm, stride_xsm, stride_we, stride_wn, stride_se, stride_sn, stride_hm, stride_hsm,
    H: tl.constexpr, I: tl.constexpr,
    HAS_LIMIT: tl.constexpr, SWIGLU_LIMIT: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, NUM_STAGES: tl.constexpr,
):
    nid = tl.program_id(0)
    tid = tl.program_id(1)
    if tid >= tl.load(num_tiles_ptr):
        return
    e = tl.load(tile_expert_ptr + tid).to(tl.int64)
    tstart = tl.load(tile_start_ptr + tid)
    tlen = tl.load(tile_len_ptr + tid)

    m_offs = tl.arange(0, BLOCK_M)
    m_mask = m_offs < tlen
    toks = tl.load(sorted_tok_ptr + tstart + m_offs, mask=m_mask, other=0).to(tl.int64)
    n_offs = nid * BLOCK_N + tl.arange(0, BLOCK_N)
    k_offs = tl.arange(0, 128)

    w_up = w13_ptr + e * stride_we + n_offs[:, None].to(tl.int64) * stride_wn
    w_gt = w_up + I * stride_wn
    s_up = s13_ptr + e * stride_se + n_offs.to(tl.int64) * stride_sn
    s_gt = s_up + I * stride_sn

    acc_up = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    acc_gt = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in tl.range(0, H, 128, num_stages=NUM_STAGES):
        kb = k0 // 128
        xm = tl.load(xq_ptr + toks[:, None] * stride_xm + k0 + k_offs[None, :], mask=m_mask[:, None], other=0.0)
        xs = tl.load(xs_ptr + toks * stride_xsm + kb, mask=m_mask, other=0.0)
        wu = tl.load(w_up + k0 + k_offs[None, :])
        su = tl.load(s_up + kb)
        acc_up += tl.dot(xm, tl.trans(wu), out_dtype=tl.float32) * (xs[:, None] * su[None, :])
        wg = tl.load(w_gt + k0 + k_offs[None, :])
        sg = tl.load(s_gt + kb)
        acc_gt += tl.dot(xm, tl.trans(wg), out_dtype=tl.float32) * (xs[:, None] * sg[None, :])

    gv = tl.minimum(acc_gt, SWIGLU_LIMIT) if HAS_LIMIT else acc_gt
    uv = tl.minimum(tl.maximum(acc_up, -SWIGLU_LIMIT), SWIGLU_LIMIT) if HAS_LIMIT else acc_up
    val = gv * tl.sigmoid(gv) * uv
    amax = tl.max(tl.abs(val), axis=1)
    sc = tl.maximum(amax / 448.0, 1e-12)
    q_val = (val / sc[:, None]).to(tl.float8e4nv)
    tl.store(hid_q_ptr + (tstart + m_offs[:, None]).to(tl.int64) * stride_hm + n_offs[None, :], q_val, mask=m_mask[:, None])
    tl.store(hid_s_ptr + (tstart + m_offs).to(tl.int64) * stride_hsm + nid, sc, mask=m_mask)


@triton.jit
def _prefill_fc2_w8a8_k128_noatomic_kernel(
    hid_q_ptr, hid_s_ptr, w2_ptr, s2_ptr, y_route_ptr,
    tile_expert_ptr, tile_start_ptr, tile_len_ptr, num_tiles_ptr, sorted_route_ptr, sorted_weight_ptr,
    stride_hm, stride_hsm, stride_we, stride_wn, stride_se, stride_sn, stride_ym,
    H: tl.constexpr, I: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, NUM_STAGES: tl.constexpr,
):
    nid = tl.program_id(0)
    tid = tl.program_id(1)
    if tid >= tl.load(num_tiles_ptr):
        return
    e = tl.load(tile_expert_ptr + tid).to(tl.int64)
    tstart = tl.load(tile_start_ptr + tid)
    tlen = tl.load(tile_len_ptr + tid)

    m_offs = tl.arange(0, BLOCK_M)
    m_mask = m_offs < tlen
    r_idx = tl.load(sorted_route_ptr + tstart + m_offs, mask=m_mask, other=0).to(tl.int64)
    rws = tl.load(sorted_weight_ptr + tstart + m_offs, mask=m_mask, other=0.0)
    n_offs = nid * BLOCK_N + tl.arange(0, BLOCK_N)
    k_offs = tl.arange(0, 128)

    w_base = w2_ptr + e * stride_we + n_offs[:, None].to(tl.int64) * stride_wn
    s_base = s2_ptr + e * stride_se + n_offs.to(tl.int64) * stride_sn

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in tl.range(0, I, 128, num_stages=NUM_STAGES):
        kb = k0 // 128
        hm = tl.load(hid_q_ptr + (tstart + m_offs[:, None]).to(tl.int64) * stride_hm + k0 + k_offs[None, :], mask=m_mask[:, None], other=0.0)
        hs = tl.load(hid_s_ptr + (tstart + m_offs).to(tl.int64) * stride_hsm + kb, mask=m_mask, other=0.0)
        w = tl.load(w_base + k0 + k_offs[None, :])
        sc = tl.load(s_base + kb)
        acc += tl.dot(hm, tl.trans(w), out_dtype=tl.float32) * (hs[:, None] * sc[None, :])

    acc = acc * rws[:, None]
    tl.store(y_route_ptr + r_idx[:, None] * stride_ym + n_offs[None, :], acc.to(tl.bfloat16), mask=m_mask[:, None])


@triton.jit
def _topk_reduce_bf16_noatomic_kernel(
    y_route_ptr, out_ptr,
    stride_ym, stride_om,
    H: tl.constexpr, TOPK: tl.constexpr, BLOCK_H: tl.constexpr,
):
    tok = tl.program_id(0).to(tl.int64)
    bh = tl.program_id(1)
    h_offs = bh * BLOCK_H + tl.arange(0, BLOCK_H)
    acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
    base = tok * TOPK * stride_ym + h_offs
    for k in tl.static_range(TOPK):
        acc += tl.load(y_route_ptr + base + k * stride_ym).to(tl.float32)
    tl.store(out_ptr + tok * stride_om + h_offs, acc.to(tl.bfloat16))


# ==============================================================================
# Custom op entry points
# ==============================================================================
@torch.library.custom_op("flare::mxfp8_moe_sm89", mutates_args=())
def _mxfp8_moe_sm89_op(
    source: torch.Tensor,
    ids: torch.Tensor,
    route_weights: torch.Tensor,
    w13_u8: torch.Tensor,
    s13_u8: torch.Tensor,
    w2_u8: torch.Tensor,
    s2_u8: torch.Tensor,
    swiglu_limit: float,
) -> torch.Tensor:
    M, H = int(source.shape[0]), int(source.shape[1])
    E = int(w13_u8.shape[0])
    I = int(w2_u8.shape[2])
    topk = int(ids.shape[1])
    if M == 0:
        return torch.empty((0, H), dtype=source.dtype, device=source.device)

    w13 = w13_u8.view(torch.float8_e4m3fn)
    w2 = w2_u8.view(torch.float8_e4m3fn)
    s13 = s13_u8.view(torch.uint8)
    s2 = s2_u8.view(torch.uint8)
    ids_c = ids.contiguous()
    wts_c = route_weights.contiguous()
    src_c = source.contiguous()
    has_limit = swiglu_limit > 0.0
    lim_val = float(swiglu_limit) if has_limit else 0.0
    R = M * topk

    if M <= 32:
        bn1 = 8 if (I % 8 == 0) else 4
        bk1 = 256 if (H % 256 == 0) else 128
        bn2 = (16 if M <= 2 else 32) if (H % 32 == 0) else (16 if (H % 16 == 0) else 8)
        bk2 = 128 if (I % 128 == 0) else 64
        ns1 = 3 if M >= 12 else 2
        evict_first = (M == 1)
        hid = torch.empty((R, I), dtype=torch.bfloat16, device=source.device)
        rout = torch.empty((R, H), dtype=torch.bfloat16, device=source.device)
        out = torch.empty((M, H), dtype=source.dtype, device=source.device)
        _decode_direct_fc1_kernel[(R, I // bn1)](
            src_c, ids_c, w13, s13, hid,
            src_c.stride(0), w13.stride(0), w13.stride(1), s13.stride(0), s13.stride(1), hid.stride(0),
            H=H, I=I, TOPK=topk, HAS_LIMIT=has_limit, SWIGLU_LIMIT=lim_val,
            BLOCK_N=bn1, BLOCK_K=bk1, NUM_STAGES=ns1, EVICT_FIRST=evict_first, num_warps=4,
        )
        _decode_direct_fc2_kernel[(R, H // bn2)](
            hid, ids_c, w2, s2, rout,
            hid.stride(0), w2.stride(0), w2.stride(1), s2.stride(0), s2.stride(1), rout.stride(0),
            H=H, I=I, BLOCK_N=bn2, BLOCK_K=bk2, NUM_STAGES=2, EVICT_FIRST=evict_first, num_warps=2,
        )
        bh = 128 if (H % 128 == 0) else 64
        _topk_reduce_kernel[(M, H // bh)](
            rout, wts_c, out,
            rout.stride(0), wts_c.stride(0), out.stride(0),
            H=H, TOPK=topk, BLOCK_H=bh, num_warps=4,
        )
        return out

    if M <= 64:
        block_m = 16
        bn1 = 64 if (I % 64 == 0) else (32 if (I % 32 == 0) else 16)
        bk1 = 128 if (H % 128 == 0) else 64
        nw1 = 8 if bn1 == 64 else 4
        bn2 = 128 if (H % 128 == 0) else (64 if (H % 64 == 0) else 32)
        bk2 = 128 if (I % 128 == 0) else 64
        nw2 = 8 if bn2 == 128 else 4
        te, ts, tl_, nt, stok, sroute, _, max_tiles = _route_group(ids_c, wts_c, E, block_m)
        hid = torch.empty((R, I), dtype=torch.bfloat16, device=source.device)
        rout = torch.empty((R, H), dtype=torch.bfloat16, device=source.device)
        out = torch.empty((M, H), dtype=source.dtype, device=source.device)
        _decode_grouped_fc1_kernel[(max_tiles, I // bn1)](
            src_c, w13, s13, hid, te, ts, tl_, nt, stok,
            src_c.stride(0), w13.stride(0), w13.stride(1), s13.stride(0), s13.stride(1), hid.stride(0),
            H=H, I=I, HAS_LIMIT=has_limit, SWIGLU_LIMIT=lim_val,
            BLOCK_N=bn1, BLOCK_K=bk1, MAX_M=block_m, num_warps=nw1,
        )
        _decode_grouped_fc2_kernel[(max_tiles, H // bn2)](
            hid, w2, s2, rout, te, ts, tl_, nt, sroute,
            hid.stride(0), w2.stride(0), w2.stride(1), s2.stride(0), s2.stride(1), rout.stride(0),
            H=H, I=I, BLOCK_N=bn2, BLOCK_K=bk2, MAX_M=block_m, num_warps=nw2,
        )
        bh = 128 if (H % 128 == 0) else 64
        _topk_reduce_kernel[(M, H // bh)](
            rout, wts_c, out,
            rout.stride(0), wts_c.stride(0), out.stride(0),
            H=H, TOPK=topk, BLOCK_H=bh, num_warps=4,
        )
        return out

    bm = 32 if M <= 4096 else 64
    bn1 = 64 if (I % 64 == 0) else 32
    bn2 = (128 if (M > 4096 and H % 128 == 0) else 64) if (H % 64 == 0) else 32
    bk = 64
    te, ts, tl_, nt, stok, _, sweight, max_tiles = _route_group(ids_c, wts_c, E, bm)
    hid = torch.empty((R, I), dtype=torch.bfloat16, device=source.device)
    out_f32 = torch.zeros((M, H), dtype=torch.float32, device=source.device)
    _prefill_fc1_bf16_kernel[(max_tiles, I // bn1)](
        src_c, w13, s13, hid, te, ts, tl_, nt, stok,
        src_c.stride(0), w13.stride(0), w13.stride(1), s13.stride(0), s13.stride(1), hid.stride(0),
        H=H, I=I, HAS_LIMIT=has_limit, SWIGLU_LIMIT=lim_val,
        BLOCK_M=bm, BLOCK_N=bn1, BLOCK_K=bk, num_warps=4,
    )
    _prefill_fc2_bf16_kernel[(max_tiles, H // bn2)](
        hid, w2, s2, out_f32, te, ts, tl_, nt, stok, sweight,
        hid.stride(0), w2.stride(0), w2.stride(1), s2.stride(0), s2.stride(1), out_f32.stride(0),
        H=H, I=I, BLOCK_M=bm, BLOCK_N=bn2, BLOCK_K=bk, num_warps=4,
    )
    return out_f32.to(source.dtype)


@_mxfp8_moe_sm89_op.register_fake
def _fake_mxfp8_moe_sm89_op(source, ids, route_weights, w13_u8, s13_u8, w2_u8, s2_u8, swiglu_limit):
    return torch.empty((source.shape[0], w2_u8.shape[1]), dtype=source.dtype, device=source.device)


# --- K=128 Direct Decode custom op (M <= 32, zero-leak traced buffers, clean speculative1x3 graph) ---
@torch.library.custom_op(
    "flare::mxfp8_moe_sm89_k128_decode_direct",
    mutates_args=("hid", "rout", "out"),
)
def _mxfp8_moe_sm89_k128_decode_direct_op(
    source: torch.Tensor,
    ids: torch.Tensor,
    route_weights: torch.Tensor,
    w13_u8: torch.Tensor,
    s13_u8: torch.Tensor,
    w2_u8: torch.Tensor,
    s2_u8: torch.Tensor,
    swiglu_limit: float,
    hid: torch.Tensor,
    rout: torch.Tensor,
    out: torch.Tensor,
) -> None:
    M, H = int(source.shape[0]), int(source.shape[1])
    if M == 0:
        return
    I = int(w2_u8.shape[2])
    topk = int(ids.shape[1])
    R = M * topk
    w13 = w13_u8.view(torch.float8_e4m3fn)
    w2 = w2_u8.view(torch.float8_e4m3fn)
    s13 = s13_u8.view(torch.uint8).view(torch.float32)
    s2 = s2_u8.view(torch.uint8).view(torch.float32)
    ids_c = ids.contiguous()
    wts_c = route_weights.contiguous()
    src_c = source.contiguous()
    has_limit = swiglu_limit > 0.0
    lim_val = float(swiglu_limit) if has_limit else 0.0

    bn1 = 8 if (I % 8 == 0) else 4
    bk1 = 256 if (H % 256 == 0) else 128
    bn2 = (16 if M <= 2 else 32) if (H % 32 == 0) else (16 if (H % 16 == 0) else 8)
    bk2 = 128
    ns1 = 3 if M >= 12 else 2
    evict_first = (M == 1)
    _decode_direct_fc1_k128_kernel[(R, I // bn1)](
        src_c, ids_c, w13, s13, hid,
        src_c.stride(0), w13.stride(0), w13.stride(1), s13.stride(0), s13.stride(1), hid.stride(0),
        H=H, I=I, TOPK=topk, HAS_LIMIT=has_limit, SWIGLU_LIMIT=lim_val,
        BLOCK_N=bn1, BLOCK_K=bk1, NUM_STAGES=ns1, EVICT_FIRST=evict_first, num_warps=4,
    )
    _decode_direct_fc2_k128_kernel[(R, H // bn2)](
        hid, ids_c, w2, s2, rout,
        hid.stride(0), w2.stride(0), w2.stride(1), s2.stride(0), s2.stride(1), rout.stride(0),
        H=H, I=I, BLOCK_N=bn2, BLOCK_K=bk2, NUM_STAGES=2, EVICT_FIRST=evict_first, num_warps=2,
    )
    bh = 128 if (H % 128 == 0) else 64
    _topk_reduce_kernel[(M, H // bh)](
        rout, wts_c, out,
        rout.stride(0), wts_c.stride(0), out.stride(0),
        H=H, TOPK=topk, BLOCK_H=bh, num_warps=4,
    )


@_mxfp8_moe_sm89_k128_decode_direct_op.register_fake
def _fake_mxfp8_moe_sm89_k128_decode_direct_op(
    source, ids, route_weights, w13_u8, s13_u8, w2_u8, s2_u8, swiglu_limit, hid, rout, out,
):
    return None


# --- K=128 Grouped Decode custom op (33 <= M <= 64, zero-leak traced buffers) ---
@torch.library.custom_op(
    "flare::mxfp8_moe_sm89_k128_decode_grouped",
    mutates_args=(
        "hid", "rout", "out",
        "counts", "offsets", "cursor", "tile_offsets", "num_tiles",
        "tile_expert", "tile_start", "tile_len", "sorted_tok", "sorted_route", "sorted_weight",
    ),
)
def _mxfp8_moe_sm89_k128_decode_grouped_op(
    source: torch.Tensor,
    ids: torch.Tensor,
    route_weights: torch.Tensor,
    w13_u8: torch.Tensor,
    s13_u8: torch.Tensor,
    w2_u8: torch.Tensor,
    s2_u8: torch.Tensor,
    swiglu_limit: float,
    hid: torch.Tensor,
    rout: torch.Tensor,
    out: torch.Tensor,
    counts: torch.Tensor,
    offsets: torch.Tensor,
    cursor: torch.Tensor,
    tile_offsets: torch.Tensor,
    num_tiles: torch.Tensor,
    tile_expert: torch.Tensor,
    tile_start: torch.Tensor,
    tile_len: torch.Tensor,
    sorted_tok: torch.Tensor,
    sorted_route: torch.Tensor,
    sorted_weight: torch.Tensor,
) -> None:
    M, H = int(source.shape[0]), int(source.shape[1])
    if M == 0:
        return
    E = int(w13_u8.shape[0])
    I = int(w2_u8.shape[2])
    topk = int(ids.shape[1])
    w13 = w13_u8.view(torch.float8_e4m3fn)
    w2 = w2_u8.view(torch.float8_e4m3fn)
    s13 = s13_u8.view(torch.uint8).view(torch.float32)
    s2 = s2_u8.view(torch.uint8).view(torch.float32)
    ids_c = ids.contiguous()
    wts_c = route_weights.contiguous()
    src_c = source.contiguous()
    has_limit = swiglu_limit > 0.0
    lim_val = float(swiglu_limit) if has_limit else 0.0

    block_m = 16
    max_tiles = int(tile_expert.shape[0])
    bn1 = 64 if (I % 64 == 0) else 32
    nw1 = 8 if bn1 == 64 else 4
    bn2 = 128 if (H % 128 == 0) else 64
    nw2 = 8 if bn2 == 128 else 4
    _route_group_into(
        ids_c, wts_c, E, block_m,
        counts, offsets, cursor, tile_offsets, num_tiles,
        tile_expert, tile_start, tile_len, sorted_tok, sorted_route, sorted_weight,
    )
    _decode_grouped_fc1_k128_kernel[(max_tiles, I // bn1)](
        src_c, w13, s13, hid, tile_expert, tile_start, tile_len, num_tiles, sorted_tok,
        src_c.stride(0), w13.stride(0), w13.stride(1), s13.stride(0), s13.stride(1), hid.stride(0),
        H=H, I=I, HAS_LIMIT=has_limit, SWIGLU_LIMIT=lim_val,
        BLOCK_N=bn1, MAX_M=block_m, num_warps=nw1,
    )
    _decode_grouped_fc2_k128_kernel[(max_tiles, H // bn2)](
        hid, w2, s2, rout, tile_expert, tile_start, tile_len, num_tiles, sorted_route,
        hid.stride(0), w2.stride(0), w2.stride(1), s2.stride(0), s2.stride(1), rout.stride(0),
        H=H, I=I, BLOCK_N=bn2, MAX_M=block_m, num_warps=nw2,
    )
    bh = 128 if (H % 128 == 0) else 64
    _topk_reduce_kernel[(M, H // bh)](
        rout, wts_c, out,
        rout.stride(0), wts_c.stride(0), out.stride(0),
        H=H, TOPK=topk, BLOCK_H=bh, num_warps=4,
    )


@_mxfp8_moe_sm89_k128_decode_grouped_op.register_fake
def _fake_mxfp8_moe_sm89_k128_decode_grouped_op(
    source, ids, route_weights, w13_u8, s13_u8, w2_u8, s2_u8, swiglu_limit,
    hid, rout, out, counts, offsets, cursor, tile_offsets, num_tiles,
    tile_expert, tile_start, tile_len, sorted_tok, sorted_route, sorted_weight,
):
    return None


# --- K=128 Prefill W8A8 NoAtomic custom op (M > 64, zero-leak traced buffers) ---
@torch.library.custom_op(
    "flare::mxfp8_moe_sm89_k128_prefill",
    mutates_args=(
        "xq", "xs", "hq", "hs", "y_route", "out",
        "counts", "offsets", "cursor", "tile_offsets", "num_tiles",
        "tile_expert", "tile_start", "tile_len", "sorted_tok", "sorted_route", "sorted_weight",
    ),
)
def _mxfp8_moe_sm89_k128_prefill_op(
    source: torch.Tensor,
    ids: torch.Tensor,
    route_weights: torch.Tensor,
    w13_u8: torch.Tensor,
    s13_u8: torch.Tensor,
    w2_u8: torch.Tensor,
    s2_u8: torch.Tensor,
    swiglu_limit: float,
    block_m: int,
    xq: torch.Tensor,
    xs: torch.Tensor,
    hq: torch.Tensor,
    hs: torch.Tensor,
    y_route: torch.Tensor,
    out: torch.Tensor,
    counts: torch.Tensor,
    offsets: torch.Tensor,
    cursor: torch.Tensor,
    tile_offsets: torch.Tensor,
    num_tiles: torch.Tensor,
    tile_expert: torch.Tensor,
    tile_start: torch.Tensor,
    tile_len: torch.Tensor,
    sorted_tok: torch.Tensor,
    sorted_route: torch.Tensor,
    sorted_weight: torch.Tensor,
) -> None:
    M, H = int(source.shape[0]), int(source.shape[1])
    if M == 0:
        return
    E = int(w13_u8.shape[0])
    I = int(w2_u8.shape[2])
    topk = int(ids.shape[1])
    max_tiles = int(tile_expert.shape[0])

    w13 = w13_u8.view(torch.float8_e4m3fn)
    w2 = w2_u8.view(torch.float8_e4m3fn)
    s13 = s13_u8.view(torch.uint8).view(torch.float32)
    s2 = s2_u8.view(torch.uint8).view(torch.float32)
    ids_c = ids.contiguous()
    wts_c = route_weights.contiguous()
    src_c = source.contiguous()
    has_limit = swiglu_limit > 0.0
    lim_val = float(swiglu_limit) if has_limit else 0.0

    _route_group_into(
        ids_c, wts_c, E, block_m,
        counts, offsets, cursor, tile_offsets, num_tiles,
        tile_expert, tile_start, tile_len, sorted_tok, sorted_route, sorted_weight,
    )

    if H <= 4096:
        bk_q = triton.next_power_of_2(H)
        _quant_act_k128_1pass_kernel[(M,)](
            src_c, xq, xs, src_c.stride(0), xq.stride(0), xs.stride(0),
            K=H, BLOCK_K=bk_q, num_warps=4,
        )
    else:
        _quant_act_k128_tiled_kernel[(triton.cdiv(M, 32), H // 128)](
            src_c, xq, xs, M, src_c.stride(0), xq.stride(0), xs.stride(0),
            BLOCK_M=32, num_warps=4,
        )

    nw1 = 8 if block_m >= 64 else 4
    nw2 = 4
    _prefill_fc1_w8a8_k128_kernel[(I // 128, max_tiles)](
        xq, xs, w13, s13, hq, hs,
        tile_expert, tile_start, tile_len, num_tiles, sorted_tok,
        xq.stride(0), xs.stride(0), w13.stride(0), w13.stride(1), s13.stride(0), s13.stride(1),
        hq.stride(0), hs.stride(0),
        H=H, I=I, HAS_LIMIT=has_limit, SWIGLU_LIMIT=lim_val,
        BLOCK_M=block_m, BLOCK_N=128, NUM_STAGES=3, num_warps=nw1,
    )
    _prefill_fc2_w8a8_k128_noatomic_kernel[(H // 128, max_tiles)](
        hq, hs, w2, s2, y_route,
        tile_expert, tile_start, tile_len, num_tiles, sorted_route, sorted_weight,
        hq.stride(0), hs.stride(0), w2.stride(0), w2.stride(1), s2.stride(0), s2.stride(1),
        y_route.stride(0),
        H=H, I=I, BLOCK_M=block_m, BLOCK_N=128, NUM_STAGES=2, num_warps=nw2,
    )
    bh = 256 if (H % 256 == 0) else 128
    _topk_reduce_bf16_noatomic_kernel[(M, H // bh)](
        y_route, out, y_route.stride(0), out.stride(0),
        H=H, TOPK=topk, BLOCK_H=bh, num_warps=4,
    )


@_mxfp8_moe_sm89_k128_prefill_op.register_fake
def _fake_mxfp8_moe_sm89_k128_prefill_op(
    source, ids, route_weights, w13_u8, s13_u8, w2_u8, s2_u8, swiglu_limit, block_m,
    xq, xs, hq, hs, y_route, out, counts, offsets, cursor, tile_offsets, num_tiles,
    tile_expert, tile_start, tile_len, sorted_tok, sorted_route, sorted_weight,
):
    return None


class Sm89FP8RoutedExperts:
    """Drop-in SM89 MXFP8 / K=128 W8A8 replacement for PreparedRoutedExperts."""

    def __init__(self, source, experts, ids, weights, output, **kwargs):
        self.experts = experts
        self.output = output
        self.plan = None
        self._functional = False
        impl = experts._impl
        for field in ("w1_fp4", "w2_fp4", "w1_blockscale", "w2_blockscale"):
            tensor = getattr(impl, field, None)
            if isinstance(tensor, torch.Tensor):
                record_numeric_tensor(tensor)
        act = getattr(getattr(experts, "plan", None), "activation", None)
        lim = getattr(act, "swiglu_limit", None)
        self._swiglu_limit = float(lim) if lim is not None else -1.0
        w2 = getattr(impl, "w2_fp4", None)
        if isinstance(w2, torch.Tensor) and w2.ndim == 3:
            H, I = int(w2.shape[1]), int(w2.shape[2])
            self._k128 = bool(sm89_prefill_fp8_moe_enabled() and (H % 128 == 0) and (I % 128 == 0))
        else:
            self._k128 = False

    def functional(self, *, session):
        self._functional = True
        return self

    def __call__(self, source=None, ids=None, weights=None, **kwargs):
        impl = self.experts._impl
        if not self._k128:
            result = torch.ops.flare.mxfp8_moe_sm89(
                source,
                ids,
                weights,
                impl.w1_fp4,
                impl.w1_blockscale,
                impl.w2_fp4,
                impl.w2_blockscale,
                self._swiglu_limit,
            )
            if not self._functional and self.output is not None:
                self.output.copy_(result)
                return self.output
            return result

        M, H = int(source.shape[0]), int(source.shape[1])
        E = int(impl.w1_fp4.shape[0])
        I = int(impl.w2_fp4.shape[2])
        topk = int(ids.shape[1])
        dev = source.device
        R = M * topk

        if M == 0:
            result = torch.empty((0, H), dtype=source.dtype, device=dev)
        elif M <= 32:
            hid = torch.empty((R, I), dtype=torch.bfloat16, device=dev)
            rout = torch.empty((R, H), dtype=torch.bfloat16, device=dev)
            result = torch.empty((M, H), dtype=source.dtype, device=dev)
            torch.ops.flare.mxfp8_moe_sm89_k128_decode_direct(
                source, ids, weights,
                impl.w1_fp4, impl.w1_blockscale, impl.w2_fp4, impl.w2_blockscale,
                self._swiglu_limit,
                hid, rout, result,
            )
        elif M <= 64:
            block_m = 16
            max_tiles = min(R, E) + R // block_m + 1
            hid = torch.empty((R, I), dtype=torch.bfloat16, device=dev)
            rout = torch.empty((R, H), dtype=torch.bfloat16, device=dev)
            result = torch.empty((M, H), dtype=source.dtype, device=dev)
            counts = torch.empty((E,), dtype=torch.int32, device=dev)
            offsets = torch.empty((E,), dtype=torch.int32, device=dev)
            cursor = torch.empty((E,), dtype=torch.int32, device=dev)
            tile_offsets = torch.empty((E,), dtype=torch.int32, device=dev)
            num_tiles = torch.empty((1,), dtype=torch.int32, device=dev)
            tile_expert = torch.empty((max_tiles,), dtype=torch.int32, device=dev)
            tile_start = torch.empty((max_tiles,), dtype=torch.int32, device=dev)
            tile_len = torch.empty((max_tiles,), dtype=torch.int32, device=dev)
            sorted_tok = torch.empty((R,), dtype=torch.int32, device=dev)
            sorted_route = torch.empty((R,), dtype=torch.int32, device=dev)
            sorted_weight = torch.empty((R,), dtype=torch.float32, device=dev)
            torch.ops.flare.mxfp8_moe_sm89_k128_decode_grouped(
                source, ids, weights,
                impl.w1_fp4, impl.w1_blockscale, impl.w2_fp4, impl.w2_blockscale,
                self._swiglu_limit,
                hid, rout, result,
                counts, offsets, cursor, tile_offsets, num_tiles,
                tile_expert, tile_start, tile_len, sorted_tok, sorted_route, sorted_weight,
            )
        else:
            block_m = 32 if M <= 2048 else 64
            max_tiles = min(R, E) + R // block_m + 1
            xq = torch.empty((M, H), dtype=torch.float8_e4m3fn, device=dev)
            xs = torch.empty((M, H // 128), dtype=torch.float32, device=dev)
            hq = torch.empty((R, I), dtype=torch.float8_e4m3fn, device=dev)
            hs = torch.empty((R, I // 128), dtype=torch.float32, device=dev)
            y_route = torch.empty((R, H), dtype=torch.bfloat16, device=dev)
            result = torch.empty((M, H), dtype=source.dtype, device=dev)
            counts = torch.empty((E,), dtype=torch.int32, device=dev)
            offsets = torch.empty((E,), dtype=torch.int32, device=dev)
            cursor = torch.empty((E,), dtype=torch.int32, device=dev)
            tile_offsets = torch.empty((E,), dtype=torch.int32, device=dev)
            num_tiles = torch.empty((1,), dtype=torch.int32, device=dev)
            tile_expert = torch.empty((max_tiles,), dtype=torch.int32, device=dev)
            tile_start = torch.empty((max_tiles,), dtype=torch.int32, device=dev)
            tile_len = torch.empty((max_tiles,), dtype=torch.int32, device=dev)
            sorted_tok = torch.empty((R,), dtype=torch.int32, device=dev)
            sorted_route = torch.empty((R,), dtype=torch.int32, device=dev)
            sorted_weight = torch.empty((R,), dtype=torch.float32, device=dev)
            torch.ops.flare.mxfp8_moe_sm89_k128_prefill(
                source, ids, weights,
                impl.w1_fp4, impl.w1_blockscale, impl.w2_fp4, impl.w2_blockscale,
                self._swiglu_limit, block_m,
                xq, xs, hq, hs, y_route, result,
                counts, offsets, cursor, tile_offsets, num_tiles,
                tile_expert, tile_start, tile_len, sorted_tok, sorted_route, sorted_weight,
            )

        if not self._functional and self.output is not None:
            self.output.copy_(result)
            return self.output
        return result
