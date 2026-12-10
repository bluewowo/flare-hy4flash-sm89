# SPDX-License-Identifier: Apache-2.0
"""High-performance SM89 (Ada / RTX 4090) W8A16 MXFP8 routed-expert MoE kernels.

Consumes row-major FP8 E4M3 weights ([E, 2*I, H] with up=[:I], gate=[I:2*I],
and [E, H, I]) plus unswizzled row-major UE8M0 K/32 block scales ([E, 2*I, H//32]
and [E, H, I//32]) with lossless BF16 activations and exact clamped SwiGLU.

Three CUDA-Graph-safe regimes (zero CPU-GPU sync, registered as a single
pure-functional torch.library.custom_op for fast torch.compile / aot_forward):
  * M <= 32       : Direct-route W8A16 decode (L2-resident expert reuse for M>=2,
                    zero route-grouping overhead, bit-exact FP32 accum; +9-14% at M=16..32)
  * 33 <= M <= 64 : Expert-grouped W8A16 decode (fused prefix+emit, branchless 8-warp dot)
  * M > 64        : Expert-grouped W8A16 BF16 Tensor-Core prefill (cos >= 0.99999)
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl

from ignition.preparation.tensor_metadata import record_numeric_tensor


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


def _route_group(topk_ids: torch.Tensor, topk_weights: torch.Tensor, num_experts: int, block_m: int):
    M, topk = topk_ids.shape
    R = M * topk
    max_tiles = min(R, num_experts) + R // block_m + 1
    dev = topk_ids.device
    counts = torch.zeros((num_experts,), dtype=torch.int32, device=dev)
    offsets = torch.empty((num_experts,), dtype=torch.int32, device=dev)
    cursor = torch.empty((num_experts,), dtype=torch.int32, device=dev)
    num_tiles = torch.empty((1,), dtype=torch.int32, device=dev)
    tile_expert = torch.empty((max_tiles,), dtype=torch.int32, device=dev)
    tile_start = torch.empty((max_tiles,), dtype=torch.int32, device=dev)
    tile_len = torch.empty((max_tiles,), dtype=torch.int32, device=dev)
    sorted_tok = torch.empty((R,), dtype=torch.int32, device=dev)
    sorted_route = torch.empty((R,), dtype=torch.int32, device=dev)
    sorted_weight = torch.empty((R,), dtype=torch.float32, device=dev)

    blk = 256
    block_e = triton.next_power_of_2(num_experts)
    _route_count_kernel[(triton.cdiv(R, blk),)](topk_ids, counts, R=R, BLOCK=blk, num_warps=4)
    if M <= 4 * block_m:
        _route_prefix_emit_small_kernel[(1,)](
            counts, offsets, cursor, tile_expert, tile_start, tile_len, num_tiles,
            NUM_EXPERTS=num_experts, BLOCK_E=block_e, BLOCK_M=block_m, num_warps=4,
        )
    else:
        tile_offsets = torch.empty((num_experts,), dtype=torch.int32, device=dev)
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
    return tile_expert, tile_start, tile_len, num_tiles, sorted_tok, sorted_route, sorted_weight, max_tiles


# ==============================================================================
# Regime 1 (M <= 32): Direct-route W8A16 decode (zero routing overhead, L2 reuse)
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


# ==============================================================================
# Regime 2 (33 <= M <= 64): Expert-grouped W8A16 decode (branchless 8-warp dot)
# ==============================================================================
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


# ==============================================================================
# Regime 3 (M > 64): Expert-grouped W8A16 BF16 Tensor-Core prefill
# ==============================================================================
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
# Custom op entry point (pure functional, zero Dynamo graph bloat)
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

    # Prefill regime (M > 64): W8A16 BF16 Tensor Core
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


class Sm89FP8RoutedExperts:
    """Drop-in SM89 W8A16 MXFP8 replacement for PreparedRoutedExperts."""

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

    def functional(self, *, session):
        self._functional = True
        return self

    def __call__(self, source=None, ids=None, weights=None, **kwargs):
        impl = self.experts._impl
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
