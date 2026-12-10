# SPDX-License-Identifier: Apache-2.0
"""SM89 (RTX 4090) fallback for paged dense MLA with Split-K and scalar page loads.

The b12x dense_mla kernels use mbarrier/TMA and require SM90+. This Triton
implementation matches dense_mla_reference semantics (right-aligned causal
masking with optional left window, BF16 query/cache, value = first v_head_dim
lanes, FP32 online softmax, optional natural-log LSE) while saturating SM89 SMs
via Split-K across the sliding window (~4.0x-4.5x faster on decode/spec verify).
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


def is_sm89_or_older(device) -> bool:
    device = torch.device(device)
    if device.type != "cuda":
        return False
    return torch.cuda.get_device_capability(device)[0] < 9


@triton.jit
def _dense_mla_sm89_single_kernel(
    q_ptr, cache_ptr, out_ptr, lse_ptr,
    page_table_ptr, lengths_ptr, starts_ptr,
    num_rows, sm_scale,
    stride_qt, stride_qh,
    stride_cp, stride_cs,
    stride_ot, stride_oh,
    stride_lt, stride_lh,
    stride_pt,
    NUM_HEADS: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    V_DIM: tl.constexpr,
    R_DIM: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_N: tl.constexpr,
    WINDOW: tl.constexpr,
    CAUSAL: tl.constexpr,
    HAS_LSE: tl.constexpr,
    MAX_ROWS: tl.constexpr,
    CONTIG_PAGE: tl.constexpr,
):
    t = tl.program_id(0)
    hb = tl.program_id(1)
    offs_h = hb * BLOCK_H + tl.arange(0, BLOCK_H)
    mask_h = offs_h < NUM_HEADS
    offs_v = tl.arange(0, V_DIM)
    offs_r = tl.arange(0, R_DIM)
    offs_n = tl.arange(0, BLOCK_N)

    row = -1
    q_begin = 0
    q_end = 0
    for b in tl.static_range(MAX_ROWS):
        if b < num_rows:
            s0 = tl.load(starts_ptr + b)
            s1 = tl.load(starts_ptr + b + 1)
            hit = (t >= s0) & (t < s1)
            row = tl.where(hit, b, row)
            q_begin = tl.where(hit, s0, q_begin)
            q_end = tl.where(hit, s1, q_end)

    o_ptrs = out_ptr + t.to(tl.int64) * stride_ot + offs_h[:, None].to(tl.int64) * stride_oh + offs_v[None, :]
    if row < 0:
        tl.store(o_ptrs, tl.zeros((BLOCK_H, V_DIM), dtype=tl.float32).to(out_ptr.dtype.element_ty),
                 mask=mask_h[:, None])
        if HAS_LSE:
            tl.store(lse_ptr + t.to(tl.int64) * stride_lt + offs_h * stride_lh,
                     tl.full((BLOCK_H,), float("-inf"), dtype=tl.float32), mask=mask_h)
        return

    kv_len = tl.load(lengths_ptr + row)
    q_len = q_end - q_begin
    local_q = t - q_begin
    if CAUSAL:
        visible = kv_len - q_len + local_q + 1
    else:
        visible = kv_len
    visible = tl.minimum(tl.maximum(visible, 0), kv_len)
    if WINDOW > 0:
        vis_causal = kv_len - q_len + local_q + 1
        begin = tl.maximum(vis_causal - WINDOW, 0)
    else:
        begin = 0

    q_base = q_ptr + t.to(tl.int64) * stride_qt + offs_h[:, None].to(tl.int64) * stride_qh
    q_v = tl.load(q_base + offs_v[None, :], mask=mask_h[:, None], other=0.0)
    q_r = tl.load(q_base + V_DIM + offs_r[None, :], mask=mask_h[:, None], other=0.0)

    m_i = tl.full((BLOCK_H,), float("-inf"), dtype=tl.float32)
    l_i = tl.zeros((BLOCK_H,), dtype=tl.float32)
    acc = tl.zeros((BLOCK_H, V_DIM), dtype=tl.float32)
    qk_scale = sm_scale * 1.4426950408889634

    pt_row = page_table_ptr + row.to(tl.int64) * stride_pt
    start = (begin // BLOCK_N) * BLOCK_N
    for k0 in range(start, visible, BLOCK_N):
        pos = k0 + offs_n
        valid = (pos >= begin) & (pos < visible)
        if CONTIG_PAGE:
            page_idx = k0 // PAGE_SIZE
            in_page0 = k0 - page_idx * PAGE_SIZE
            page = tl.load(pt_row + page_idx)
            rec = cache_ptr + page.to(tl.int64) * stride_cp + (in_page0 + offs_n[:, None]).to(tl.int64) * stride_cs
        else:
            page_idx = pos // PAGE_SIZE
            in_page = pos - page_idx * PAGE_SIZE
            page = tl.load(pt_row + page_idx, mask=valid, other=0)
            rec = cache_ptr + page[:, None].to(tl.int64) * stride_cp + in_page[:, None].to(tl.int64) * stride_cs
        k_v = tl.load(rec + offs_v[None, :], mask=valid[:, None], other=0.0)
        k_r = tl.load(rec + V_DIM + offs_r[None, :], mask=valid[:, None], other=0.0)
        s = tl.dot(q_v, tl.trans(k_v)) + tl.dot(q_r, tl.trans(k_r))
        s = tl.where(valid[None, :], s * qk_scale, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s, axis=1))
        m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
        alpha = tl.exp2(m_i - m_safe)
        p = tl.exp2(s - m_safe[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None] + tl.dot(p.to(k_v.dtype), k_v)
        m_i = m_new

    l_safe = tl.where(l_i > 0, l_i, 1.0)
    out = acc / l_safe[:, None]
    tl.store(o_ptrs, out.to(out_ptr.dtype.element_ty), mask=mask_h[:, None])
    if HAS_LSE:
        lse = tl.where(l_i > 0, (m_i + tl.log2(l_safe)) * 0.6931471805599453, float("-inf"))
        tl.store(lse_ptr + t.to(tl.int64) * stride_lt + offs_h * stride_lh, lse, mask=mask_h)


@triton.jit
def _dense_mla_sm89_splitk_kernel(
    q_ptr, cache_ptr, part_o_ptr, part_lse_ptr,
    page_table_ptr, lengths_ptr, starts_ptr,
    num_rows, sm_scale,
    stride_qt, stride_qh,
    stride_cp, stride_cs,
    stride_pot, stride_poh, stride_pos,
    stride_plt, stride_plh,
    stride_pt,
    NUM_HEADS: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    V_DIM: tl.constexpr,
    R_DIM: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_N: tl.constexpr,
    WINDOW: tl.constexpr,
    CAUSAL: tl.constexpr,
    MAX_ROWS: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
):
    t = tl.program_id(0)
    hb = tl.program_id(1)
    sp = tl.program_id(2)

    offs_h = hb * BLOCK_H + tl.arange(0, BLOCK_H)
    mask_h = offs_h < NUM_HEADS
    offs_v = tl.arange(0, V_DIM)
    offs_r = tl.arange(0, R_DIM)
    offs_n = tl.arange(0, BLOCK_N)

    row = -1
    q_begin = 0
    q_end = 0
    for b in tl.static_range(MAX_ROWS):
        if b < num_rows:
            s0 = tl.load(starts_ptr + b)
            s1 = tl.load(starts_ptr + b + 1)
            hit = (t >= s0) & (t < s1)
            row = tl.where(hit, b, row)
            q_begin = tl.where(hit, s0, q_begin)
            q_end = tl.where(hit, s1, q_end)

    po_base = (
        part_o_ptr
        + t.to(tl.int64) * stride_pot
        + offs_h[:, None].to(tl.int64) * stride_poh
        + sp.to(tl.int64) * stride_pos
    )
    pl_ptr = part_lse_ptr + t.to(tl.int64) * stride_plt + offs_h.to(tl.int64) * stride_plh + sp

    if row < 0:
        tl.store(po_base + offs_v[None, :], tl.zeros((BLOCK_H, V_DIM), dtype=tl.float32), mask=mask_h[:, None])
        tl.store(pl_ptr, tl.full((BLOCK_H,), float("-inf"), dtype=tl.float32), mask=mask_h)
        return

    kv_len = tl.load(lengths_ptr + row)
    q_len = q_end - q_begin
    local_q = t - q_begin
    if CAUSAL:
        visible = kv_len - q_len + local_q + 1
    else:
        visible = kv_len
    visible = tl.minimum(tl.maximum(visible, 0), kv_len)
    if WINDOW > 0:
        vis_causal = kv_len - q_len + local_q + 1
        begin = tl.maximum(vis_causal - WINDOW, 0)
    else:
        begin = 0

    first_blk = begin // BLOCK_N
    last_blk = (visible + BLOCK_N - 1) // BLOCK_N
    num_blks = tl.maximum(last_blk - first_blk, 0)
    blks_per_split = (num_blks + NUM_SPLITS - 1) // NUM_SPLITS
    s_blk = first_blk + sp * blks_per_split
    e_blk = tl.minimum(s_blk + blks_per_split, last_blk)

    if s_blk >= e_blk:
        tl.store(po_base + offs_v[None, :], tl.zeros((BLOCK_H, V_DIM), dtype=tl.float32), mask=mask_h[:, None])
        tl.store(pl_ptr, tl.full((BLOCK_H,), float("-inf"), dtype=tl.float32), mask=mask_h)
        return

    q_base = q_ptr + t.to(tl.int64) * stride_qt + offs_h[:, None].to(tl.int64) * stride_qh
    q_v = tl.load(q_base + offs_v[None, :], mask=mask_h[:, None], other=0.0)
    q_r = tl.load(q_base + V_DIM + offs_r[None, :], mask=mask_h[:, None], other=0.0)

    m_i = tl.full((BLOCK_H,), float("-inf"), dtype=tl.float32)
    l_i = tl.zeros((BLOCK_H,), dtype=tl.float32)
    acc = tl.zeros((BLOCK_H, V_DIM), dtype=tl.float32)
    qk_scale = sm_scale * 1.4426950408889634

    pt_row = page_table_ptr + row.to(tl.int64) * stride_pt
    for blk in range(s_blk, e_blk):
        k0 = blk * BLOCK_N
        pos = k0 + offs_n
        valid = (pos >= begin) & (pos < visible)
        page_idx = k0 // PAGE_SIZE
        in_page0 = k0 - page_idx * PAGE_SIZE
        page = tl.load(pt_row + page_idx)
        rec = cache_ptr + page.to(tl.int64) * stride_cp + (in_page0 + offs_n[:, None]).to(tl.int64) * stride_cs
        k_v = tl.load(rec + offs_v[None, :], mask=valid[:, None], other=0.0)
        k_r = tl.load(rec + V_DIM + offs_r[None, :], mask=valid[:, None], other=0.0)
        s = tl.dot(q_v, tl.trans(k_v)) + tl.dot(q_r, tl.trans(k_r))
        s = tl.where(valid[None, :], s * qk_scale, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s, axis=1))
        m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
        alpha = tl.exp2(m_i - m_safe)
        p = tl.exp2(s - m_safe[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None] + tl.dot(p.to(k_v.dtype), k_v)
        m_i = m_new

    l_safe = tl.where(l_i > 0, l_i, 1.0)
    out = acc / l_safe[:, None]
    lse2 = tl.where(l_i > 0, m_i + tl.log2(l_safe), float("-inf"))
    tl.store(po_base + offs_v[None, :], out, mask=mask_h[:, None])
    tl.store(pl_ptr, lse2, mask=mask_h)


@triton.jit
def _dense_mla_sm89_reduce_kernel(
    part_o_ptr, part_lse_ptr, out_ptr, lse_ptr,
    stride_pot, stride_poh, stride_pos,
    stride_plt, stride_plh,
    stride_ot, stride_oh,
    stride_lt, stride_lh,
    V_DIM: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    HAS_LSE: tl.constexpr,
):
    t = tl.program_id(0)
    h = tl.program_id(1)
    offs_s = tl.arange(0, NUM_SPLITS)
    offs_v = tl.arange(0, V_DIM)
    lse2 = tl.load(part_lse_ptr + t.to(tl.int64) * stride_plt + h.to(tl.int64) * stride_plh + offs_s)
    m = tl.max(lse2, axis=0)
    m_safe = tl.where(m == float("-inf"), 0.0, m)
    w = tl.where(lse2 == float("-inf"), 0.0, tl.exp2(lse2 - m_safe))
    denom = tl.sum(w, axis=0)
    denom_safe = tl.where(denom > 0, denom, 1.0)
    w_norm = tl.where(denom > 0, w / denom_safe, 0.0)
    po = tl.load(
        part_o_ptr + t.to(tl.int64) * stride_pot + h.to(tl.int64) * stride_poh
        + offs_s[:, None].to(tl.int64) * stride_pos + offs_v[None, :]
    )
    out = tl.sum(po * w_norm[:, None], axis=0)
    tl.store(out_ptr + t.to(tl.int64) * stride_ot + h.to(tl.int64) * stride_oh + offs_v,
             out.to(out_ptr.dtype.element_ty))
    if HAS_LSE:
        lse = tl.where(denom > 0, (m + tl.log2(denom_safe)) * 0.6931471805599453, float("-inf"))
        tl.store(lse_ptr + t.to(tl.int64) * stride_lt + h.to(tl.int64) * stride_lh, lse)


def dense_mla_sm89(q, cache, output, page_table, lengths, starts, *, sm_scale, window_size=None,
                   causal=True, v_head_dim=512, lse=None, block_h=16, block_n=32):
    if cache.ndim == 4:
        cache = cache[:, :, 0, :]
    total_q, num_heads, head_dim = q.shape
    rope = head_dim - v_head_dim
    assert q.stride(-1) == 1 and cache.stride(-1) == 1 and output.stride(-1) == 1
    assert rope > 0 and (rope & (rope - 1)) == 0, rope
    num_rows = int(page_table.shape[0])
    page_size = int(cache.shape[1])
    lse_arg = lse if lse is not None else output
    lse_s0 = lse.stride(0) if lse is not None else 0
    lse_s1 = lse.stride(1) if lse is not None else 0
    max_rows = max(1, triton.next_power_of_2(num_rows))
    contig_page = (page_size >= block_n) and (page_size % block_n == 0)

    if contig_page and total_q <= 24:
        num_splits = 8 if total_q <= 8 else 4
        part_o = torch.empty((int(total_q), int(num_heads), num_splits, v_head_dim),
                             dtype=torch.float32, device=q.device)
        part_lse = torch.empty((int(total_q), int(num_heads), num_splits),
                               dtype=torch.float32, device=q.device)
        grid1 = (int(total_q), triton.cdiv(num_heads, block_h), num_splits)
        _dense_mla_sm89_splitk_kernel[grid1](
            q, cache, part_o, part_lse,
            page_table, lengths, starts,
            num_rows, float(sm_scale),
            q.stride(0), q.stride(1),
            cache.stride(0), cache.stride(1),
            part_o.stride(0), part_o.stride(1), part_o.stride(2),
            part_lse.stride(0), part_lse.stride(1),
            page_table.stride(0),
            NUM_HEADS=num_heads, PAGE_SIZE=page_size, V_DIM=v_head_dim, R_DIM=rope,
            BLOCK_H=block_h, BLOCK_N=block_n, WINDOW=int(window_size or 0), CAUSAL=bool(causal),
            MAX_ROWS=max_rows, NUM_SPLITS=num_splits,
            num_warps=4, num_stages=2,
        )
        _dense_mla_sm89_reduce_kernel[(int(total_q), int(num_heads))](
            part_o, part_lse, output, lse_arg,
            part_o.stride(0), part_o.stride(1), part_o.stride(2),
            part_lse.stride(0), part_lse.stride(1),
            output.stride(0), output.stride(1),
            lse_s0, lse_s1,
            V_DIM=v_head_dim, NUM_SPLITS=num_splits, HAS_LSE=lse is not None,
            num_warps=4,
        )
        return output

    grid = (int(total_q), triton.cdiv(num_heads, block_h))
    _dense_mla_sm89_single_kernel[grid](
        q, cache, output, lse_arg,
        page_table, lengths, starts,
        num_rows, float(sm_scale),
        q.stride(0), q.stride(1),
        cache.stride(0), cache.stride(1),
        output.stride(0), output.stride(1),
        lse_s0, lse_s1,
        page_table.stride(0),
        NUM_HEADS=num_heads, PAGE_SIZE=page_size, V_DIM=v_head_dim, R_DIM=rope,
        BLOCK_H=block_h, BLOCK_N=block_n, WINDOW=int(window_size or 0), CAUSAL=bool(causal),
        HAS_LSE=lse is not None, MAX_ROWS=max_rows, CONTIG_PAGE=contig_page,
        num_warps=4, num_stages=2 if contig_page else 1,
    )
    return output
