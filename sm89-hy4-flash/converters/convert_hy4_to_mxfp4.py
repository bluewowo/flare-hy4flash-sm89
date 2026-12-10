#!/usr/bin/env python3
"""Standalone GPU-accelerated resumable converter:
    tencent/Hy4-flash (official FP8) -> Hy4-flash-SM89-MXFP4 (for 2x RTX 4090 48G TP2)

What this script converts:
  - Phase 0: Copies tokenizer, config, processor, and chat_template files untouched.
  - Phase 1: Packs all non-expert / non-Engram tensors (Attention, shared experts,
             dense layer 0, DFly2 draft head, Vision encoder, embeddings, LM head)
             losslessly into ~3.5 GiB dense safetensors shards.
  - Phase 2: Converts 41 layers of routed experts (128x128 block-FP8) into OCP MXFP4
             (E2M1 + UE8M0 K/32 scales) with MSE-optimal exp_hi vs exp_hi-1 search
             and exact RTNE rounding (typical cosine similarity ~0.9937).
  - Phase 3: Stream-quantizes the 4 BF16 Engram tables (layers 1, 11, 21, 31; width=96)
             into FP8_E4M3_E8M0 (group=32, ~60.85 GiB total, typical cos ~0.99964)
             for host-RAM serving.

Usage:
    python convert_hy4_to_mxfp4.py \
        --src /path/to/Hy4-flash \
        --dst /path/to/Hy4-flash-SM89-MXFP4 \
        --device cuda:0
"""
from __future__ import annotations

import argparse
import concurrent.futures
import gc
import json
import os
import re
import shutil
import struct
import time
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

FP8_E4M3_MAX = 448.0
_POS_GRID_CPU = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=torch.float32)
_SIGNED_GRID_CPU = torch.tensor(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
     -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=torch.float32,
)


def valid_safetensors(path: Path) -> list[str] | None:
    if not path.exists() or path.stat().st_size < 16:
        return None
    try:
        with safe_open(str(path), framework="pt", device="cpu") as f:
            return list(f.keys())
    except Exception:
        return None


def link_or_copy(src: Path, dst: Path) -> None:
    if dst.exists():
        return
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


@torch.no_grad()
def quantize_mxfp4_cuda(w_f32: torch.Tensor, pos_grid: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """w_f32: CUDA float32 [B, R, C], C % 32 == 0 -> (packed uint8 [B, R, C//2], scale uint8 [B, R, C//32])."""
    orig = w_f32.shape
    c = orig[-1]
    nb = c // 32
    blocks = w_f32.reshape(-1, nb, 32)
    abs_b = blocks.abs()
    amax = abs_b.amax(dim=-1)
    nz = amax > 0.0
    ratio = torch.where(nz, (amax / 6.0).clamp(min=2.0 ** -127), torch.ones_like(amax))
    exp_hi = torch.ceil(torch.log2(ratio)).clamp(-127, 127).to(torch.int32)
    exp_hi = torch.where(nz, exp_hi, torch.zeros_like(exp_hi))
    exp_lo = (exp_hi - 1).clamp(min=-127)
    sign_bit = ((blocks < 0.0).to(torch.uint8) << 3)

    def _eval(exp_c: torch.Tensor):
        s = torch.where(nz, torch.ldexp(torch.ones_like(amax), exp_c), torch.zeros_like(amax))
        inv_s = torch.where(nz, torch.ldexp(torch.ones_like(amax), -exp_c), torch.zeros_like(amax))
        ax = abs_b * inv_s.unsqueeze(-1)
        code = (
            (ax > 0.25).to(torch.uint8)
            + (ax >= 0.75).to(torch.uint8)
            + (ax > 1.25).to(torch.uint8)
            + (ax >= 1.75).to(torch.uint8)
            + (ax > 2.50).to(torch.uint8)
            + (ax >= 3.50).to(torch.uint8)
            + (ax > 5.00).to(torch.uint8)
        )
        deq_abs = pos_grid[code.long()]
        diff = abs_b - deq_abs * s.unsqueeze(-1)
        err = (diff * diff).sum(dim=-1)
        return code, err

    c_hi, e_hi = _eval(exp_hi)
    c_lo, e_lo = _eval(exp_lo)
    use_lo = nz & (e_lo < e_hi)
    best_exp = torch.where(use_lo, exp_lo, exp_hi)
    best_mag = torch.where(use_lo.unsqueeze(-1), c_lo, c_hi)
    full_code = (sign_bit | best_mag).reshape(*orig)
    packed = (full_code[..., 0::2] & 0x0F) | ((full_code[..., 1::2] & 0x0F) << 4)
    scale_u8 = (best_exp + 127).to(torch.uint8).reshape(*orig[:-1], nb)
    return packed, scale_u8


@torch.no_grad()
def dequant_block_fp8_128_cuda(w_fp8: torch.Tensor, s_inv: torch.Tensor) -> torch.Tensor:
    e, r, c = w_fp8.shape
    rb, cb = r // 128, c // 128
    w = w_fp8.to(torch.float32).reshape(e, rb, 128, cb, 128)
    s = s_inv.to(torch.float32).reshape(e, rb, 1, cb, 1)
    return (w * s).reshape(e, r, c)


@torch.no_grad()
def dequant_mxfp4_cuda(packed: torch.Tensor, scale_u8: torch.Tensor, signed_grid: torch.Tensor) -> torch.Tensor:
    shape = packed.shape
    c = shape[-1] * 2
    low = (packed & 0x0F).long()
    high = ((packed >> 4) & 0x0F).long()
    codes = torch.empty((*shape[:-1], c), dtype=torch.long, device=packed.device)
    codes[..., 0::2] = low
    codes[..., 1::2] = high
    vals = signed_grid[codes].reshape(*shape[:-1], c // 32, 32)
    factor = torch.ldexp(
        torch.ones(scale_u8.shape, dtype=torch.float32, device=packed.device),
        scale_u8.to(torch.int32) - 127,
    ).unsqueeze(-1)
    return (vals * factor).reshape(*shape[:-1], c)


def cos_cuda(a: torch.Tensor, b: torch.Tensor) -> float:
    af, bf = a.reshape(-1).float(), b.reshape(-1).float()
    return float(torch.dot(af, bf) / (af.norm() * bf.norm() + 1e-12))


@torch.no_grad()
def quantize_mxfp8_block32_cuda(w_bf16: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """w_bf16: CUDA [rows, 96] -> (w_fp8 [rows, 96] float8_e4m3fn, scale_u8 [rows, 3] uint8)."""
    rows, cols = w_bf16.shape
    nb = cols // 32
    wf = w_bf16.to(torch.float32).reshape(rows, nb, 32)
    amax = wf.abs().amax(dim=-1)
    nz = amax > 0.0
    ratio = torch.where(nz, (amax / FP8_E4M3_MAX).clamp(min=2.0 ** -127), torch.ones_like(amax))
    exp_hi = torch.ceil(torch.log2(ratio)).clamp(-127, 127).to(torch.int32)
    exp_hi = torch.where(nz, exp_hi, torch.zeros_like(exp_hi))
    exp_lo = (exp_hi - 1).clamp(min=-127)

    def _eval(exp_c: torch.Tensor):
        s = torch.where(nz, torch.ldexp(torch.ones_like(amax), exp_c), torch.zeros_like(amax))
        inv_s = torch.where(nz, torch.ldexp(torch.ones_like(amax), -exp_c), torch.zeros_like(amax))
        q = (wf * inv_s.unsqueeze(-1)).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX).to(torch.float8_e4m3fn)
        deq = q.to(torch.float32) * s.unsqueeze(-1)
        err = ((wf - deq) ** 2).sum(dim=-1)
        return q, err

    q_hi, e_hi = _eval(exp_hi)
    q_lo, e_lo = _eval(exp_lo)
    use_lo = nz & (e_lo < e_hi)
    best_exp = torch.where(use_lo, exp_lo, exp_hi)
    best_q = torch.where(use_lo.unsqueeze(-1), q_lo, q_hi).reshape(rows, cols)
    scale_u8 = (best_exp + 127).to(torch.uint8)
    return best_q, scale_u8


def stream_engram_table_cuda(
    src_shard: Path,
    src_key: str,
    dst_path: Path,
    dst_w_key: str,
    dst_s_key: str,
    device: torch.device,
    chunk_rows: int = 4_000_000,
) -> tuple[int, float]:
    t0 = time.time()
    with safe_open(str(src_shard), framework="pt", device="cpu") as f:
        sl = f.get_slice(src_key)
        rows, cols = sl.get_shape()
        assert cols == 96, f"Expected 96 cols, got {cols}"

        w_bytes = rows * 96
        s_bytes = rows * 3
        header = {
            "__metadata__": {"format": "pt", "engram_format": "FP8_E4M3_E8M0"},
            dst_w_key: {"dtype": "F8_E4M3", "shape": [rows, 96], "data_offsets": [0, w_bytes]},
            dst_s_key: {"dtype": "F8_E8M0", "shape": [rows, 3], "data_offsets": [w_bytes, w_bytes + s_bytes]},
        }
        hb = json.dumps(header, separators=(",", ":")).encode("utf-8")
        pad = (8 - (len(hb) % 8)) % 8
        hb += b" " * pad
        w_start = 8 + len(hb)
        s_start = w_start + w_bytes

        tmp_path = dst_path.with_suffix(".safetensors.tmp")
        cos_sample = None
        with open(tmp_path, "wb") as out:
            out.write(struct.pack("<Q", len(hb)))
            out.write(hb)
            out.truncate(s_start + s_bytes)
            for r0 in range(0, rows, chunk_rows):
                r1 = min(r0 + chunk_rows, rows)
                chunk_cpu = sl[r0:r1, :]
                chunk_gpu = chunk_cpu.to(device, non_blocking=False)
                q_gpu, s_gpu = quantize_mxfp8_block32_cuda(chunk_gpu)
                if cos_sample is None:
                    n = min(4096, r1 - r0)
                    s_f32 = torch.ldexp(
                        torch.ones((n, 3), dtype=torch.float32, device=device),
                        s_gpu[:n].to(torch.int32) - 127,
                    )
                    deq = q_gpu[:n].to(torch.float32).reshape(n, 3, 32) * s_f32.unsqueeze(-1)
                    cos_sample = cos_cuda(chunk_gpu[:n], deq.reshape(n, 96))
                q_cpu = q_gpu.view(torch.uint8).cpu().numpy()
                s_cpu = s_gpu.cpu().numpy()
                out.seek(w_start + r0 * 96)
                out.write(memoryview(q_cpu))
                out.seek(s_start + r0 * 3)
                out.write(memoryview(s_cpu))
                del chunk_cpu, chunk_gpu, q_gpu, s_gpu, q_cpu, s_cpu
                if r0 % (chunk_rows * 10) == 0:
                    print(f"    Engram {src_key}: {r1/1e6:.1f}/{rows/1e6:.1f}M rows ({time.time()-t0:.1f}s)", flush=True)
        tmp_path.replace(dst_path)
    return rows, cos_sample


def prepare_metadata_and_dense(
    src: Path,
    dst: Path,
    wm: dict[str, str],
    dense_keys: list[str],
    reuse_from: Path | None,
) -> dict[str, str]:
    # Phase 0: Copy non-safetensors metadata/tokenizer/config files
    for item in sorted(src.iterdir()):
        if (
            item.is_file()
            and not item.name.endswith(".safetensors")
            and item.name not in ("model.safetensors.index.json", "download.log")
        ):
            if not (dst / item.name).exists():
                shutil.copy2(item, dst / item.name)
        elif item.is_dir() and item.name == "assets":
            if not (dst / "assets").exists():
                shutil.copytree(item, dst / "assets")

    # Phase 1: Reuse or pack dense tensors into ~3.5 GiB shards
    dmap: dict[str, str] = {}
    if reuse_from is not None:
        reused_shards = sorted(reuse_from.glob("model-dense-*.safetensors"))
        if reused_shards:
            for p in reused_shards:
                link_or_copy(p, dst / p.name)
                ks = valid_safetensors(dst / p.name)
                assert ks is not None, f"Corrupt reused dense shard {p}"
                for k in ks:
                    dmap[k] = p.name
            if set(dmap.keys()) == set(dense_keys):
                print(f"[Phase 1] Linked {len(reused_shards)} dense shards ({len(dmap)} tensors) from {reuse_from}.", flush=True)
                return dmap
            dmap.clear()

    existing_dense = sorted(dst.glob("model-dense-*.safetensors"))
    if existing_dense:
        ok = True
        for p in existing_dense:
            ks = valid_safetensors(p)
            if ks is None:
                ok = False
                break
            for k in ks:
                dmap[k] = p.name
        if ok and set(dmap.keys()) == set(dense_keys):
            print(f"[Phase 1] Reused existing {len(existing_dense)} dense shards ({len(dmap)} tensors).", flush=True)
            return dmap
        dmap.clear()

    print(f"[Phase 1] Packing {len(dense_keys)} dense tensors from {src}...", flush=True)
    by_file: dict[str, list[str]] = {}
    for k in dense_keys:
        by_file.setdefault(wm[k], []).append(k)

    dense_shard_idx = 1
    cur_tensors: dict[str, torch.Tensor] = {}
    cur_bytes = 0
    max_shard_bytes = int(3.5 * 1024**3)

    for fn in sorted(by_file):
        with safe_open(str(src / fn), framework="pt", device="cpu") as h:
            for k in by_file[fn]:
                t = h.get_tensor(k)
                nb = t.numel() * t.element_size()
                if cur_bytes > 0 and cur_bytes + nb > max_shard_bytes:
                    out_name = f"model-dense-{dense_shard_idx:03d}.safetensors"
                    tmp = dst / f"{out_name}.tmp"
                    save_file(cur_tensors, str(tmp))
                    tmp.replace(dst / out_name)
                    for ck in cur_tensors:
                        dmap[ck] = out_name
                    cur_tensors.clear()
                    cur_bytes = 0
                    dense_shard_idx += 1
                cur_tensors[k] = t
                cur_bytes += nb

    if cur_tensors:
        out_name = f"model-dense-{dense_shard_idx:03d}.safetensors"
        tmp = dst / f"{out_name}.tmp"
        save_file(cur_tensors, str(tmp))
        tmp.replace(dst / out_name)
        for ck in cur_tensors:
            dmap[ck] = out_name
        cur_tensors.clear()

    gc.collect()
    print(f"[Phase 1] Packed {len(dmap)} dense tensors into {dense_shard_idx} shards.", flush=True)
    return dmap


def main():
    ap = argparse.ArgumentParser(description="Convert official Hy4-flash FP8 checkpoint to SM89 MXFP4 + FP8 Engram.")
    ap.add_argument("--src", type=Path, required=True, help="Path to official Tencent Hy4-flash FP8 checkpoint")
    ap.add_argument("--dst", type=Path, required=True, help="Output directory for SM89 MXFP4 checkpoint")
    ap.add_argument("--device", default="cuda:0", help="CUDA device for conversion (default: cuda:0)")
    ap.add_argument("--reuse-from", type=Path, default=None, help="Optional existing SM89 checkpoint to hardlink dense/Engram shards")
    args = ap.parse_args()

    args.dst.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    pos_grid = _POS_GRID_CPU.to(device)
    signed_grid = _SIGNED_GRID_CPU.to(device)
    t_all = time.time()

    idx = json.loads((args.src / "model.safetensors.index.json").read_text())
    wm: dict[str, str] = idx["weight_map"]

    expert_layers = sorted({
        int(m.group(1))
        for k in wm
        for m in [re.match(r"^model\.layers\.(\d+)\.mlp\.experts\.", k)]
        if m
    })
    engram_keys = sorted([k for k in wm if ".engram_layer.multi_head_embedding." in k and k.endswith(".weight")])

    special_keys = set(engram_keys)
    for L in expert_layers:
        for suf in ("gate_up_proj", "gate_up_proj_scale_inv", "down_proj", "down_proj_scale_inv"):
            special_keys.add(f"model.layers.{L}.mlp.experts.{suf}")
    dense_keys = sorted([k for k in wm if k not in special_keys])

    new_wm: dict[str, str] = {}
    new_wm.update(prepare_metadata_and_dense(args.src, args.dst, wm, dense_keys, args.reuse_from))
    metrics = {"experts": {}, "engram": {}}

    # Phase 2: Routed experts -> OCP MXFP4
    todo_layers = []
    for L in expert_layers:
        out_name = f"model-experts-L{L:02d}.safetensors"
        out_path = args.dst / out_name
        ks = valid_safetensors(out_path)
        if ks is not None and len(ks) == 6:
            for k in ks:
                new_wm[k] = out_name
        else:
            todo_layers.append(L)

    print(f"[Phase 2-GPU] Converting {len(todo_layers)}/{len(expert_layers)} expert layers on {torch.cuda.get_device_name(device)}...", flush=True)

    def _read_layer_cpu(L: int):
        k_gu = f"model.layers.{L}.mlp.experts.gate_up_proj"
        k_gu_s = f"model.layers.{L}.mlp.experts.gate_up_proj_scale_inv"
        k_dn = f"model.layers.{L}.mlp.experts.down_proj"
        k_dn_s = f"model.layers.{L}.mlp.experts.down_proj_scale_inv"
        with safe_open(str(args.src / wm[k_gu]), framework="pt", device="cpu") as f:
            w_gu = f.get_tensor(k_gu)
        with safe_open(str(args.src / wm[k_gu_s]), framework="pt", device="cpu") as f:
            s_gu = f.get_tensor(k_gu_s)
        with safe_open(str(args.src / wm[k_dn]), framework="pt", device="cpu") as f:
            w_dn = f.get_tensor(k_dn)
        with safe_open(str(args.src / wm[k_dn_s]), framework="pt", device="cpu") as f:
            s_dn = f.get_tensor(k_dn_s)
        return L, w_gu, s_gu, w_dn, s_dn

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as io_pool:
        fut = io_pool.submit(_read_layer_cpu, todo_layers[0]) if todo_layers else None
        for idx_l, L in enumerate(todo_layers):
            tl = time.time()
            _, w_gu_cpu, s_gu_cpu, w_dn_cpu, s_dn_cpu = fut.result()
            if idx_l + 1 < len(todo_layers):
                fut = io_pool.submit(_read_layer_cpu, todo_layers[idx_l + 1])

            E = w_gu_cpu.shape[0]
            gate_w = torch.empty((E, 1536, 768), dtype=torch.uint8)
            gate_s = torch.empty((E, 1536, 48), dtype=torch.uint8)
            up_w = torch.empty((E, 1536, 768), dtype=torch.uint8)
            up_s = torch.empty((E, 1536, 48), dtype=torch.uint8)
            dn_w = torch.empty((E, 1536, 768), dtype=torch.uint8)
            dn_s = torch.empty((E, 1536, 48), dtype=torch.uint8)

            cos_g = cos_u = cos_d = 0.0
            step = 64
            for e0 in range(0, E, step):
                e1 = min(e0 + step, E)
                gu_f32 = dequant_block_fp8_128_cuda(w_gu_cpu[e0:e1].to(device), s_gu_cpu[e0:e1].to(device))
                gw, gs = quantize_mxfp4_cuda(gu_f32[:, :1536, :].contiguous(), pos_grid)
                uw, us = quantize_mxfp4_cuda(gu_f32[:, 1536:, :].contiguous(), pos_grid)
                if e0 == 0:
                    cos_g = cos_cuda(gu_f32[0, :1536, :], dequant_mxfp4_cuda(gw[0], gs[0], signed_grid))
                    cos_u = cos_cuda(gu_f32[0, 1536:, :], dequant_mxfp4_cuda(uw[0], us[0], signed_grid))
                gate_w[e0:e1].copy_(gw, non_blocking=False)
                gate_s[e0:e1].copy_(gs, non_blocking=False)
                up_w[e0:e1].copy_(uw, non_blocking=False)
                up_s[e0:e1].copy_(us, non_blocking=False)
                del gu_f32, gw, gs, uw, us

                dn_f32 = dequant_block_fp8_128_cuda(w_dn_cpu[e0:e1].to(device), s_dn_cpu[e0:e1].to(device))
                dw, ds = quantize_mxfp4_cuda(dn_f32, pos_grid)
                if e0 == 0:
                    cos_d = cos_cuda(dn_f32[0], dequant_mxfp4_cuda(dw[0], ds[0], signed_grid))
                dn_w[e0:e1].copy_(dw, non_blocking=False)
                dn_s[e0:e1].copy_(ds, non_blocking=False)
                del dn_f32, dw, ds

            assert cos_g > 0.985 and cos_u > 0.985 and cos_d > 0.985, f"Low MXFP4 cos L{L}: {cos_g} {cos_u} {cos_d}"

            out_name = f"model-experts-L{L:02d}.safetensors"
            out_path = args.dst / out_name
            keys_l = [
                f"model.layers.{L}.mlp.experts.gate_proj.weight",
                f"model.layers.{L}.mlp.experts.gate_proj.weight_scale",
                f"model.layers.{L}.mlp.experts.up_proj.weight",
                f"model.layers.{L}.mlp.experts.up_proj.weight_scale",
                f"model.layers.{L}.mlp.experts.down_proj.weight",
                f"model.layers.{L}.mlp.experts.down_proj.weight_scale",
            ]
            tmp_path = out_path.with_suffix(".safetensors.tmp")
            save_file(
                {
                    keys_l[0]: gate_w,
                    keys_l[1]: gate_s.view(torch.float8_e8m0fnu),
                    keys_l[2]: up_w,
                    keys_l[3]: up_s.view(torch.float8_e8m0fnu),
                    keys_l[4]: dn_w,
                    keys_l[5]: dn_s.view(torch.float8_e8m0fnu),
                },
                str(tmp_path),
                metadata={"format": "pt", "expert_format": "fp4_e8m0_k32"},
            )
            tmp_path.replace(out_path)
            for k in keys_l:
                new_wm[k] = out_name
            metrics["experts"][str(L)] = {
                "cos_gate": round(cos_g, 5),
                "cos_up": round(cos_u, 5),
                "cos_down": round(cos_d, 5),
            }
            print(
                f"  [GPU] Layer {L:02d}/41 ({idx_l+1}/{len(todo_layers)}) in {time.time()-tl:.1f}s "
                f"-> {out_name} (cos g={cos_g:.4f} u={cos_u:.4f} d={cos_d:.4f})",
                flush=True,
            )
            del w_gu_cpu, s_gu_cpu, w_dn_cpu, s_dn_cpu, gate_w, gate_s, up_w, up_s, dn_w, dn_s

    # Phase 3: Stream-quantize Engram tables to FP8_E4M3_E8M0
    print(f"[Phase 3-GPU] Processing {len(engram_keys)} Engram tables (FP8_E4M3_E8M0)...", flush=True)
    for k in engram_keys:
        L = int(re.match(r"^model\.layers\.(\d+)\.", k).group(1))
        out_name = f"model-engram-L{L:02d}.safetensors"
        out_path = args.dst / out_name
        dst_w = f"model.layers.{L}.engram_layer.multi_head_embedding.weight"
        dst_s = f"model.layers.{L}.engram_layer.multi_head_embedding.scale"
        if not out_path.exists() and args.reuse_from is not None and (args.reuse_from / out_name).exists():
            link_or_copy(args.reuse_from / out_name, out_path)
        if valid_safetensors(out_path) is not None:
            new_wm[dst_w] = out_name
            new_wm[dst_s] = out_name
            print(f"  Engram L{L:02d}: ready ({out_name}), skipping.", flush=True)
            continue
        t_e = time.time()
        rows, cos_e = stream_engram_table_cuda(args.src / wm[k], k, out_path, dst_w, dst_s, device)
        assert cos_e > 0.998, f"Low Engram cos L{L}: {cos_e}"
        new_wm[dst_w] = out_name
        new_wm[dst_s] = out_name
        metrics["engram"][str(L)] = {"rows": rows, "cos": round(cos_e, 6)}
        print(f"  [GPU] Engram L{L:02d} done in {time.time()-t_e:.1f}s -> {out_name} (rows={rows}, cos={cos_e:.6f})", flush=True)

    total_bytes = sum((args.dst / fn).stat().st_size for fn in sorted(set(new_wm.values())))
    (args.dst / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": total_bytes}, "weight_map": new_wm}, indent=2) + "\n"
    )
    (args.dst / "sm89_conversion_report.json").write_text(
        json.dumps(
            {
                "total_size_gb": round(total_bytes / 1e9, 3),
                "elapsed_s": round(time.time() - t_all, 1),
                "expert_format": "fp4_e8m0_k32",
                "engram_format": "FP8_E4M3_E8M0",
                "metrics": metrics,
            },
            indent=2,
        )
        + "\n"
    )
    print(f"ALL DONE in {time.time() - t_all:.1f}s! Total size: {total_bytes/1e9:.2f} GB ({len(new_wm)} tensors)", flush=True)


if __name__ == "__main__":
    main()
