#!/usr/bin/env python3
"""Standalone GPU-accelerated resumable converter:
    tencent/Hy4-flash (official FP8) -> Hy4-flash-SM89-FP8 (for 4x RTX 4090 48G TP4)

What this script converts:
  - Phase 0: Copies tokenizer, config, processor, and chat_template files untouched.
  - Phase 1: Packs all non-expert / non-Engram tensors losslessly into ~3.5 GiB dense
             safetensors shards (or hardlinks them if --reuse-from is provided).
  - Phase 2: Converts 41 layers of routed experts (128x128 block-FP8) into per-expert
             MXFP8 (E4M3 + UE8M0 K/32 scales) without dropping to 4-bit
             (typical cosine similarity 0.99961 - 0.99970).
  - Phase 3: Stream-quantizes the 4 BF16 Engram tables (layers 1, 11, 21, 31; width=96)
             into FP8_E4M3_E8M0 (~60.85 GiB total, typical cos ~0.99964) for host-RAM
             serving (or hardlinks them if --reuse-from is provided).

Usage:
    python convert_hy4_to_mxfp8.py \
        --src /path/to/Hy4-flash \
        --dst /path/to/Hy4-flash-SM89-FP8 \
        --device cuda:0

    # Optional: if you already converted MXFP4, reuse dense + Engram shards (~72 GiB saved):
    python convert_hy4_to_mxfp8.py \
        --src /path/to/Hy4-flash \
        --dst /path/to/Hy4-flash-SM89-FP8 \
        --reuse-from /path/to/Hy4-flash-SM89-MXFP4
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import re
import time
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from convert_hy4_to_mxfp4 import (
    FP8_E4M3_MAX,
    cos_cuda,
    dequant_block_fp8_128_cuda,
    link_or_copy,
    prepare_metadata_and_dense,
    stream_engram_table_cuda,
    valid_safetensors,
)

EXPECTED_EXPERT_KEYS = 512 * 6


def valid_expert_layer(path: Path) -> list[str] | None:
    ks = valid_safetensors(path)
    return ks if ks is not None and len(ks) == EXPECTED_EXPERT_KEYS else None


@torch.no_grad()
def quantize_mxfp8_rows_cuda(w_f32: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """FP32 [B, R, C] -> (E4M3 values [B, R, C], UE8M0 uint8 K/32 scales [B, R, C//32]).

    Matches b12x MXFP8 UE8M0 ceiling power-of-two scaling (no b12x runtime import required).
    """
    orig = w_f32.shape
    chunks = orig[-1] // 32
    blocked = w_f32.view(*orig[:-1], chunks, 32)
    max_abs = blocked.abs().amax(dim=-1)
    nz = max_abs > 0.0
    ratio = torch.where(nz, (max_abs / FP8_E4M3_MAX).clamp(min=2.0 ** -127), torch.ones_like(max_abs))
    exp = torch.ceil(torch.log2(ratio)).clamp(-127, 127).to(torch.int32)
    exp = torch.where(nz, exp, torch.zeros_like(exp))
    scale_u8 = (exp + 127).to(torch.uint8)
    scale_f32 = scale_u8.view(torch.float8_e8m0fnu).to(torch.float32)
    values = torch.where(
        nz.unsqueeze(-1),
        (blocked / scale_f32.unsqueeze(-1)).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX),
        torch.zeros_like(blocked),
    ).to(torch.float8_e4m3fn)
    return values.view(*orig[:-1], orig[-1]), scale_u8


@torch.no_grad()
def dequant_mxfp8_rows_cuda(values: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    f32 = scales.view(torch.float8_e8m0fnu).to(torch.float32)
    return (
        values.to(torch.float32).view(*values.shape[:-1], values.shape[-1] // 32, 32) * f32.unsqueeze(-1)
    ).view(*values.shape)


def main():
    ap = argparse.ArgumentParser(description="Convert official Hy4-flash FP8 checkpoint to SM89 MXFP8 + FP8 Engram.")
    ap.add_argument("--src", type=Path, required=True, help="Path to official Tencent Hy4-flash FP8 checkpoint")
    ap.add_argument("--dst", type=Path, required=True, help="Output directory for SM89 FP8 checkpoint")
    ap.add_argument("--device", default="cuda:0", help="CUDA device for conversion (default: cuda:0)")
    ap.add_argument("--reuse-from", type=Path, default=None, help="Optional existing SM89 checkpoint to hardlink dense/Engram shards")
    ap.add_argument("--layers", default="1-41", help="Expert layer range, e.g. 1-41 (default: 1-41)")
    args = ap.parse_args()

    def wanted(layer_idx: int) -> bool:
        if "-" in args.layers:
            a, b = args.layers.split("-", 1)
            return int(a) <= layer_idx <= int(b)
        return layer_idx == int(args.layers)

    args.dst.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    t_all = time.time()

    idx = json.loads((args.src / "model.safetensors.index.json").read_text())
    wm: dict[str, str] = idx["weight_map"]

    expert_layers = sorted({
        int(m.group(1))
        for k in wm
        for m in [re.match(r"^model\.layers\.(\d+)\.mlp\.experts\.", k)]
        if m
    })
    engram_keys = sorted(k for k in wm if ".engram_layer.multi_head_embedding." in k and k.endswith(".weight"))

    special_keys = set(engram_keys)
    for L in expert_layers:
        for suf in ("gate_up_proj", "gate_up_proj_scale_inv", "down_proj", "down_proj_scale_inv"):
            special_keys.add(f"model.layers.{L}.mlp.experts.{suf}")
    dense_keys = sorted([k for k in wm if k not in special_keys])

    new_wm: dict[str, str] = {}
    new_wm.update(prepare_metadata_and_dense(args.src, args.dst, wm, dense_keys, args.reuse_from))
    metrics: dict[str, dict] = {"experts": {}, "engram": {}}

    # Phase 2: Routed experts -> per-expert MXFP8 (E4M3 + UE8M0 K/32)
    todo_layers = []
    for L in expert_layers:
        if not wanted(L):
            continue
        out_path = args.dst / f"model-experts-L{L:02d}.safetensors"
        ks = valid_expert_layer(out_path)
        if ks is not None:
            for k in ks:
                new_wm[k] = out_path.name
        else:
            todo_layers.append(L)

    print(f"[Phase 2-GPU] Converting {len(todo_layers)}/{len(expert_layers)} FP8 expert layers on {torch.cuda.get_device_name(device)}...", flush=True)

    def read_layer(L: int):
        k_gu = f"model.layers.{L}.mlp.experts.gate_up_proj"
        k_gs = f"model.layers.{L}.mlp.experts.gate_up_proj_scale_inv"
        k_dn = f"model.layers.{L}.mlp.experts.down_proj"
        k_ds = f"model.layers.{L}.mlp.experts.down_proj_scale_inv"
        with safe_open(str(args.src / wm[k_gu]), framework="pt", device="cpu") as f:
            gu, gs = f.get_tensor(k_gu), f.get_tensor(k_gs)
        with safe_open(str(args.src / wm[k_dn]), framework="pt", device="cpu") as f:
            dn, ds = f.get_tensor(k_dn), f.get_tensor(k_ds)
        return L, gu, gs, dn, ds

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        future = pool.submit(read_layer, todo_layers[0]) if todo_layers else None
        for pos, L in enumerate(todo_layers):
            started = time.time()
            _, gu, gs, dn, ds = future.result()
            if pos + 1 < len(todo_layers):
                future = pool.submit(read_layer, todo_layers[pos + 1])

            E = gu.shape[0]
            gate_w = torch.empty((E, 1536, 1536), dtype=torch.float8_e4m3fn)
            gate_s = torch.empty((E, 1536, 48), dtype=torch.uint8)
            up_w, up_s = torch.empty_like(gate_w), torch.empty_like(gate_s)
            down_w, down_s = torch.empty_like(gate_w), torch.empty_like(gate_s)

            cos_g = cos_u = cos_d = 0.0
            step = 32
            for e0 in range(0, E, step):
                e1 = min(e0 + step, E)
                gu32 = dequant_block_fp8_128_cuda(gu[e0:e1].to(device), gs[e0:e1].to(device))
                gw, gsc = quantize_mxfp8_rows_cuda(gu32[:, :1536].contiguous())
                uw, usc = quantize_mxfp8_rows_cuda(gu32[:, 1536:].contiguous())
                if e0 == 0:
                    cos_g = cos_cuda(gu32[0, :1536], dequant_mxfp8_rows_cuda(gw[0], gsc[0]))
                    cos_u = cos_cuda(gu32[0, 1536:], dequant_mxfp8_rows_cuda(uw[0], usc[0]))
                gate_w[e0:e1].copy_(gw, non_blocking=False)
                gate_s[e0:e1].copy_(gsc, non_blocking=False)
                up_w[e0:e1].copy_(uw, non_blocking=False)
                up_s[e0:e1].copy_(usc, non_blocking=False)
                del gu32, gw, gsc, uw, usc

                dn32 = dequant_block_fp8_128_cuda(dn[e0:e1].to(device), ds[e0:e1].to(device))
                dw, dsc = quantize_mxfp8_rows_cuda(dn32)
                if e0 == 0:
                    cos_d = cos_cuda(dn32[0], dequant_mxfp8_rows_cuda(dw[0], dsc[0]))
                down_w[e0:e1].copy_(dw, non_blocking=False)
                down_s[e0:e1].copy_(dsc, non_blocking=False)
                del dn32, dw, dsc

            assert cos_g > 0.995 and cos_u > 0.995 and cos_d > 0.995, (L, cos_g, cos_u, cos_d)

            tensors = {}
            for i in range(E):
                ep = f"model.layers.{L}.mlp.experts._e{i}"
                tensors[f"{ep}.gate_proj.weight"] = gate_w[i]
                tensors[f"{ep}.gate_proj.weight_scale"] = gate_s[i]
                tensors[f"{ep}.up_proj.weight"] = up_w[i]
                tensors[f"{ep}.up_proj.weight_scale"] = up_s[i]
                tensors[f"{ep}.down_proj.weight"] = down_w[i]
                tensors[f"{ep}.down_proj.weight_scale"] = down_s[i]

            out = args.dst / f"model-experts-L{L:02d}.safetensors"
            tmp = out.with_suffix(".safetensors.tmp")
            save_file(tensors, str(tmp), metadata={"format": "pt", "expert_format": "mxfp8_e8m0_k32"})
            tmp.replace(out)
            for k in tensors:
                new_wm[k] = out.name
            metrics["experts"][str(L)] = {
                "cos_gate": round(cos_g, 6),
                "cos_up": round(cos_u, 6),
                "cos_down": round(cos_d, 6),
            }
            print(
                f"  [GPU] Layer {L:02d}/41 ({pos+1}/{len(todo_layers)}) in {time.time()-started:.1f}s "
                f"-> {out.name} (cos g={cos_g:.6f} u={cos_u:.6f} d={cos_d:.6f})",
                flush=True,
            )
            del gu, gs, dn, ds, gate_w, gate_s, up_w, up_s, down_w, down_s, tensors

    # Phase 3: Stream-quantize or reuse Engram tables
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

    total_bytes = sum((args.dst / name).stat().st_size for name in sorted(set(new_wm.values())))
    (args.dst / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": total_bytes}, "weight_map": new_wm}, indent=2) + "\n"
    )
    (args.dst / "fp8_conversion_report.json").write_text(
        json.dumps(
            {
                "total_size_gb": round(total_bytes / 1e9, 3),
                "elapsed_s": round(time.time() - t_all, 1),
                "expert_format": "mxfp8_e8m0_k32",
                "engram_format": "FP8_E4M3_E8M0",
                "scale_group": 32,
                "metrics": metrics,
            },
            indent=2,
        )
        + "\n"
    )
    print(f"ALL DONE in {time.time() - t_all:.1f}s! Total size: {total_bytes/1e9:.2f} GB ({len(new_wm)} tensors)", flush=True)


if __name__ == "__main__":
    main()
