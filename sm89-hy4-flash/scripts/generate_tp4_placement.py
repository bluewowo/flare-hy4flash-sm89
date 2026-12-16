#!/usr/bin/env python3
"""Generate a rank-aware CUDA VMM flare.placement.json for ANY self-exported Hy4-Flash TP4 core.

Reads the core's SignedRank allocations, PreparedWeightCatalog tensor offsets,
and vision execution buffers directly from model.safetensors — no hardcoded
device-XX names or 165-specific SHA-256 digests.

Usage:
  python3 sm89-hy4-flash/scripts/generate_tp4_placement.py \
    --core /path/to/exported-core/model.safetensors \
    --profile fast-vision-600k \
    -o /path/to/flare.placement.json
"""

from __future__ import annotations

import argparse
import ctypes as ct
import hashlib
import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

MIB = 1 << 20
ALIGN_MIB = 2


def _load_libzstd():
    for name in ("libzstd.so.1", "libzstd.so"):
        try:
            lib = ct.CDLL(name)
            lib.ZSTD_decompress.argtypes = [ct.c_void_p, ct.c_size_t, ct.c_void_p, ct.c_size_t]
            lib.ZSTD_decompress.restype = ct.c_size_t
            return lib
        except OSError:
            continue
    raise RuntimeError("libzstd.so.1 not found; install libzstd (e.g. apt install libzstd1)")


def decompress_zstd(raw: bytes, decoded_nbytes: int) -> bytes:
    z = _load_libzstd()
    buf = ct.create_string_buffer(decoded_nbytes)
    n = z.ZSTD_decompress(buf, decoded_nbytes, raw, len(raw))
    if n != decoded_nbytes:
        raise RuntimeError(f"zstd decompress failed: got {n}, expected {decoded_nbytes}")
    return buf.raw


def load_proto_modules(proto_dir: Path | None = None):
    """Compile helios/proto/{core,runtime_core}.proto on the fly if not already cached."""
    if proto_dir is None:
        repo_root = Path(__file__).resolve().parents[2]
        proto_dir = repo_root / "helios/proto"
    core_proto = proto_dir / "core.proto"
    rt_proto = proto_dir / "runtime_core.proto"
    if not core_proto.is_file() or not rt_proto.is_file():
        raise FileNotFoundError(f"Missing proto files in {proto_dir}")

    key = hashlib.sha256(core_proto.read_bytes() + rt_proto.read_bytes()).hexdigest()[:12]
    cache_dir = Path(tempfile.gettempdir()) / f"flare_hy4_pb2_{key}"
    if not (cache_dir / "core_pb2.py").is_file() or not (cache_dir / "runtime_core_pb2.py").is_file():
        protoc = shutil.which("protoc")
        if not protoc:
            raise RuntimeError("protoc not found in PATH; install protobuf-compiler")
        tmp_dir = Path(tempfile.mkdtemp(prefix="flare_pb2_build_"))
        try:
            subprocess.run(
                [
                    protoc,
                    f"-I{proto_dir}",
                    f"--python_out={tmp_dir}",
                    str(rt_proto),
                    str(core_proto),
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            cache_dir.mkdir(parents=True, exist_ok=True)
            for fn in ("runtime_core_pb2.py", "core_pb2.py"):
                shutil.copy2(tmp_dir / fn, cache_dir / fn)
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

    if str(cache_dir) not in sys.path:
        sys.path.insert(0, str(cache_dir))
    import core_pb2  # type: ignore
    import runtime_core_pb2  # type: ignore

    return core_pb2, runtime_core_pb2


def inner_aligned_mib(start_bytes: int, end_bytes: int) -> tuple[int, int]:
    """Return the largest [start_mib, end_mib] 2 MiB-aligned interval strictly inside [start_bytes, end_bytes]."""
    step = ALIGN_MIB * MIB
    s = ((start_bytes + step - 1) // step) * ALIGN_MIB
    e = (end_bytes // step) * ALIGN_MIB
    if s >= e:
        raise ValueError(
            f"Byte span [{start_bytes}, {end_bytes}) is too small for 2 MiB-aligned inner range"
        )
    return s, e


def merge_ranges(ranges: list[tuple[int, int]]) -> list[list[int]]:
    if not ranges:
        return []
    ordered = sorted(ranges)
    merged: list[list[int]] = [[ordered[0][0], ordered[0][1]]]
    for s, e in ordered[1:]:
        if s <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e])
    return merged


def _read_rank_resource(orig_dir: Path, rank, rid: int, loc_map: dict) -> bytes:
    res = rank.resources[rid]
    loca = loc_map[res.stored.payload_id]
    with (orig_dir / loca.file).open("rb") as ff:
        hlen = int.from_bytes(ff.read(8), "little")
        h2 = json.loads(ff.read(hlen))
        ff.seek(h2[loca.tensor]["data_offsets"][0] + res.stored.offset, 1)
        raw = ff.read(res.stored.nbytes)
    return decompress_zstd(raw, res.decoded_nbytes)


def _find_vision_buffers(orig_dir: Path, rank, loc_map: dict, rt, weight_alloc_name: str) -> list[tuple[str, int]]:
    """Semantically locate cold vision-only / non-decode device buffers (pixel values + vision feature arena)."""
    found: list[tuple[str, int]] = []
    seen: set[str] = set()
    alloc_by_name = {a.name: a for a in rank.allocations}

    # 1. Exact execution buffer for vision pixel values (typically 48 MiB)
    for buf in rank.execution.buffers:
        alloc_name = buf.reference.allocation if buf.HasField("reference") else ""
        if buf.name == "vision_pixel_values" and alloc_name in alloc_by_name:
            al = alloc_by_name[alloc_name]
            if al.memory == 0 and not al.HasField("sizing") and al.HasField("address") and al.nbytes % (ALIGN_MIB * MIB) == 0:
                found.append((al.name, al.nbytes // MIB))
                seen.add(al.name)

    # 2. Vision feature window arena (typically 96 MiB): referenced by vision* graphs,
    #    NOT referenced by speculative* / decode* graphs, fixed Device allocation, not weights.
    candidates = [
        al
        for al in rank.allocations
        if al.memory == 0
        and not al.HasField("sizing")
        and al.HasField("address")
        and al.name != weight_alloc_name
        and al.name not in seen
        and 64 * MIB <= al.nbytes <= 256 * MIB
        and al.nbytes % (ALIGN_MIB * MIB) == 0
    ]
    if candidates:
        vision_refs: set[str] = set()
        decode_refs: set[str] = set()
        for g in rank.graphs:
            is_vis = g.name.startswith("vision")
            is_dec = g.name.startswith(("speculative", "decode", "mixed"))
            if not (is_vis or is_dec):
                continue
            raw = _read_rank_resource(orig_dir, rank, g.resource, loc_map)
            off = 0
            for _ in range(g.node_count):
                sz = int.from_bytes(raw[off : off + 4], "little")
                off += 4
                n = rt.Node()
                n.ParseFromString(raw[off : off + sz])
                off += sz
                if not n.HasField("kernel"):
                    continue
                for arg in n.kernel.arguments:
                    if len(arg.data) >= 8:
                        addr = int.from_bytes(arg.data[:8], "little")
                        for al in candidates:
                            if al.address <= addr < al.address + al.nbytes:
                                if is_vis:
                                    vision_refs.add(al.name)
                                if is_dec:
                                    decode_refs.add(al.name)
        for al in candidates:
            if al.name in vision_refs and al.name not in decode_refs:
                found.append((al.name, al.nbytes // MIB))
                seen.add(al.name)

    return found


def generate_placement(
    core_path: Path,
    profile: str,
    include_vision_buffers: bool = True,
    proto_dir: Path | None = None,
) -> list[dict]:
    if profile not in ("v2-dma", "fast-vision-600k", "fast-vision", "max-kv"):
        raise ValueError(f"Unsupported profile: {profile}")

    c, rt = load_proto_modules(proto_dir)
    orig_dir = core_path.parent
    with core_path.open("rb") as fp:
        hlen = struct.unpack("<Q", fp.read(8))[0]
        header = json.loads(fp.read(hlen))
        tail = fp.read()

    a, b = header["flare.manifest"]["data_offsets"]
    manifest = c.ProtectedCore.FromString(tail[a:b])
    la, lb = header["flare.locations"]["data_offsets"]
    loc_map = {x.payload_id: x for x in c.LocationSet.FromString(tail[la:lb]).locations}

    rank_plans: list[dict] = []
    per_rank_vis_bufs: dict[int, list[tuple[str, int]]] = {}

    for sr in sorted(manifest.ranks, key=lambda x: x.rank):
        rank = c.RankBody.FromString(sr.body)
        if rank.HasField("compressed_prepared_weights") and rank.compressed_prepared_weights.decoded_nbytes:
            comp = rank.compressed_prepared_weights
            cat = c.PreparedWeightCatalog.FromString(decompress_zstd(comp.zstd, comp.decoded_nbytes))
        else:
            cat = rank.prepared_weights

        if not cat.views:
            raise RuntimeError(f"Rank {sr.rank} has no PreparedWeightCatalog views")

        by_name = {v.name: v for v in cat.views}
        emb = by_name.get("weights.embedding")
        if emb is None:
            raise RuntimeError(f"Rank {sr.rank}: weights.embedding not found in PreparedWeightCatalog")
        weight_alloc = rank.allocations[emb.allocation]
        if weight_alloc.nbytes % (ALIGN_MIB * MIB) != 0:
            raise RuntimeError(f"Rank {sr.rank}: weight allocation {weight_alloc.name} not 2 MiB aligned")

        ranges: list[tuple[int, int]] = []
        # 1. Token embedding (cold lookup per step; sharded 177 MiB/rank on TP4)
        ranges.append(inner_aligned_mib(emb.offset, emb.offset + emb.nbytes))

        # 2. Vision weights span depending on profile
        pos_embed = by_name.get("weights.vision['pos_embed']")
        if pos_embed is None:
            raise RuntimeError(f"Rank {sr.rank}: weights.vision['pos_embed'] not found")
        if pos_embed.allocation != emb.allocation:
            raise RuntimeError(f"Rank {sr.rank}: vision weights live in a different allocation than embedding")

        vis_start = pos_embed.offset
        if profile == "fast-vision":
            vis_end = pos_embed.offset + pos_embed.nbytes
        elif profile == "fast-vision-600k":
            conv2 = by_name.get("weights.vision['conv2_w']")
            if conv2 is None:
                raise RuntimeError(f"Rank {sr.rank}: weights.vision['conv2_w'] not found")
            vis_end = conv2.offset + conv2.nbytes
        else:  # max-kv
            vis_views = [v for v in cat.views if v.name.startswith("weights.vision[") and v.allocation == emb.allocation]
            vis_end = max(v.offset + v.nbytes for v in vis_views)

        # Allow the starting edge to align cleanly on 2 MiB boundary when pos_embed sits just past a 2 MiB boundary
        # (patch_b is ~3 KiB right before pos_embed at 40228.002 MiB, also vision-only).
        patch_w = by_name.get("weights.vision['patch_w']")
        if patch_w is not None and patch_w.allocation == emb.allocation and patch_w.offset < vis_start:
            vis_start = min(vis_start, patch_w.offset)
        ranges.append(inner_aligned_mib(vis_start, vis_end))

        merged = merge_ranges(ranges)
        rank_plans.append(
            {
                "rank": int(sr.rank),
                "allocation": weight_alloc.name,
                "size_mib": int(weight_alloc.nbytes // MIB),
                "host_ranges_mib": merged,
            }
        )

        if include_vision_buffers:
            per_rank_vis_bufs[int(sr.rank)] = _find_vision_buffers(orig_dir, rank, loc_map, rt, weight_alloc.name)

    plans = list(rank_plans)
    if include_vision_buffers and per_rank_vis_bufs:
        # Collapse identical vision buffer specs across all ranks into shared entries; otherwise emit per-rank entries.
        unique_sets = {tuple(v) for v in per_rank_vis_bufs.values()}
        if len(unique_sets) == 1:
            for name, size_mib in next(iter(unique_sets)):
                plans.append({"allocation": name, "size_mib": int(size_mib), "host_ranges_mib": [[0, int(size_mib)]]})
        else:
            for r, items in sorted(per_rank_vis_bufs.items()):
                for name, size_mib in items:
                    plans.append(
                        {"rank": r, "allocation": name, "size_mib": int(size_mib), "host_ranges_mib": [[0, int(size_mib)]]}
                    )

    return plans


def format_placement_json(plans: list[dict]) -> str:
    lines = ["["]
    for i, item in enumerate(plans):
        comma = "," if i + 1 < len(plans) else ""
        lines.append("  " + json.dumps(item, separators=(", ", ": ")) + comma)
    lines.append("]\n")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--core", required=True, type=Path, help="Path to exported TP4 core model.safetensors")
    parser.add_argument(
        "--profile",
        default="v2-dma",
        choices=("v2-dma", "fast-vision-600k", "fast-vision", "max-kv"),
        help="VMM offload profile (v2-dma: full ~890 MiB vision offload for 661K KV with 27-block DMA prefetch; fast-vision-600k / fast-vision / max-kv)",
    )
    parser.add_argument("-o", "--output", type=Path, help="Write JSON to this path (default: stdout)")
    parser.add_argument("--no-vision-buffers", action="store_true", help="Do not offload 48/96 MiB vision scratch buffers")
    parser.add_argument("--proto-dir", type=Path, default=None, help="Directory containing core.proto & runtime_core.proto")
    args = parser.parse_args()

    plans = generate_placement(
        args.core,
        args.profile,
        include_vision_buffers=not args.no_vision_buffers,
        proto_dir=args.proto_dir,
    )
    text = format_placement_json(plans)

    # Summarize per-rank offload MiB and estimated KV gain (~124.3 tokens/MiB on TP4 FP8)
    ranks = sorted({p["rank"] for p in plans if "rank" in p})
    shared_mib = sum(e - s for p in plans if "rank" not in p for s, e in p["host_ranges_mib"])
    per_rank = {
        r: shared_mib + sum(e - s for p in plans if p.get("rank") == r for s, e in p["host_ranges_mib"])
        for r in ranks
    }
    min_mib = min(per_rank.values()) if per_rank else shared_mib
    est_kv_gain = int(min_mib * 124.3)
    host_ram_gib = (sum(per_rank.values()) / 1024.0) if per_rank else (shared_mib * 4 / 1024.0)

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text)
        sha = hashlib.sha256(text.encode()).hexdigest()
        print(
            f"Wrote {args.output} (profile={args.profile}, sha256={sha[:16]}...)\n"
            f"  Per-rank offload: {per_rank} MiB (total host RAM: {host_ram_gib:.2f} GiB)\n"
            f"  Estimated GPU KV gain: +{est_kv_gain:,} tokens",
            file=sys.stderr,
        )
    else:
        sys.stdout.write(text)


if __name__ == "__main__":
    main()
