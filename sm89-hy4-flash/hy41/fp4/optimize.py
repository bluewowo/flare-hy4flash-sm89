#!/usr/bin/env python3
"""Apply graph optimizations to a locally signed Hy4.1-Flash MXFP4 TP2 core.

Compile persistent DSA logits from the same FlashInfer source as the export.
Stage vision blocks through a double buffer and overlap independent paths in
the single-request three-row verification graph. Re-sign the modified graphs
with the original development publisher and hardlink unchanged payloads.

Usage:
  python3 sm89-hy4-flash/hy41/fp4/optimize.py \
    --core /path/to/exported-core/model.safetensors \
    --out /path/to/exported-core-opt \
    --signing-key /path/to/development-signing-key.pem \
    --flashinfer /path/to/patched-flashinfer
"""

from __future__ import annotations

import argparse
import json
import os
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR.parents[1] / "scripts"))

from generate_tp4_placement import decompress_zstd, load_proto_modules
from optimize_tp4_core import (
    compile_persistent_dsa_cubin,
    compress_zstd,
    digest,
    disjoint_ranges,
    elf_text,
    find_unreferenced_scratch_pool,
    sig_msg,
    update_payload,
    write_st,
)

U = 1 << 20


def compile_compactbf_cubin(rank_id: int, rows: list[tuple[str, int, int]], work_dir: Path) -> bytes:
    assert len(rows) == 126
    assert all(nb % 4096 == 0 and st % 256 == 0 for _, st, nb in rows)
    tables = (
        "#define NMAT 126\n"
        "__constant__ unsigned long long offsets[NMAT]={" + ",".join(f"{st}ull" for _, st, _ in rows) + "};\n"
        "__constant__ unsigned tiles[NMAT]={" + ",".join(str(nb // 4096) for _, _, nb in rows) + "};\n"
    )
    compact_src = (SCRIPT_DIR / "decode/compact.cu").read_text()
    cu_src = (
        (SCRIPT_DIR / "decode/live.cuh").read_text()
        + compact_src[compact_src.index("#include") :]
        + tables
        + (SCRIPT_DIR / "decode/transform.cuh").read_text()
    )
    cu_path = work_dir / f"live{rank_id}.cu"
    cubin_path = work_dir / f"live{rank_id}.cubin"
    cu_path.write_text(cu_src)
    cmd = [
        "nvcc",
        "-arch=sm_89",
        "-cubin",
        "-O3",
        "-Xptxas=-v",
        str(cu_path),
        "-o",
        str(cubin_path),
    ]
    subprocess.run(cmd, check=True)
    print(f"  [nvcc rank {rank_id}] compiled {cubin_path.name} ({cubin_path.stat().st_size} bytes)")
    return cubin_path.read_bytes()


def validate_tiles(orig_dir, rank, loc_map, rows, arena):
    """Each warp can store up to 31 exception words in a 4 KiB tile."""
    import numpy as np

    slices = {x.destination_offset: x.source.slice for x in rank.initializers if x.allocation == arena}
    for name, offset, nbytes in rows:
        src = slices[offset]
        if src.nbytes != nbytes:
            raise ValueError(f"Unexpected initializer for {name}")
        location = loc_map[src.payload_id]
        with (orig_dir / location.file).open("rb") as f:
            header = json.loads(f.read(int.from_bytes(f.read(8), "little")))
            f.seek(header[location.tensor]["data_offsets"][0] + src.offset, 1)
            words = np.fromfile(f, dtype="<u2", count=nbytes // 2)
        if words.nbytes != nbytes:
            raise ValueError(f"Short weight read for {name}")
        exceptions = (words.reshape(-1, 32, 8) & 0x7800) != 0x3800
        if exceptions.any(axis=2).all(axis=1).any():
            raise ValueError(f"Too many BF16 exceptions for a warp in {name}")


def optimize_core(
    orig_core_path: Path,
    dest_dir: Path,
    signing_key_path: Path,
    flashinfer_root: Path | None = None,
    dsa_cubin_path: Path | None = None,
    cuda_device: int = 0,
    proto_dir: Path | None = None,
    short8: bool = False,
) -> Path:
    from ignition.signing import load_key  # noqa: WPS433

    if not __debug__:
        raise RuntimeError("Graph validation requires Python assertions")
    c, rt = load_proto_modules(proto_dir)
    if not __debug__:
        raise RuntimeError("Graph checks require Python assertions")

    def split_graph(raw: bytes, node_count: int, edge_count: int):
        off = 0
        ns, es = [], []
        for cnt, typ, out_l in ((node_count, rt.Node, ns), (edge_count, rt.Edge, es)):
            for _ in range(cnt):
                sz = struct.unpack_from("<I", raw, off)[0]
                off += 4
                out_l.append(typ.FromString(raw[off : off + sz]))
                off += sz
        assert off == len(raw)
        return ns, es

    with tempfile.TemporaryDirectory() as build:
        reload_path = Path(build) / "reload.cubin"
        subprocess.run(
            [
                "nvcc",
                "-arch=sm_89",
                "-O3",
                "-cubin",
                str(SCRIPT_DIR / "decode/reload.cu"),
                "-o",
                str(reload_path),
            ],
            check=True,
        )
        reload_cubin = reload_path.read_bytes()
    orig_dir = orig_core_path.parent
    if not orig_core_path.is_file():
        raise FileNotFoundError(f"Core manifest not found: {orig_core_path}")
    if orig_dir.resolve() == dest_dir.resolve():
        raise ValueError("--out must be a different directory than the source core")

    ref_text: dict[str, bytes] | None = None
    persist_cubin: bytes | None = None
    if dsa_cubin_path is not None:
        persist_cubin = dsa_cubin_path.read_bytes()
    elif flashinfer_root is not None:
        ref_cubin, persist_cubin = compile_persistent_dsa_cubin(flashinfer_root, device=cuda_device)
        ref_text = elf_text(ref_cubin)
    else:
        raise ValueError("Expected the patched FlashInfer source or a matching DSA cubin")

    if dest_dir.resolve().is_relative_to(orig_dir.resolve()):
        raise ValueError("Place the optimized core outside the raw core directory")
    dest_dir.mkdir(parents=True, exist_ok=False)
    for root, _dirs, files in os.walk(orig_dir):
        rel = Path(root).relative_to(orig_dir)
        (dest_dir / rel).mkdir(parents=True, exist_ok=True)
        for fn in files:
            if rel == Path(".") and fn == "model.safetensors":
                continue
            os.link(Path(root) / fn, dest_dir / rel / fn)

    with orig_core_path.open("rb") as fp:
        hlen = struct.unpack("<Q", fp.read(8))[0]
        h = json.loads(fp.read(hlen))
        pos = fp.tell()
        full_tail = fp.read()

    def get_key(k: str) -> bytes:
        a, b = h[k]["data_offsets"]
        return full_tail[a:b]

    m = c.ProtectedCore.FromString(get_key("flare.manifest"))
    locations = c.LocationSet.FromString(get_key("flare.locations"))
    loc_map = {x.payload_id: x for x in locations.locations}

    key = load_key(signing_key_path)
    pub = key.public_key()
    if digest(pub.public_bytes_raw()) != m.signer:
        raise RuntimeError(
            "Signing key does not match the local publisher. "
            "pass the same development-signing-key.pem used during `ignition export`."
        )

    deploy = m.deployments[0]
    dep = c.DeploymentBody.FromString(deploy.body)
    core = c.CoreBody.FromString(m.core_body)

    def read_res(rank, rid: int) -> bytes:
        res = rank.resources[rid]
        loca = loc_map[res.stored.payload_id]
        with (orig_dir / loca.file).open("rb") as ff:
            h2 = json.loads(ff.read(int.from_bytes(ff.read(8), "little")))
            ff.seek(h2[loca.tensor]["data_offsets"][0] + res.stored.offset, 1)
            raw = ff.read(res.stored.nbytes)
        return decompress_zstd(raw, res.decoded_nbytes)

    def encoded(o) -> bytes:
        b = o.SerializeToString()
        return struct.pack("<I", len(b)) + b

    for sr in m.ranks:
        rank = c.RankBody.FromString(sr.body)
        changes: dict[int, bytes] = {}

        fids = [
            i for i, fn in enumerate(rank.functions) if fn.symbol == "_sm89_contiguous_logits_tiled_q_kernel"
        ]
        if len(fids) != 1:
            raise RuntimeError(f"Rank {sr.rank}: expected 1 DSA logits function, found {fids}")
        mod = next(md for md in rank.modules if md.name == rank.functions[fids[0]].module)
        if mod.globals or sum(x.cubin == mod.cubin for x in rank.modules) != 1:
            raise RuntimeError(f"Rank {sr.rank}: DSA module has unexpected globals or shared cubin")
        old_cubin = read_res(rank, mod.cubin)
        if ref_text is not None:
            if elf_text(old_cubin) != ref_text:
                raise RuntimeError(
                    f"Rank {sr.rank}: exported DSA cubin .text differs from local reference build "
                    "(check the Triton version and source revision)"
                )
        elif elf_text(old_cubin).keys() != elf_text(persist_cubin).keys():
            raise RuntimeError(f"Rank {sr.rank}: DSA cubin symbol mismatch")
        changes[mod.cubin] = persist_cubin

        dsa_total = 0
        dec_counts = [0, 0, 0]  # shared_expert, attn_gate, moe_router
        vis_dma_patched = 0

        # 27-block double-buffered Vision DMA prefetch (w_arena -> scratch_pool[end-66M..end-2M])
        import numpy as np  # noqa: WPS433

        U = 1 << 20
        cat = (
            c.PreparedWeightCatalog.FromString(
                decompress_zstd(
                    rank.compressed_prepared_weights.zstd, rank.compressed_prepared_weights.decoded_nbytes
                )
            )
            if rank.HasField("compressed_prepared_weights")
            and rank.compressed_prepared_weights.decoded_nbytes
            else rank.prepared_weights
        )
        emb_v = next((v for v in cat.views if v.name == "weights.embedding"), None)
        if emb_v is not None:
            w_arena = rank.allocations[emb_v.allocation]
            # Select the largest fixed scratch arena outside the weights.
            s_cands = [
                a
                for a in rank.allocations
                if a.memory == 0
                and not a.HasField("sizing")
                and a.HasField("address")
                and a.name != w_arena.name
                and a.nbytes >= 256 * U
            ]
            if s_cands:
                s_arena = max(s_cands, key=lambda a: a.nbytes)
                if short8:
                    # Extend into the reserved address gap. Vision DMA uses the added 66 MiB.
                    assert s_arena.name == "device-20" and s_arena.nbytes == 500 * U
                    following = [a.address for a in rank.allocations if a.address > s_arena.address]
                    assert following and min(following) >= s_arena.address + 566 * U
                    s_arena.nbytes = 566 * U
                vis_spans = []
                for j in range(27):
                    layer = sorted(
                        [
                            (v.offset, v.offset + v.nbytes, v.name)
                            for v in cat.views
                            if v.name.startswith(f"weights.vision['blocks'][{j}]")
                            and v.allocation == emb_v.allocation
                        ]
                    )
                    if len(layer) != 12:
                        vis_spans = []
                        break
                    st_v, en_v = layer[0][0], layer[-1][1]
                    assert en_v - st_v < 30 * U and st_v % 256 == 0
                    vis_spans.append((w_arena.address + st_v, w_arena.address + en_v, layer))

                if len(vis_spans) == 27:
                    pos_buf = (s_arena.nbytes // U - 66) * U
                    lo_v, hi_v = vis_spans[0][0], vis_spans[-1][1]
                    for g in rank.graphs:
                        if not g.name.startswith("vision"):
                            continue
                        raw = read_res(rank, g.resource)
                        off = 0
                        ns_v = []
                        for _ in range(g.node_count):
                            sz = int.from_bytes(raw[off : off + 4], "little")
                            off += 4
                            n_v = rt.Node()
                            n_v.ParseFromString(raw[off : off + sz])
                            off += sz
                            ns_v.append(n_v)
                        es_v = []
                        for _ in range(g.edge_count):
                            sz = int.from_bytes(raw[off : off + 4], "little")
                            off += 4
                            e_v = rt.Edge()
                            e_v.ParseFromString(raw[off : off + sz])
                            off += sz
                            es_v.append(e_v)
                        assert off == len(raw) and len(es_v) == len(ns_v) - 1
                        ptrs_arr = np.ndarray(len(raw) - 7, "<u8", buffer=raw, strides=(1,))
                        hits = (
                            ptrs_arr[
                                (ptrs_arr >= s_arena.address) & (ptrs_arr < s_arena.address + s_arena.nbytes)
                            ]
                            - s_arena.address
                        )
                        assert not len(hits) or max(hits) < (pos_buf if short8 else pos_buf - 30 * U)
                        seen = [[] for _ in vis_spans]
                        for idx_n, n_v in enumerate(ns_v):
                            if not n_v.HasField("kernel"):
                                continue
                            for arg in n_v.kernel.arguments:
                                buf = bytearray(arg.data)
                                for o in range(0, len(buf) - 7, 4):
                                    x = struct.unpack_from("<Q", buf, o)[0]
                                    if lo_v <= x < hi_v:
                                        jb = next(
                                            k for k, (l_b, h_b, _) in enumerate(vis_spans) if l_b <= x < h_b
                                        )
                                        st_b, _en_b, layer_b = vis_spans[jb]
                                        assert x - w_arena.address in [v[0] for v in layer_b]
                                        seen[jb].append((idx_n, x))
                                        dest_p = s_arena.address + pos_buf + (jb % 2) * 32 * U + x - st_b
                                        struct.pack_into("<Q", buf, o, dest_p)
                                arg.data = bytes(buf)
                        last_use = []
                        insertions: dict[int, list] = {}
                        for jb, (st_b, en_b, views_b) in enumerate(vis_spans):
                            hj = seen[jb]
                            assert {x - w_arena.address for _, x in hj} == {v[0] for v in views_b}
                            first_u = min(idx_n for idx_n, _ in hj)
                            last_use.append(max(idx_n for idx_n, _ in hj))
                            cp = rt.Node()
                            cp.copy.source.allocation = w_arena.name
                            cp.copy.source.offset = st_b - w_arena.address
                            cp.copy.destination.allocation = s_arena.name
                            cp.copy.destination.offset = pos_buf + (jb % 2) * 32 * U
                            cp.copy.nbytes = en_b - st_b
                            insertions.setdefault(1 if jb < 2 else last_use[jb - 2] + 1, []).append(
                                (cp, first_u)
                            )
                        orig_idx = {}
                        moved = []
                        extra = []
                        for idx_n, n_v in enumerate(ns_v):
                            for cp, first_u in insertions.get(idx_n, []):
                                extra.append((idx_n - 1, len(moved), first_u))
                                moved.append(cp)
                            orig_idx[idx_n] = len(moved)
                            moved.append(n_v)
                        e2 = [(orig_idx[e_v.source], orig_idx[e_v.destination]) for e_v in es_v]
                        for prev_u, cp_id, first_u in extra:
                            e2.extend([(orig_idx[prev_u], cp_id), (cp_id, orig_idx[first_u])])
                        assert all(u < v for u, v in e2)
                        new_edges = [rt.Edge(source=u, destination=v, data=bytes(8)) for u, v in sorted(e2)]
                        g.node_count = len(moved)
                        g.edge_count = len(new_edges)
                        changes[g.resource] = b"".join(encoded(n) for n in moved + new_edges)
                        vis_dma_patched += 1

        for g in rank.graphs:
            if g.name.startswith("prefill"):
                raw = read_res(rank, g.resource)
                off = 0
                ns = []
                for _ in range(g.node_count):
                    sz = int.from_bytes(raw[off : off + 4], "little")
                    off += 4
                    n = rt.Node()
                    n.ParseFromString(raw[off : off + sz])
                    off += sz
                    ns.append(n)
                syms = [rank.functions[n.kernel.function].symbol if n.HasField("kernel") else "" for n in ns]

                def ptr(i: int, j: int = 0) -> bytes:
                    return ns[i].kernel.arguments[j].data[:8]

                cnt = 0
                for i, s in enumerate(syms):
                    if s != "_sm89_contiguous_logits_tiled_q_kernel":
                        continue
                    K = ns[i].kernel
                    assert K.shared == 12288 and list(K.block) == [128, 1, 1] and K.grid[1] == 256
                    assert (
                        syms[i - 1] == "_gather_shared_paged_supertile_kernel" and "TiledTopk" in syms[i + 1]
                    )
                    assert (
                        ptr(i - 1, 6) == ptr(i, 5)
                        and ptr(i - 1, 2) == ptr(i + 1, 7)
                        and ptr(i, 6) == ptr(i + 1, 0)
                    )
                    assert int.from_bytes(ptr(i - 1, 9), "little") * 64 == int.from_bytes(
                        ptr(i + 1, 16), "little"
                    )
                    assert [int.from_bytes(a.data, "little") for a in K.arguments[7:11]] == [
                        2048,
                        16,
                        128,
                        K.grid[0] * 4,
                    ]
                    K.grid[1] = 16
                    cnt += 1
                if cnt > 0:
                    dsa_total += cnt
                    changes[g.resource] = b"".join(encoded(n) for n in ns) + raw[off:]

            elif g.name == "speculative1x3":
                raw = read_res(rank, g.resource)
                off = 0
                ns = []
                for _ in range(g.node_count):
                    sz = int.from_bytes(raw[off : off + 4], "little")
                    off += 4
                    n = rt.Node()
                    n.ParseFromString(raw[off : off + sz])
                    off += sz
                    ns.append(n)
                edges: set[tuple[int, int]] = set()
                for j in range(g.edge_count):
                    sz = int.from_bytes(raw[off : off + 4], "little")
                    off += 4
                    e = rt.Edge()
                    e.ParseFromString(raw[off : off + sz])
                    off += sz
                    assert e.source == j and e.destination == j + 1 and e.data == bytes(8)
                    edges.add((j, j + 1))
                assert off == len(raw)

                syms = [rank.functions[n.kernel.function].symbol if n.HasField("kernel") else "" for n in ns]

                def args(i: int):
                    return ns[i].kernel.arguments

                def ptr(i: int, j: int = 0) -> bytes:
                    return args(i)[j].data[:8]

                def replace_ptr(i: int, orig: bytes, dest: bytes):
                    n_rep = 0
                    for a in args(i):
                        if a.data[:8] == orig:
                            a.data = dest + a.data[8:]
                            n_rep += 1
                    assert n_rep > 0

                pool = find_unreferenced_scratch_pool(rank, ns)

                def slot(idx: int) -> bytes:
                    return struct.pack("<Q", pool.address + 65536 * idx)

                def fork(first: int, last: int, join: int):
                    # A nested fork starts at the predecessor of the existing branch.
                    predecessors = [u for u, v in edges if v == first]
                    assert len(predecessors) == 1
                    edges.remove((last, last + 1))
                    edges.add((predecessors[0], last + 1))
                    edges.add((last, join))

                for i, s in enumerate(syms):
                    if "Sm89DecodeFc1Kernel" not in s:
                        continue
                    j = i - 8
                    assert pool.name == ("device-20" if short8 else "device-21")
                    assert "Pointwise" in syms[j + 1] and "fused_add" in syms[i + 3]
                    assert (
                        ptr(j) == ptr(j + 3) == ptr(j + 5)
                        and ptr(j, 3) == ptr(j + 1)
                        and ptr(j + 1, 2) == ptr(j + 2)
                    )
                    assert ptr(j + 2, 3) == ptr(i + 3, 1)
                    addr = int.from_bytes(ptr(j), "little")
                    assert not any(
                        -131072 <= int.from_bytes(a.data[:8], "little") - addr < 18432
                        and not (l in (j + 3, j + 5) and a.data[:8] == ptr(j))
                        for l in range(j + 3, i + 3)
                        for a in args(l)
                        if len(a.data) >= 8
                    )
                    for v, u, t in [
                        (ptr(j, 3), slot(1), [j, j + 1]),
                        (ptr(j + 1, 2), slot(2), [j + 1, j + 2]),
                        (ptr(j + 2, 3), slot(3), [j + 2, i + 3]),
                    ]:
                        for l in t:
                            replace_ptr(l, v, u)
                    fork(j, j + 2, i + 3)
                    dec_counts[0] += 1
                    # Run the two BF16 routing kernels alongside the SIMT projection.
                    r = j + 3
                    top = r + 1
                    proj = r + 2
                    assert (
                        "SmallNGemvKernel" in syms[r]
                        and list(ns[r].kernel.grid) == [512, 1, 1]
                        and ptr(r, 3) == ptr(top)
                    )
                    assert syms[top] == "_route_topk_kernel" and list(ns[top].kernel.grid) == [3, 1, 1]
                    assert "SmallNMxfp8GemvKernel" in syms[proj] and list(ns[proj].kernel.grid) == [768, 1, 1]
                    assert (
                        len(args(proj)) == 7
                        and ptr(proj, 3) == ptr(proj + 1)
                        and ptr(top, 2) == ptr(proj + 2)
                    )
                    assert disjoint_ranges(
                        [(int.from_bytes(ptr(proj, 3), "little"), 9216)],
                        [(int.from_bytes(ptr(top, k), "little"), 192) for k in (2, 3)],
                    )
                    for node, arg, index in ((r, 3, 4), (top, 0, 4), (top, 1, 5)):
                        field = args(node)[arg]
                        assert len(field.data) in (8, 16)
                        field.data = slot(index) + field.data[8:]
                    fork(r, top, proj + 1)
                    dec_counts[2] += 1

                for i, s in enumerate(syms):
                    # Gate overlap is qualified only for the four-slot scratch layout.
                    if short8 or "bf16_gemv" not in s or i == 0:
                        continue
                    out_p = ptr(i, 3)
                    consumer = None
                    for k_idx in range(i + 1, min(len(syms), i + 25)):
                        if "mul_sigmoid" in syms[k_idx] and any(
                            a.data[:8] == out_p for a in args(k_idx) if len(a.data) >= 8
                        ):
                            consumer = k_idx
                            break
                    if consumer is None or consumer <= i + 1:
                        continue
                    join = consumer
                    reads = {
                        l
                        for l in range(i + 1, join)
                        if any(a.data[:8] == ptr(i) for a in args(l) if len(a.data) >= 8)
                    }
                    addr = int.from_bytes(ptr(i), "little")
                    if any(
                        -131072 <= int.from_bytes(a.data[:8], "little") - addr < 18432
                        and not (l in reads and a.data[:8] == ptr(i))
                        for l in range(i + 1, join)
                        for a in args(l)
                        if len(a.data) >= 8
                    ):
                        continue
                    if any(
                        ptr(l, j_a) == out_p
                        for l in range(i + 1, consumer)
                        for j_a, a in enumerate(args(l))
                        if len(a.data) >= 8
                    ):
                        continue
                    replace_ptr(i, out_p, slot(6))
                    replace_ptr(consumer, out_p, slot(6))
                    fork(i, i, join)
                    dec_counts[1] += 1

                edge_objs = [
                    rt.Edge(source=u, destination=v, data=bytes(8))
                    for u, v in sorted(edges, key=lambda e: (e[1], e[0]))
                ]
                g.node_count = len(ns)
                g.edge_count = len(edge_objs)
                changes[g.resource] = b"".join(encoded(n) for n in ns) + b"".join(
                    encoded(e) for e in edge_objs
                )

        print(
            f"Rank {sr.rank}: dsa_patched={dsa_total}, vision_dma={vis_dma_patched}, "
            f"decode_overlaps(shared={dec_counts[0]}, attn_gate={dec_counts[1]}, moe_route={dec_counts[2]})",
            flush=True,
        )

        if vis_dma_patched != 4:
            raise RuntimeError(f"Rank {sr.rank} expected four vision DMA graphs")
        if dec_counts[0] != 41 or dec_counts[2] != 41:
            raise RuntimeError(f"Rank {sr.rank} missing shared expert or router overlap")
        if dsa_total == 0:
            raise RuntimeError(f"Rank {sr.rank} did not match any DSA nodes")

        from overlay41 import overlay

        overlay(rank, cat, rt, changes, read_res, encoded, sr.rank, reload_cubin, short8=short8)
        vs = cat.views
        w_arena = next(a for a in rank.allocations if a.name == ("device-39" if short8 else "device-37"))
        lo_d = next(
            v.offset for v in vs if v.name == "weights.draft.layers[0].attention['qkv_a'].weight.values"
        )
        g_spec = next(g for g in rank.graphs if g.name == "speculative1x3")
        work_dir = dest_dir.parent

        def get_graph_bytes(g):
            return changes[g.resource] if g.resource in changes else read_res(rank, g.resource)

        COMPACT_SHAPES = {
            (8192, 3072, 128, 1): ("bf4100", 30),
            (8192, 1024, 256, 2): ("bf4101", 30),
            (3072, 8192, 256, 1): ("bf4102", 30),
            (4096, 3072, 64, 1): ("bf4103", 12),
            (4096, 1024, 128, 1): ("bf4104", 12),
            (3072, 4096, 256, 1): ("bf4105", 12),
        }
        bf_rows = []
        for layer_i in range(42):
            for proj in ("q_b", "gate", "o_proj"):
                vname = f"weights.layers[{layer_i}].attention['{proj}']"
                v = next(x for x in vs if x.name == vname)
                assert v.dtype == "bfloat16", f"{vname} dtype={v.dtype}"
                assert (
                    354 * U <= v.offset and v.offset + v.nbytes < lo_d
                ), f"{vname} offset {v.offset/U:.2f} out of range"
                bf_rows.append((vname, v.offset, v.nbytes))
        assert len(bf_rows) == 126
        validate_tiles(orig_dir, rank, loc_map, bf_rows, w_arena.name)
        expected_addrs = {w_arena.address + st for _, st, _ in bf_rows}
        live_cubin = compile_compactbf_cubin(sr.rank, bf_rows, work_dir)

        res_bf = len(rank.resources)
        res_bf_obj = rank.resources.add()
        res_bf_obj.CopyFrom(rank.resources[0])
        res_bf_obj.resource_id = 30000 + sr.rank * 1000 + res_bf
        assert len({x.resource_id for x in rank.resources}) == len(rank.resources)
        rank.modules.add(name="three-rows", cubin=res_bf)
        changes[res_bf] = live_cubin

        z_spec = get_graph_bytes(g_spec)
        ns, es = split_graph(z_spec, g_spec.node_count, g_spec.edge_count)
        covered_addrs = set()
        old_to_new_fid = {}
        shape_counts = {}
        for nd in ns:
            if not nd.HasField("kernel"):
                continue
            k = nd.kernel
            if len(k.arguments) != 11:
                continue
            fn_obj = rank.functions[k.function]
            if list(fn_obj.parameter_sizes) != [16, 16, 16, 16, 4, 8, 8, 8, 8, 8, 4]:
                continue
            addr = int.from_bytes(k.arguments[1].data[:8], "little")
            if addr not in expected_addrs:
                continue
            tail_vals = [int.from_bytes(v.data, "little") for v in k.arguments[4:]]
            m_val, k_dim, k_dim2, n_dim, s1, s2, s3 = tail_vals
            assert (
                m_val == 3 and k_dim == k_dim2 and (s1, s2, s3) == (1, 1, 1)
            ), f"Unexpected GEMV args: {tail_vals}"
            b_dim = int(k.block[0])
            c_dim = n_dim // int(k.grid[0])
            assert list(k.grid) == [n_dim // c_dim, 1, 1] and list(k.block) == [b_dim, 1, 1]
            key_shape = (n_dim, k_dim, b_dim, c_dim)
            assert (
                key_shape in COMPACT_SHAPES
            ), f"Unmatched BF16 GEMV shape {key_shape} for sym {fn_obj.symbol}"
            sym_new, _ = COMPACT_SHAPES[key_shape]
            old_fid = k.function
            if old_fid in old_to_new_fid:
                assert old_to_new_fid[old_fid][1] == sym_new
            if old_fid not in old_to_new_fid:
                new_fid = len(rank.functions)
                rank.functions.add(
                    module="three-rows", symbol=sym_new, parameter_sizes=[8, 8, 8, 8, 4, 8, 8, 8, 8, 8, 4]
                )
                old_to_new_fid[old_fid] = (new_fid, sym_new)
                g_spec.functions.append(new_fid)
            new_fid, sym_new = old_to_new_fid[old_fid]
            assert addr not in covered_addrs
            covered_addrs.add(addr)
            k.function = new_fid
            k.shared = 0
            for v in k.arguments[:4]:
                assert int.from_bytes(v.data[:8], "little") % 16 == 0
                v.data = v.data[:8]
            shape_counts[sym_new] = shape_counts.get(sym_new, 0) + 1

        assert covered_addrs == expected_addrs, f"Covered {len(covered_addrs)}/126 BF16 weights!"
        assert len(old_to_new_fid) == 6
        for old_fid in old_to_new_fid:
            if not any(nd.HasField("kernel") and nd.kernel.function == old_fid for nd in ns):
                g_spec.functions.remove(old_fid)
        changes[g_spec.resource] = b"".join(encoded(n) for n in ns + es)

        fid_xform = len(rank.functions)
        rank.functions.add(module="three-rows", symbol="transform", parameter_sizes=[8, 4])
        xform_cnt = 0
        for g in rank.graphs:
            if not g.name.startswith(("speculative", "prefill")):
                continue
            zbuf = get_graph_bytes(g)
            ns, es = split_graph(zbuf, g.node_count, g.edge_count)
            roots = set(range(len(ns))) - {e.destination for e in es}
            assert roots
            node = rt.Node()
            kf = node.kernel
            kf.function = fid_xform
            kf.grid.extend([512, 1, 1])
            kf.block.extend([256, 1, 1])
            kf.arguments.add(data=struct.pack("<Q", w_arena.address))
            kf.arguments.add(data=struct.pack("<I", int(g.name == "speculative1x3")))
            g.functions.append(fid_xform)
            for e in es:
                e.source += 1
                e.destination += 1
            es = [rt.Edge(source=0, destination=v + 1, data=bytes(8)) for v in sorted(roots)] + es
            ns.insert(0, node)
            g.node_count = len(ns)
            g.edge_count = len(es)
            changes[g.resource] = b"".join(encoded(n) for n in ns + es)
            xform_cnt += 1
        if short8:
            assert xform_cnt == 21 and dsa_total == 1152
        print(
            f"  [5/5] BF16 lossless decode compression patched: 126/126 GEMVs ({shape_counts}), transform injected in {xform_cnt} graphs"
        )

        # Repack ONLY modified rank payload files (hardlinked unchanged weight blobs stay untouched!)
        for old_pid in sorted({rank.resources[j].stored.payload_id for j in changes}):
            loca = loc_map[old_pid]
            orig_blob = orig_dir / loca.file
            dest_blob = dest_dir / loca.file
            if dest_blob.exists():
                dest_blob.unlink()
            with orig_blob.open("rb") as fp:
                bhlen = int.from_bytes(fp.read(8), "little")
                bhead = json.loads(fp.read(bhlen))
                bindex = fp.tell()
                bpayload = fp.read()
            assert digest(bpayload) == old_pid
            new_buf = bytearray()
            for idx_r, x in enumerate(rank.resources):
                if x.stored.payload_id != old_pid:
                    continue
                a = x.stored.offset
                blk = bpayload[a : a + x.stored.nbytes]
                assert len(x.chunk_sha256) == 1 and digest(blk) == x.chunk_sha256[0]
                if idx_r in changes:
                    blk = compress_zstd(changes[idx_r])
                    x.decoded_nbytes = len(changes[idx_r])
                    x.chunk_sha256[0] = digest(blk)
                x.stored.offset = len(new_buf)
                x.stored.nbytes = len(blk)
                new_buf.extend(blk)
            update_payload(rank, dep, loca, old_pid, bytes(new_buf))
            bhead[loca.tensor].update(shape=[len(new_buf)], data_offsets=[0, len(new_buf)])
            write_st(dest_blob, bhead, bindex, bytes(new_buf))

        sr.body = rank.SerializeToString()
        dep.ranks[sr.rank].body_digest = digest(sr.body)

    deploy.body = dep.SerializeToString()
    core.deployments[0].body_digest = digest(deploy.body)
    m.core_id = digest(m.core_id + deploy.body + b"hy41-tp2-mxfp4-v1")
    core.core_id = m.core_id
    m.core_body = core.SerializeToString()
    for sr in m.ranks:
        sr.signature = key.sign(sig_msg(m, 3, sr.rank, sr.body))
    deploy.signature = key.sign(sig_msg(m, 2, 0, deploy.body))
    m.core_signature = key.sign(sig_msg(m, 1, 0, m.core_body))

    manifest_bytes = m.SerializeToString()
    ls_bytes = locations.SerializeToString()
    assert len(ls_bytes) == len(get_key("flare.locations"))
    body = bytearray(full_tail)
    pad = h["align.000000"]["data_offsets"][1] - len(manifest_bytes)
    if pad < 0:
        extra = ((-pad + 4095) // 4096) * 4096
        old_end = h["align.000000"]["data_offsets"][1]
        body[old_end:old_end] = bytes(extra)
        for k, v in h.items():
            if "data_offsets" in v and v["data_offsets"][0] >= old_end:
                v["data_offsets"] = [i + extra for i in v["data_offsets"]]
        pad += extra
    body[: len(manifest_bytes) + pad] = manifest_bytes + bytes(pad)
    h["align.000000"].update(shape=[pad], data_offsets=[len(manifest_bytes), len(manifest_bytes) + pad])
    h["flare.manifest"].update(shape=[len(manifest_bytes)], data_offsets=[0, len(manifest_bytes)])
    a, b = h["flare.locations"]["data_offsets"]
    body[a:b] = ls_bytes
    out_st = dest_dir / "model.safetensors"
    write_st(out_st, h, pos, bytes(body))
    print(f"SUCCESS! Built signed optimized core: {out_st}")
    print(f"SHA256: {digest(out_st.read_bytes()).hex()}")
    return out_st


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--core", required=True, type=Path, help="Source exported core model.safetensors")
    parser.add_argument(
        "--out", required=True, type=Path, help="Output directory for hardlinked optimized core"
    )
    parser.add_argument(
        "--signing-key", required=True, type=Path, help="Path to local development-signing-key.pem"
    )
    parser.add_argument(
        "--flashinfer",
        type=Path,
        default=None,
        help="Patched FlashInfer checkout to compile persistent DSA cubin",
    )
    parser.add_argument(
        "--dsa-cubin",
        type=Path,
        default=None,
        help="Pre-compiled persistent DSA cubin (alternative to --flashinfer)",
    )
    parser.add_argument(
        "--cuda-device", type=int, default=0, help="CUDA device index for compiling persistent DSA cubin"
    )
    parser.add_argument(
        "--proto-dir", type=Path, default=None, help="Directory containing core.proto & runtime_core.proto"
    )
    parser.add_argument("--short8", action="store_true", help="Use the 8-slot, 2048-token prefill layout")
    args = parser.parse_args()

    optimize_core(
        orig_core_path=args.core,
        short8=args.short8,
        dest_dir=args.out,
        signing_key_path=args.signing_key,
        flashinfer_root=args.flashinfer,
        dsa_cubin_path=args.dsa_cubin,
        cuda_device=args.cuda_device,
        proto_dir=args.proto_dir,
    )


if __name__ == "__main__":
    main()
