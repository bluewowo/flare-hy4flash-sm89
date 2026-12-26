#!/usr/bin/env python3
"""Apply graph optimizations to a locally signed Hy4-Flash FP8 TP4 core.

Compile persistent DSA logits from the same FlashInfer source as the export.
Stage vision blocks through a double buffer and overlap independent paths in
the single-request three-row verification graph. Re-sign the modified graphs
with the original development publisher and hardlink unchanged payloads.

Usage:
  python3 sm89-hy4-flash/scripts/optimize_tp4_core.py \
    --core /path/to/exported-core/model.safetensors \
    --out /path/to/exported-core-opt \
    --signing-key /path/to/development-signing-key.pem \
    --flashinfer /path/to/patched-flashinfer
"""

from __future__ import annotations

import argparse
import ctypes as ct
import hashlib
import importlib.util
import json
import os
import shutil
import struct
import sys
import tempfile
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from generate_tp4_placement import decompress_zstd, load_proto_modules  # noqa: E402
from prepare_tp2_kernels import persistent_logits  # noqa: E402


def _load_libzstd():
    for name in ("libzstd.so.1", "libzstd.so"):
        try:
            lib = ct.CDLL(name)
            lib.ZSTD_compressBound.argtypes = [ct.c_size_t]
            lib.ZSTD_compressBound.restype = ct.c_size_t
            lib.ZSTD_compress.argtypes = [ct.c_void_p, ct.c_size_t, ct.c_void_p, ct.c_size_t, ct.c_int]
            lib.ZSTD_compress.restype = ct.c_size_t
            return lib
        except OSError:
            continue
    raise RuntimeError("libzstd.so.1 not found")


def compress_zstd(data: bytes, level: int = 5) -> bytes:
    z = _load_libzstd()
    bound = z.ZSTD_compressBound(len(data))
    tmp = ct.create_string_buffer(bound)
    n = z.ZSTD_compress(tmp, bound, data, len(data), level)
    if not (0 < n <= bound):
        raise RuntimeError(f"zstd compress failed: n={n}, bound={bound}")
    return tmp.raw[:n]


def digest(x: bytes) -> bytes:
    return hashlib.sha256(x).digest()


def pack_u32(i: int) -> bytes:
    return struct.pack("<I", i)


def sig_msg(m, kind: int, rank: int, body: bytes) -> bytes:
    fields = [
        b"flare-package-signature-v5",
        pack_u32(2),
        m.core_id,
        m.signer,
        pack_u32(kind),
        pack_u32(0),
        pack_u32(rank),
        body,
    ]
    return b"".join(struct.pack("<Q", len(x)) + x for x in fields)


def elf_text(blob: bytes) -> dict[str, bytes]:
    shoff = struct.unpack_from("<Q", blob, 40)[0]
    shentsize, shnum, shstrndx = struct.unpack_from("<HHH", blob, 58)

    def sh(i: int):
        return struct.unpack_from("<IIQQQQIIQQ", blob, shoff + i * shentsize)

    st = sh(shstrndx)
    names = blob[st[4] : st[4] + st[5]]
    out: dict[str, bytes] = {}
    for i in range(shnum):
        s = sh(i)
        nm = names[s[0] : names.index(0, s[0])].decode()
        if nm.startswith(".text."):
            out[nm] = blob[s[4] : s[4] + s[5]]
    return out


def write_st(path: Path, head: dict, offset: int, body: bytes):
    header = json.dumps(head, separators=(",", ":")).encode()
    if len(header) > offset - 8:
        raise RuntimeError(f"Header grew beyond reserved offset in {path}")
    with path.open("wb") as fp:
        fp.write(struct.pack("<Q", offset - 8))
        fp.write(header.ljust(offset - 8))
        fp.write(body)
    path.chmod(0o444)


def compile_persistent_dsa_cubin(flashinfer_root: Path, device: int = 0) -> tuple[bytes, bytes]:
    """Compile both reference and persistent (grid[1]=16) DSA logits cubins on the local SM89 GPU."""
    import torch  # noqa: WPS433

    paged_py = flashinfer_root / "flashinfer/experimental/b12x/attention/dsa_indexer/paged.py"
    if not paged_py.is_file():
        raise FileNotFoundError(f"Missing FlashInfer DSA indexer source: {paged_py}")
    paged_src = paged_py.read_text()

    start = paged_src.index("@triton.jit\ndef _sm89_contiguous_logits_tiled_q_kernel")
    ref_src = "import triton\nimport triton.language as tl\n" + paged_src[start:].split("\n\n@triton.jit", 1)[0] + "\n"
    persist_src = persistent_logits(paged_src)

    torch.cuda.set_device(device)
    fp8 = torch.float8_e4m3fn
    q_len, k_len = 128, 32768
    q = torch.randn((q_len, 16, 128), device="cuda").to(fp8)
    w = torch.randn((q_len, 16), device="cuda", dtype=torch.float32)
    k = torch.randn((k_len, 128), device="cuda").to(fp8)
    ks = torch.randn((k_len,), device="cuda", dtype=torch.float32)
    a = torch.zeros(q_len, device="cuda", dtype=torch.int32)
    b = torch.randint(0, k_len + 1, (q_len,), device="cuda", dtype=torch.int32)
    out = torch.empty((q_len // 32, 128, 32, 256), device="cuda", dtype=torch.float32)

    tmp_dir = Path(tempfile.mkdtemp(prefix="flare_tp4_dsa_"))
    try:
        def load_mod(name: str, src: str):
            p = tmp_dir / f"{name}.py"
            p.write_text(src)
            spec = importlib.util.spec_from_file_location(name, p)
            mod = importlib.util.module_from_spec(spec)
            assert spec and spec.loader
            spec.loader.exec_module(mod)
            return mod

        ref_mod = load_mod("dsa_ref", ref_src)
        per_mod = load_mod("dsa_persist", persist_src)

        ref_k = ref_mod._sm89_contiguous_logits_tiled_q_kernel[(q_len // 4, 256)](
            q, w, k, ks, a, b, out, 2048, 16, 128, q_len, 16, 128, 32, 256, 128, 4, num_warps=4
        )
        gold = out.clone()
        out.fill_(float("nan"))
        per_k = per_mod._sm89_contiguous_logits_tiled_q_kernel[(q_len // 4, 16)](
            q, w, k, ks, a, b, out, 2048, 16, 128, q_len, 16, 128, 32, 256, 128, 4, num_warps=4
        )
        torch.cuda.synchronize()
        match = ((out == gold) | (torch.isnan(out) & torch.isneginf(gold))).all().item()
        if not match:
            raise RuntimeError("Persistent DSA kernel numerical verification failed against reference!")
        if per_k.metadata.shared > 12288:
            raise RuntimeError(f"Persistent DSA shared memory {per_k.metadata.shared} > 12288")
        return ref_k.asm["cubin"], per_k.asm["cubin"]
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def find_unreferenced_scratch_pool(rank, nodes, *, exclude=()):
    """Find a fixed Device allocation (>= 1 MiB, not weights) completely unreferenced in speculative1x3."""
    referenced_addrs: list[int] = []
    for n in nodes:
        if not n.HasField("kernel"):
            continue
        for arg in n.kernel.arguments:
            if len(arg.data) >= 8:
                referenced_addrs.append(int.from_bytes(arg.data[:8], "little"))

    candidates = []
    for al in rank.allocations:
        if al.name in exclude:
            continue
        if al.memory != 0 or al.HasField("sizing") or not al.HasField("address"):
            continue
        if al.nbytes < (1 << 20) or al.nbytes > (4 << 30):
            continue
        lo, hi = al.address, al.address + al.nbytes
        if not any(lo <= addr < hi for addr in referenced_addrs):
            candidates.append(al)

    if not candidates:
        raise RuntimeError("No unreferenced fixed Device scratch pool (>= 1 MiB) found for speculative1x3")
    # Pick the largest unreferenced non-weight scratch pool (e.g. 1,116 MiB prefill scratch arena)
    return max(candidates, key=lambda al: al.nbytes)


def router_output_index(symbol):
    """Locate the router logits without rewriting split-K partials or flags."""
    if "SmallNGemvKernel" in symbol:
        return 3
    if "bf16_gemv_tensor_coreTensorCoreGemvKernel" in symbol:
        return 2
    return None


def disjoint_ranges(left, right):
    return all(a + n <= b or b + m <= a for a, n in left for b, m in right)


def update_payload(rank, deployment, location, old_id, data):
    """Keep the rank, deployment catalog and companion locator consistent."""
    descriptors = [p for p in rank.payloads if p.id == old_id]
    copies = [p for p in deployment.payloads if p.id == old_id]
    if len(descriptors) != 1 or len(copies) > 1 or location.payload_id != old_id:
        raise ValueError("Inconsistent executable payload descriptors")
    new_id = digest(data)
    for descriptor in descriptors + copies:
        descriptor.id = new_id
        descriptor.nbytes = len(data)
    for resource in rank.resources:
        if resource.stored.payload_id == old_id:
            resource.stored.payload_id = new_id
    location.payload_id = new_id


def optimize_core(
    orig_core_path: Path,
    dest_dir: Path,
    signing_key_path: Path,
    flashinfer_root: Path | None = None,
    dsa_cubin_path: Path | None = None,
    skip_dsa: bool = False,
    skip_decode_overlap: bool = False,
    skip_vision_dma: bool = False,
    skip_ref_text_check: bool = False,
    cuda_device: int = 0,
    proto_dir: Path | None = None,
    simt_small_projection: bool = False,
) -> Path:
    from ignition.signing import load_key  # noqa: WPS433

    c, rt = load_proto_modules(proto_dir)
    if not __debug__:
        raise RuntimeError("Graph checks require Python assertions")
    orig_dir = orig_core_path.parent
    if not orig_core_path.is_file():
        raise FileNotFoundError(f"Core manifest not found: {orig_core_path}")
    if orig_dir.resolve() == dest_dir.resolve():
        raise ValueError("--out must be a different directory than the source core")

    ref_text: dict[str, bytes] | None = None
    persist_cubin: bytes | None = None
    if not skip_dsa:
        if dsa_cubin_path is not None:
            persist_cubin = dsa_cubin_path.read_bytes()
        elif flashinfer_root is not None:
            print(f"Compiling persistent DSA Indexer cubin from {flashinfer_root} on cuda:{cuda_device}...", flush=True)
            ref_cubin, persist_cubin = compile_persistent_dsa_cubin(flashinfer_root, device=cuda_device)
            ref_text = elf_text(ref_cubin)
            print(f"Compiled & numerically verified persistent DSA cubin ({len(persist_cubin)} bytes)", flush=True)
        else:
            raise ValueError("Provide --flashinfer <dir>, --dsa-cubin <file>, or --skip-dsa")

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
            f"Signing key {signing_key_path} does not match core signer digest {m.signer.hex()}; "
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

        if not skip_dsa and persist_cubin is not None:
            fids = [i for i, fn in enumerate(rank.functions) if fn.symbol == "_sm89_contiguous_logits_tiled_q_kernel"]
            if len(fids) != 1:
                raise RuntimeError(f"Rank {sr.rank}: expected 1 DSA logits function, found {fids}")
            mod = next(md for md in rank.modules if md.name == rank.functions[fids[0]].module)
            if mod.globals or sum(x.cubin == mod.cubin for x in rank.modules) != 1:
                raise RuntimeError(f"Rank {sr.rank}: DSA module has unexpected globals or shared cubin")
            old_cubin = read_res(rank, mod.cubin)
            if ref_text is not None and not skip_ref_text_check:
                if elf_text(old_cubin) != ref_text:
                    raise RuntimeError(
                        f"Rank {sr.rank}: exported DSA cubin .text differs from local reference build "
                        "(pass --skip-ref-text-check if Triton minor version changed since export)"
                    )
            elif elf_text(old_cubin).keys() != elf_text(persist_cubin).keys():
                raise RuntimeError(f"Rank {sr.rank}: DSA cubin symbol mismatch")
            changes[mod.cubin] = persist_cubin

        dsa_total = 0
        dec_counts = [0, 0, 0]  # shared_expert, attn_gate, moe_router
        vis_dma_patched = 0

        if not skip_vision_dma:
            # 27-block double-buffered Vision DMA prefetch (w_arena -> scratch_pool[end-66M..end-2M])
            # Allows full ~890 MiB vision weight offload (+54K KV -> 661.5K) at ~0.43s/image (6x1024 in 2.60s)!
            import numpy as np  # noqa: WPS433

            U = 1 << 20
            cat = (
                c.PreparedWeightCatalog.FromString(
                    decompress_zstd(rank.compressed_prepared_weights.zstd, rank.compressed_prepared_weights.decoded_nbytes)
                )
                if rank.HasField("compressed_prepared_weights") and rank.compressed_prepared_weights.decoded_nbytes
                else rank.prepared_weights
            )
            emb_v = next((v for v in cat.views if v.name == "weights.embedding"), None)
            if emb_v is not None:
                w_arena = rank.allocations[emb_v.allocation]
                # Pick largest fixed Device scratch pool (e.g. device-21, ~1.1-1.3 GiB)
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
                    vis_spans = []
                    for j in range(27):
                        layer = sorted(
                            [
                                (v.offset, v.offset + v.nbytes, v.name)
                                for v in cat.views
                                if v.name.startswith(f"weights.vision['blocks'][{j}]") and v.allocation == emb_v.allocation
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
                            hits = ptrs_arr[(ptrs_arr >= s_arena.address) & (ptrs_arr < s_arena.address + s_arena.nbytes)] - s_arena.address
                            assert not len(hits) or max(hits) < pos_buf - 30 * U
                            seen = [[] for _ in vis_spans]
                            for idx_n, n_v in enumerate(ns_v):
                                if not n_v.HasField("kernel"):
                                    continue
                                for arg in n_v.kernel.arguments:
                                    buf = bytearray(arg.data)
                                    for o in range(0, len(buf) - 7, 4):
                                        x = struct.unpack_from("<Q", buf, o)[0]
                                        if lo_v <= x < hi_v:
                                            jb = next(k for k, (l_b, h_b, _) in enumerate(vis_spans) if l_b <= x < h_b)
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
                                insertions.setdefault(1 if jb < 2 else last_use[jb - 2] + 1, []).append((cp, first_u))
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
            if not skip_dsa and g.name.startswith("prefill"):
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
                    assert syms[i - 1] == "_gather_shared_paged_supertile_kernel" and "TiledTopk" in syms[i + 1]
                    assert ptr(i - 1, 6) == ptr(i, 5) and ptr(i - 1, 2) == ptr(i + 1, 7) and ptr(i, 6) == ptr(i + 1, 0)
                    assert int.from_bytes(ptr(i - 1, 9), "little") * 64 == int.from_bytes(ptr(i + 1, 16), "little")
                    assert [int.from_bytes(a.data, "little") for a in K.arguments[7:11]] == [2048, 16, 128, K.grid[0] * 4]
                    K.grid[1] = 16
                    cnt += 1
                if cnt > 0:
                    dsa_total += cnt
                    changes[g.resource] = b"".join(encoded(n) for n in ns) + raw[off:]

            elif not skip_decode_overlap and g.name == "speculative1x3":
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
                    # (A) Shared expert overlap: [i-6..i-4] parallel with [i-3..i+3], join at [i+4]
                    if s in ("_decode_direct_fc1_kernel", "_decode_direct_fc1_k128_kernel"):
                        j = i - 6
                        if (
                            j >= 1
                            and i + 4 < len(syms)
                            and "Pointwise" in syms[j + 1]
                            and "fused_add" in syms[i + 4]
                            and ptr(j) == ptr(i - 3) == ptr(i - 1)
                            and ptr(j, 3) == ptr(j + 1)
                            and ptr(j + 1, 2) == ptr(j + 2)
                            and ptr(j + 2, 3) == ptr(i + 4, 1)
                        ):
                            addr = int.from_bytes(ptr(j), "little")
                            conflict = any(
                                -131072 <= int.from_bytes(a.data[:8], "little") - addr < 18432
                                and not (l in (i - 3, i - 1) and a.data[:8] == ptr(j))
                                for l in range(i - 3, i + 4)
                                for a in args(l)
                                if len(a.data) >= 8
                            )
                            if not conflict:
                                for orig_p, dst_p, targets in [
                                    (ptr(j, 3), slot(1), [j, j + 1]),
                                    (ptr(j + 1, 2), slot(2), [j + 1, j + 2]),
                                    (ptr(j + 2, 3), slot(3), [j + 2, i + 4]),
                                ]:
                                    for l in targets:
                                        replace_ptr(l, orig_p, dst_p)
                                fork(j, j + 2, i + 4)
                                dec_counts[0] += 1

                        # The router and expert input projection share an input. The
                        # tensor-core router puts logits before its split-K scratch.
                        router = syms[i - 3]
                        logits = router_output_index(router)
                        simt_small = simt_small_projection and "blockscaled_mxfp8_simt_gemvSmallNMxfp8GemvKernel_object" in syms[i-1]
                        if (
                            i >= 4 and logits is not None
                            and syms[i - 2] == "_route_topk_kernel"
                            and ("MultiRowTCGemvKernel" in syms[i - 1] or simt_small)
                            and ptr(i - 3) == ptr(i - 1)
                            and ptr(i - 3, logits) == ptr(i - 2)
                        ):
                            def address(node, arg):
                                return int.from_bytes(ptr(node, arg), "little")

                            # Three rows of 512 FP32 logits and 16 selected experts.
                            # Both transient outputs originally alias projection scratch.
                            assert abs(address(i-2, 1) - address(i-2, 0)) < 1024 * 1024
                            assert list(ns[i-2].kernel.grid) == [3, 1, 1]
                            proj = ns[i-1].kernel
                            if simt_small:
                                # _mxfp8_simt_gemv.py SmallNMxfp8GemvKernel, no split-K.
                                # One output only, three rows of 1536 BF16 channels into FC1.
                                assert len(args(i-1)) == 7 and list(proj.grid) == [384, 1, 1]
                                assert address(i-1, 4) == 3 and address(i-1, 5) == 3072
                                assert ptr(i-1, 3) == ptr(i, 0)
                                assert ptr(i-2, 2) == ptr(i, 1)
                                assert logits == 3 and list(ns[i-3].kernel.grid) == [512, 1, 1]
                            splits = proj.grid[1]
                            writes = [(address(i-1, 3), 3 * 1536 * 2)]
                            if splits > 1:
                                blocks = proj.grid[0]
                                assert blocks in (48, 96, 192)
                                writes.extend([(address(i-1, 4), max(blocks, 96) * splits * 512),
                                               (address(i-1, 5), blocks * 4)])
                            branch = [(address(i-2, 2), 192), (address(i-2, 3), 192)]
                            if logits == 2:
                                blocks, splits, _ = ns[i-3].kernel.grid
                                assert blocks in (32, 64)
                                if splits > 1:
                                    branch.extend([(address(i-3, 3), blocks * splits * 512),
                                                   (address(i-3, 4), blocks * 4)])
                            assert disjoint_ranges(writes, branch), "Overlapping router and projection buffers"
                            for node, arg, index in ((i-3, logits, 4), (i-2, 0, 4), (i-2, 1, 5)):
                                field = args(node)[arg]
                                assert len(field.data) in (8, 16)
                                field.data = slot(index) + field.data[8:]
                            fork(i - 3, i - 2, i)
                            dec_counts[2] += 1

                    # (C) Conflict-free Attention Gate overlap
                    if (
                        ("SmallNGemvKernel" in s or
                         ("MultiRowTCGemvKernel" in s and list(ns[i].kernel.grid) == [512, 1, 1]))
                        and i + 17 < len(syms)
                        and "simt_gemv" in syms[i + 1]
                        and "mul_sigmoid" in syms[i + 17]
                        and ptr(i) == ptr(i + 1)
                        and ptr(i, 3) == ptr(i + 17, 1)
                    ):
                        in_addr = int.from_bytes(ptr(i), "little")
                        out_addr = int.from_bytes(ptr(i, 3), "little")
                        conflict = any(
                            (-262144 <= int.from_bytes(a.data[:8], "little") - in_addr < 18432 and not (l == i + 1 and a.data[:8] == ptr(i)))
                            or (-65536 <= int.from_bytes(a.data[:8], "little") - out_addr < 65536)
                            for l in range(i + 1, i + 17)
                            for a in args(l)
                            if len(a.data) >= 8
                        )
                        if not conflict:
                            fork(i, i, i + 17)
                            dec_counts[1] += 1

                edge_objs = [rt.Edge(source=u, destination=v, data=bytes(8)) for u, v in sorted(edges, key=lambda e: (e[1], e[0]))]
                g.node_count = len(ns)
                g.edge_count = len(edge_objs)
                changes[g.resource] = b"".join(encoded(n) for n in ns) + b"".join(encoded(e) for e in edge_objs)

        print(
            f"Rank {sr.rank}: dsa_patched={dsa_total}, vision_dma={vis_dma_patched}, "
            f"decode_overlaps(shared={dec_counts[0]}, attn_gate={dec_counts[1]}, moe_route={dec_counts[2]})",
            flush=True,
        )

        if not skip_vision_dma and vis_dma_patched != 4:
            raise RuntimeError(f"Rank {sr.rank} expected four vision DMA graphs")
        if not skip_decode_overlap and (dec_counts[0] != 41 or dec_counts[2] != 41):
            raise RuntimeError(f"Rank {sr.rank} missing shared expert or router overlap")
        if not skip_dsa and dsa_total == 0:
            raise RuntimeError(f"Rank {sr.rank} did not match any DSA nodes")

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
            if digest(bpayload) != old_pid:
                raise ValueError(f"Executable payload digest mismatch in {orig_blob}")
            new_buf = bytearray()
            for idx_r, x in enumerate(rank.resources):
                if x.stored.payload_id != old_pid:
                    continue
                a = x.stored.offset
                blk = bpayload[a : a + x.stored.nbytes]
                if len(x.chunk_sha256) != 1 or digest(blk) != x.chunk_sha256[0]:
                    raise ValueError(f"Executable chunk mismatch in {orig_blob}")
                if idx_r in changes:
                    blk = compress_zstd(changes[idx_r])
                    x.decoded_nbytes = len(changes[idx_r])
                    x.chunk_sha256[0] = digest(blk)
                x.stored.offset = len(new_buf)
                x.stored.nbytes = len(blk)
                new_buf.extend(blk)
            update_payload(rank, dep, loca, old_pid, new_buf)
            bhead[loca.tensor].update(shape=[len(new_buf)], data_offsets=[0, len(new_buf)])
            write_st(dest_blob, bhead, bindex, bytes(new_buf))

        sr.body = rank.SerializeToString()
        dep.ranks[sr.rank].body_digest = digest(sr.body)

    deploy.body = dep.SerializeToString()
    core.deployments[0].body_digest = digest(deploy.body)
    m.core_id = digest(m.core_id + deploy.body + b"tp4-fp8-opt-v1")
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
    assert pad >= 0, f"Manifest grew past align padding: pad={pad}"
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
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--core", required=True, type=Path, help="Source exported core model.safetensors")
    parser.add_argument("--out", required=True, type=Path, help="Output directory for hardlinked optimized core")
    parser.add_argument("--signing-key", required=True, type=Path, help="Path to local development-signing-key.pem")
    parser.add_argument("--flashinfer", type=Path, default=None, help="Patched FlashInfer checkout to compile persistent DSA cubin")
    parser.add_argument("--dsa-cubin", type=Path, default=None, help="Pre-compiled persistent DSA cubin (alternative to --flashinfer)")
    parser.add_argument("--skip-dsa", action="store_true", help="Skip DSA persistent kernel replacement (apply decode overlap only)")
    parser.add_argument("--skip-decode-overlap", action="store_true", help="Skip speculative1x3 DAG overlap (apply DSA only)")
    parser.add_argument("--skip-vision-dma", action="store_true", help="Skip 27-block Vision double-buffered DMA prefetch")
    parser.add_argument("--skip-ref-text-check", action="store_true", help="Allow DSA replacement even if Triton minor version changed .text")
    parser.add_argument("--cuda-device", type=int, default=0, help="CUDA device index for compiling persistent DSA cubin")
    parser.add_argument("--proto-dir", type=Path, default=None, help="Directory containing core.proto & runtime_core.proto")
    parser.add_argument("--simt-small-projection", action="store_true", help="Validate the three-row SIMT projection for router overlap")
    args = parser.parse_args()

    optimize_core(
        orig_core_path=args.core,
        dest_dir=args.out,
        signing_key_path=args.signing_key,
        flashinfer_root=args.flashinfer,
        dsa_cubin_path=args.dsa_cubin,
        skip_dsa=args.skip_dsa,
        skip_decode_overlap=args.skip_decode_overlap,
        skip_vision_dma=args.skip_vision_dma,
        skip_ref_text_check=args.skip_ref_text_check,
        cuda_device=args.cuda_device,
        proto_dir=args.proto_dir,
        simt_small_projection=args.simt_small_projection,
    )


if __name__ == "__main__":
    main()
