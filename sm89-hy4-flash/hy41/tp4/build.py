"""Specialize a verified K128 TP4 export without changing its weight files."""

import json
import os
import struct
import sys
import subprocess
from pathlib import Path

from generate_tp4_placement import decompress_zstd, generate_placement, load_proto_modules
from optimize_tp4_core import (
    compress_zstd,
    digest,
    disjoint_ranges,
    find_unreferenced_scratch_pool,
    sig_msg,
    update_payload,
    write_st,
)
from tp4 import KEY, verify

HERE = Path(__file__).resolve().parent


def optimize_core(orig_core_path, dest_dir, signing_key_path, *, compact):
    from ignition.signing import load_key  # noqa: WPS433

    c, rt = load_proto_modules()
    if not __debug__:
        raise RuntimeError("Graph checks require Python assertions")
    placement = generate_placement(orig_core_path, "v2-dma")
    collective_ids = json.loads((HERE / "collectives.json").read_text())
    orig_dir = orig_core_path.parent
    if not orig_core_path.is_file():
        raise FileNotFoundError(f"Core manifest not found: {orig_core_path}")
    if orig_dir.resolve() == dest_dir.resolve():
        raise ValueError("--out must be a different directory than the source core")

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

    if dest_dir.resolve().is_relative_to(orig_dir.resolve()):
        raise ValueError("Place the optimized core outside the raw core directory")
    dest_dir.mkdir(parents=True, exist_ok=False)
    for root, _dirs, files in os.walk(orig_dir):
        if any((Path(root) / n).is_symlink() for n in _dirs + files):
            raise ValueError("Use a core without symbolic links")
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
        assert (orig_dir / loca.file).resolve().is_relative_to(orig_dir)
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

        if compact:
            U = 1048576
            z = rank.compressed_prepared_weights
            cat = c.PreparedWeightCatalog.FromString(decompress_zstd(z.zstd, z.decoded_nbytes))
            vs = cat.views
            w_arena = rank.allocations[
                next(v.allocation for v in vs if v.name == "weights.layers[0].attention['q_b']")
            ]
            assert w_arena.nbytes == 42186 * U and len(rank.graphs) == 59
            lo_d = 41282 * U
            g_spec = next(g for g in rank.graphs if g.name == "speculative1x3")

            def get_graph_bytes(g):
                return changes[g.resource] if g.resource in changes else read_res(rank, g.resource)

            COMPACT_SHAPES = {
                shape: (
                    "bf" + str(4500 + i),
                    30 if shape in ((3072, 4096, 64, 2), (4096, 1024, 256, 1), (4096, 3072, 256, 4)) else 12,
                )
                for i, shape in enumerate(
                    [
                        (2048, 1024, 256, 1),
                        (2048, 3072, 128, 1),
                        (3072, 2048, 64, 1),
                        (3072, 4096, 64, 2),
                        (4096, 1024, 256, 1),
                        (4096, 3072, 256, 4),
                    ]
                )
            }
            bf_rows = []
            for layer_i in range(42):
                for proj in ("q_b", "gate", "o_proj"):
                    vname = f"weights.layers[{layer_i}].attention['{proj}']"
                    v = next(x for x in vs if x.name == vname)
                    assert v.dtype == "bfloat16", f"{vname} dtype={v.dtype}"
                    assert (
                        176 * U <= v.offset and v.offset + v.nbytes < lo_d
                    ), f"{vname} offset {v.offset/U:.2f} out of range"
                    bf_rows.append((vname, v.offset, v.nbytes))
            assert len(bf_rows) == 126
            expected_addrs = {w_arena.address + st for _, st, _ in bf_rows}
            live_cubin = Path(f"live{sr.rank}.cubin").read_bytes()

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

            assert shape_counts == {s0: n for s0, n in COMPACT_SHAPES.values()}
            assert {str(k): v[1][2:] for k, v in old_to_new_fid.items()} == json.loads(
                Path(f"map{sr.rank}.json").read_text()
            )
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
            print(
                f"Reversible BF16 layout: 126/126 GEMVs ({shape_counts}), transform injected in {xform_cnt} graphs"
            )

            assert xform_cnt == 35
        else:
            seen = set()
            res = len(rank.resources)
            ob = rank.resources.add()
            ob.CopyFrom(rank.resources[0])
            ob.resource_id = 50000 + sr.rank * 1000 + res
            assert len({x.resource_id for x in rank.resources}) == len(rank.resources)
            rank.modules.add(name="rsag4", cubin=res)
            changes[res] = Path(f"ar{sr.rank}.cubin").read_bytes()
            for g in rank.graphs:
                if g.name not in (
                    "speculative1x3",
                    "speculative2x3",
                    "speculative4x3",
                    "speculative6x3",
                    "speculative8x3",
                ):
                    continue
                batch = int(g.name[-3])
                m0 = batch * 3
                seen.add(batch)
                ns, es = split_graph(read_res(rank, g.resource), g.node_count, g.edge_count)
                assert all(e.data == bytes(8) for e in es)
                edges = {(e.source, e.destination) for e in es}

                def args(i):
                    return ns[i].kernel.arguments

                def p(i, j):
                    return int.from_bytes(args(i)[j].data[:8], "little")

                def ptr(i, j, adr):
                    f = args(i)[j]
                    assert len(f.data) in (8, 16)
                    f.data = struct.pack("<Q", adr) + f.data[8:]

                syms = [rank.functions[n.kernel.function].symbol if n.HasField("kernel") else "" for n in ns]
                ops = [i for i, s in enumerate(syms) if s == "_decode_direct_fc1_k128_kernel"]
                assert len(ops) == 41
                if batch > 1:
                    # Exclude host-mapped vision buffers and initialized allocations.
                    excluded = {r["allocation"] for r in placement if r.get("rank", sr.rank) == sr.rank}
                    excluded.update(x.allocation for x in rank.initializers)
                    pool = find_unreferenced_scratch_pool(rank, ns, exclude=excluded)
                    assert pool.nbytes >= 2**21

                    # 256 KiB per temporary. Keep the split-K counters in their original allocations.
                    def slot(k):
                        return pool.address + 262144 * k

                    for i in ops:
                        j = i - 6
                        assert all((l, l + 1) in edges for l in range(j - 1, i + 4))
                        assert (
                            p(j, 0) == p(i - 3, 0) == p(i - 1, 0)
                            and "TensorCoreGemvKernel" in syms[j]
                            and "Pointwise" in syms[j + 1]
                        )
                        assert (
                            p(j, 2) == p(j + 1, 0) == p(j + 1, 1)
                            and p(j + 1, 2) == p(j + 2, 0)
                            and p(j + 2, 2) == p(i + 4, 1)
                        )
                        assert "TensorCoreGemvKernel" in syms[j + 2] and list(ns[j + 2].kernel.grid)[1] == 1
                        assert (
                            "TensorCoreGemvKernel" in syms[i - 3]
                            and syms[i - 2] == "_route_topk_kernel"
                            and p(i - 3, 2) == p(i - 2, 0)
                        )
                        assert (
                            "MultiRowTC" in syms[i - 1] and p(i - 1, 3) == p(i, 0) and p(i - 2, 2) == p(i, 1)
                        )
                        assert p(i - 2, 3) == p(i + 2, 1) and "fused_add" in syms[i + 4]
                        assert p(i - 1, 4) == p(i - 2, 0)
                        # Avoid read/write aliases on the input, incl. the scratch for Split-K.
                        split = [
                            (p(i - 1, 4), 1024 * 384),
                            (p(i - 1, 5), ns[i - 1].kernel.grid[0] * 4),
                            (p(i - 1, 3), m0 * 1536 * 2),
                        ]
                        branch = [
                            (p(i - 2, 2), m0 * 64),
                            (p(i - 2, 3), m0 * 64),
                            (p(i - 3, 4), ns[i - 3].kernel.grid[0] * 4),
                        ]
                        inp = [(p(j, 0), m0 * 3072 * 2)]
                        assert disjoint_ranges(split, branch + inp) and disjoint_ranges(branch, inp), (
                            i,
                            split,
                            branch,
                            inp,
                        )
                        # Use private partials for the two BF16 branches, leaving their counters intact.
                        if ns[j].kernel.grid[1] > 1:
                            assert disjoint_ranges(
                                [(p(j, 4), 4 * ns[j].kernel.grid[0])], split + branch + inp
                            )
                            ptr(j, 3, slot(6))
                        ptr(i - 3, 3, slot(7))
                        for l, k, s0 in [
                            (j, 2, 1),
                            (j + 1, 0, 1),
                            (j + 1, 1, 1),
                            (j + 1, 2, 2),
                            (j + 2, 0, 2),
                            (j + 2, 2, 3),
                            (i + 4, 1, 3),
                            (i - 3, 2, 4),
                            (i - 2, 0, 4),
                            (i - 2, 1, 5),
                        ]:
                            ptr(l, k, slot(s0))
                        # All three readers start at the same predecessor. FC1 can reuse the input only when all readers finish.
                        edges.remove((j + 2, i - 3))
                        edges.remove((i - 2, i - 1))
                        edges.update([(j - 1, i - 3), (j - 1, i - 1), (j, i), (i - 2, i), (j + 2, i + 4)])
                    print(sr.rank, g.name, "parallel", len(ops), pool.name, hex(pool.address))
                prev = {
                    n.kernel.function
                    for n in ns
                    if n.HasField("kernel")
                    and "OneshotLaunch" in rank.functions[n.kernel.function].symbol
                    and int.from_bytes(n.kernel.arguments[5].data, "little") == batch * 1152
                }
                assert len(prev) == 1
                oldmod = rank.functions[next(iter(prev))].module
                module = read_res(rank, next(v.cubin for v in rank.modules if v.name == oldmod))
                if digest(module).hex() != collective_ids[f"{sr.rank}-{g.name}"]:
                    raise ValueError(
                        f"Unrecognized collective on rank {sr.rank} in {g.name}. Keep the standard TP4 profile."
                    )
                exec_ar(ns, syms, rank, sr.rank, g, batch, ops, edges)
                assert all(u < v for u, v in edges)
                assert {v for u, v in edges} == set(range(1, len(ns)))
                assert {u for u, v in edges} == set(range(len(ns) - 1))
                es = [
                    rt.Edge(source=u, destination=v, data=bytes(8))
                    for u, v in sorted(edges, key=lambda x: (x[1], x[0]))
                ]
                g.edge_count = len(es)
                g.node_count = len(ns)
                changes[g.resource] = b"".join(encoded(n) for n in ns + es)
            assert seen == {1, 2, 4, 6, 8}
        # Unlink the destination before rewriting each shared payload.
        for old_pid in sorted({rank.resources[j].stored.payload_id for j in changes}):
            loca = loc_map[old_pid]
            orig_blob = orig_dir / loca.file
            dest_blob = dest_dir / loca.file
            assert dest_blob.resolve().is_relative_to(dest_dir) and dest_blob.samefile(orig_blob)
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
    m.core_id = digest(
        m.core_id + deploy.body + (b"tp4-bf16-compact-3r-v1" if compact else b"tp4-schedule-v1")
    )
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


def exec_ar(ns, syms, rank, r, g, batch, ops, edges):
    N = batch * 1152
    ids = {}
    removed = set()

    def ptr(i, j):
        return int.from_bytes(ns[i].kernel.arguments[j].data[:8], "little")

    def setptr(k, j, val):
        assert len(k.arguments[j].data) == 8 and val % 16 == 0
        k.arguments[j].data = struct.pack("<Q", val)

    c = [0, 0]
    for i, s in enumerate(syms):
        if "OneshotLaunch" not in s or ptr(i, 5) != N:
            continue
        k = ns[i].kernel
        assert len(k.arguments) == 12 and ptr(i, 2) == ptr(i, 3)
        assert [ptr(i, j) for j in range(6, 12)] == [0xF0000, 0x18000, 0, 0, 0, 0]
        assert k.shared == 0 and k.grid[1:] == [1, 1] and k.block[1:] == [1, 1]
        add = i - 5 in ops
        if add:
            j = i - 1
            assert (
                syms[j].startswith("triton_poi_fused_add_") and ptr(j, 2) == ptr(i, 2) and ptr(j, 3) == N * 8
            )
            assert {v for u, v in edges if u == j} == {i}
            assert {u for u, v in edges if v == i} == {j}
            assert ptr(i, 4) != ptr(j, 0) and ptr(i, 4) != ptr(j, 1)
            for u, v in list(edges):
                if v == j:
                    edges.remove((u, v))
                    edges.add((u, i))
            edges.remove((j, i))
            removed.add(j)
            setptr(k, 2, ptr(j, 0))
            setptr(k, 3, ptr(j, 1))
        sym = ("add" if add else "ar") + str(N)
        if sym not in ids:
            ids[sym] = len(rank.functions)
            rank.functions.add(module="rsag4", symbol=sym, parameter_sizes=[8] * 5)
            g.functions.append(ids[sym])
        c[int(add)] += 1
        k.function = ids[sym]
        del k.arguments[5:]
        block = 64 if batch <= 2 else 128
        k.grid[0] = (N + block - 1) // block
        k.block[0] = block
    assert c == [43, 41], c
    remap = {i: j for j, i in enumerate(i for i in range(len(ns)) if i not in removed)}
    changed = {(remap[u], remap[v]) for u, v in edges}
    edges.clear()
    edges.update(changed)
    ns[:] = [n for i, n in enumerate(ns) if i not in removed]
    print("rsag4", r, g.name, c)


def build(work, source, output):
    if not __debug__:
        raise RuntimeError("Graph checks require Python assertions")
    verify(work, source / "model.safetensors", max_width=5, tuned=True)
    rules = generate_placement(source / "model.safetensors", "v2-dma")
    for idx in range(4):
        subprocess.run([sys.executable, HERE / "compile_rank.py", source, str(idx)], check=True)
    intermediate = Path.cwd() / "parallel"
    for compact, target in [(False, intermediate), (True, output)]:
        core = optimize_core(source / "model.safetensors", target, work / KEY, compact=compact)
        verify(work, core, max_width=5, tuned=True)
        if rules != generate_placement(core, "v2-dma"):
            raise ValueError("TP4 optimization changed the placement")
        source = target
    subprocess.run([sys.executable, HERE / "audit_layout.py", intermediate, output], check=True)


if __name__ == "__main__":
    build(*(Path(x).resolve() for x in sys.argv[1:]))
