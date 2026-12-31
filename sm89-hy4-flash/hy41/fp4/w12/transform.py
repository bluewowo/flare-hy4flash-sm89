"""First schedule and prune the large graph, then restore BF16 projection math."""

import json
import os
from pathlib import Path
import struct
from optimize_tp2_core import (
    compress_zstd,
    decompress_zstd,
    digest,
    elf_text,
    load_proto_modules,
    sig_msg,
    write_st,
)
from ignition.signing import load_key
import collections


def create(orig_dir, dest_dir, signing_key_path, restore):
    if not __debug__:
        raise RuntimeError("Graph checks require Python assertions")
    T = Path.cwd()
    orig_core_path = orig_dir / "model.safetensors"
    (c, rt) = load_proto_modules()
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
        (a, b) = h[k]["data_offsets"]
        return full_tail[a:b]

    m = c.ProtectedCore.FromString(get_key("flare.manifest"))
    locations = c.LocationSet.FromString(get_key("flare.locations"))
    loc_map = {x.payload_id: x for x in locations.locations}
    key = load_key(signing_key_path)
    pub = key.public_key()
    if digest(pub.public_bytes_raw()) != m.signer:
        raise RuntimeError(
            f"Signing key {signing_key_path} does not match core signer digest {m.signer.hex()}; pass the same development-signing-key.pem used during `ignition export`."
        )
    deploy = m.deployments[0]
    dep = c.DeploymentBody.FromString(deploy.body)
    core = c.CoreBody.FromString(m.core_body)
    pub.verify(m.core_signature, sig_msg(m, 1, 0, m.core_body))
    pub.verify(deploy.signature, sig_msg(m, 2, 0, deploy.body))
    assert digest(deploy.body) == core.deployments[0].body_digest
    for signed in m.ranks:
        pub.verify(signed.signature, sig_msg(m, 3, signed.rank, signed.body))
        assert digest(signed.body) == dep.ranks[signed.rank].body_digest
    for loc in locations.locations:
        if loc.file:
            assert (orig_dir / loc.file).resolve().is_relative_to(orig_dir.resolve())
            assert (dest_dir / loc.file).resolve().is_relative_to(dest_dir.resolve())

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
        for g in rank.graphs:
            if g.name == "prefill4096":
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
                syms = [
                    (
                        rank.functions[n.kernel.function].symbol
                        if n.HasField("kernel")
                        else ""
                    )
                    for n in ns
                ]
                if restore:
                    import patch12

                    patch12.modify(ns, syms, rank, changes, sr.rank, T, read_res, c, rt)
                    changes[g.resource] = b"".join((encoded(n) for n in ns)) + raw[off:]
                    continue
                import distributed6 as dcp

                dcp.distribute(rank, sr.rank, ns, syms, raw, off, g, rt)
                syms = [
                    (
                        rank.functions[n.kernel.function].symbol
                        if n.HasField("kernel")
                        else ""
                    )
                    for n in ns
                ]
                used = set()

                def replace(fid, file):
                    if fid in used:
                        return
                    assert not any(
                        (fid in x.functions for x in rank.graphs if x.name != g.name)
                    )
                    fn = rank.functions[fid]
                    md = next((v for v in rank.modules if v.name == fn.module))
                    assert all((x.symbol.startswith("_$_str") for x in md.globals))
                    if md.globals:
                        del md.globals[:]
                    assert (
                        not md.globals
                        and sum((x.module == fn.module for x in rank.functions)) == 1
                    )
                    new = (T / file).read_bytes()
                    assert ".text." + fn.symbol in elf_text(new)
                    changes[md.cubin] = new
                    used.add(fid)

                replacements = {}

                def add_new(fid, file):
                    if fid in replacements:
                        return replacements[fid]
                    fn = rank.functions[fid]
                    md = next((v for v in rank.modules if v.name == fn.module))
                    a = rank.resources.add()
                    a.CopyFrom(rank.resources[md.cubin])
                    a.resource_id = 1340000 + len(replacements) + sr.rank * 10
                    j = len(rank.resources) - 1
                    new = (T / file).read_bytes()
                    names = [
                        x[6:]
                        for x in elf_text(new)
                        if x.startswith(".text.kernel_cutlass")
                    ]
                    assert len(names) == 1 and names[0].split("_Sm89Prefill")[1].rstrip(
                        "_0"
                    ) == fn.symbol.split("_Sm89Prefill")[1].rstrip("_0")
                    changes[j] = new
                    mod = rank.modules.add(name="hy41-layout-" + file, cubin=j)
                    f = rank.functions.add()
                    f.CopyFrom(fn)
                    f.symbol = names[0]
                    f.module = mod.name
                    fidnew = len(rank.functions) - 1
                    g.functions.append(fidnew)
                    replacements[fid] = fidnew
                    return fidnew

                counts = collections.Counter()
                for i, (n, s) in enumerate(zip(ns, syms)):
                    if not s:
                        continue
                    k = n.kernel
                    if "Sm89PrefillFc" in s and "V2Kernel" in s:
                        first = "Fc1" in s
                        assert list(k.grid) == (
                            [12, 1535, 1] if first else [1535, 12, 1]
                        )
                        assert k.shared == (33792 if first else 25856)
                        k.function = add_new(
                            k.function, "sw1d4.cubin" if first else "sw2d1.cubin"
                        )
                        k.grid[0] = 12
                        k.grid[1] = 1536 if first else 1535
                        counts["sw"] += 1
                    if s == "_prefill" and len(k.arguments) == 9:
                        replace(k.function, "ih4.cubin")
                        assert list(k.grid) == [4096 // 4, 1, 1]
                        k.block[0] = 1024
                        k.shared = 98816
                        next(
                            (
                                a
                                for a in rank.functions[k.function].attributes
                                if a.id == 8
                            )
                        ).value = 101376
                        counts["ih"] += 1
                    if s == "triton_poi_fused_mul_sigmoid_view_87":
                        k2 = ns[i + 1].kernel
                        assert (
                            syms[i + 1] == "_quant_rowwise_bf16_1pass_kernel"
                            and k2.grid[0] == 4096
                            and (k.arguments[2] == k2.arguments[0])
                        )
                        replace(k.function, "widefuse-8.cubin")
                        k.arguments[2].CopyFrom(k2.arguments[1])
                        k.arguments[3].CopyFrom(k2.arguments[2])
                        rank.functions[k.function].parameter_sizes[3] = 8
                        k.block[0] = 256
                        k.grid[0] = 4096
                        k.shared = 32
                        ns[i + 1].ClearField("kernel")
                        ns[i + 1].empty.SetInParent()
                        counts["g"] += 1
                assert counts["sw"] == 82
                print(sr.rank, counts)
                assert counts["ih"] == 79 * True and counts["g"] == 30 * True
                from ov10 import overlap

                changes[g.resource] = overlap(rank, g, raw, off, ns, syms, rt, encoded)
                continue
                changes[g.resource] = b"".join((encoded(n) for n in ns)) + raw[off:]
        assert changes
        if not restore:
            omit = {
                f"prefill{x}" for x in (256, 512, 1024, 1536, 2048, 2560, 3072, 3584)
            }
            omit.update({f"speculative{b}x2" for b in (1, 2, 4, 6, 8)})
            for catalog in (rank.graphs, rank.execution.graphs):
                assert omit.issubset({z.name for z in catalog})
                for j in reversed(range(len(catalog))):
                    if catalog[j].name in omit:
                        del catalog[j]
            ids = sorted({x for g in rank.graphs for x in g.functions})
            remap = {x: j for (j, x) in enumerate(ids)}
            modules = {rank.functions[x].module for x in ids}
            for g in rank.graphs:
                z = (
                    changes[g.resource]
                    if g.resource in changes
                    else read_res(rank, g.resource)
                )
                from swap11 import align

                z = align(rank, g, z, rt, encoded)
                off = 0
                parts = []
                active = set()
                for t in range(g.node_count):
                    n = int.from_bytes(z[off : off + 4], "little")
                    off += 4
                    node = rt.Node.FromString(z[off : off + n])
                    off += n
                    if node.HasField("kernel"):
                        active.add(node.kernel.function)
                        node.kernel.function = remap[node.kernel.function]
                    parts.append(encoded(node))
                assert active.issubset(set(g.functions))
                g.functions[:] = [remap[x] for x in g.functions]
                changes[g.resource] = b"".join(parts) + z[off:]
            fns = [rank.functions[x] for x in ids]
            mods = [x for x in rank.modules if x.name in modules]
            print("trim", len(rank.functions), len(fns), len(rank.modules), len(mods))
            del rank.functions[:]
            rank.functions.extend(fns)
            del rank.modules[:]
            rank.modules.extend(mods)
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
            new_hsh = digest(bytes(new_buf))
            for x in rank.resources:
                if x.stored.payload_id == old_pid:
                    x.stored.payload_id = new_hsh
            pd = next((p for p in rank.payloads if p.id == old_pid))
            pd.id = new_hsh
            pd.nbytes = len(new_buf)
            loca.payload_id = new_hsh
            bhead[loca.tensor].update(
                shape=[len(new_buf)], data_offsets=[0, len(new_buf)]
            )
            write_st(dest_blob, bhead, bindex, bytes(new_buf))
        sr.body = rank.SerializeToString()
        dep.ranks[sr.rank].body_digest = digest(sr.body)
    deploy.body = dep.SerializeToString()
    core.deployments[0].body_digest = digest(deploy.body)
    m.core_id = digest(
        m.core_id
        + deploy.body
        + (b"hy41-tp2-w12-bf16" if restore else b"hy41-tp2-w12-schedule")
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
        extra = (-pad + 4095) // 4096 * 4096
        old_end = h["align.000000"]["data_offsets"][1]
        body[old_end:old_end] = bytes(extra)
        for k, v in h.items():
            if "data_offsets" in v and v["data_offsets"][0] >= old_end:
                v["data_offsets"] = [i + extra for i in v["data_offsets"]]
        pad += extra
    body[: len(manifest_bytes) + pad] = manifest_bytes + bytes(pad)
    h["align.000000"].update(
        shape=[pad], data_offsets=[len(manifest_bytes), len(manifest_bytes) + pad]
    )
    h["flare.manifest"].update(
        shape=[len(manifest_bytes)], data_offsets=[0, len(manifest_bytes)]
    )
    (a, b) = h["flare.locations"]["data_offsets"]
    body[a:b] = ls_bytes
    out_st = dest_dir / "model.safetensors"
    write_st(out_st, h, pos, bytes(body))
    print(f"SUCCESS! Built signed optimized core: {out_st}")
    print(f"SHA256: {digest(out_st.read_bytes()).hex()}")
