import struct, copy


def distribute(rank, r, ns, syms, raw, off, g, rt):
    edges = []
    for j in range(g.edge_count):
        sz = int.from_bytes(raw[off : off + 4], "little")
        off += 4
        e = rt.Edge.FromString(raw[off : off + sz])
        off += sz
        edges.append((e.source, e.destination))
    assert off == len(raw)
    addresses = {x.name: x.address for x in rank.allocations}
    size = 1 << 20
    dma = next(
        j
        for j, n in enumerate(ns)
        if n.HasField("copy")
        and n.copy.destination.allocation == "peer-2"
        and all("FlagLaunch" in syms[l] for l in (j + 1, j + 2))
    )
    barrier = ns[dma + 1 : dma + 3]

    def val(a):
        return int.from_bytes(a.data[:8], "little")

    recv = val(barrier[1].kernel.arguments[0])
    receive_arena = next(x for x in rank.allocations if x.address == recv)
    rows = int(g.name[7:])
    slices = rows // 512
    count = 2 * slices
    assert rows in (2048, 4096, 8192) and receive_arena.nbytes >= (1 + slices) * size, (
        rows,
        receive_arena.nbytes,
    )
    assert ns[dma].copy.destination.offset == 32768
    print("Split plan", dma, rows, receive_arena.name, receive_arena.nbytes)
    groups = 0
    for i, s in enumerate(syms):
        if (
            not s.startswith("triton_poi_fused_cat_")
            or "DSATiledTopk" not in syms[i - 1]
        ):
            continue
        assert all("fused_cat_" in syms[j] for j in range(i, i + count))
        triples = [
            j
            for j in range(i - slices * 27 - 2, i)
            if "_gather_shared_paged_supertile" in syms[j]
        ]
        assert len(triples) == slices * 8
        start = triples[0]
        assert all(
            b == a + 1
            for a, b in edges
            if start <= a < i + count - 1 or start < b <= i + count - 1
        )
        omit = set()
        for k, j in enumerate(triples):
            assert (
                "contiguous_logits_tiled" in syms[j + 1]
                and "DSATiledTopk" in syms[j + 2]
            )
            # Only valid with KV cap <= 380416, 4 input tokens per pooled key.
            if 3 <= k % 8 <= 6:
                assert val(ns[j + 2].kernel.arguments[16]) == (k % 8) * 32768
                if k % 8 == 3:
                    final = ns[triples[k + 4] + 2].kernel
                    assert all(
                        ns[j + 2].kernel.arguments[h] == final.arguments[h]
                        for h in [5, 6]
                    )
                omit.update([j, j + 1, j + 2])
            if k // (slices * 4) != r:
                omit.update([j, j + 1, j + 2])
        keep = [ns[j] for j in range(start, i) if j not in omit]
        tasks = []
        for h in range(count):
            a = ns[i + h].kernel.arguments[0]
            idx = h % slices
            last = ns[triples[8 * idx + 7] + 2].kernel
            assert val(a) == val(last.arguments[4 - h // slices]), (
                i,
                h,
                hex(val(a)),
                [hex(val(x)) for x in last.arguments[:8]],
            )
            slot = (1 + (slices // 2) * (h // slices) + idx % (slices // 2)) * size
            if idx // (slices // 2) == r:
                t = copy.deepcopy(ns[dma])
                alloc = next(
                    x
                    for x in rank.allocations
                    if x.address <= val(a) and val(a) + size <= x.address + x.nbytes
                )
                t.copy.source.allocation = alloc.name
                t.copy.source.offset = val(a) - alloc.address
                t.copy.destination.offset = slot
                t.copy.nbytes = size
                tasks.append(t)
            else:
                assert not a.relocations
                a.data = struct.pack("<Q", recv + slot)
        assert len(tasks) == slices
        jobs = keep + barrier + tasks + barrier
        for j in range(start + len(jobs), i):
            t = rt.Node()
            t.empty.SetInParent()
            jobs.append(t)
        assert len(jobs) == i - start
        ns[start:i] = jobs
        groups += 1
    assert groups == 12
    print("DSA splits", r, groups)
