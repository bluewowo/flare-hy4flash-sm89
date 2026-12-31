import struct, collections


def overlap(rank, g, raw, off, ns, syms, rt, encoded):
    edges = set()
    for _ in range(g.edge_count):
        size = int.from_bytes(raw[off : off + 4], "little")
        off += 4
        e = rt.Edge.FromString(raw[off : off + size])
        off += size
        assert e.data == bytes(8) and e.source < e.destination
        edges.add((e.source, e.destination))
    assert len(edges) == g.edge_count and off == len(raw)
    a = next(x for x in rank.allocations if x.name == "device-20")
    assert a.nbytes >= 566 * 2**20
    lo = a.address + 276 * 2**20
    hi = lo + 80 * 2**20
    assert a.nbytes == 682 * 2**20
    import numpy as np

    def read(i, j):
        return int.from_bytes(ns[i].kernel.arguments[j].data[:8], "little")

    def move(i, consumer, slot, offq, span):
        k = ns[i].kernel
        assert k.grid[0] <= 8192
        ptrs = (slot, slot + span - 2**20)
        for j, z in enumerate(ptrs):
            old = k.arguments[offq + j]
            assert len(old.data) == 8 and not old.relocations
            v = struct.pack("<Q", z)
            args = ns[consumer].kernel.arguments
            assert sum(a.data.count(old.data) for a in args) == 1
            for arg in args:
                if old.data in arg.data:
                    assert not arg.relocations
                    arg.data = arg.data.replace(old.data, v)
            old.data = v

    ops = collections.Counter()
    splice = collections.defaultdict(list)
    for i, s in enumerate(syms):
        if s != "_prefill" or not "FlagLaunch" in syms[i - 1]:
            continue
        if (
            i < 350
            or "QuantLaunch" not in syms[i - 22]
            or not ns[i - 20].HasField("copy")
        ):
            continue
        jobs = []
        if syms[i + 23] != "triton_poi_fused_mul_sigmoid_view_87":
            continue
        where = i + 23
        assert syms[where - 7] == "_swa_mla_prefill_kernel"
        specs = [
            (i + 3, i + 5, 2, 6),
            (i + 9, i + 10, 1, 9),
            (where - 3, where - 1, 1, 25),
            (where + 2, where + 4, 1, 25),
        ]
        assert ns[i + 2].kernel.function == ns[where - 4].kernel.function
        assert read(i + 2, 0) == read(where - 4, 0)
        assert all(
            ns[t].kernel.grid[0] == x
            for t, x in [
                (i + 3, 1600),
                (i + 9, 256),
                (where - 3, 8192),
                (where + 2, 3072),
            ]
        )
        for j in range(i - 20, where + 5):
            b = ns[j].SerializeToString()
            if len(b) < 8:
                continue
            ar = np.ndarray(len(b) - 7, "<u8", buffer=b, strides=(1,))
            assert not ((ar >= lo) & (ar < hi)).any()
        move(i + 2, i + 5, lo + 66 * 2**20, 1, 13 * 2**20)
        move(where - 4, where - 1, lo + 66 * 2**20, 1, 13 * 2**20)
        ns[where - 4].ClearField("kernel")
        ns[where - 4].empty.SetInParent()
        cur = lo
        for j, cons, offq, span in specs:
            t = syms[j]
            assert t in [
                "_quant_rowwise_bf16_1pass_kernel",
                "_mxfp8_to_rowwise_1pass_kernel",
                "_mxfp8_to_k128_kernel",
                "_quant_k128_bf16_kernel",
            ], (i, j, t)
            assert "Kernel2" in syms[cons] or syms[cons] == "_gemm_k128_fp8_kernel"
            move(j, cons, cur, offq, span * 2**20)
            cur += span * 2**20
            assert cur <= hi
            ops[t] += 1
            jobs.append(j)
        if jobs:
            pred = i - 20
            for j in jobs:
                assert [u for u, v in edges if v == j] == [j - 1] and [
                    v for u, v in edges if u == j
                ] == [j + 1]
                edges.remove((j - 1, j))
                edges.add((j - 1, j + 1))
                edges.add((pred, j))
                splice[i - 19].append(j)
                pred = j
    print(ops, "overlap groups", len(splice))
    # Split off shared path after first projection, reuse the identical quantized input.
    mb = 2**20

    def slot(m):
        assert 276 <= m < 356
        return a.address + m * mb

    def link(src, j, dest, loc, delta=0):
        arg = ns[src].kernel.arguments[j]
        orig = arg.data
        assert not arg.relocations and len(orig) == 8
        new = struct.pack("<Q", slot(loc))
        for t in dest:
            cnt = 0
            for z in ns[t].kernel.arguments:
                if orig in z.data:
                    assert not z.relocations
                    cnt += z.data.count(orig)
                    z.data = z.data.replace(orig, new)
            assert cnt == 1, (src, j, t, cnt)
        arg.data = new

    groups_moe = 0
    for i, s in enumerate(syms):
        if "PrefillFc1V2Kernel" not in s:
            continue
        assert "QuantLaunch" in syms[i - 33] and ns[i - 31].HasField("copy")
        assert syms[i - 11] == "_prefill" and "add_82" in syms[i + 14]
        assert ns[i - 7].kernel.function == ns[i + 6].kernel.function and read(
            i - 7, 0
        ) == read(i + 6, 0)
        assert all((j, j + 1) in edges for j in range(i - 8, i + 14))
        for j in range(i - 31, i + 15):
            buf = ns[j].SerializeToString()
            if len(buf) < 8:
                continue
            ar = np.ndarray(len(buf) - 7, "<u8", buffer=buf, strides=(1,))
            assert not ((ar >= lo) & (ar < hi)).any(), (i, j)
        jobs = []
        for jj, cc, b, z, span in [
            (-6, -4, 2, 276, 6),
            (4, 5, 2, 282, 6),
            (7, 9, 1, 288, 6),
            (12, 13, 1, 294, 4),
        ]:
            t = i + jj
            assert syms[t] in (
                "_mxfp8_to_rowwise_1pass_kernel",
                "_quant_rowwise_bf16_1pass_kernel",
                "_quant_k128_bf16_kernel",
                "_mxfp8_to_k128_kernel",
            ), (i, syms[t])
            assert "Kernel2" in syms[i + cc] or "_gemm_k128_fp8_kernel" == syms[i + cc]
            move(t, i + cc, slot(z), b, span * mb)
            jobs.append(t)
        move(i - 7, i - 4, slot(298), 1, 13 * mb)
        move(i + 6, i + 9, slot(298), 1, 13 * mb)
        ns[i + 6].ClearField("kernel")
        ns[i + 6].empty.SetInParent()
        # shared up [4096,1536], activation [4096,768], down [4096,3072]
        arg = ns[i + 9].kernel.arguments[0]
        old = ns[i + 10].kernel.arguments[0].data
        assert not arg.relocations and arg.data.count(old) == 1 and len(old) == 8
        assert ns[i + 10].kernel.arguments[1].data == old
        new = struct.pack("<Q", slot(311))
        arg.data = arg.data.replace(old, new)
        for z in ns[i + 10].kernel.arguments[:2]:
            assert not z.relocations
            z.data = new
        link(i + 10, 2, [i + 11], 323)
        move(i + 11, i + 13, slot(329), 1, 4 * mb)
        link(i + 13, 4, [i + 14], 298)
        pred = i - 31
        for j in jobs:
            assert [u for u, v in edges if v == j] == [j - 1] and [
                v for u, v in edges if u == j
            ] == [j + 1]
            edges.remove((j - 1, j))
            edges.add((j - 1, j + 1))
            edges.add((pred, j))
            splice[i - 30].append(j)
            pred = j
        # Only join once both paths have materialized their FP32/BF16 outputs.
        assert (
            ns[i + 8].HasField("memset")
            and ns[i + 8].memset.destination.allocation == "device-13"
        )
        edges.remove((i + 6, i + 8))
        edges.add((i + 6, i + 14))
        edges.add((i - 4, i + 8))
        splice[i - 3].extend([i + 8, i + 9, i + 10, i + 11, i + 13])
        groups_moe += 1
    assert groups_moe == 41
    print("overlap shared MoE groups", groups_moe)
    moved = set(sum(splice.values(), []))
    indices = []
    for j in range(len(ns)):
        if j not in moved:
            indices.extend(splice[j] + [j])
    assert sorted(indices) == list(range(len(ns)))
    mapping = {j: i for i, j in enumerate(indices)}
    pairs = sorted(
        ((mapping[u], mapping[v]) for u, v in edges), key=lambda x: (x[1], x[0])
    )
    assert all(u < v for u, v in pairs)
    g.edge_count = len(pairs)
    return b"".join(encoded(ns[j]) for j in indices) + b"".join(
        encoded(rt.Edge(source=u, destination=v, data=bytes(8))) for u, v in pairs
    )
