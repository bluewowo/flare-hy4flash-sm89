import struct
import numpy as np


def overlay(rank, cat, rt, changes, read_res, encoded, rank_index, reload_cubin, *, short8=False):
    U = 1 << 20
    weights, scratch = ("device-39", "device-20") if short8 else ("device-37", "device-21")
    w = next(a for a in rank.allocations if a.name == weights)
    s = next(a for a in rank.allocations if a.name == scratch)
    assert w.nbytes == (44308 if short8 else 44306) * U
    assert s.nbytes == (566 if short8 else 682) * U
    layers = 2 if short8 else 4
    end_page = 42588 if short8 else 42918
    dirty = (232 if short8 else 1) * U
    start = (236 if short8 else 2) * U
    lo, hi = [
        next(
            v.offset
            for v in cat.views
            if v.name == f"weights.draft.layers[{i}].attention['qkv_a'].weight.values"
        )
        for i in (0, layers)
    ]
    assert (
        42258 * U < lo < 42260 * U < end_page * U < hi < (end_page + 2) * U
        and start + hi - lo < s.nbytes
        and lo % 256 == hi % 256 == 0
    )
    assert not any(x.allocation == s.name for x in rank.initializers)
    for v in cat.views:
        if rank.allocations[v.allocation].name == w.name and lo < v.offset + v.nbytes and v.offset < hi:
            assert v.name.startswith("weights.draft.layers[") and v.offset >= lo and v.offset + v.nbytes <= hi
    addr = s.address + start
    count = 0
    for x in list(rank.initializers):
        b = x.destination_offset
        end = b + x.source.slice.nbytes
        if x.allocation == w.name and b < hi and end > lo:
            assert lo <= b and end <= hi
            y = rank.initializers.add()
            y.CopyFrom(x)
            y.allocation = s.name
            y.destination_offset = start + b - lo
            count += 1
    assert count == 22 * layers
    mod = "hy41-restore-draft"
    j = len(rank.resources)
    fid = len(rank.functions)
    r = rank.resources.add()
    r.CopyFrom(rank.resources[0])
    assert max(x.resource_id for x in rank.resources) < 1000000
    r.resource_id = 1000000 + rank_index
    rank.modules.add(name=mod, cubin=j)
    rank.functions.add(module=mod, symbol="restore_vectors", parameter_sizes=[8, 8, 8, 4])
    changes[j] = reload_cubin

    def op(g, read):
        g.functions.append(fid)
        node = rt.Node()
        k = node.kernel
        k.function = fid
        k.grid.extend([512, 1, 1])
        k.block.extend([256, 1, 1])
        for ptr in (addr, w.address + lo, s.address + dirty):
            k.arguments.add(data=struct.pack("<Q", ptr))
        k.arguments.add(data=struct.pack("<I", (hi - lo) // 16 if read else 0))
        return node

    def refs(buf, l, h):
        if len(buf) < 8:
            return []
        ptr = np.ndarray(len(buf) - 7, "<u8", buffer=buf, strides=(1,))
        return [(int(i), int(ptr[i])) for i in np.flatnonzero((ptr >= l) & (ptr < h))]

    readers = writers = patched = 0
    for g in rank.graphs:
        z = changes[g.resource] if g.resource in changes else read_res(rank, g.resource)
        src = refs(z, w.address + lo, w.address + hi)
        hits = refs(z, s.address + dirty if short8 else addr, s.address + s.nbytes)
        if short8 and g.name.startswith("speculative"):
            assert not refs(z, s.address + 182 * U, s.address + s.nbytes), g.name
        if not (src or hits or g.name.startswith("vision") or (short8 and g.name.startswith("prefill"))):
            continue
        assert not (src and hits), g.name
        off = 0

        def parse(kind):
            nonlocal off
            n = int.from_bytes(z[off : off + 4], "little")
            off += 4
            obj = kind.FromString(z[off : off + n])
            off += n
            return obj

        ns = [parse(rt.Node) for _ in range(g.node_count)]
        es = [parse(rt.Edge) for _ in range(g.edge_count)]
        assert off == len(z)
        if short8 and g.name in ("prefill128", "prefill256"):
            # These captures preserve the two draft layers. Leave any prior dirty state intact.
            assert not src and not hits
            assert not refs(z, s.address + 70 * U, s.address + s.nbytes)
            for nd in ns:
                if nd.HasField("copy"):
                    for endpoint in (nd.copy.destination, nd.copy.source):
                        if endpoint.allocation == s.name:
                            assert endpoint.offset + nd.copy.nbytes < dirty
            continue
        if src:
            assert g.name.startswith("speculative") and g.name.endswith(("x2", "x3"))
            nfix = 0
            for n in ns:
                if not n.HasField("kernel"):
                    continue
                for arg in n.kernel.arguments:
                    buf = bytearray(arg.data)
                    for ix, x in refs(buf, w.address + lo, w.address + hi):
                        assert x % 128 == 0
                        struct.pack_into("<Q", buf, ix, addr + (x - w.address - lo))
                        nfix += 1
                    arg.data = bytes(buf)
            assert nfix == len(src)
            starts = set(range(len(ns))) - {e.destination for e in es}
            for e in es:
                e.source += 1
                e.destination += 1
            es = [rt.Edge(source=0, destination=i + 1, data=bytes(8)) for i in sorted(starts)] + es
            ns.insert(0, op(g, True))
            readers += 1
            patched += nfix
        else:
            assert g.name.startswith(("vision", "prefill")), g.name
            ends = set(range(len(ns))) - {e.source for e in es}
            for i in sorted(ends):
                es.append(rt.Edge(source=i, destination=len(ns), data=bytes(8)))
            ns.append(op(g, False))
            writers += 1
        g.node_count = len(ns)
        g.edge_count = len(es)
        changes[g.resource] = b"".join(map(encoded, ns + es))
    expected = (10, 370, 8) if short8 else (6, 444, 12)
    assert (readers, patched, writers) == expected, (readers, patched, writers)
    print("DFly2.1 scratch overlay", rank.rank, "MiB", (hi - lo) / U, readers, patched, writers, flush=True)
