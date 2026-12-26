"""Compare the graph before and after inserting the reversible layout."""

import hashlib
import json
import sys
from pathlib import Path
from generate_tp4_placement import decompress_zstd, load_proto_modules

if not __debug__:
    raise RuntimeError("Layout verification requires Python assertions")
c, rt = load_proto_modules()


def load(d):
    with open(d / "model.safetensors", "rb") as f:
        h = json.loads(f.read(int.from_bytes(f.read(8), "little")))
        tail = f.read()

    def val(k):
        i, j = h[k]["data_offsets"]
        return tail[i:j]

    m = c.ProtectedCore.FromString(val("flare.manifest"))
    locs = c.LocationSet.FromString(val("flare.locations"))
    ld = {x.payload_id: x for x in locs.locations}

    def read(r, rid):
        v = r.resources[rid]
        l = ld[v.stored.payload_id]
        with open(d / l.file, "rb") as f:
            h = json.loads(f.read(int.from_bytes(f.read(8), "little")))
            f.seek(h[l.tensor]["data_offsets"][0] + v.stored.offset, 1)
            raw = f.read(v.stored.nbytes)
        assert hashlib.sha256(raw).digest() == v.chunk_sha256[0]
        return decompress_zstd(raw, v.decoded_nbytes)

    return [c.RankBody.FromString(sr.body) for sr in m.ranks], read


a, ar = load(Path(sys.argv[1]))
b, br = load(Path(sys.argv[2]))


def graph(rank, g, reader):
    z = reader(rank, g.resource)
    off = 0

    def read(cls):
        nonlocal off
        n = int.from_bytes(z[off : off + 4], "little")
        off += 4
        off += n
        return cls.FromString(z[off - n : off])

    nodes = [read(rt.Node) for _ in range(g.node_count)]
    edges = [read(rt.Edge) for _ in range(g.edge_count)]
    assert off == len(z)
    return nodes, edges


assert len(a) == len(b) == 4
for old, new in zip(a, b):
    assert (
        old.rank == new.rank and old.initializers == new.initializers and old.allocations == new.allocations
    )
    assert (
        old.compressed_prepared_weights == new.compressed_prepared_weights and old.execution == new.execution
    )
    assert br(new, new.modules[-1].cubin) == Path(f"live{old.rank}.cubin").read_bytes()
    truth, ident, changed = 0, 0, 0
    for g, h in zip(old.graphs, new.graphs):
        assert g.name == h.name
        if not g.name.startswith(("speculative", "prefill")):
            assert g == h and ar(old, g.resource) == br(new, h.resource)
            ident += 1
            continue
        os, oe = graph(old, g, ar)
        ns, ne = graph(new, h, br)
        t = ns.pop(0).kernel
        assert new.functions[t.function].symbol == "transform"
        assert int.from_bytes(t.arguments[1].data, "little") == int(g.name == "speculative1x3")
        roots = set(range(len(os))) - {e.destination for e in oe}
        assert [e.destination - 1 for e in ne if e.source == 0] == sorted(roots)
        assert [(e.source, e.destination, e.data) for e in oe] == [
            (e.source - 1, e.destination - 1, e.data) for e in ne if e.source
        ]
        assert len(ns) == len(os)
        for orig, mod in zip(os, ns):
            if orig == mod:
                continue
            assert g.name == "speculative1x3"
            assert new.functions[mod.kernel.function].module == "three-rows"
            assert orig.kernel.arguments[4:] == mod.kernel.arguments[4:]
            assert all(
                v.data[:8] == u.data for v, u in zip(orig.kernel.arguments[:4], mod.kernel.arguments[:4])
            )
            assert orig.kernel.block == mod.kernel.block and orig.kernel.grid == mod.kernel.grid
            changed += 1
        truth += 1
    assert (truth, ident, changed) == (35, 24, 126)
    print(
        "OK",
        old.rank,
        "original DAG intact, transformed/untouched graphs, GEMVs:",
        truth,
        ident,
        changed,
        flush=True,
    )
