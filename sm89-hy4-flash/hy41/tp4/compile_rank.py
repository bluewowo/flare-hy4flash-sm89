"""Check every BF16 tile and compile rank-specific SM89 kernels offline."""

import json
import sys
import struct
import subprocess
from pathlib import Path
import numpy as np
from generate_tp4_placement import decompress_zstd, load_proto_modules

HERE = Path(__file__).resolve().parent
if not __debug__:
    raise RuntimeError("Tile verification requires Python assertions")
idx = int(sys.argv[2])
c, rt = load_proto_modules()
orig_dir = Path(sys.argv[1])
orig_core_path = orig_dir / "model.safetensors"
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


def read_res(rank, rid: int) -> bytes:
    res = rank.resources[rid]
    loca = loc_map[res.stored.payload_id]
    assert (orig_dir / loca.file).resolve().is_relative_to(orig_dir)
    with (orig_dir / loca.file).open("rb") as ff:
        h2 = json.loads(ff.read(int.from_bytes(ff.read(8), "little")))
        ff.seek(h2[loca.tensor]["data_offsets"][0] + res.stored.offset, 1)
        raw = ff.read(res.stored.nbytes)
    return decompress_zstd(raw, res.decoded_nbytes)


sr = m.ranks[idx]
assert sr.rank == idx
rank = c.RankBody.FromString(sr.body)
v = rank.compressed_prepared_weights
vs = c.PreparedWeightCatalog.FromString(decompress_zstd(v.zstd, v.decoded_nbytes)).views
w = rank.allocations[next(v.allocation for v in vs if v.name == "weights.layers[0].attention['q_b']")]
rows = {
    w.address + x.offset: x
    for x in vs
    if x.name.startswith("weights.layers[")
    and x.name.endswith(("attention['q_b']", "attention['gate']", "attention['o_proj']"))
}
g = next(x for x in rank.graphs if x.name == "speculative1x3")
raw = read_res(rank, g.resource)
off = 0
found = {}
for i in range(g.node_count):
    sz = int.from_bytes(raw[off : off + 4], "little")
    off += 4
    n = rt.Node.FromString(raw[off : off + sz])
    off += sz
    k = n.kernel
    if not n.HasField("kernel"):
        continue
    addr = next(
        (
            int.from_bytes(arg.data[:8], "little")
            for arg in k.arguments
            if int.from_bytes(arg.data[:8], "little") in rows
        ),
        0,
    )
    if addr in rows:
        vv = rows[addr]
        dim, kk = vv.shape
        found[addr] = (k.function, k)

a = rank


def read_weight(rank, view):
    name = rank.allocations[view.allocation].name
    ini = next(
        x
        for x in rank.initializers
        if x.allocation == name
        and x.destination_offset <= view.offset
        and x.destination_offset + x.source.slice.nbytes >= view.offset + view.nbytes
    )
    sl = ini.source.slice
    l = loc_map[sl.payload_id]
    assert (orig_dir / l.file).resolve().is_relative_to(orig_dir)
    with open(orig_dir / l.file, "rb") as file:
        header = json.loads(file.read(int.from_bytes(file.read(8), "little")))
        file.seek(header[l.tensor]["data_offsets"][0] + sl.offset + view.offset - ini.destination_offset, 1)
        return bytearray(file.read(view.nbytes))


assert len(found) == len(rows) == 126
peak = 0
for adr, v in rows.items():
    assert v.dtype == "bfloat16" and v.offset % 256 == v.nbytes % 4096 == 0
    raw = read_weight(a, v)
    assert len(raw) == v.nbytes
    values = np.frombuffer(raw, dtype="<u2").reshape(-1, 32, 8)
    masks = ((values & 0x7800) != 0x3800).any(axis=2).sum(axis=1)
    peak = max(peak, int(masks.max()))
    if peak > 31:
        raise ValueError(f"Too many exception vectors in {v.name}")
print("rank", idx, "peak", peak, "/ 31, verified", len(rows))


def shape(k):
    m, K, K2, N, u, v, r = [int.from_bytes(b.data, "little") for b in k.arguments[4:]]
    assert m == 3 and K == K2 and (u, v, r) == (1, 1, 1)
    return N, K, k.block[0], N // k.grid[0]


shapes = sorted(set(shape(k) for _, k in found.values()))
assert len(shapes) == 6 and len(rows) == len(found) == 126
mapping = {str(f): str(4500 + shapes.index(shape(k))) for f, k in found.values()}
assert len(mapping) == 6
print(idx, shapes, flush=True)
assert sum(r.nbytes for r in rows.values()) == 2016 * 2**20
for ad, v in rows.items():
    f, k = found[ad]
    assert (
        int.from_bytes(k.arguments[1].data[:8], "little") == ad
        and list(v.shape) == list(shape(k)[:2])
        and v.dtype == "bfloat16"
        and v.offset % 256 == v.nbytes % 4096 == 0
        and v.offset + v.nbytes <= w.nbytes
    )
    assert "SmallNGemvKernel" in a.functions[f].symbol and list(a.functions[f].parameter_sizes) == [
        16
    ] * 4 + [4] + [8] * 5 + [4]
    assert k.grid[1:] == [1, 1] and k.block[1:] == [1, 1]
    assert k.grid[0] * shape(k)[-1] == v.shape[0]
    assert v.allocation == next(i for i, t in enumerate(a.allocations) if t.name == w.name)


def write(name, t):
    Path(name).write_text(t)


write(f"map{idx}.json", json.dumps(mapping))
s = (HERE / "gemv.cuh").read_text()
s += "".join(f"DEF({4500+j}," + ",".join(map(str, z)) + ")\n" for j, z in enumerate(shapes))
s += (
    "#define NMAT 126\n__constant__ unsigned long long offsets[NMAT]={"
    + ",".join(str(v.offset) + "ull" for v in rows.values())
    + "};\n__constant__ unsigned tiles[NMAT]={"
    + ",".join(str(v.nbytes // 4096) for v in rows.values())
    + "};\n"
)
s += (HERE / "transform.cuh").read_text()
write(f"live{idx}.cu", s)
subprocess.run(
    ["nvcc", "-arch=sm_89", "-cubin", "-O3", "-Xptxas=-v", f"live{idx}.cu", "-o", f"live{idx}.cubin"],
    check=True,
)

subprocess.run(
    ["nvcc", "-O3", "-arch=sm_89", "--cubin", f"-DRANK={idx}", HERE / "ar.cu", "-o", f"ar{idx}.cubin"],
    check=True,
)
