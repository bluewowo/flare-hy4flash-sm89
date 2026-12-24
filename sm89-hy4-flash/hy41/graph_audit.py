import json, struct, sys, collections
from pathlib import Path
from generate_tp4_placement import decompress_zstd, load_proto_modules

c, rt = load_proto_modules()
for directory in sys.argv[1:]:
    orig_dir = Path(directory)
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
        with (orig_dir / loca.file).open("rb") as ff:
            h2 = json.loads(ff.read(int.from_bytes(ff.read(8), "little")))
            ff.seek(h2[loca.tensor]["data_offsets"][0] + res.stored.offset, 1)
            raw = ff.read(res.stored.nbytes)
        return decompress_zstd(raw, res.decoded_nbytes)

    for sr in m.ranks:
        rank = c.RankBody.FromString(sr.body)
        for g in rank.graphs:
            if g.name in ("prefill2048", "prefill3072", "prefill4096", "prefill6144", "prefill8192"):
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
                cnt = collections.Counter(syms)
                counts = {
                    "fc1": cnt["_prefill_fc1_w8a8_k128_kernel"],
                    "fc2": cnt["_prefill_fc2_w8a8_k128_noatomic_kernel"],
                    "dense_E4M3": sum(v for k, v in cnt.items() if "e4m3" in k.lower()),
                    "dense_K128": cnt["_gemm_k128_fp8_kernel"],
                }
                print("rank", sr.rank, g.name, "nodes", len(syms), counts)
                if sr.rank == 0:
                    pairs = collections.Counter()
                    for i, s in enumerate(syms):
                        if (
                            i < 2
                            or s != "_gemm_k128_fp8_kernel"
                            or syms[i - 2 : i] != ["_quant_k128_bf16_kernel"] * 2
                        ):
                            continue
                        a, w = ns[i - 2].kernel.grid, ns[i - 1].kernel.grid
                        pairs[a[0] * 32, w[0] * 32, w[1] * 128] += 1
                    print("BF16 inputs to K128 quantization, (M,N,K)", dict(pairs))
