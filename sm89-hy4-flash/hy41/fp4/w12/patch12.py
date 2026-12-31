import struct, json, collections, copy


def modify(ns, syms, rank, changes, r, T, read_res, c, rt):
    from generate_tp4_placement import decompress_zstd

    cat = c.PreparedWeightCatalog.FromString(
        decompress_zstd(
            rank.compressed_prepared_weights.zstd,
            rank.compressed_prepared_weights.decoded_nbytes,
        )
    )
    names = {rank.allocations[v.allocation].address + v.offset: v for v in cat.views}
    plan = json.loads((T / "bf12.json").read_text())
    count = collections.Counter()
    bind = {}
    drop = set()

    def p(x):
        return int.from_bytes(x.data, "little")

    for i, s in enumerate(syms):
        if s == "_quant_k128_bf16_kernel":
            a = ns[i].kernel.arguments
            bind[p(a[1]), p(a[2])] = i
        if s != "_gemm_k128_fp8_kernel":
            continue
        z = ns[i].kernel
        a = z.arguments
        if (p(a[2]), p(a[3])) not in bind:
            continue
        w = bind[p(a[2]), p(a[3])]
        wa = ns[w].kernel.arguments[0]
        v = names[p(wa)]
        if list(v.shape) not in [[3072, 768], [4096, 1024]]:
            continue
        N, K = v.shape
        assert (
            v.name.endswith((".mlp.shared.down", "attention['q_b']"))
            and v.dtype == "bfloat16"
        )
        act = bind[p(a[0]), p(a[1])]
        assert (
            w < i
            and act < i
            and i - act <= 2
            and i - w < 60
            and act not in drop
            and w not in drop
        )
        assert list(ns[act].kernel.grid) == [128, K // 128, 1]
        aa = ns[act].kernel.arguments[0]
        out = a[4]
        assert not any(t.relocations for t in (aa, wa, out))
        assert p(out) + 4096 * N * 2 <= p(aa) or p(aa) + 4096 * K * 2 <= p(out)
        path, grid, block, shared = plan[str(K)]
        fid = z.function
        fn = rank.functions[fid]
        md = next(x for x in rank.modules if x.name == fn.module)
        if md.cubin not in changes:
            assert not any(
                fid in g.functions for g in rank.graphs if g.name != "prefill4096"
            )
            assert sum(f.module == fn.module for f in rank.functions) == 1
            assert all(x.symbol.startswith("_$_str") for x in md.globals)
            del md.globals[:]
            changes[md.cubin] = (T / path).read_bytes()
            fn.symbol = "hy_bf12"
            fn.parameter_sizes[:] = [8] * 5
            next(a for a in fn.attributes if a.id == 8).value = max(49152, shared)
        assert changes[md.cubin] == (T / path).read_bytes()
        args = [copy.deepcopy(j) for j in (aa, wa, out, a[-2], a[-1])]
        assert all(len(t.data) == 8 for t in args)
        del a[:]
        a.extend(args)
        z.grid[:] = [grid, 1, 1]
        z.block[:] = [block, 1, 1]
        z.shared = shared
        count[K] += 1
        drop.update([w, act])
    assert count == {768: 41, 1024: 12} and len(drop) == 106 and len(changes) == 2
    for j in drop:
        ns[j].ClearField("kernel")
        ns[j].empty.SetInParent()
    print("bf16", r, count, len(drop))
