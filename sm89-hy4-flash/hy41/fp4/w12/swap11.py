import struct, numpy as np

MB = 1 << 20


def align(rank, g, z, rt, encoded):
    if g.name not in (
        "speculative1x3",
        "speculative1x1",
        "speculative2x3",
        "speculative4x3",
        "prefill128",
        "vision1024",
        "prefill4096",
    ):
        return z
    big = next(a for a in rank.allocations if a.name == "device-20")
    small = next(a for a in rank.allocations if a.name == "device-15")
    assert small.nbytes == 96 * MB and big.nbytes == 682 * MB

    def refs(buf, addr, n):
        if len(buf) < 8:
            return []
        ptr = np.ndarray(len(buf) - 7, "<u8", buffer=buf, strides=(1,))
        return [
            (int(i), int(ptr[i]))
            for i in np.flatnonzero((ptr >= addr) & (ptr < addr + n))
        ]

    off = 0
    converted = 0
    parts = []
    mix = 0
    base = big.address + 64 * MB
    pf = g.name == "prefill4096"
    if not pf:
        assert not refs(z, base, 112 * MB), g.name
    for i in range(g.node_count):
        n = int.from_bytes(z[off : off + 4], "little")
        off += 4
        node = rt.Node.FromString(z[off : off + n])
        off += n
        if node.HasField("kernel"):
            k = node.kernel
            if pf and rank.functions[k.function].symbol == "_mix_kernel":
                orig = int.from_bytes(k.arguments[0].data, "little")
                assert (orig - big.address) // MB == (455 if mix == 0 else 359)
                base = [
                    orig - 96 * MB,
                    big.address + 480 * MB,
                    orig + 96 * MB,
                    big.address + 480 * MB,
                ][mix]
                mix += 1
            for arg in k.arguments:
                buf = bytearray(arg.data)
                for ix, x in refs(buf, small.address, small.nbytes):
                    assert not arg.relocations
                    if pf:
                        assert x == small.address and mix and converted // 4 + 1 == mix
                    struct.pack_into("<Q", buf, ix, base + x - small.address)
                    converted += 1
                arg.data = bytes(buf)
        elif node.HasField("copy") or node.HasField("memset"):
            items = (
                [node.copy.source, node.copy.destination]
                if node.HasField("copy")
                else [node.memset.destination]
            )
            for item in items:
                if item.allocation == small.name:
                    assert not pf
                    item.allocation = big.name
                    item.offset += 64 * MB
                elif item.allocation == big.name and not pf:
                    assert item.offset < 32 * MB or item.offset >= 186 * MB
        parts.append(encoded(node))
    result = b"".join(parts) + z[off:]
    assert b"device-15" not in result and not refs(result, small.address, small.nbytes)
    assert not pf or (mix == 4 and converted == 16)
    print(g.name, converted)
    return result
