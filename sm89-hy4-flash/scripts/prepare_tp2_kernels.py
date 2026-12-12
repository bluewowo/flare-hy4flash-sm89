#!/usr/bin/env python3
"""Extract isolated SM89 kernel sources for the Hy4 TP2 capture from patched FlashInfer."""

import argparse
import hashlib
from pathlib import Path

PAGED = "d76de7e26ca1c5f8748da3bf32cfcb577bf0b769069a7e29c0e528b15b58dba9"
MOE = "b9bf8dd56d26e7ecb097f92f03e78145d0544109cb178c56d0d4da4e397e641e"


def read_source(path, digest):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"Unqualified source revision: {path}")
    return data.decode()


def persistent_logits(source):
    """Generate the 16-program K grid for the range-masked Top-K consumer."""
    start = source.index("@triton.jit\ndef _sm89_contiguous_logits_tiled_q_kernel")
    kernel = source[start:].split("\n\n@triton.jit", 1)[0]
    prefix, body = kernel.split("    k_tile = k0 // BLOCK_K", 1)
    prefix = prefix.replace("    k0 = kb * CHUNK_K\n", "")
    prefix = prefix.replace("    offs_k = k0 + tl.arange(0, CHUNK_K)\n", "")
    coords, tail = body.split("    max_ke =", 1)
    compute = tail.split("        return\n", 1)[1]
    loop = """    max_ke = tl.max(ke, axis=0)
    for ix in tl.range(kb, tl.cdiv(max_ke, CHUNK_K), tl.num_programs(1), num_stages=1):
        k0 = ix * CHUNK_K
        offs_k = k0 + tl.arange(0, CHUNK_K)
"""
    body = "    k_tile = k0 // BLOCK_K" + coords.rstrip() + "\n" + compute
    indented = "\n".join("    " + line if line else "" for line in body.splitlines())
    return "import triton\nimport triton.language as tl\n" + prefix + loop + indented.rstrip() + "\n"


def projection_sources(source):
    """Build separate compilation inputs. Only the named projection from each is usable."""
    load = "ld.global.nc.L1::no_allocate.L2::128B.v4.u32"
    fc1 = source.replace(load, "ld.global.nc.L1::no_allocate.v4.u32")
    # The pinned FC2 branch covers three complete K tiles per split (768 / 2 / 128).
    lines = source.splitlines(keepends=True)
    pos = 7548 - 1
    if lines[pos].strip() != "for t_off in range(n_full):" or fc1 == source:
        raise ValueError("Projection specialization sites do not match")
    lines[pos] = lines[pos].replace("range(n_full)", "cutlass.range_constexpr(3)")
    return fc1, "".join(lines)


def prepare(root, dest):
    b12x = root / "flashinfer/experimental/b12x"
    paged = read_source(b12x / "attention/dsa_indexer/paged.py", PAGED)
    moe = read_source(b12x / "moe/_shared/kernels/w4a8_sm89.py", MOE)
    fc1, fc2 = projection_sources(moe)
    sources = {
        "dsa_logits.py": persistent_logits(paged),
        "fc1/w4a8_sm89.py": fc1,
        "fc2/w4a8_sm89.py": fc2,
    }
    for name, text in sources.items():
        compile(text, name, "exec")
    dest.mkdir(mode=0o700, parents=True, exist_ok=False)
    for name, text in sources.items():
        path = dest / name
        path.parent.mkdir(exist_ok=True)
        path.write_text(text)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("flashinfer", type=Path, help="Patched FlashInfer 9bf66487 checkout")
    parser.add_argument("output", type=Path, help="Unused directory outside the import path")
    args = parser.parse_args()
    prepare(args.flashinfer, args.output)
