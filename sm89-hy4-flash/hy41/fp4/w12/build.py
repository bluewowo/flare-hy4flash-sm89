"""This subprocess works only in a new private directory next to the raw export."""

import shutil
import subprocess
import sys
from pathlib import Path
from tp4 import KEY, verify
from optimize_tp2_core import optimize_core
from transform import create

HERE = Path(__file__).resolve().parent


def main(work, raw, target):
    if not __debug__:
        raise RuntimeError("Enable assertions")

    def check(path, final=False):
        verify(work, path, tp=2, fixed_tp2=True, short8=True, w12_final=final)

    check(raw)
    key = work / KEY
    for name in ("dense", "experts"):
        subprocess.run([sys.executable, HERE / (name + ".py")], check=True)
    for src, flags, out in [
        (HERE / "ih.cu", ["-DBT=4", "--fmad=false"], "ih4.cubin"),
        (HERE.parent / "decode/reload.cu", [], "reload.cubin"),
    ]:
        subprocess.run(
            ["nvcc", "-O3", "-arch=sm_89", "--cubin", *flags, src, "-o", out],
            check=True,
        )
    shutil.copy(HERE / "bf12.json", "bf12.json")
    packed = Path.cwd() / "packed"
    thin = Path.cwd() / "thin"
    optimize_core(
        orig_core_path=raw,
        dest_dir=packed,
        signing_key_path=key,
        flashinfer_root=work / "src/flashinfer",
    )
    check(packed / "model.safetensors")
    create(packed, thin, key, False)
    create(thin, target, key, True)
    check(target / "model.safetensors", True)


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
