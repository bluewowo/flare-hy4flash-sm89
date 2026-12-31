"""Prepare a locally signed Hy4.1 core for the selected tensor parallel degree."""

import json
import os
from pathlib import Path
import sys
import subprocess
import tempfile
from tp4 import CONFIG, KEY, PROFILE, SCRIPTS, preflight, require, run, short_profile
from tp4 import verify as verify_tp4, w12_profile
from verify_input import check_ready

HERE = Path(__file__).resolve().parent


FP4 = sys.argv[2:] == ["--fp4"]
TP = 2 if FP4 else 4
SHORT8 = FP4 and short_profile(Path(os.environ["WORK_DIR"]))


W12 = FP4 and w12_profile(Path(os.environ["WORK_DIR"]))


def verify(work, path, *, final=False):
    if FP4:
        return verify_tp4(work, path, tp=2, fixed_tp2=True, short8=SHORT8, w12_final=W12 and final)
    return verify_tp4(work, path, max_width=5, tuned=is_tuned(work))


def is_tuned(work):
    return not FP4 and (work / "tensor-parallel").read_text().strip() == "hy41-tp4-k128-4096-tuned"


def build(work):
    out = work / "cores" / "optimized"
    placement = work / "bin/flare.placement.json"
    if not out.exists():
        raw_file = work / "raw-core.txt"
        if not raw_file.exists():
            ckpt = Path(os.environ["CKPT"]).resolve()

            check_ready(ckpt, FP4)
            os.environ.update(CKPT=str(ckpt), CFG=str(work / CONFIG))
            if FP4:
                run("bash", HERE / "fp4/export.sh", "w12" if W12 else "short8" if SHORT8 else "four")
            else:
                run("bash", HERE / "export.sh", "--speculative-token-capacity", "48")
            candidates = list((work / "cores/models").glob("*/*/model.safetensors"))
            require(len(candidates) == 1, f"Expected one exported core in {work / 'cores/models'}")
            verify(work, candidates[0])
            raw_file.write_text(str(candidates[0]))
        raw = Path(raw_file.read_text().strip())
        require(raw.resolve().is_relative_to((work / "cores/models").resolve()), "Unexpected raw core path")
        verify(work, raw)
        with tempfile.TemporaryDirectory(prefix="patch-", dir=work / "cores") as tmp:
            target = Path(tmp) / "signed"
            if W12:
                subprocess.run([sys.executable, HERE / "fp4/w12/build.py", work, raw, target], cwd=tmp, check=True)
            else:
                run(
                    sys.executable,
                    *(
                        [HERE / "fp4/optimize.py", *(["--short8"] if SHORT8 else [])]
                        if FP4
                        else [SCRIPTS / "optimize_tp4_core.py", "--simt-small-projection"]
                    ),
                    "--core",
                    raw,
                    "--out",
                    target,
                    "--signing-key",
                    work / KEY,
                    "--flashinfer",
                    work / "src/flashinfer",
                )
            verify(work, target / "model.safetensors", final=True)
            if is_tuned(work):
                # Compile and verify both passes before making the core visible to serve.
                tuned = Path(tmp) / "tuned"
                subprocess.run(
                    [sys.executable, HERE / "tp4/build.py", work, target, tuned],
                    cwd=tmp,
                    check=True,
                )
                target = tuned
            target.rename(out)
    verify(work, out / "model.safetensors", final=True)
    placement.with_suffix(".tmp").write_text(json.dumps(expected_rules(out / "model.safetensors"), indent=2))
    placement.with_suffix(".tmp").replace(placement)
    print("Prepared", out)


def expected_rules(core):
    if W12:
        return json.loads((HERE / "fp4/w12/placement.json").read_text())
    if FP4:
        from fp4.profile import placement

        from tp4 import compact_profile

        return placement(core, short8=SHORT8, compact=compact_profile(Path(os.environ["WORK_DIR"])))
    from generate_tp4_placement import generate_placement

    return generate_placement(core, "v2-dma")


def main(action):
    work = Path(os.environ["WORK_DIR"]).resolve()
    if action == "gpu":
        return preflight(TP)
    if action in ("up", "build"):
        if not (work / "cores/optimized").exists():
            preflight(TP)
        build(work)
        if action == "build":
            return
    core = work / "cores/optimized/model.safetensors"
    print("Using", core, flush=True)
    verify(work, core, final=True)
    placement = work / "bin/flare.placement.json"
    rules = json.loads(placement.read_text())
    require(rules == expected_rules(core), "Placement differs from this local core")
    require({r.get("rank") for r in rules if "rank" in r} == set(range(TP)), "Incomplete placement")
    if FP4:
        from fp4.profile import launch

        return launch(work, core, action == "check", short8=SHORT8)
    os.environ.update(
        FLARE_BIN=str(work / "bin/flare"),
        CONFIG=str(work / CONFIG),
        PUBLISHER=str(work / PROFILE),
        TRUST_STORE=str(work / "trust.toml"),
        FLARE_HOST=os.getenv("FLARE_HOST", "127.0.0.1"),
    )
    args = ["bash", str(SCRIPTS / "serve_tp4_fp8.sh"), str(core), "--custom-profile"]
    if action == "check":
        args.append("--check")
    os.execvp("bash", args)


if __name__ == "__main__":
    require(FP4 or len(sys.argv) == 2, "Invalid deployment options")
    main(sys.argv[1])
