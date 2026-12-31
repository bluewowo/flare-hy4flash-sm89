"""Build a local Hy4-Flash TP2 or TP4 core and verify its deployment contract."""
from __future__ import annotations

import hashlib
import json
import os
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

PACK = Path(__file__).resolve().parents[1]
SCRIPTS = PACK / "scripts"
MODEL = "tencent/Hy4-flash-FP8"
REV = "c658d020bd502f2d388328caf73dbda42668de54"
INDEX = "model.safetensors.index.json"
SOURCE_HASHES = {
    name: digest for digest, name in (
        line.split() for line in (PACK / "config/tencent-fp8.sha256").read_text().splitlines()
    )
}
KEY = "development-signing-key.pem"
PROFILE = "development-publisher.json"
CONFIG = "ignition.toml"


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def run(*cmd):
    print("+", *cmd, flush=True)
    subprocess.run(cmd, check=True)


def check_imports(work):
    from importlib.util import find_spec

    for module, folder in (("ignition", "src/ignition-python"), ("hyperflare_recipes", "src/hyperflare-recipes"),
                           ("flashinfer", "src/flashinfer"), ("b12x", "src/flashinfer"),
                           ("flare_heliopause", "native")):
        spec = find_spec(module)
        require(spec and spec.origin and Path(spec.origin).resolve().is_relative_to((work / folder).resolve()),
                f"{module} must come from {work / folder}")


def w12_profile(work):
    marker = work / "tensor-parallel"
    return marker.is_file() and marker.read_text().strip() == "hy41-tp2-mxfp4-w12v3"


def short_profile(work):
    if w12_profile(work):
        return True
    marker = work / "tensor-parallel"
    return marker.is_file() and marker.read_text().strip() in {
        "hy41-tp2-mxfp4-short8", "hy41-tp2-mxfp4-short8c", "hy41-tp2-mxfp4-short8d"
    }


def compact_profile(work):
    marker = work / "tensor-parallel"
    return marker.is_file() and marker.read_text().strip() in {
        "hy41-tp2-mxfp4-short8c", "hy41-tp2-mxfp4-short8d"
    }


def initialize(work):
    import flare_heliopause
    from ignition.cli.config import Configuration
    from ignition.signing import load_key

    cfg = work / CONFIG
    location = work / "cores"
    location.mkdir(exist_ok=True)
    cache = work / "kernel-cache"
    cache.mkdir(exist_ok=True)
    contents = (f'[paths]\ncore_cache = {json.dumps(str(location))}\n'
                f'kernel_cache = {json.dumps(str(cache))}\n'
                f'\n[prefix_cache]\nmemory = "64G"\n')
    if short_profile(work):
        contents += '\n[server]\nscheduler_checkpoint_extra_work_fraction = 0.20\n'
    require(not cfg.is_symlink(), "Use a local configuration")
    if not cfg.exists():
        cfg.write_text(contents)
    require(cfg.read_text() == contents, "Configuration differs from the private workspace paths")
    Configuration.load(cfg)
    private = work / KEY
    public = work / PROFILE
    require(private.exists() == public.exists(), "Incomplete local key pair. Restore the original pair or use a fresh workspace.")
    require(not private.is_symlink() and not public.is_symlink(), "Key paths must be local regular files")
    if private.exists():
        require(private.is_file() and public.is_file(), "Expected regular key and publisher files")
    if not private.exists():
        require(not (work / "optimized").exists() and not (work / "raw-core.txt").exists()
                and not any(location.rglob("model.safetensors")),
                "Missing signing credentials for an existing export")
        flare_heliopause.export_development_publisher(str(work))
    pub = load_key(private).public_key().public_bytes_raw()
    require(pub == public_bytes(work), "Private key does not match the local publisher")
    print("Development signer", hashlib.sha256(pub).hexdigest(), flush=True)


def public_bytes(work):
    path = work / PROFILE
    require(path.is_file() and not path.is_symlink(), "Expected a local publisher profile")
    profile = json.loads(path.read_text())
    require(isinstance(profile, list) and len(profile) == 1, "Expected one development publisher")
    entry = profile[0]
    require(entry.get("namespace") == "local-development" and entry.get("development") is True
            and set(entry) == {"name", "namespace", "public_key", "development"}, "Invalid development profile")
    raw = entry["public_key"]
    require(isinstance(raw, list) and len(raw) == 32 and
            all(type(x) is int and 0 <= x <= 255 for x in raw), "Invalid Ed25519 public key")
    return bytes(raw)


def check_source(path):
    for name, digest in SOURCE_HASHES.items():
        if not name.endswith(".safetensors"):
            require(hashlib.sha256((path / name).read_bytes()).hexdigest() == digest,
                    f"Expected {MODEL}@{REV} metadata in {path / name}")
    check_index(path, 2199, 148)


def check_index(path, count, files, *, tp=4):
    from safetensors import safe_open
    from collections import defaultdict

    wm = json.loads((path / INDEX).read_text())["weight_map"]
    expected = defaultdict(set)
    for key, name in wm.items():
        require(Path(name).name == name and name.endswith(".safetensors"), f"Unexpected shard name {name}")
        expected[name].add(key)
    require(len(wm) == count and len(expected) == files, f"Unexpected tensor count or shard count in {path}")
    for name, keys in expected.items():
        with safe_open(path / name, framework="pt", device="cpu") as f:
            require(set(f.keys()) == keys, f"Incomplete or mismatched file {name}")
            if name.startswith("model-experts-") and tp == 2:
                layer = int(name.removeprefix("model-experts-L").removesuffix(".safetensors"))
                require((f.metadata() or {}).get("expert_format") == "fp4_e8m0_k32",
                        f"Expected MXFP4 expert format in {name}")
                for proj in ("gate", "up", "down"):
                    prefix = f"model.layers.{layer}.mlp.experts.{proj}_proj.weight"
                    for suffix, dtype, width in (("", "U8", 768), ("_scale", "F8_E8M0", 48)):
                        tensor = f.get_slice(prefix + suffix)
                        require(tensor.get_dtype() == dtype and tensor.get_shape() == [512, 1536, width],
                                f"Unexpected MXFP4 tensor {prefix + suffix}")
                require(len(keys) == 6, f"Unexpected MXFP4 expert count in {name}")
            elif name.startswith("model-experts-"):
                require(f.metadata().get("scale_rule") == "min_sse_e8m0", "Expert scale rule mismatch")
                require(len(keys) == 3072, f"Expected 512 expert triplets in {name}")
                require(all(f.get_slice(k).get_dtype() == ("F8_E8M0" if k.endswith("_scale") else "F8_E4M3")
                            for k in keys), f"Unexpected expert dtype in {name}")
    print(f"Checked {len(wm)} indexed tensors in {len(expected)} files at {path}", flush=True)


def verify(work, path, tp=4, *, max_width=3, fixed_tp2=False, short8=False, tuned=False, w12_final=False):
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
    from generate_tp4_placement import load_proto_modules
    from optimize_tp4_core import digest, sig_msg

    c, _ = load_proto_modules()
    raw = path.read_bytes()
    size, = struct.unpack_from("<Q", raw)
    header = json.loads(raw[8:8+size])
    a, b = header["flare.manifest"]["data_offsets"]
    m = c.ProtectedCore.FromString(raw[8+size+a:8+size+b])
    pub = public_bytes(work)
    pk = Ed25519PublicKey.from_public_bytes(pub)
    require(m.version == 2 and digest(pub) == m.signer, "This core does not belong to the local publisher")
    require(tp in (2, 4) and len(m.deployments) == 1 and len(m.ranks) == tp,
            f"Expected one TP{tp} deployment")
    pk.verify(m.core_signature, sig_msg(m, 1, 0, m.core_body))
    core = c.CoreBody.FromString(m.core_body)
    d = m.deployments[0]
    require(core.core_id == m.core_id and len(core.deployments) == 1 and d.index == 0
            and core.deployments[0].body_digest == digest(d.body), "Deployment commitment mismatch")
    pk.verify(d.signature, sig_msg(m, 2, 0, d.body))
    deployment = c.DeploymentBody.FromString(d.body)
    require(core.publisher.development and core.publisher.namespace == "local-development",
            "Expected a local development core")
    require(deployment.tensor_parallel == tp and list(deployment.architecture) == [8, 9]
            and core.deployments[0].deployment_id == deployment.deployment_id,
            f"Expected SM89 TP{tp} metadata")
    require([r.rank for r in deployment.ranks] == list(range(tp))
            and sorted(s.rank for s in m.ranks) == list(range(tp)), f"Missing TP{tp} rank")
    require(max_width == 3 or (max_width == 5 and tp == 4), "Unknown verification width")
    require(not short8 or fixed_tp2, "Short requires the fixed TP2 verification width")
    batches = (1, 2, 4) if tp == 2 and not short8 else (1, 2, 4, 6, 8)
    require(not fixed_tp2 or (tp == 2 and max_width == 3), "Expected TP2 with two drafts")
    widths = (3,) if fixed_tp2 else tuple(range(1, max_width + 1))
    required = {f"speculative{batch}x{width}" for batch in batches for width in widths}
    required.update(f"{op}{b}" for op in ("resume", "init", "restore", "snapshot") for b in batches)
    chunks = (128, 256, 512, 1024, 1536, 2048) if short8 else (
        128, 256, 512, *range(1024, 4097 if fixed_tp2 else 8193, 1024)
    )
    if tuned:
        require(tp == 4 and max_width == 5, "The tuned TP4 profile needs DFly2.1")
        chunks = (128, 256, *range(512, 4097, 512))
    w12 = w12_profile(work)
    if w12:
        require(short8 and tp == 2, "W12 requires eight slots")
        chunks = (128, 4096) if w12_final else (128, 256, *range(512, 4097, 512))
    required.update(f"prefill{n}" for n in chunks)
    required.update(f"vision{n}" for n in (256, 1024, 4096, 16384))
    for sr in m.ranks:
        pk.verify(sr.signature, sig_msg(m, 3, sr.rank, sr.body))
        rank = c.RankBody.FromString(sr.body)
        require(sr.deployment == 0 and sr.rank == rank.rank and
                rank.deployment_id == deployment.deployment_id and
                deployment.ranks[sr.rank].body_digest == digest(sr.body), "Rank commitment mismatch")
        names = {g.name for g in rank.graphs}
        require(rank.execution.max_active == batches[-1], f"Rank {sr.rank} has max_active={rank.execution.max_active}")
        if w12 and w12_final:
            require(len(rank.graphs) == len(rank.execution.graphs) == len(names) == 36
                    and names == {g.name for g in rank.execution.graphs}, "W12 catalog mismatch")
            require({"hy_bf12", "restore_vectors"} <= {f.symbol for f in rank.functions}, "Missing W12 kernels")
            rules = json.loads((SCRIPTS.parent / "hy41/fp4/w12/placement.json").read_text())
            arenas = {a.name: a.nbytes for a in rank.allocations}
            for rule in rules:
                if rule.get("rank", sr.rank) == sr.rank:
                    require(arenas.get(rule["allocation"]) == rule["size_mib"] * 2**20, "W12 placement mismatch")
        if short8 or tuned:
            require({n for n in names if n.startswith("prefill")} == {f"prefill{n}" for n in chunks},
                    "Unexpected eight-slot prefill catalog")
        require(required <= names, f"Missing graphs {sorted(required - names)}")
    print(f"Verified {tp+2} signatures, {tp} ranks, max_active={batches[-1]} and verification widths {widths}", flush=True)
    return m.signer.hex()


def preflight(tp):
    import torch
    require(torch.cuda.device_count() == tp, f"Expose exactly {tp} GPUs using CUDA_VISIBLE_DEVICES")
    for i in range(tp):
        prop = torch.cuda.get_device_properties(i)
        require((prop.major, prop.minor) == (8, 9) and prop.total_memory >= 47 * 2**30,
                f"GPU {i} must be SM89 with 48 GiB")
        free, _ = torch.cuda.mem_get_info(i)
        require(free >= 46 * 2**30, f"GPU {i} has only {free / 2**30:.2f} GiB free")
        require(all(torch.cuda.can_device_access_peer(i, j) for j in range(tp) if i != j),
                f"GPU {i} lacks full peer access")
        print(f"GPU {i} {prop.name} {free/2**30:.2f} GiB free")


def raw_core(work):
    path = Path((work / "raw-core.txt").read_text().strip()).resolve(strict=True)
    require(path.is_relative_to(work / "cores/models") and path.name == "model.safetensors",
            "Unexpected raw core path")
    return path


def export(work, source, tp):
    marker = work / "raw-core.txt"
    if not marker.exists():
        folder = work / "cores/models"
        candidates = list(folder.glob("*/*/model.safetensors"))
        if not candidates:
            if source:
                src = Path(source).resolve()
            else:
                from huggingface_hub import snapshot_download
                src = Path(snapshot_download(MODEL, revision=REV, local_dir=work / "official",
                           allow_patterns=[*SOURCE_HASHES, "LICENSE", "README.md"]))
            check_source(src)
            ckpt = Path(os.environ.get(f"TP{tp}_CHECKPOINT_DIR", work / "checkpoint")).resolve()
            require(not ckpt.is_relative_to(src) and not src.is_relative_to(ckpt), "Keep the source separate")
            ckpt.mkdir(exist_ok=True, parents=True)
            origin = ckpt / f".tp{tp}-source"
            if not origin.exists():
                require(not any(ckpt.iterdir()), f"Choose an empty checkpoint directory, found files in {ckpt}")
                origin.write_text(str(src))
            require(origin.read_text() == str(src), "Checkpoint source directory changed")
            fmt = "mxfp4" if tp == 2 else "mxfp8"
            run(sys.executable, PACK / f"converters/convert_hy4_to_{fmt}.py", "--src", src, "--dst", ckpt)
            check_index(ckpt, 2285 if tp == 2 else 127991, 49, tp=tp)
            os.environ.update(CKPT=str(ckpt), MAX_CONCURRENCY=str(tp * 2), IMAGE_CONCURRENCY="1",
                              PREFILL_CHUNK="8192", CFG=str(work / CONFIG))
            script = "export_tp2_mxfp4.sh" if tp == 2 else "export_tp4_fp8.sh"
            run("bash", SCRIPTS / script, "--speculative-token-capacity", "48")
            candidates = list(folder.glob("*/*/model.safetensors"))
        require(len(candidates) == 1, f"Expected one exported core in {folder}")
        verify(work, candidates[0], tp)
        tmp = marker.with_suffix(".tmp")
        tmp.write_text(str(candidates[0]))
        tmp.replace(marker)
    raw = raw_core(work)
    verify(work, raw, tp)
    return raw


def inspect_core(work, core):
    subprocess.run([work / "bin/flare", "inspect", core, "--config", work / CONFIG,
                    "--publisher-keys", work / PROFILE, "--trust-store", work / "trust.toml", "--json"],
                   stdout=subprocess.DEVNULL, check=True)


def build(work, source, tp):
    out = work / "optimized"
    placement = work / "bin/flare.placement.json"
    if tp == 2:
        require(not out.exists() and not placement.exists(), "TP2 requires a separate workspace without TP4 placement")
        raw = export(work, source, tp)
        inspect_core(work, raw)
        print("Prepared", raw)
        return
    if not out.exists():
        raw = export(work, source, tp)
        inspect_core(work, raw)
        with tempfile.TemporaryDirectory(prefix="patch-", dir=work) as tmp:
            target = Path(tmp) / "signed"
            run(sys.executable, SCRIPTS / "optimize_tp4_core.py", "--core", raw, "--out", target,
                "--signing-key", work / KEY, "--flashinfer", work / "src/flashinfer")
            verify(work, target / "model.safetensors")
            target.rename(out)
    verify(work, out / "model.safetensors")
    inspect_core(work, out / "model.safetensors")
    run(sys.executable, SCRIPTS / "generate_tp4_placement.py", "--core", out / "model.safetensors",
        "--profile", "v2-dma", "--output", placement.with_suffix(".tmp"))
    placement.with_suffix(".tmp").replace(placement)
    print("Prepared", out)


def main(action, source, parallel="4"):
    tp = int(parallel)
    require(tp in (2, 4), "Choose TP2 or TP4")
    work = Path(os.environ["WORK_DIR"]).resolve()
    if action == "bench":
        os.execv(sys.executable, [sys.executable, str(SCRIPTS / "bench_tp4.py"), str(tp)])
    if action in ("setup", "up", "build"):
        check_imports(work)
        initialize(work)
        subprocess.run([sys.executable, "-m", "hyperflare_recipes.cli", "export", "--help"],
                       stdout=subprocess.DEVNULL, check=True)
        print("Checked patched Python, native exporter and CLI", flush=True)
        if action == "setup":
            return
        if not (work / "optimized").exists() and not (tp == 2 and (work / "raw-core.txt").exists()):
            run(sys.executable, __file__, "gpu", "", parallel)
        build(work, source, tp)
        if action == "build":
            return
    if action == "gpu":
        return preflight(tp)
    core = raw_core(work) if tp == 2 else work / "optimized/model.safetensors"
    verify(work, core, tp)
    inspect_core(work, core)
    placement = work / "bin/flare.placement.json"
    if tp == 4:
        from generate_tp4_placement import generate_placement
        require(placement.is_file(), f"Missing TP4 placement file {placement}. Use tp4.sh build to regenerate it.")
        rules = json.loads(placement.read_text())
        require(rules == generate_placement(core, "v2-dma"), "Placement does not match this TP4 core")
    else:
        require(not placement.exists(), "Unexpected placement beside the TP2 engine")
    os.environ.update(FLARE_BIN=str(work / "bin/flare"), CONFIG=str(work / CONFIG),
                      PUBLISHER=str(work / PROFILE), TRUST_STORE=str(work / "trust.toml"),
                      FLARE_HOST=os.getenv("FLARE_HOST", "127.0.0.1"))
    if tp == 2:
        args = ["bash", str(SCRIPTS / "serve_tp2_mxfp4.sh"), str(core)]
    else:
        args = ["bash", str(SCRIPTS / "serve_tp4_fp8.sh"), str(core), "--custom-profile"]
    if action == "check":
        args.append("--check")
    os.execvp("bash", args)


if __name__ == "__main__":
    main(*sys.argv[1:])
