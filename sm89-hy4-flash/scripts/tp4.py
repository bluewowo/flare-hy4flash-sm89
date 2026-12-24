"""Build one local Hy4-Flash TP4 core and verify its deployment contract."""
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
CONTROL = {
    "config.json": "900be55e0e07f4dd9e10a656c8ce15f65a8f329cb34df82b50957647cddb9506",
    "processor_config.json": "cc5cc63da33e0ebf53b8ac035879982ba18c47965f82a5f341bc82d98759dc1d",
    INDEX: "50927d159b771ccffd4bb3d076751c2d63850d475c1287f8b15268e4398a3421",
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
    if not cfg.exists():
        cfg.write_text(contents)
    require(cfg.read_text() == contents, "Configuration differs from the private workspace paths")
    Configuration.load(cfg)
    private = work / KEY
    public = work / PROFILE
    require(private.exists() == public.exists(), "Incomplete local key pair. Restore the original pair or use a fresh workspace.")
    require(not private.is_symlink() and not public.is_symlink(), "Key paths must be local regular files")
    if not private.exists():
        require(not (work / "optimized").exists() and not any(location.rglob("model.safetensors")),
                "Missing signing credentials for an existing export")
        flare_heliopause.export_development_publisher(str(work))
    pub = load_key(private).public_key().public_bytes_raw()
    require(pub == public_bytes(work), "Private key does not match the local publisher")
    print("Development signer", hashlib.sha256(pub).hexdigest(), flush=True)


def public_bytes(work):
    profile = json.loads((work / PROFILE).read_text())
    require(isinstance(profile, list) and len(profile) == 1, "Expected one development publisher")
    entry = profile[0]
    require(entry.get("namespace") == "local-development" and entry.get("development") is True
            and set(entry) == {"name", "namespace", "public_key", "development"}, "Invalid development profile")
    key = bytes(entry["public_key"])
    require(len(key) == 32, "Invalid Ed25519 public key length")
    return key


def check_source(path):
    for name, digest in CONTROL.items():
        require(hashlib.sha256((path / name).read_bytes()).hexdigest() == digest,
                f"Expected {MODEL}@{REV} metadata in {path / name}")
    for name in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "generation_config.json"):
        require((path / name).stat().st_size > 0, f"Missing or empty {name}")
    check_index(path, 2199, 148)


def check_index(path, count, files):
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
            if name.startswith("model-experts-"):
                require(f.metadata().get("scale_rule") == "min_sse_e8m0", "Expert scale rule mismatch")
                require(len(keys) == 3072, f"Expected 512 expert triplets in {name}")
                require(all(f.get_slice(k).get_dtype() == ("F8_E8M0" if k.endswith("_scale") else "F8_E4M3")
                            for k in keys), f"Unexpected expert dtype in {name}")
    print(f"Checked {len(wm)} indexed tensors in {len(expected)} files at {path}", flush=True)


def verify(work, path):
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
    require(len(m.deployments) == 1 and len(m.ranks) == 4, "Expected one TP4 deployment")
    pk.verify(m.core_signature, sig_msg(m, 1, 0, m.core_body))
    core = c.CoreBody.FromString(m.core_body)
    d = m.deployments[0]
    require(core.core_id == m.core_id and len(core.deployments) == 1 and d.index == 0
            and core.deployments[0].body_digest == digest(d.body), "Deployment commitment mismatch")
    pk.verify(d.signature, sig_msg(m, 2, 0, d.body))
    deployment = c.DeploymentBody.FromString(d.body)
    require(len(deployment.ranks) == 4 and sorted(s.rank for s in m.ranks) == [0, 1, 2, 3], "Missing TP4 rank")
    batches = (1, 2, 4, 6, 8)
    required = {f"speculative{batch}x{width}" for batch in batches for width in (1, 2, 3)}
    required.update(f"{op}{b}" for op in ("resume", "init", "restore", "snapshot") for b in batches)
    required.update(f"prefill{n}" for n in (128, 256, 512, *range(1024, 8193, 1024)))
    required.update(f"vision{n}" for n in (256, 1024, 4096, 16384))
    for sr in m.ranks:
        pk.verify(sr.signature, sig_msg(m, 3, sr.rank, sr.body))
        rank = c.RankBody.FromString(sr.body)
        require(sr.deployment == 0 and sr.rank == rank.rank and
                deployment.ranks[sr.rank].body_digest == digest(sr.body), "Rank commitment mismatch")
        names = {g.name for g in rank.graphs}
        require(rank.execution.max_active == 8, f"Rank {sr.rank} has max_active={rank.execution.max_active}")
        require(required <= names, f"Missing graphs {sorted(required - names)}")
    print("Verified six signatures, four ranks, max_active=8 and draft widths 1 through 3", flush=True)
    return m.signer.hex()


def preflight():
    import torch
    require(torch.cuda.device_count() == 4, "Expose exactly four GPUs using CUDA_VISIBLE_DEVICES")
    for i in range(4):
        prop = torch.cuda.get_device_properties(i)
        require((prop.major, prop.minor) == (8, 9) and prop.total_memory >= 47 * 2**30,
                f"GPU {i} must be SM89 with 48 GiB")
        free, _ = torch.cuda.mem_get_info(i)
        require(free >= 46 * 2**30, f"GPU {i} has only {free / 2**30:.2f} GiB free")
        require(all(torch.cuda.can_device_access_peer(i, j) for j in range(4) if i != j),
                f"GPU {i} lacks full peer access")
        print(f"GPU {i} {prop.name} {free/2**30:.2f} GiB free")


def build(work, source):
    out = work / "optimized"
    placement = work / "bin/flare.placement.json"
    if not out.exists():
        raw_file = work / "raw-core.txt"
        if not raw_file.exists():
            if source:
                src = Path(source).resolve()
            else:
                from huggingface_hub import snapshot_download
                src = Path(snapshot_download(MODEL, revision=REV, local_dir=work / "official",
                           allow_patterns=["*.json", "*.jinja", "*.safetensors", "LICENSE", "README.md"]))
            check_source(src)
            ckpt = Path(os.environ.get("TP4_CHECKPOINT_DIR", work / "checkpoint")).resolve()
            require(not ckpt.is_relative_to(src) and not src.is_relative_to(ckpt), "Keep the source separate")
            ckpt.mkdir(exist_ok=True, parents=True)
            origin = ckpt / ".tp4-source"
            if not origin.exists():
                require(not any(ckpt.iterdir()), f"Choose an empty checkpoint directory, found files in {ckpt}")
                origin.write_text(str(src))
            require(origin.read_text() == str(src), "Checkpoint source directory changed")
            run(sys.executable, PACK / "converters/convert_hy4_to_mxfp8.py", "--src", src, "--dst", ckpt)
            check_index(ckpt, 127991, 49)
            os.environ.update(CKPT=str(ckpt), MAX_CONCURRENCY="8", IMAGE_CONCURRENCY="1",
                              PREFILL_CHUNK="8192", CFG=str(work / CONFIG))
            run("bash", SCRIPTS / "export_tp4_fp8.sh", "--speculative-token-capacity", "48")
            candidates = list((work / "cores/models").glob("*/*/model.safetensors"))
            require(len(candidates) == 1, f"Expected one exported core in {work / 'cores/models'}")
            verify(work, candidates[0])
            raw_file.write_text(str(candidates[0]))
        raw = Path(raw_file.read_text().strip())
        require(raw.resolve().is_relative_to(work / "cores/models"), "Unexpected raw core path")
        verify(work, raw)
        with tempfile.TemporaryDirectory(prefix="patch-", dir=work) as tmp:
            target = Path(tmp) / "signed"
            run(sys.executable, SCRIPTS / "optimize_tp4_core.py", "--core", raw, "--out", target,
                "--signing-key", work / KEY, "--flashinfer", work / "src/flashinfer")
            verify(work, target / "model.safetensors")
            target.rename(out)
    verify(work, out / "model.safetensors")
    run(sys.executable, SCRIPTS / "generate_tp4_placement.py", "--core", out / "model.safetensors",
        "--profile", "v2-dma", "--output", placement.with_suffix(".tmp"))
    placement.with_suffix(".tmp").replace(placement)
    print("Prepared", out)


def main(action, source):
    work = Path(os.environ["WORK_DIR"]).resolve()
    if action == "bench":
        os.execv(sys.executable, [sys.executable, str(SCRIPTS / "bench_tp4.py")])
    if action in ("setup", "up", "build"):
        check_imports(work)
        initialize(work)
        subprocess.run([sys.executable, "-m", "hyperflare_recipes.cli", "export", "--help"],
                       stdout=subprocess.DEVNULL, check=True)
        print("Checked patched Python, native exporter and CLI", flush=True)
        if action == "setup":
            return
        if not (work / "optimized").exists():
            run(sys.executable, __file__, "gpu", "")
        build(work, source)
        if action == "build":
            return
    if action == "gpu":
        return preflight()
    core = work / "optimized/model.safetensors"
    verify(work, core)
    placement = work / "bin/flare.placement.json"
    rules = json.loads(placement.read_text())
    require({r.get("rank") for r in rules if "rank" in r} == set(range(4)), "Incomplete TP4 placement")
    os.environ.update(FLARE_BIN=str(work / "bin/flare"), CONFIG=str(work / CONFIG),
                      PUBLISHER=str(work / PROFILE), TRUST_STORE=str(work / "trust.toml"),
                      FLARE_HOST=os.getenv("FLARE_HOST", "127.0.0.1"))
    args = ["bash", str(SCRIPTS / "serve_tp4_fp8.sh"), str(core), "--custom-profile"]
    if action == "check":
        args.append("--check")
    os.execvp("bash", args)


if __name__ == "__main__":
    main(*sys.argv[1:])
