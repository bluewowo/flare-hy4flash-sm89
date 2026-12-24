import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

KIT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(KIT / "scripts"))

import generate_tp4_placement as gen_place


@pytest.mark.parametrize(
    "filename,expected_sha,expected_per_rank_mib,expected_vision_end",
    [
        (
            "tp4-fp8-fast-vision-600k.placement.json",
            "2b6b9b501a47211d9cb12269752b3cb66f3f6084b3b091911218ea71de727659",
            422,
            40330,
        ),
        (
            "tp4-fp8-fast-vision.placement.json",
            "d793554ae248bf20e70d0a5f19da963e42c8758738c11365913a99b67c7699a0",
            356,
            40264,
        ),
        (
            "tp4-fp8-max-kv.placement.json",
            "588985acd47ab0bd2f2770f08b9a9c3c46d8095faf1dde1df9a93834ce43b64c",
            1208,
            41116,
        ),
    ],
)
def test_tp4_fp8_placements(filename, expected_sha, expected_per_rank_mib, expected_vision_end):
    raw = (KIT / "config" / filename).read_bytes()
    assert hashlib.sha256(raw).hexdigest() == expected_sha
    plans = json.loads(raw)

    # Verify rank-aware allocation names: rank 2 uses device-39, ranks 0/1/3 use device-38.
    rank_plans = {p["rank"]: p for p in plans if "rank" in p}
    assert set(rank_plans) == {0, 1, 2, 3}
    assert rank_plans[2]["allocation"] == "device-39"
    for r in (0, 1, 3):
        assert rank_plans[r]["allocation"] == "device-38"

    shared_plans = [p for p in plans if "rank" not in p]
    shared_mib = sum(end - start for p in shared_plans for start, end in p["host_ranges_mib"])
    assert shared_mib == 144

    for r, plan in rank_plans.items():
        spans = plan["host_ranges_mib"]
        assert spans[0] == [0, 176]
        assert spans[1] == [40228, expected_vision_end]
        for start, end in spans:
            assert start % 2 == 0 and end % 2 == 0 and 0 <= start < end <= plan["size_mib"]
        rank_mib = sum(end - start for start, end in spans) + shared_mib
        assert rank_mib == expected_per_rank_mib


def test_tp4_launcher_standard_custom_and_profile_rejection(tmp_path):
    engine = tmp_path / "flare"
    engine.write_text('#!/bin/bash\nprintf "%s\\n" "$@"\n')
    engine.chmod(0o700)
    (tmp_path / "development-publisher.json").write_text(json.dumps({"public_key": [0] * 32}))
    for name in ("trust.toml", "ignition.toml", "model.safetensors"):
        (tmp_path / name).write_text("fixture")
    env = dict(
        os.environ,
        WORK_DIR=str(tmp_path),
        FLARE_BIN=str(engine),
        CONFIG=str(tmp_path / "ignition.toml"),
        TRUST_STORE=str(tmp_path / "trust.toml"),
        PUBLISHER=str(tmp_path / "development-publisher.json"),
    )
    cmd = ["bash", str(KIT / "scripts/serve_tp4_fp8.sh"), str(tmp_path / "model.safetensors")]

    # Standard mode uses valid --prefix-cache-memory CLI flag (never removed --host-prefix-cache-limit).
    standard = subprocess.run(cmd, env=env, check=True, text=True, capture_output=True)
    args = standard.stdout.splitlines()
    assert args[args.index("--scheduler-policy") + 1] == "balanced"
    assert args[args.index("--gpus") + 1] == "0,1,2,3"
    assert "--host-prefix-cache-limit" not in args
    assert args[args.index("--prefix-cache-memory") + 1] == "64G"

    # --custom-profile works with any self-built engine and validates adjacent placement JSON.
    place = tmp_path / "flare.placement.json"
    place.write_text(
        json.dumps([{"rank": 0, "allocation": "device-38", "size_mib": 41126, "host_ranges_mib": [[0, 176]]}])
    )
    custom_env = dict(env, PREFIX_CACHE_MEMORY="16G")
    custom = subprocess.run(cmd + ["--custom-profile"], env=custom_env, check=True, text=True, capture_output=True)
    cargs = custom.stdout.splitlines()
    assert cargs[cargs.index("--scheduler-policy") + 1] == "throughput"
    assert cargs[cargs.index("--prefix-cache-memory") + 1] == "16G"

    # Malformed (non-2MiB-aligned) placement JSON is rejected in --custom-profile.
    place.write_text(
        json.dumps([{"rank": 0, "allocation": "device-38", "size_mib": 41126, "host_ranges_mib": [[1, 176]]}])
    )
    bad_place = subprocess.run(cmd + ["--custom-profile"], env=custom_env, text=True, capture_output=True)
    assert bad_place.returncode != 0

    # Strict reference presets still reject unmatched engines.
    for flag in ("--fast-vision-600k", "--fast-vision", "--max-kv"):
        rejected = subprocess.run(cmd + [flag], env=env, text=True, capture_output=True)
        assert rejected.returncode != 0 and "engine digest" in rejected.stderr
        assert not rejected.stdout

    for bad in (["--fast-vision-600k", "--max-kv"], ["--check", "--fast-vision-600k"], ["--custom-profile", "--max-kv"]):
        assert subprocess.run(cmd + bad, env=env, capture_output=True).returncode == 2


def test_generate_tp4_placement_helpers():
    mib = 1 << 20
    assert gen_place.inner_aligned_mib(0, 177 * mib) == (0, 176)
    assert gen_place.inner_aligned_mib(int(40226.315 * mib), int(40331.516 * mib)) == (40228, 40330)
    assert gen_place.inner_aligned_mib(int(40226.315 * mib), int(40264.005 * mib)) == (40228, 40264)
    assert gen_place.merge_ranges([(0, 176), (40228, 40264), (40264, 40330)]) == [[0, 176], [40228, 40330]]


def test_tp4_scripts_help_and_syntax():
    for script in ("generate_tp4_placement.py", "optimize_tp4_core.py"):
        res = subprocess.run([sys.executable, str(KIT / "scripts" / script), "--help"], check=True, capture_output=True, text=True)
        assert "--core" in res.stdout


def test_tp4_workspace_engine_and_required_placement(tmp_path):
    engine = tmp_path / "bin/flare"
    engine.parent.mkdir()
    shutil.copy2(shutil.which("true"), engine)
    core = tmp_path / "model.safetensors"
    core.write_bytes(b"fixture")
    (tmp_path / "ignition.toml").write_text("[paths]")
    (tmp_path / "development-publisher.json").write_text(json.dumps([{"public_key": list(range(32))}]))
    env = {"PATH": os.environ["PATH"], "WORK_DIR": str(tmp_path)}
    cmd = ["bash", KIT / "scripts/serve_tp4_fp8.sh", core, "--custom-profile", "--check"]
    missing = subprocess.run(cmd, env=env, text=True, capture_output=True)
    assert missing.returncode and "Missing TP4 placement" in missing.stderr
    placement = engine.with_suffix(".placement.json")
    placement.write_text(json.dumps([dict(rank=0, allocation="weights", size_mib=8, host_ranges_mib=[[0, 2]])]))
    result = subprocess.run(cmd, env=env, text=True, capture_output=True, check=True)
    assert str(engine) in result.stdout
    placement.write_text("[]")
    invalid = subprocess.run(cmd, env=dict(env, PYTHONOPTIMIZE="1"), text=True, capture_output=True)
    assert invalid.returncode and "placement must be a non-empty" in invalid.stderr
