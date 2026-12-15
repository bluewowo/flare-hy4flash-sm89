import hashlib
import json
import os
import subprocess
from pathlib import Path

import pytest

KIT = Path(__file__).resolve().parents[1]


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


def test_tp4_launcher_standard_and_profile_rejection(tmp_path):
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
    standard = subprocess.run(cmd, env=env, check=True, text=True, capture_output=True)
    args = standard.stdout.splitlines()
    assert args[args.index("--scheduler-policy") + 1] == "balanced"
    assert args[args.index("--gpus") + 1] == "0,1,2,3"

    for flag in ("--fast-vision-600k", "--fast-vision", "--max-kv"):
        rejected = subprocess.run(cmd + [flag], env=env, text=True, capture_output=True)
        assert rejected.returncode != 0 and "engine digest" in rejected.stderr
        assert not rejected.stdout

    for bad in (["--fast-vision-600k", "--max-kv"], ["--check", "--fast-vision-600k"]):
        assert subprocess.run(cmd + bad, env=env, capture_output=True).returncode == 2
