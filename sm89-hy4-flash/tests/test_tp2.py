import hashlib
import io
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

KIT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(KIT / "scripts"))

import benchmark_tp2 as bench
import prepare_tp2_kernels as prepare


def test_decode_accounting(monkeypatch, capsys):
    calls = []

    def stream(base, body):
        calls.append(body)
        length = body["max_tokens"]
        return "text", "", {"completion_tokens": length, "prompt_tokens": 16}, 1, 2, 3

    monkeypatch.setattr(bench, "post_chat_stream", stream)
    bench.decode("http://localhost", "model")
    rows = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert len(calls) == 23
    assert [r["task"] for r in rows[:-1] if r["scored"]] == list(range(20))
    assert rows[-1]["tokens_per_second"] == (1023 + 19 * 511) / 40
    assert all(c["seed"] == 0 and c["chat_template_kwargs"]["reasoning_effort"] == "no_think"
               for c in calls)


def test_prefill_counts_and_retrieval(monkeypatch, capsys):
    def stream(base, body):
        usage = {"prompt_tokens": 987, "completion_tokens": 4,
                 "prompt_tokens_details": {"cached_tokens": 12}}
        return "123abc", "", usage, 0.5, 1, 1.5

    monkeypatch.setattr(bench, "post_chat_stream", stream)
    monkeypatch.setattr(bench.secrets, "token_hex", lambda size: "123abc")
    bench.prefill("http://localhost", "model", 4096, [1024])
    result = json.loads(capsys.readouterr().out)
    assert (result["tokens_per_second"], result["cached"]) == (1974, 12)
    with pytest.raises(ValueError, match="needs room"):
        bench.prefill("http://localhost", "model", 4096, [4096])
    monkeypatch.setattr(bench.secrets, "token_hex", lambda size: "456def")
    with pytest.raises(ValueError, match="Retrieval failed"):
        bench.prefill("http://localhost", "model", 4096, [1024])


def test_source_mismatch_leaves_no_output(tmp_path):
    paged = tmp_path / "flashinfer/experimental/b12x/attention/dsa_indexer/paged.py"
    paged.parent.mkdir(parents=True)
    paged.write_text("different revision")
    dest = tmp_path / "out"
    with pytest.raises(ValueError, match="Unqualified"):
        prepare.prepare(tmp_path, dest)
    assert not dest.exists()


def test_standard_launch_and_rejection_of_unmatched_engine(tmp_path):
    engine = tmp_path / "flare"
    engine.write_text('#!/bin/bash\nprintf "%s\\n" "$@"\n')
    engine.chmod(0o700)
    (tmp_path / "development-publisher.json").write_text(json.dumps({"public_key": [0] * 32}))
    for name in ("trust.toml", "ignition.toml", "model.safetensors"):
        (tmp_path / name).write_text("fixture")
    env = dict(os.environ, WORK_DIR=str(tmp_path), FLARE_BIN=str(engine),
               CONFIG=str(tmp_path / "ignition.toml"), TRUST_STORE=str(tmp_path / "trust.toml"),
               PUBLISHER=str(tmp_path / "development-publisher.json"))
    cmd = ["bash", str(KIT / "scripts/serve_tp2_mxfp4.sh"), str(tmp_path / "model.safetensors")]
    standard = subprocess.run(cmd, env=env, check=True, text=True, capture_output=True)
    args = standard.stdout.splitlines()
    assert args[args.index("--scheduler-policy") + 1] == "balanced"
    assert "--memory-limit=-1110M" not in args
    by_name = dict(env, FLARE_BIN="flare", PATH=str(tmp_path) + os.pathsep + env["PATH"])
    assert subprocess.run(cmd, env=by_name, check=True, text=True, capture_output=True).stdout == standard.stdout
    for flag in ("--compact-moe", "--vision-prefetch"):
        rejected = subprocess.run(cmd + [flag], env=env, text=True, capture_output=True)
        assert rejected.returncode != 0 and "engine digest" in rejected.stderr
        assert not rejected.stdout
    for flags in (["--compact-moe", "--vision-prefetch"], ["--check", "--vision-prefetch"]):
        assert subprocess.run(cmd + flags, env=env, capture_output=True).returncode == 2


def test_prefetch_placement():
    placement = (KIT / "config/tp2-vision-prefetch.placement.json").read_bytes()
    digest = hashlib.sha256(placement).hexdigest()
    assert digest == "82ed6d4634bc122588edbeda1f5ab2c43be1134e24448777394102fe462d46cc"
    ranges = {item["allocation"]: item["host_ranges_mib"] for item in json.loads(placement)}
    assert ranges["device-41"][-1] == [41494, 42278]
    assert sum(end - start for spans in ranges.values() for start, end in spans) == 1318


@pytest.mark.parametrize("flag,window", [("--check-vision-prefetch", 559360), ("--check-compact", 456960)])
def test_profile_check(monkeypatch, flag, window):
    model = {"id": "hy4", "max_model_len": window,
             "flare": {"prefill_chunk_size": 4096, "max_concurrency": 4}}

    def models(url, timeout):
        return io.StringIO(json.dumps({"data": [model]}))

    monkeypatch.setattr(bench.urllib.request, "urlopen", models)
    monkeypatch.setattr(sys, "argv", ["benchmark_tp2.py", flag])
    bench.main()
    model["max_model_len"] = 456960 if window == 559360 else 559360
    with pytest.raises(SystemExit) as error:
        bench.main()
    assert error.value.code == 2
