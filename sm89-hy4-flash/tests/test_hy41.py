"""Check workspace isolation, fixed BF16 inventory and recovery from incomplete downloads."""
import importlib.util
import json
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("hy41_source", ROOT / "hy41/source.py")
source = importlib.util.module_from_spec(spec)
spec.loader.exec_module(source)


def launch(script, *args):
    return subprocess.run(["bash", ROOT / script, *args], capture_output=True, text=True, timeout=8)


@pytest.mark.parametrize("suffix,chunk", [("", 4096), ("-short", 2048), ("-c", 2048),
                                          ("-d", 2048), ("-w12", 4096)])
def test_tp2_help_matches_entry(suffix, chunk):
    name = f"hy41-tp2{suffix}.sh"
    help_text = launch(name, "--help")
    assert help_text.returncode == 0
    assert name in help_text.stdout and str(chunk) in help_text.stdout
    for args in ((), ("setup",), ("invalid",)):
        error = launch(name, *args)
        assert error.returncode == 2 and name in error.stderr


def test_w12_runtime_patch_is_packaged():
    patch = ROOT / "patches/runtime-0711.patch"
    assert patch.is_file() and not patch.is_symlink() and patch.stat().st_size
    subprocess.run(["git", "apply", "--stat", patch], check=True, stdout=subprocess.DEVNULL)


def test_separate_recipe_workspaces(tmp_path):
    w = tmp_path / "work"
    w.mkdir(mode=0o700)
    for marker in ("4", "2"):
        (w / "tensor-parallel").write_text(marker)
        attempt = launch("hy41.sh", "setup", w)
        assert attempt.returncode != 0 and "Wrong recipe" in attempt.stderr
    (w / "tensor-parallel").write_text("hy41-tp4-k128-8192")
    for script in ("tp4.sh", "tp2.sh"):
        attempt = launch(script, "setup", w)
        assert attempt.returncode != 0 and "separate" in attempt.stderr
    for path in (ROOT, w, w / "source", w.parent):
        attempt = launch("hy41.sh", "up", w, path)
        assert attempt.returncode != 0 and "separate" in attempt.stderr
    assert not (w / "venv").exists()


def test_no_foreign_workspace_or_incomplete_setup(tmp_path):
    w = tmp_path / "workspace"
    w.mkdir(mode=0o700)
    (w / "keep").write_text("preserve")
    result = launch("hy41.sh", "setup", w)
    assert result.returncode != 0 and "empty private" in result.stderr
    assert (w / "keep").read_text() == "preserve"
    assert not (w / "tensor-parallel").exists()
    assert launch("hy41.sh", "serve", w).returncode != 0


def test_source_inventory_and_bad_sizes(tmp_path):
    assert len(source.SIZES) == 152
    assert sum(source.SIZES.values()) == 440545610156
    assert sum(name.endswith(".safetensors") for name in source.SIZES) == 132
    with pytest.raises(ValueError, match="wrong size"):
        source.source(tmp_path)
    files = sorted(name for name in source.SIZES if name.endswith(".safetensors"))
    # Verify the index and recovery logic using a miniature, local inventory.
    items = {"weight_map": {str(i): name for i, name in enumerate(files)}}
    data = json.dumps(items).encode()
    idx = "model.safetensors.index.json"
    (tmp_path / idx).write_bytes(data)
    sizes = {idx: len(data)}
    for name in files:
        (tmp_path / name).write_bytes(b"x")
        sizes[name] = 1
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(source, "SIZES", sizes)
        assert source.source(tmp_path) == items["weight_map"]
        (tmp_path / files[0]).write_bytes(b"bad")
        with pytest.raises(ValueError, match="wrong size"):
            source.source(tmp_path, download=True)
        assert (tmp_path / files[0]).read_bytes() == b"bad"


def test_tp2_rejects_wrong_recipe_and_unsupported_checks(tmp_path):
    w = tmp_path / "private"
    w.mkdir(mode=0o700)
    marker = w / "tensor-parallel"
    marker.write_text("hy41-tp4-k128-8192")
    assert "Wrong recipe" in launch("hy41-tp2.sh", "setup", w).stderr
    marker.write_text("hy41-tp2-mxfp4-4096")
    assert "Wrong recipe" in launch("hy41.sh", "setup", w).stderr
    assert "Wrong recipe" in launch("hy41-tp2-short.sh", "setup", w).stderr
    assert marker.read_text() == "hy41-tp2-mxfp4-4096"
    marker.write_text("hy41-tp2-mxfp4-short8")
    assert "Wrong recipe" in launch("hy41-tp2.sh", "setup", w).stderr
    assert marker.read_text() == "hy41-tp2-mxfp4-short8"
    for script in ("tp4.sh", "tp2.sh"):
        assert "separate" in launch(script, "setup", w).stderr
    for action in ("audit", "mixed", "long"):
        assert launch("hy41-tp2.sh", action, w).returncode == 2
    assert not (w / "venv").exists()


def test_tp2_mxfp4_reconstruction(monkeypatch):
    torch = pytest.importorskip("torch")
    pytest.importorskip("safetensors")
    monkeypatch.syspath_prepend(str(ROOT / "converters"))
    monkeypatch.syspath_prepend(str(ROOT / "hy41"))
    from fp4.experts import convert, signature

    rng = torch.Generator().manual_seed(123)
    gu = torch.randn((3, 3072, 1536), dtype=torch.bfloat16, generator=rng)
    dn = torch.randn((3, 1536, 1536), dtype=torch.bfloat16, generator=rng)
    tensors, scores = convert(1, gu, dn)
    assert set(tensors) == set(signature(1, 3))
    assert len(scores) == 9 and min(scores.values()) > 0.98
    for name, t in tensors.items():
        assert list(t.shape) == signature(1, 3)[name][1]
        assert t.dtype == (torch.float8_e8m0fnu if name.endswith("_scale") else torch.uint8)


@pytest.mark.parametrize(
    "script,marker",
    [
        ("hy41.sh", "hy41-tp4-k128-4096-tuned"),
        ("hy41-tp4-tuned.sh", "hy41-tp4-k128-8192"),
        ("hy41-tp4-tuned.sh", "hy41-tp2-mxfp4-short8"),
        ("hy41-tp2-short.sh", "hy41-tp4-k128-4096-tuned"),
        ("hy41-tp2-w12.sh", "hy41-tp2-mxfp4-short8d"),
        ("hy41-tp2-d.sh", "hy41-tp2-mxfp4-w12v3"),
        ("hy41-tp2-d.sh", "hy41-tp2-mxfp4-short8c"),
        ("hy41-tp2-c.sh", "hy41-tp2-mxfp4-short8d"),
    ],
)
def test_tp4_tuned_keeps_engines_separate(tmp_path, script, marker):
    work = tmp_path / "work"
    work.mkdir(mode=0o700)
    path = work / "tensor-parallel"
    path.write_text(marker)
    for action in ("setup", "check", "serve"):
        attempt = launch(script, action, work)
        assert attempt.returncode and "Wrong recipe" in attempt.stderr
        assert path.read_text() == marker
        assert not (work / "bin").exists()


@pytest.mark.parametrize(
    "marker,chunk",
    [("hy41-tp4-k128-4096-tuned", "4096"), ("hy41-tp4-k128-8192", "8192")],
)
def test_tp4_export_profile(tmp_path, monkeypatch, marker, chunk):
    (tmp_path / "tensor-parallel").write_text(marker + "\n")
    monkeypatch.setenv("WORK_DIR", str(tmp_path))
    monkeypatch.setenv("CKPT", str(tmp_path / "checkpoint"))
    monkeypatch.setenv("IGNITION", "/bin/echo")
    result = launch("hy41/export.sh", "--speculative-token-capacity", "48")
    assert result.returncode == 0, result.stderr
    args = result.stdout.split()
    for option, value in [
        ("--prefill-chunk-size", chunk),
        ("--max-concurrency", "8"),
        ("--image-concurrency", "1"),
        ("--mtp-draft-tokens", "4"),
        ("--speculative-token-capacity", "48"),
    ]:
        assert args.count(option) == 1 and args[args.index(option) + 1] == value

def test_w12_export_contract(tmp_path, monkeypatch):
    python = tmp_path / "python"
    python.write_text('#!/bin/sh\nprintf "%s\\n" "$@"\n')
    python.chmod(0o700)
    monkeypatch.setenv("PATH", str(tmp_path) + ":/usr/bin:/bin")
    monkeypatch.setenv("CKPT", str(tmp_path / "checkpoint"))
    monkeypatch.setenv("CFG", str(tmp_path / "config"))
    proc = launch("hy41/fp4/export.sh", "w12")
    assert proc.returncode == 0, proc.stderr
    args = proc.stdout.splitlines()
    for option, value in [("--prefill-chunk-size", "4096"), ("--max-concurrency", "8"),
                          ("--image-concurrency", "1"), ("--mtp-draft-tokens", "2")]:
        assert args.count(option) == 1 and args[args.index(option) + 1] == value
    assert "--no-mtp-adaptive-verification" in args
