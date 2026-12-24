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
