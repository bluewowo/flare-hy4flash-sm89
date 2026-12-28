"""Exercise both SM89 deployment paths without allocating GPUs or loading weights."""
import json
import shutil
import struct
import subprocess
import sys
from pathlib import Path

import pytest

KIT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(KIT / "scripts"))
import tp4


def test_work_cannot_be_inside_checkout():
    result = subprocess.run(["bash", KIT / "tp4.sh", "build", KIT / "bad-work"], capture_output=True)
    assert result.returncode == 2 and b"separate workspace" in result.stderr


def test_private_data_rejected_in_public_profile(tmp_path):
    entry = dict(name="local-development", namespace="local-development",
                 development=True, public_key=list(range(32)))
    path = tmp_path / tp4.PROFILE
    path.write_text(json.dumps([entry]))
    assert tp4.public_bytes(tmp_path) == bytes(range(32))
    entry["private_key"] = []
    path.write_text(json.dumps([entry]))
    with pytest.raises(ValueError, match="profile"):
        tp4.public_bytes(tmp_path)


def test_index_rejects_external_shards(tmp_path):
    pytest.importorskip("safetensors")
    (tmp_path / tp4.INDEX).write_text(json.dumps({"weight_map": {"x": "../other.safetensors"}}))
    with pytest.raises(ValueError, match="shard name"):
        tp4.check_index(tmp_path, 1, 1)


def test_native_publisher_round_trip(tmp_path):
    pytest.importorskip("flare_heliopause")
    tp4.initialize(tmp_path)
    original = tp4.public_bytes(tmp_path)
    tp4.initialize(tmp_path)
    assert tp4.public_bytes(tmp_path) == original
    assert (tmp_path / tp4.KEY).stat().st_mode & 0o077 == 0
    (tmp_path / tp4.KEY).unlink()
    with pytest.raises(ValueError, match="Incomplete"):
        tp4.initialize(tmp_path)


@pytest.mark.skipif(not shutil.which("protoc"), reason="requires protobuf-compiler")
@pytest.mark.parametrize("tp", [2, 4])
def test_signature_and_graph_contract(tmp_path, tp):
    pytest.importorskip("google.protobuf")
    pytest.importorskip("cryptography")
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat
    from cryptography.exceptions import InvalidSignature
    from generate_tp4_placement import load_proto_modules
    from optimize_tp4_core import digest, sig_msg

    c, _ = load_proto_modules()
    key = Ed25519PrivateKey.generate()
    pub = key.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw)
    profile = dict(name="local-development", namespace="local-development",
                   development=True, public_key=list(pub))
    (tmp_path / tp4.PROFILE).write_text(json.dumps([profile]))
    m = c.ProtectedCore(version=2, signer=digest(pub), core_id=digest(b"sample"))
    core = c.CoreBody(core_id=m.core_id)
    core.publisher.namespace = "local-development"
    core.publisher.development = True
    dep = c.DeploymentBody(tensor_parallel=tp, architecture=[8, 9])
    path = tmp_path / "sample.safetensors"

    def write():
        body = m.SerializeToString()
        header = json.dumps({"flare.manifest": {"data_offsets": [0, len(body)]}}).encode()
        path.write_bytes(struct.pack("<Q", len(header)) + header + body)

    def sign(max_active, width=3, *, short=False, omit=None):
        del m.ranks[:], dep.ranks[:], core.deployments[:], m.deployments[:]
        for i in range(tp):
            rank = c.RankBody(rank=i)
            rank.execution.max_active = max_active
            batches = (1, 2, 4) if tp == 2 and not short else (1, 2, 4, 6, 8)
            names = [f"speculative{b}x{w}" for b in batches for w in range(1, width + 1)]
            names += [f"{op}{b}" for op in ("resume", "init", "restore", "snapshot") for b in batches]
            chunks = (128, 256, 512, 1024, 1536, 2048) if short else (128, 256, 512, *range(1024, 8193, 1024))
            names += [f"prefill{n}" for n in chunks if n != omit]
            for name in names + ["vision256", "vision1024", "vision4096", "vision16384"]:
                rank.graphs.add(name=name)
            sr = m.ranks.add(rank=i, body=rank.SerializeToString())
            sr.signature = key.sign(sig_msg(m, 3, i, sr.body))
            dep.ranks.add(rank=i, body_digest=digest(sr.body))
        d = m.deployments.add(body=dep.SerializeToString())
        d.signature = key.sign(sig_msg(m, 2, 0, d.body))
        core.deployments.add(body_digest=digest(d.body))
        m.core_body = core.SerializeToString()
        m.core_signature = key.sign(sig_msg(m, 1, 0, m.core_body))
        write()

    sign(2 * tp)
    assert tp4.verify(tmp_path, path, tp) == m.signer.hex()
    with pytest.raises(ValueError, match="deployment"):
        tp4.verify(tmp_path, path, 6 - tp)
    if tp == 4:
        with pytest.raises(ValueError, match="Missing graphs"):
            tp4.verify(tmp_path, path, max_width=5)
        sign(8, width=5)
        assert tp4.verify(tmp_path, path, max_width=5) == m.signer.hex()
    else:
        with pytest.raises(ValueError, match="max_active"):
            tp4.verify(tmp_path, path, 2, fixed_tp2=True, short8=True)
        sign(8, short=True, omit=1536)
        with pytest.raises(ValueError, match="prefill catalog"):
            tp4.verify(tmp_path, path, 2, fixed_tp2=True, short8=True)
        sign(8, short=True)
        assert tp4.verify(tmp_path, path, 2, fixed_tp2=True, short8=True) == m.signer.hex()
        with pytest.raises(ValueError, match="max_active"):
            tp4.verify(tmp_path, path, 2, fixed_tp2=True)
        sign(4)
    wrong = dict(profile, public_key=list(bytes(32)))
    (tmp_path / tp4.PROFILE).write_text(json.dumps([wrong]))
    with pytest.raises(ValueError, match="local publisher"):
        tp4.verify(tmp_path, path, tp)
    (tmp_path / tp4.PROFILE).write_text(json.dumps([profile]))
    m.ranks[-1].body += b"x"
    write()
    with pytest.raises(InvalidSignature):
        tp4.verify(tmp_path, path, tp)
    sign(1)
    with pytest.raises(ValueError, match="max_active"):
        tp4.verify(tmp_path, path, tp)


def test_router_output_and_workspace_guards():
    from optimize_tp4_core import disjoint_ranges, router_output_index

    assert router_output_index("kernel_SmallNGemvKernel_") == 3
    assert router_output_index("kernel_bf16_gemv_tensor_coreTensorCoreGemvKernel_") == 2
    assert router_output_index("kernel_MXFP8MultiRowTCGemvKernel") is None
    assert disjoint_ranges([(427008, 9216)], [(436224, 192), (436416, 192)])
    assert not disjoint_ranges([(427008, 9216)], [(436223, 192)])
    assert not disjoint_ranges([(0, 196608)], [(6144, 192)])

def test_workspace_isolation(tmp_path):
    for tp in (2, 4):
        cmd = ["bash", KIT / f"tp{tp}.sh", "check", tmp_path]
        tmp_path.chmod(0o755)
        result = subprocess.run(cmd, capture_output=True)
        assert result.returncode and b"0700" in result.stderr
        tmp_path.chmod(0o700)
        (tmp_path / "tensor-parallel").write_text(str(6 - tp))
        result = subprocess.run(cmd, capture_output=True)
        assert result.returncode and b"separate workspaces" in result.stderr


def test_local_signers_are_independent(tmp_path):
    pytest.importorskip("flare_heliopause")
    a, b = tmp_path / "tp2", tmp_path / "tp4"
    for path in (a, b):
        path.mkdir(mode=0o700)
        tp4.initialize(path)
    assert tp4.public_bytes(a) != tp4.public_bytes(b)
    (a / tp4.KEY).chmod(0o644)
    with pytest.raises(ValueError, match="owner-only"):
        tp4.initialize(a)
    (a / tp4.KEY).chmod(0o600)
    shutil.copyfile(b / tp4.PROFILE, a / tp4.PROFILE)
    with pytest.raises(ValueError, match="does not match"):
        tp4.initialize(a)
    (a / tp4.KEY).unlink()
    (a / tp4.PROFILE).unlink()
    (a / "raw-core.txt").touch()
    with pytest.raises(ValueError, match="Missing signing"):
        tp4.initialize(a)
    assert not (a / tp4.KEY).exists()


def test_payload_catalog_matches_repacked_executable():
    from generate_tp4_placement import load_proto_modules
    from optimize_tp4_core import digest, update_payload

    c, _ = load_proto_modules()
    rank, dep = c.RankBody(), c.DeploymentBody()
    old = digest(b"abc")
    loc = c.PayloadLocation(payload_id=old)
    for body in (rank, dep):
        body.payloads.add(id=old, nbytes=3)
    rank.resources.add().stored.payload_id = old
    update_payload(rank, dep, loc, old, b"abcd")
    assert loc.payload_id == rank.resources[0].stored.payload_id == digest(b"abcd")
    assert dep.payloads[0] == rank.payloads[0] == c.PayloadDescriptor(id=digest(b"abcd"), nbytes=4)
    with pytest.raises(ValueError, match="Inconsistent"):
        update_payload(rank, dep, loc, old, b"abc")


@pytest.mark.parametrize("tp", [2, 4])
def test_setup_rejects_archive_nested_in_unrelated_git_tree(tmp_path, tp):
    parent = tmp_path / "parent"
    subprocess.run(["git", "init", "-q", parent], check=True)
    archive = parent / "download" / KIT.name
    shutil.copytree(KIT, archive)
    work = tmp_path / "work"
    result = subprocess.run(["bash", archive / f"tp{tp}.sh", "setup", work],
                            cwd=parent, text=True, capture_output=True)
    assert result.returncode == 2 and "git clone" in result.stderr
    assert not (work / "venv").exists()
    assert not (work / tp4.KEY).exists()


def test_compact_workspace_keeps_short_export_and_separate_runtime(tmp_path):
    work = tmp_path / "private"
    work.mkdir(mode=0o700)
    marker = work / "tensor-parallel"
    for tag, entry in (("short8", "hy41-tp2-c.sh"), ("short8c", "hy41-tp2-short.sh"),
                       ("short8d", "hy41-tp2-c.sh"), ("short8c", "hy41-tp2-d.sh")):
        marker.write_text("hy41-tp2-mxfp4-" + tag)
        assert tp4.short_profile(work)
        assert tp4.compact_profile(work) == (tag in {"short8c", "short8d"})
        result = subprocess.run(["bash", KIT / entry, "setup", work], capture_output=True)
        assert result.returncode == 1 and b"Wrong recipe" in result.stderr
        assert marker.read_text() == "hy41-tp2-mxfp4-" + tag


def test_compact_placement_requires_exact_layout_and_verification(monkeypatch):
    from types import SimpleNamespace as Obj

    monkeypatch.syspath_prepend(str(KIT / "hy41"))
    from fp4.profile import _COMPACT_MIB, add_compact_rules, check_compact_rank

    rank = Obj(rank=0, allocations=[
        Obj(name=name, memory=0, nbytes=size << 20, HasField=lambda key: key == "address")
        for name, size in _COMPACT_MIB.items()
    ], execution=Obj(graphs=[
        Obj(batch_capacity=b, token_capacity=w, packed_token_capacity=b*w,
            kind="speculative", sampling_mode="general")
        for b, w in [(1, 1), (1, 3), (2, 3), (4, 3), (6, 3), (8, 3)]
    ]))
    check_compact_rank(rank)
    rules = []
    add_compact_rules(rules)
    assert len(rules) == 12 and sum(r["size_mib"] for r in rules) == 58
    assert all(r["host_ranges_mib"] == [[0, r["size_mib"]]] for r in rules)
    with pytest.raises(ValueError, match="overlap"):
        add_compact_rules(rules)
    rank.execution.graphs[-1].packed_token_capacity = 23
    with pytest.raises(ValueError, match="full fixed-width"):
        check_compact_rank(rank)
    rank.execution.graphs[-1].packed_token_capacity = 24
    rank.allocations[0].nbytes += 1
    with pytest.raises(ValueError, match="Unexpected compact allocation"):
        check_compact_rank(rank)
