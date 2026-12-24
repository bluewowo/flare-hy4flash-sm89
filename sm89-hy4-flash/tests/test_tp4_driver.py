"""Exercise TP4 admission checks without allocating GPUs or loading weights."""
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
def test_signature_and_graph_contract(tmp_path):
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
    dep = c.DeploymentBody()
    path = tmp_path / "sample.safetensors"

    def write():
        body = m.SerializeToString()
        header = json.dumps({"flare.manifest": {"data_offsets": [0, len(body)]}}).encode()
        path.write_bytes(struct.pack("<Q", len(header)) + header + body)

    def sign(max_active):
        del m.ranks[:], dep.ranks[:], core.deployments[:], m.deployments[:]
        for i in range(4):
            rank = c.RankBody(rank=i)
            rank.execution.max_active = max_active
            batches = (1, 2, 4, 6, 8)
            names = [f"speculative{b}x{w}" for b in batches for w in (1, 2, 3)]
            names += [f"{op}{b}" for op in ("resume", "init", "restore", "snapshot") for b in batches]
            names += [f"prefill{n}" for n in (128, 256, 512, *range(1024, 8193, 1024))]
            for name in names + ["vision256", "vision1024", "vision4096", "vision16384"]:
                rank.graphs.add(name=name)
            sr = m.ranks.add(rank=i, body=rank.SerializeToString())
            sr.signature = key.sign(sig_msg(m, 3, i, sr.body))
            dep.ranks.add(body_digest=digest(sr.body))
        d = m.deployments.add(body=dep.SerializeToString())
        d.signature = key.sign(sig_msg(m, 2, 0, d.body))
        core.deployments.add(body_digest=digest(d.body))
        m.core_body = core.SerializeToString()
        m.core_signature = key.sign(sig_msg(m, 1, 0, m.core_body))
        write()

    sign(8)
    assert tp4.verify(tmp_path, path) == m.signer.hex()
    m.ranks[3].body += b"x"
    write()
    with pytest.raises(InvalidSignature):
        tp4.verify(tmp_path, path)
    sign(4)
    with pytest.raises(ValueError, match="max_active"):
        tp4.verify(tmp_path, path)


def test_router_output_and_workspace_guards():
    from optimize_tp4_core import disjoint_ranges, router_output_index

    assert router_output_index("kernel_SmallNGemvKernel_") == 3
    assert router_output_index("kernel_bf16_gemv_tensor_coreTensorCoreGemvKernel_") == 2
    assert router_output_index("kernel_MXFP8MultiRowTCGemvKernel") is None
    assert disjoint_ranges([(427008, 9216)], [(436224, 192), (436416, 192)])
    assert not disjoint_ranges([(427008, 9216)], [(436223, 192)])
    assert not disjoint_ranges([(0, 196608)], [(6144, 192)])
