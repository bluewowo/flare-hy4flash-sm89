"""Placement and startup contract for the compact two-rank core."""

import hashlib
import json
import os
from tp4 import CONFIG, PROFILE, public_bytes, require


# The eight-slot export uses a 36 MiB vision arena and eleven small fixed buffers.
_COMPACT_MIB = {"device-12": 36, **{
    f"device-{i}": 2 for i in (22, 26, 31, 34, 35, 36, 37, 18, 15, 16, 5)
}}


def check_compact_rank(rank):
    allocations = {a.name: a for a in rank.allocations}
    for name, size in _COMPACT_MIB.items():
        a = allocations.get(name)
        require(a is not None and a.memory == 0 and a.HasField("address")
                and not a.HasField("sizing") and a.nbytes == size * (1 << 20),
                f"Unexpected compact allocation {name} on rank {rank.rank}")
    shapes = {(g.batch_capacity, g.token_capacity, g.packed_token_capacity)
              for g in rank.execution.graphs if g.kind == "speculative" and g.sampling_mode == "general"}
    require(any(b == w == 1 for b, w, _ in shapes)
            and all((b, 3, b * 3) in shapes for b in (1, 2, 4, 6, 8)),
            "Compact placement needs full fixed-width verification and a singleton fallback")


def add_compact_rules(rules):
    require(not any(r["allocation"] in _COMPACT_MIB for r in rules),
            "Compact buffers overlap an existing mapping")
    rules.extend({"allocation": name, "size_mib": size, "host_ranges_mib": [[0, size]]}
                 for name, size in _COMPACT_MIB.items())


def placement(core, *, short8=False, compact=False):
    from generate_tp4_placement import generate_placement, load_proto_modules

    # A raw signed export has the same arena, but lacks the reloading kernels.
    c, _ = load_proto_modules()
    raw = core.read_bytes()
    n = int.from_bytes(raw[:8], "little")
    header = json.loads(raw[8 : 8 + n])

    def read(name):
        i, j = header[name]["data_offsets"]
        return raw[8 + n + i : 8 + n + j]

    manifest = c.ProtectedCore.FromString(read("flare.manifest"))
    locations = {x.payload_id for x in c.LocationSet.FromString(read("flare.locations")).locations}
    deployment = c.DeploymentBody.FromString(manifest.deployments[0].body)
    require(all(p.id in locations for p in deployment.payloads), "Missing deployment payload location")
    for signed in manifest.ranks:
        rank = c.RankBody.FromString(signed.body)
        require(rank.execution.max_active == (8 if short8 else 4), "Wrong TP2 capacity")
        if compact:
            require(short8, "Compact placement requires the eight-slot export")
            check_compact_rank(rank)
        functions = {(f.module, f.symbol) for f in rank.functions}
        require(
            {("hy41-restore-draft", "restore_vectors"), ("three-rows", "transform")} <= functions,
            "This core lacks the draft reload or BF16 transform. Run build first.",
        )
    rules = generate_placement(core, "v2-dma")
    rows = [r for r in rules if "rank" in r]
    require([r["rank"] for r in rows] == [0, 1], "Expected two rank-local weight arenas")
    for r in rows:
        require(
            r["allocation"] == ("device-39" if short8 else "device-37")
            and r["size_mib"] == (44308 if short8 else 44306)
            and r["host_ranges_mib"] == [[0, 354], [43410, 44298]],
            "Unexpected draft layout. Do not use this placement with another core.",
        )
        r["host_ranges_mib"].insert(1, [42260, 42588 if short8 else 42918])
    if compact:
        add_compact_rules(rules)
    return rules


def launch(work, core, check, *, short8=False):
    from tp4 import w12_profile
    binary = work / "bin/flare"
    for name in (CONFIG, PROFILE):
        require((work / name).is_file(), f"Missing {name}")
    fingerprint = hashlib.sha256(public_bytes(work)).hexdigest()
    if check:
        os.execv(binary, [str(binary), "--version"])
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.execv(
        binary,
        [
            str(binary),
            "run",
            str(core),
            "--config",
            str(work / CONFIG),
            "--publisher-keys",
            str(work / PROFILE),
            "--trust-store",
            str(work / "trust.toml"),
            "--dangerously-accept-publisher",
            "local-development",
            "--dangerously-approve-key",
            fingerprint,
            "--gpus",
            "0,1",
            "--bypass-performance-check",
            "--embedding-table-storage",
            "ram",
            "--kv-cache-limit",
            *(["380416", "--kv-cache-extend", "off"] if w12_profile(work) else ["memory"]),
            "--prefix-cache-memory",
            "64G",
            "--max-concurrency",
            "8" if short8 else "4",
            "--memory-limit=-1110M",
            "--scheduler-policy",
            "throughput",
            "--mtp-draft-tokens",
            "2",
            "--no-mtp-adaptive-verification",
            "--host",
            os.getenv("FLARE_HOST", "127.0.0.1"),
            "--port",
            os.getenv("FLARE_PORT", "8075"),
        ],
    )
