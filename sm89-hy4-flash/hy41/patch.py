from pathlib import Path
import os, json, hashlib, subprocess, sys

root = Path(__file__).resolve().parent
repo = Path(os.environ["WORK_DIR"]) / "src/hyperflare-recipes"
sums = json.loads((root / "files.json").read_text())


def match(idx):
    return all(
        hashlib.sha256((repo / name).read_bytes()).hexdigest() == pair[idx] for name, pair in sums.items()
    )


if not match(1):
    if "apply" not in sys.argv or not match(0):
        raise SystemExit(
            "Unknown recipe revision. Use an empty dedicated work directory with the pinned checkout."
        )
    for extra in [["--check"], []]:
        subprocess.run(["git", "apply", *extra, str(root / "hy41-k128-sync.patch")], cwd=repo, check=True)
assert match(1)
print("Hy4.1 patch verified (four recipe modules)")
