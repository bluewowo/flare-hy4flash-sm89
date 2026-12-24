"""Download fixed ModelScope revision or check local source sizes. Never execute model code."""

from pathlib import Path
import sys, json, urllib.request as net, urllib.parse, time, os, shutil
from concurrent.futures import ThreadPoolExecutor

REV = "8e12b6e426a4f7218dedde0b1669415dffda4445"
SIZES = json.loads((Path(__file__).resolve().parent / "sizes.json").read_text())
assert len(SIZES) == 152 and sum(SIZES.values()) == 440545610156


def source(root, download=False):
    def one(pair):
        name, n = pair
        p = root / name
        assert p.resolve().is_relative_to(root) and not p.is_symlink()
        if p.is_file() and p.stat().st_size == n:
            return
        if not download or p.exists():
            raise ValueError(
                f"Missing or wrong size {name}, expected {n}. Move any damaged file aside before retrying."
            )
        p.parent.mkdir(exist_ok=True, parents=True)
        tmp = p.with_name(p.name + ".hy41-part")
        if tmp.is_symlink():
            raise ValueError(tmp)
        for i in range(6):
            try:
                url = (
                    "https://modelscope.cn/models/Tencent-Hunyuan/Hy4.1-flash/resolve/"
                    + REV
                    + "/"
                    + urllib.parse.quote(name)
                )
                if i % 2:
                    url = (
                        "https://modelscope.cn/api/v1/models/Tencent-Hunyuan/Hy4.1-flash/repo/?"
                        + urllib.parse.urlencode({"Revision": REV, "FilePath": name})
                    )
                with net.urlopen(url, timeout=150) as src, tmp.open("wb") as out:
                    shutil.copyfileobj(src, out, 8 << 20)
                assert tmp.stat().st_size == n, name
                tmp.replace(p)
                print("OK", name, n, flush=True)
                return
            except Exception:
                if i == 5:
                    raise
                time.sleep(2**i)

    if download:
        root.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(int(os.getenv("DOWNLOAD_WORKERS", "3"))) as pool:
        list(pool.map(one, SIZES.items()))
    wm = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
    assert (
        set(wm.values()) == {n for n in SIZES if n.endswith(".safetensors")} and len(set(wm.values())) == 132
    )
    print("BF16 • 152 files / 132 shards / 440545610156 bytes (size only)", flush=True)
    return wm


if __name__ == "__main__":
    source(Path(sys.argv[1]).resolve(), sys.argv[2] == "download")
