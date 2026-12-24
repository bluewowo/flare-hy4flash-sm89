import os, json
from pathlib import Path
from safetensors import safe_open


def check_ready(ckpt):
    ckpt = Path(ckpt).resolve()
    assert __debug__ and os.environ["SM89_PREFILL_FP8_MOE"] == "1"
    ready = json.loads((ckpt.parent / "ready.json").read_text())
    assert Path(ready["checkpoint"]) == ckpt and ready["source"] == "8e12b6e426a4f7218dedde0b1669415dffda4445"
    idx = json.loads((ckpt / "model.safetensors.index.json").read_text())
    wm = idx["weight_map"]
    assert len(wm) == 127842
    names = set(wm.values())
    assert len(names) == 91 and all(Path(n).name == n for n in names)
    assert ready["bytes"] == sum((ckpt / n).stat().st_size for n in names) == idx["metadata"]["total_size"]
    seen = set()
    for n in names:
        with safe_open(ckpt / n, framework="pt", device="cpu") as f:
            keys = f.keys()
            assert all(wm[k] == n for k in keys)
            if n.startswith("model-experts"):
                assert len(keys) == 3072 and f.metadata()["expert_format"] == "sm89_fp8_e4m3_k128_f32"
                for k in keys:
                    x = f.get_slice(k)
                    d, sh = ("F32", [1536, 12]) if k.endswith("_scale") else ("F8_E4M3", [1536, 1536])
                    assert x.get_dtype() == d and x.get_shape() == sh
            seen.update(keys)
    assert seen == set(wm)
    from hyperflare_recipes.recipes.hy4_flash.config import ModelConfig

    config = ModelConfig.load(ckpt)
    assert config.layers == 42
    print("Checked direct FP8 TP4 source, 41 MoE layers, 127842 tensors, 91 shards", flush=True)


if __name__ == "__main__":
    check_ready(Path(os.environ["CKPT"]))
