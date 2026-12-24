"""Check an independent retrieval near the running server's shared capacity."""

import json
import random
import secrets

from bench_tp4 import chat, open_local


def check_long():
    rng = random.Random(1214)
    with open_local("/v1/models") as resp:
        limit = json.load(resp)["data"][0]["max_model_len"]
    for count in (min(31600, (limit - 8000) // 19),):
        if count < 100:
            raise RuntimeError("window too small")
        code = "FP8-TP4-" + secrets.token_hex(5)
        lines = [f"批次 {secrets.token_hex(8)}：以下是传感器原始日志。\n"]
        for i in range(count):
            if i == count // 2:
                lines.append(f"【核心核对码】本次唯一核对码为 {code}，请务必牢记。\n")
            else:
                lines.append(
                    f"区段{i:05d} 读数 {rng.randrange(10**8):08d} 状态 {rng.randrange(1000):03d} 校验 {rng.randrange(10**6):06d}\n"
                )
        if code not in chat("".join(lines) + "\n请只输出核心核对码本身。", 48)[-1]:
            raise RuntimeError(f"Failed retrieval at {count} lines")
    print("Long retrieval passed", flush=True)


check_long()
