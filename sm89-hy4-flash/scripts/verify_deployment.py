#!/usr/bin/env python3
"""Full functional & performance verification suite for Hy4-Flash on Flare v0.7.3.

Tests:
  1. Native <think:opensource> reasoning split & math accuracy
  2. Native HyArgumentTags tool calling
  3. RowNewline HD Vision (64x64 + 1024x1024)
  4. C=1, C=2, C=4 concurrency decode (E2E tok/s + Flare Prometheus HW ms/round & tok/s)
  5. Long-context Prefill & Needle-in-a-Haystack (NIAH)

Usage:
    python verify_deployment.py --base-url http://127.0.0.1:8075 --niah 100,200
"""
from __future__ import annotations

import argparse
import base64
import concurrent.futures
import io
import json
import time
import urllib.request

from PIL import Image


def post_chat(base: str, payload: dict, timeout: int = 300) -> tuple[dict, float]:
    req = urllib.request.Request(
        f"{base}/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        data = json.loads(r.read().decode())
    return data, time.perf_counter() - t0


def post_chat_stream(base: str, payload: dict, timeout: int = 600):
    payload = dict(payload, stream=True, stream_options={"include_usage": True})
    req = urllib.request.Request(
        f"{base}/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    t_first = None
    content, reasoning, usage = [], [], {}
    with urllib.request.urlopen(req, timeout=timeout) as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data: "):
                continue
            body = line[6:]
            if body == "[DONE]":
                break
            obj = json.loads(body)
            if obj.get("usage"):
                usage = obj["usage"]
            choices = obj.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                c = delta.get("content") or ""
                rc = delta.get("reasoning_content") or ""
                if (c or rc) and t_first is None:
                    t_first = time.perf_counter()
                if c:
                    content.append(c)
                if rc:
                    reasoning.append(rc)
    t_end = time.perf_counter()
    ttft = (t_first - t0) if t_first else (t_end - t0)
    gen_dt = max(1e-6, t_end - (t_first or t0))
    return "".join(content), "".join(reasoning), usage, ttft, gen_dt, t_end - t0


def fetch_metrics(base: str) -> dict[str, float]:
    out: dict[str, float] = {}
    with urllib.request.urlopen(f"{base}/metrics", timeout=10) as r:
        for ln in r.read().decode().splitlines():
            if not ln.startswith("#") and ln.strip():
                parts = ln.rsplit(None, 1)
                if len(parts) == 2:
                    try:
                        out[parts[0]] = float(parts[1])
                    except ValueError:
                        pass
    return out


def main():
    ap = argparse.ArgumentParser(description="Verify Hy4-Flash SM89 deployment on Flare v0.7.3")
    ap.add_argument("--base-url", default="http://127.0.0.1:8075", help="Flare server base URL")
    ap.add_argument("--niah", default="100,200", help="Comma-separated NIAH targets in K tokens (empty to skip)")
    ap.add_argument("--max-tokens", type=int, default=512, help="Max tokens per decode concurrency test")
    args = ap.parse_args()

    base = args.base_url.rstrip("/")
    models = json.loads(urllib.request.urlopen(f"{base}/v1/models", timeout=10).read().decode())
    m = models["data"][0]
    model_id = m["id"]
    max_len = m.get("max_model_len", 0)
    print(f"=== MODEL: {model_id} | root={m.get('root')} | max_model_len={max_len} ===", flush=True)

    # 1. Reasoning
    d, dt = post_chat(base, {
        "model": model_id,
        "messages": [{"role": "user", "content": "计算 37 * 43，直接给出最终数字。"}],
        "max_tokens": 256,
        "temperature": 0.0,
    })
    msg = d["choices"][0]["message"]
    ans = (msg.get("content") or "").strip()
    assert "1591" in ans and bool(msg.get("reasoning_content")), f"Reasoning failed: {msg}"
    print(f"[1. THINK ] PASS | {dt*1000:.0f} ms | ans={ans[:32]!r}", flush=True)

    # 2. Tool calling
    d, dt = post_chat(base, {
        "model": model_id,
        "messages": [{"role": "user", "content": "查一下北京现在的天气。"}],
        "tools": [{
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get current weather for a city",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"],
                },
            },
        }],
        "max_tokens": 256,
        "temperature": 0.0,
    })
    tcs = d["choices"][0]["message"].get("tool_calls") or []
    assert tcs and tcs[0]["function"]["name"] == "get_weather", f"Tool calling failed: {tcs}"
    print(f"[2. TOOLS ] PASS | {dt*1000:.0f} ms | tool_calls={tcs}", flush=True)

    # 3. Vision
    for label, size, color, expect in [
        ("64x64_Red", (64, 64), (235, 25, 25), ("红", "red")),
        ("1024x1024_Blue", (1024, 1024), (25, 60, 235), ("蓝", "blue")),
    ]:
        buf = io.BytesIO()
        Image.new("RGB", size, color).save(buf, format="PNG")
        b64 = base64.b64encode(buf.getvalue()).decode()
        d, dt = post_chat(base, {
            "model": model_id,
            "messages": [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                {"type": "text", "text": "这张图片是什么颜色？只用两个字回答。"},
            ]}],
            "chat_template_kwargs": {"reasoning_effort": "no_think"},
            "max_tokens": 32,
            "temperature": 0.0,
        })
        vans = (d["choices"][0]["message"].get("content") or "").strip()
        assert any(w in vans.lower() for w in expect), f"Vision {label} failed: {vans!r}"
        print(f"[3. VISION] PASS ({label}) | {dt*1000:.0f} ms | pt={d['usage']['prompt_tokens']} | ans={vans!r}", flush=True)

    # 4. Concurrency Decode (C=1, 2, 4)
    for c in (1, 2, 4):
        m0 = fetch_metrics(base)

        def one(i: int):
            _, _, usage, ttft, gen_dt, total_dt = post_chat_stream(base, {
                "model": model_id,
                "messages": [{"role": "user", "content": f"[BENCH-C{c}-{i}] 请详细写一篇关于分布式GPU张量并行通信原理与显存带宽优化的技术长文，分五个小节展开，不要省略。"}],
                "max_tokens": args.max_tokens,
                "temperature": 0.0,
            })
            return usage.get("completion_tokens", 0), ttft, gen_dt, total_dt

        t0 = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=c) as ex:
            res = list(ex.map(one, range(c)))
        wall = time.perf_counter() - t0
        m1 = fetch_metrics(base)

        tot_ct = sum(r[0] for r in res)
        avg_req = sum(r[0] / r[2] for r in res) / c
        k_tok = f'flare_speculative_emitted_tokens_total{{batch="{c}",width="3"}}'
        k_ns = f'flare_speculative_gpu_nanoseconds_total{{batch="{c}",width="3"}}'
        k_rnd = f'flare_speculative_rounds_total{{batch="{c}",width="3"}}'
        d_tok = m1.get(k_tok, 0.0) - m0.get(k_tok, 0.0)
        d_ns = m1.get(k_ns, 0.0) - m0.get(k_ns, 0.0)
        d_rnd = m1.get(k_rnd, 0.0) - m0.get(k_rnd, 0.0)
        hw_str = ""
        if d_ns > 0 and d_rnd > 0:
            hw_str = f" | hw={d_tok/(d_ns/1e9):.1f} t/s ({(d_ns/1e6)/d_rnd:.2f} ms/round)"
        print(f"[4. DECODE C={c}] e2e={tot_ct/wall:.1f} t/s | avg_req={avg_req:.1f} t/s{hw_str}", flush=True)

    # 5. Long-context NIAH
    if args.niah.strip():
        unit = "这是一段用于测试超长上下文注意力机制、稀疏索引与显存缓存稳定性的填充段落，包含系统架构、矩阵乘法与分布式调度描述。\n"
        for tok_str in [s.strip() for s in args.niah.split(",") if s.strip()]:
            target_k = int(tok_str)
            if max_len and target_k * 1000 >= max_len - 1024:
                print(f"[5. NIAH {target_k}K] SKIP (exceeds max_model_len={max_len})", flush=True)
                continue
            code = f"HY4-SM89-{target_k}K-7391"
            n_units = int(target_k * 1000 / 31.0)
            half = n_units // 2
            prompt = (
                f"[UNIQUE-NIAH-{target_k}K-{int(time.time())}]\n"
                + unit * half
                + f"\n【关键秘密校验码：本次实验的唯一秘密校验码是 {code}，请务必牢记。】\n"
                + unit * (n_units - half)
                + "\n请直接输出文档中提到的唯一秘密校验码，不要输出其他无关内容。"
            )
            c_str, r_str, usage, ttft, gen_dt, _ = post_chat_stream(base, {
                "model": model_id,
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": 256,
                "temperature": 0.0,
            })
            pt = usage.get("prompt_tokens", 0)
            ct = usage.get("completion_tokens", 0)
            hit = (code in c_str) or (code in r_str)
            assert hit, f"NIAH {target_k}K miss! got={c_str!r}"
            print(
                f"[5. NIAH {target_k}K] PASS | pt={pt} | ttft={ttft:.2f}s | prefill={pt/ttft:.1f} t/s | decode={ct/gen_dt:.1f} t/s",
                flush=True,
            )

    print("\n✅ ALL ACCEPTANCE TESTS PASSED!")


if __name__ == "__main__":
    main()
