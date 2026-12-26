"""Verify active scheduler slots and independent replies on the local TP2 or TP4 endpoint."""

import base64
import io
import json
import os
import random
import secrets
import statistics
import sys
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

from PIL import Image

URL = "http://127.0.0.1:" + os.environ.get("FLARE_PORT", "8075")
TOPICS = [
    "详细解释 Linux epoll 的底层红黑树与就绪链表机制，给出 C 伪代码。",
    "用 Python 编写一个支持优先级的异步任务调度器并分析边界条件。",
    "详细说明数据库 MVCC 与可重复读隔离级别的实现原理与幻读防护。",
    "系统阐述 TCP 拥塞控制 CUBIC 与 BBR 算法的核心区别与适用场景。",
    "举例说明如何用 Rust 实现多生产者单消费者队列并分析性能。",
    "详细说明 LSM 树的读写放大和压缩机制，给出实现范例。",
    "用 Python 写一个带过期时间的 LRU 缓存并设计单元测试。",
    "举例分析常见的分布式共识算法，说明主节点故障时的选举过程。",
]


def open_local(path, body=None):
    client = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    data = None if body is None else json.dumps(body, ensure_ascii=False).encode()
    req = urllib.request.Request(URL + path, data, {"Content-Type": "application/json"})
    return client.open(req, timeout=300 if body else 5)


def chat(content, cap, mode="no_think", barrier=None):
    body = dict(model="Hy4-Flash", messages=[dict(role="user", content=content)],
                max_tokens=cap, stream=True, stream_options={"include_usage": True},
                temperature=0.0, top_p=1.0, seed=1214, chat_template_kwargs={"reasoning_effort": mode})
    if barrier:
        barrier.wait(timeout=10)
    start = time.perf_counter()
    first = usage = finish = None
    output = []
    with open_local("/v1/chat/completions", body) as resp:
        for line in resp:
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                break
            msg = json.loads(data)
            if "error" in msg:
                raise RuntimeError(msg["error"])
            usage = msg.get("usage") or usage
            for c in msg.get("choices", []):
                finish = c.get("finish_reason") or finish
                delta = c.get("delta", {})
                if delta.get("content") or delta.get("reasoning_content"):
                    first = first or time.perf_counter()
                output.append(delta.get("content") or "")
        else:
            raise RuntimeError("Stream closed before [DONE]")
    end = time.perf_counter()
    if not first or not usage or not usage["completion_tokens"] or not "".join(output).strip() or finish not in ("stop", "length"):
        raise RuntimeError(f"Empty or invalid response, usage={usage} finish={finish}")
    result = "".join(output)
    if os.getenv("TP4_BENCH_LONG") == "1" and usage["prompt_tokens"] > 10000:
        pt = usage["prompt_tokens"]
        cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
        print(f"prompt={pt} cached={cached} TTFT={first-start:.3f}s effective_prefill={pt/(first-start):.1f} tok/s",
              flush=True)
    return start, first, end, usage["completion_tokens"], result


def active():
    with open_local("/metrics") as resp:
        for row in resp:
            if row.startswith(b"flare_active_requests "):
                return int(float(row.split()[1]))
    raise RuntimeError("Missing flare_active_requests")


def batch(size):
    if active():
        raise RuntimeError("Run the benchmark on an idle server")
    barrier = threading.Barrier(size)
    peak = 0
    with ThreadPoolExecutor(size) as pool:
        tasks = [pool.submit(chat, topic, 512, "no_think", barrier) for topic in TOPICS[:size]]
        while not all(t.done() for t in tasks):
            peak = max(peak, active())
            time.sleep(0.05)
        rows = [t.result() for t in tasks]
    total = sum(r[3] for r in rows)
    elapsed = max(r[2] for r in rows) - min(r[0] for r in rows)
    ttft = statistics.median((f-s)*1000 for s,f,_,_,_ in rows)
    print(f"C={size} active_peak={peak} total={total} wall={elapsed:.3f}s "
          f"aggregate={total/elapsed:.1f} tok/s median_TTFT={ttft:.1f} ms", flush=True)
    if peak != size or len({r[4] for r in rows}) != size:
        raise RuntimeError("Check scheduler concurrency and independent completions")


def check_tool():
    spec = dict(name="lookup_weather", description="Query the weather for a city",
                parameters=dict(type="object", properties={"city": {"type": "string"}}, required=["city"]))
    body = dict(model="Hy4-Flash", temperature=0.0, max_tokens=256,
                chat_template_kwargs={"reasoning_effort": "no_think"},
                messages=[dict(role="user", content="请调用 lookup_weather 获取上海今天的天气，只调用一次。")],
                tools=[dict(type="function", function=spec)])
    with open_local("/v1/chat/completions", body) as resp:
        choice = json.load(resp)["choices"][0]
    calls = choice["message"].get("tool_calls", [])
    if choice["finish_reason"] != "tool_calls" or len(calls) != 1:
        raise RuntimeError("Expected one tool call")
    call = calls[0]["function"]
    if call["name"] != spec["name"] or "上海" not in json.loads(call["arguments"])["city"]:
        raise RuntimeError("Unexpected tool name or arguments")
    print("Tool schema passed", flush=True)


def check_long():
    rng = random.Random(1214)
    for count in (700, 1750, 3500, 7000, 11600):
        code = "HY4-" + secrets.token_hex(5)
        lines = [f"批次 {secrets.token_hex(8)}：以下是传感器原始日志。\n"]
        for i in range(count):
            if i == count // 2:
                lines.append(f"【核心核对码】本次唯一核对码为 {code}，请务必牢记。\n")
            else:
                lines.append(f"区段{i:05d} 读数 {rng.randrange(10**8):08d} 状态 {rng.randrange(1000):03d} 校验 {rng.randrange(10**6):06d}\n")
        if code not in chat("".join(lines) + "\n请只输出核心核对码本身。", 48)[-1]:
            raise RuntimeError(f"Failed retrieval at {count} lines")
    print("Long retrieval passed", flush=True)


def main():
    tp = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    chunk = int(sys.argv[2]) if len(sys.argv) > 2 else 8192
    with open_local("/v1/models") as resp:
        models = json.load(resp)["data"]
    if len(models) != 1 or models[0]["id"] != "Hy4-Flash":
        raise RuntimeError("Expected the dedicated Hy4-Flash endpoint")
    settings = models[0]["flare"]
    slots = 8 if (tp, chunk) == (2, 2048) else tp * 2
    if settings["max_concurrency"] != slots or settings["prefill_chunk_size"] != chunk:
        raise RuntimeError(f"Wrong service for TP{tp}. Check FLARE_PORT and the selected core")
    print("Hy4-Flash", settings["max_concurrency"], "slots, shared KV", models[0]["max_model_len"])
    if "1290" not in chat("计算 29*31 + 17*23，最后只写整数。", 2048, "high")[-1].replace(",", ""):
        raise RuntimeError("Arithmetic check failed")
    print("High arithmetic passed", flush=True)
    for size in sorted({1, tp, 2 * tp, slots}):
        batch(size)
    for color, label in (("red", "红"), ("blue", "蓝")):
        buf = io.BytesIO()
        Image.new("RGB", (576, 576), color).save(buf, "PNG")
        url = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
        result = chat([dict(type="image_url", image_url={"url": url}),
                       dict(type="text", text="这张图片主要是什么颜色？只答一个汉字。")], 32)[-1]
        if label not in result or ("红" in result and "蓝" in result):
            raise RuntimeError(f"Vision check for {color} failed")
        print("Vision passed", color, flush=True)
    check_tool()
    if os.getenv("TP4_BENCH_LONG") == "1":
        check_long()


if __name__ == "__main__":
    main()
