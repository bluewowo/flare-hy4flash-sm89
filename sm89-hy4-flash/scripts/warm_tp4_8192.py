"""Warm the Hy4 TP4 FP8 (chunk=8192) prefill cost model on local 8075."""
import json
import os
import random
import time
import urllib.request

api = os.environ.get("HY4_API", "http://127.0.0.1:8075")
client = urllib.request.build_opener(urllib.request.ProxyHandler({}))

def prompt(k):
    rng = random.Random(11538 + k)
    lines = [f"档案 H{11538+k}，请根据以下独立记录作答。"]
    for i in range(k):
        lines.append("区段%05d 读数 %08d 状态 %03d" %
                     (i, rng.randrange(10**8), rng.randrange(1000)))
    lines.insert(k // 9, "本批档案的唯一核对码是 36758294。")
    lines.insert(k * 3 // 4, "本批档案的唯一交付码是 48023615。")
    return "\n".join(lines) + "\n这批档案的核对码是什么？仅输出八位数字。"

def main():
    start = time.monotonic()
    # Covers 128..8192 prefill graph buckets
    sizes = (3, 12, 27, 63, 95, 132, 167, 203, 239, 278, 345, 415, 485, 560)
    for count, k in enumerate(sizes):
        with client.open(api + "/metrics", timeout=2) as res:
            active = {line.split()[0]: float(line.split()[1])
                      for line in res.read().decode().splitlines()
                      if line.startswith(("flare_active_requests ", "flare_pending_requests ",
                                          "flare_http_inflight_requests "))}
        if len(active) != 3 or any(active.values()):
            print(f"预热完成 {count}/{len(sizes)} 条，检测到其他请求或指标缺失，停止预热")
            return
        body = dict(model="Hy4-Flash", messages=[dict(role="user", content=prompt(k))],
                    max_tokens=40, temperature=0.1, seed=1214, top_p=1.0,
                    chat_template_kwargs=dict(reasoning_effort="no_think"))
        req = urllib.request.Request(api + "/v1/chat/completions",
                                     data=json.dumps(body, ensure_ascii=False).encode(),
                                     headers={"Content-Type": "application/json"})
        with client.open(req, timeout=15) as res:
            result = json.load(res)
        if "36758294" not in result["choices"][0]["message"]["content"]:
            raise RuntimeError(f"预热第 {count+1} 条未返回预期核对码")
    print(f"Hy4 TP4-8192 长材料缓存预热完成 {len(sizes)}/{len(sizes)}，耗时 {time.monotonic()-start:.2f} 秒")

if __name__ == "__main__":
    main()
