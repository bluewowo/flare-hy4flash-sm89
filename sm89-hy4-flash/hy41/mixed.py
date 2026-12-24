from bench_tp4 import TOPICS, open_local
import json, time, concurrent.futures as cf, sys


def once(i):
    cap = [177, 71, 330, 512, 1024, 253, 457, 725, 174, 966, 106, 241, 297][i % 13]
    msg = f"案例 {i+1}。" + TOPICS[i % 8]
    body = dict(
        model="Hy4-Flash",
        messages=[dict(role="user", content=msg)],
        temperature=0.1,
        max_tokens=cap,
        chat_template_kwargs={"reasoning_effort": "high"},
        stream=False,
    )
    with open_local("/v1/chat/completions", body) as resp:
        result = json.load(resp)
    why = result["choices"][0]["finish_reason"]
    n = result["usage"]["completion_tokens"]
    assert why in ("stop", "length") and 0 < n <= cap, (i, n, why)
    return n


nreq = int(sys.argv[1]) if len(sys.argv) > 1 else 48
start = time.monotonic()
with cf.ThreadPoolExecutor(8) as pool:
    total = 0
    for i, f in enumerate(cf.as_completed([pool.submit(once, i) for i in range(nreq)]), 1):
        total += f.result()
        if i % 8 == 0:
            print(
                i,
                "requests",
                total,
                "tokens",
                round(total / (time.monotonic() - start), 1),
                "t/s",
                flush=True,
            )
