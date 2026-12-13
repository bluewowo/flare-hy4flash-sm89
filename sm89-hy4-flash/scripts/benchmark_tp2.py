#!/usr/bin/env python3
"""Measure single-stream Hy4 decode and report prefill separately by input length."""

import argparse
import hashlib
import json
import secrets
import urllib.request
from pathlib import Path

from verify_deployment import post_chat_stream


def emit(**fields):
    print(json.dumps(fields, ensure_ascii=False), flush=True)


def request(base, model, prompt, limit):
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "seed": 0, "temperature": 0.0, "max_tokens": limit,
        "chat_template_kwargs": {"reasoning_effort": "no_think"},
    }
    text, _, usage, ttft, seconds, _ = post_chat_stream(base, body)
    if not text or not usage.get("completion_tokens") or not usage.get("prompt_tokens"):
        raise ValueError("Missing text or token counts in streaming response")
    result = dict(prompt=usage["prompt_tokens"], completion=usage["completion_tokens"],
                  cached=(usage.get("prompt_tokens_details") or {}).get("cached_tokens"),
                  sha256=hashlib.sha256(text.encode()).hexdigest())
    return text, result, ttft, seconds


def decode(base, model):
    prompts = json.loads((Path(__file__).resolve().parents[1] / "config/tp2-prompts.json").read_text())
    if len(prompts) != 20:
        raise ValueError("Expected 20 decode prompts")
    tokens, duration = 0, 0.0
    # Preserve the request history of the measured run. Score the third long response.
    order = [(0, 128), (0, 1024), (0, 1024), (0, 1024)]
    order.extend((i, 512) for i in range(1, len(prompts)))
    for index, (task, limit) in enumerate(order):
        _, row, _, seconds = request(base, model, prompts[task], limit)
        if row["completion"] != limit:
            raise ValueError(f"Task {task} ended at {row['completion']} of {limit} tokens")
        emit(kind="decode", task=task, scored=index >= 3, **row,
             seconds=seconds, tokens_per_second=(limit - 1) / seconds)
        if index >= 3:
            tokens += limit - 1
            duration += seconds
    emit(kind="decode_summary", tasks=len(prompts), tokens=tokens, seconds=duration,
         tokens_per_second=tokens / duration)


def prefill(base, model, window, targets):
    for target in targets:
        # The leading nonce limits reuse. Report actual tokenizer counts and cache hits.
        if target < 128 or target + 128 > window:
            raise ValueError(f"Target {target} needs room for the template and reply in {window}")
        code = secrets.token_hex(5)
        side = " dummy" * ((target - 64) // 2)
        prompt = f"{secrets.token_hex(8)}{side} Remember this exact code: {code}.{side}\nReply with only the code."
        text, row, ttft, _ = request(base, model, prompt, 32)
        hit = code in text
        emit(kind="prefill", target=target, **row, hit=hit, ttft=ttft,
             tokens_per_second=row["prompt"] / ttft)
        if not hit:
            raise ValueError(f"Retrieval failed at target {target}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8075")
    parser.add_argument("--decode", action="store_true", help="Run the 20-task suite")
    parser.add_argument("--prefill", type=int, nargs="+", metavar="TOKENS")
    checks = parser.add_mutually_exclusive_group()
    checks.add_argument("--check-vision-prefetch", dest="expected", action="store_const",
                        const=(559360, 4096, 4), help="Require the 559,360-token TP2 profile")
    checks.add_argument("--check-compact", dest="expected", action="store_const",
                        const=(456960, 4096, 4), help="Require the 456,960-token TP2 profile")
    args = parser.parse_args()
    if not (args.decode or args.prefill or args.expected):
        parser.error("select --decode, --prefill, --check-vision-prefetch or --check-compact")
    base = args.base_url.rstrip("/")
    with urllib.request.urlopen(base + "/v1/models", timeout=10) as resp:
        model = json.load(resp)["data"][0]
    config = model["flare"]
    window = model["max_model_len"]
    shape = window, config["prefill_chunk_size"], config["max_concurrency"]
    emit(kind="model", model=model["id"], window=window, chunk=shape[1], concurrency=shape[2],
         sampling=config.get("sampling_defaults"))
    if args.expected and shape != args.expected:
        parser.error(f"expected {args.expected}, received {shape}")
    if args.decode:
        decode(base, model["id"])
    if args.prefill:
        prefill(base, model["id"], window, args.prefill)


if __name__ == "__main__":
    main()
