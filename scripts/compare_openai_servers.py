"""Send the same concurrent chat workload to pico-vLLM and a vLLM server.

Configure and start both servers separately with the same model, dtype,
GPU, block size, and token budget. This client records request latency and
server-reported output throughput; it deliberately does not install vLLM.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import statistics
import time
import urllib.request

PROMPTS = [
    "Explain why the sky appears blue in two short paragraphs.",
    "Give a concise summary of how a compiler works.",
    "Write a Python function that checks whether an integer is prime.",
    "Compare TCP and UDP for a latency-sensitive application.",
    "Describe the difference between a process and a thread.",
    "List three ways to reduce memory use in a data pipeline.",
    "What causes seasons on Earth? Answer in a few sentences.",
    "Explain the purpose of a database index with a small example.",
    "Give a short checklist for reviewing a pull request.",
    "Describe breadth-first search and when it is useful.",
    "What is numerical precision and why does it matter in ML?",
    "Summarize the request lifecycle in a web API.",
    "Explain caching to a new software engineer.",
    "Give an example of a useful invariant in a queue implementation.",
    "How does grouped-query attention reduce KV-cache memory?",
    "Describe a simple method for detecting data leakage.",
]


def request_once(url: str, model: str, prompt: str, output_tokens: int) -> dict:
    payload = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": output_tokens,
        "temperature": 0,
    }).encode()
    request = urllib.request.Request(url.rstrip("/") + "/v1/chat/completions", data=payload,
                                     headers={"Content-Type": "application/json"})
    start = time.perf_counter()
    with urllib.request.urlopen(request, timeout=600) as response:
        result = json.loads(response.read())
    elapsed = time.perf_counter() - start
    usage = result.get("usage", {})
    return {"latency_seconds": elapsed, "completion_tokens": usage.get("completion_tokens"),
            "response_chars": len(result["choices"][0]["message"]["content"])}


def run_endpoint(label: str, url: str, model: str, count: int, concurrency: int, output_tokens: int):
    prompts = [PROMPTS[i % len(PROMPTS)] for i in range(count)]
    started = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
        results = list(pool.map(lambda prompt: request_once(url, model, prompt, output_tokens), prompts))
    wall = time.perf_counter() - started
    latencies = [row["latency_seconds"] for row in results]
    known_tokens = [row["completion_tokens"] for row in results if row["completion_tokens"] is not None]
    total_tokens = sum(known_tokens) if len(known_tokens) == len(results) else None
    print(json.dumps({
        "server": label, "requests": count, "concurrency": concurrency,
        "wall_seconds": wall, "mean_latency_seconds": statistics.mean(latencies),
        "p50_latency_seconds": statistics.median(latencies),
        "p95_latency_seconds": sorted(latencies)[max(0, int(.95 * len(latencies)) - 1)],
        "completion_tokens": total_tokens,
        "output_tokens_per_second": total_tokens / wall if total_tokens is not None else None,
    }, sort_keys=True))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pico-url", required=True)
    parser.add_argument("--vllm-url", required=True)
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--requests", type=int, default=16)
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--output-tokens", type=int, default=48)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=2)
    args = parser.parse_args()
    if min(args.requests, args.concurrency, args.output_tokens, args.runs) < 1:
        parser.error("all count arguments must be positive")
    for label, url in (("pico-vllm", args.pico_url), ("vllm", args.vllm_url)):
        for index in range(args.warmup):
            request_once(url, args.model, PROMPTS[index % len(PROMPTS)], args.output_tokens)
    endpoints = [("pico-vllm", args.pico_url), ("vllm", args.vllm_url)]
    for run in range(1, args.runs + 1):
        print(f"run={run}")
        ordered = endpoints if run % 2 else list(reversed(endpoints))
        for label, url in ordered:
            run_endpoint(label, url, args.model, args.requests, args.concurrency, args.output_tokens)


if __name__ == "__main__":
    main()
