"""Repeated local sweeps for block size, token budget, and request concurrency.

Example: uv run python scripts/run_ablations.py --runs 3 --output results/ablations.csv
Each configuration is run repeatedly and raw observations plus mean/sample-SD
summaries are written as CSV. Model loading is shared; cache allocation and
generation are timed per trial.
"""

from __future__ import annotations

import argparse
import csv
import math
import statistics
import time
from pathlib import Path

import torch

from pico_vllm.core.block_manager import BlockManager
from pico_vllm.core.kv_cache import KVCache
from pico_vllm.engine.scheduler import Scheduler
from pico_vllm.models.registry import ModelRegistry

MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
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
OUTPUT_TOKENS = 48
TOTAL_CACHE_TOKENS = 2048


class MeasuredScheduler(Scheduler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.completed_at: dict[str, float] = {}
        self.peak_fragmentation = 0.0

    def step(self):
        active_before = set(self.running)
        has_work = super().step()
        now = time.perf_counter()
        for seq_id in active_before - set(self.running):
            self.completed_at[seq_id] = now
        allocated = sum(len(m.seq.block_indices) for m in self.running.values())
        live_tokens = sum(m.seq.seq_len for m in self.running.values())
        allocated_slots = allocated * self.kv_cache.block_size
        if allocated_slots:
            waste = max(0, allocated_slots - live_tokens) / allocated_slots
            self.peak_fragmentation = max(self.peak_fragmentation, waste)
        return has_work


def percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, math.ceil(fraction * len(ordered)) - 1)]


def one_trial(runner, *, block_size: int, token_budget: int, concurrency: int) -> dict:
    num_blocks = TOTAL_CACHE_TOKENS // block_size
    bm = BlockManager(num_blocks)
    cache = KVCache(
        architecture=runner.architecture,
        num_blocks=num_blocks,
        block_size=block_size,
        device=runner.device,
        dtype=next(runner.model.parameters()).dtype,
    )
    scheduler = MeasuredScheduler(
        runner, block_manager=bm, kv_cache=cache,
        max_batched_tokens=token_budget,
    )
    prompts = [PROMPTS[i % len(PROMPTS)] for i in range(concurrency)]
    for i, prompt in enumerate(prompts):
        scheduler.add_request(f"trial-{i}", prompt, OUTPUT_TOKENS)

    if runner.device.type == "cuda":
        torch.cuda.synchronize(runner.device)
    started = time.perf_counter()
    finished = scheduler.run(max_steps=10000)
    if runner.device.type == "cuda":
        torch.cuda.synchronize(runner.device)
    elapsed = time.perf_counter() - started
    token_count = sum(len(item.generated_ids) for item in finished.values())
    latencies = [stamp - started for stamp in scheduler.completed_at.values()]
    if len(finished) != concurrency or len(latencies) != concurrency:
        raise RuntimeError(f"Trial incomplete: finished {len(finished)} of {concurrency} requests")
    return {
        "elapsed_seconds": elapsed,
        "tokens_per_second": token_count / elapsed,
        "mean_latency_seconds": statistics.mean(latencies),
        "p50_latency_seconds": percentile(latencies, 0.50),
        "p95_latency_seconds": percentile(latencies, 0.95),
        "peak_internal_fragmentation": scheduler.peak_fragmentation,
        "tokens_generated": token_count,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--dtype", choices=["float32", "float16", "bfloat16"], default="float32")
    parser.add_argument("--output", type=Path, default=Path("results/ablations.csv"))
    args = parser.parse_args()
    if args.runs < 2:
        parser.error("--runs must be at least 2 to report run-to-run spread")
    device = "cuda" if args.device == "auto" and torch.cuda.is_available() else ("cpu" if args.device == "auto" else args.device)
    if device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA requested but unavailable")
    dtype = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}[args.dtype]
    runner = ModelRegistry.create(MODEL_ID, device=device, dtype=dtype)

    configs = []
    configs += [("block_size", value, 512, 4) for value in (8, 16, 32, 64)]
    configs += [("max_batched_tokens", value, value, 4) for value in (16, 32, 64, 128, 256, 512)]
    configs += [("concurrency", value, 512, value) for value in (1, 2, 4, 8, 16)]

    rows = []
    for sweep, value, budget, concurrency in configs:
        block_size = value if sweep == "block_size" else 16
        print(f"{sweep}={value}: {args.runs} runs, concurrency={concurrency}, token_budget={budget}", flush=True)
        for run_index in range(args.runs):
            metrics = one_trial(runner, block_size=block_size, token_budget=budget, concurrency=concurrency)
            rows.append({
                "sweep": sweep, "value": value, "run": run_index + 1,
                "block_size": block_size, "token_budget": budget,
                "concurrency": concurrency, **metrics,
            })

    args.output.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0])
    with args.output.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    summary_path = args.output.with_name(args.output.stem + "_summary.csv")
    summary_fields = ["sweep", "value", "metric", "mean", "sample_sd", "runs"]
    summaries = []
    groups = sorted({(row["sweep"], row["value"]) for row in rows})
    metrics_names = ["elapsed_seconds", "tokens_per_second", "mean_latency_seconds", "p50_latency_seconds", "p95_latency_seconds", "peak_internal_fragmentation"]
    for group in groups:
        grouped = [row for row in rows if (row["sweep"], row["value"]) == group]
        for metric in metrics_names:
            samples = [float(row[metric]) for row in grouped]
            summaries.append({"sweep": group[0], "value": group[1], "metric": metric,
                              "mean": statistics.mean(samples), "sample_sd": statistics.stdev(samples), "runs": len(samples)})
    with summary_path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=summary_fields)
        writer.writeheader()
        writer.writerows(summaries)
    concurrency_means = {
        int(row["value"]): float(row["mean"])
        for row in summaries
        if row["sweep"] == "concurrency" and row["metric"] == "tokens_per_second"
    }
    ordered_concurrency = sorted(concurrency_means)
    plateau = next((n for n, following in zip(ordered_concurrency, ordered_concurrency[1:])
                    if concurrency_means[following] <= concurrency_means[n] * 1.05), None)
    if plateau is None:
        print("No <=5% marginal-throughput plateau detected in the concurrency sweep.")
    else:
        print(f"First candidate throughput plateau: concurrency {plateau} "
              f"(next measured point improves by <=5%; inspect run variance).")
    print(f"Wrote raw trials to {args.output} and mean/sample-SD summary to {summary_path}")


if __name__ == "__main__":
    main()
