"""Phase 5 benchmark: TTFT on a shared-prefix workload with prefix caching off vs on."""

from __future__ import annotations

import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from pico_vllm.core.block_manager import BlockManager
from pico_vllm.core.kv_cache import KVCache
from pico_vllm.engine.scheduler import Scheduler
from pico_vllm.models.qwen2 import Qwen2Runner

MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"

# Long shared system prompt (~256+ tokens) repeated across requests.
SHARED_PREFIX = (
    "You are a concise systems engineering assistant specializing in GPU inference, "
    "memory hierarchy, compiler optimization, and distributed systems. Follow every "
    "instruction precisely: answer in short technical sentences, define terminology "
    "before using acronyms, avoid speculation, cite concrete invariants such as "
    "reference counts, cache-line alignment, block tables, and tail latency bounds. "
) * 5

SUFFIXES = [
    "Explain why paged KV caches reduce external fragmentation.",
    "Define time to first token and inter-token latency.",
    "Why does grouped-query attention reduce KV cache memory bandwidth?",
    "Summarize the tradeoff between continuous batching and static batching.",
    "What problem does online softmax solve in FlashAttention?",
    "How does prefix caching avoid redundant prefill computation?",
    "Why do CUDA graphs reduce Python dispatch overhead during decode?",
    "Describe chunked prefill and how it bounds decode tail latency.",
]


def _sync(device: str) -> None:
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize()


def _percentile(values: list[float], p: float) -> float:
    ordered = sorted(values)
    rank = (p / 100.0) * (len(ordered) - 1)
    lo, hi = math.floor(rank), math.ceil(rank)
    return ordered[lo] if lo == hi else ordered[lo] + (rank - lo) * (ordered[hi] - ordered[lo])


def run_workload(runner, tokenizer, *, enable_prefix_caching: bool, device: str, dtype: torch.dtype) -> dict:
    num_blocks = 256
    block_size = 16
    bm = BlockManager(num_block=num_blocks, enable_prefix_caching=enable_prefix_caching)
    kv = KVCache(architecture=runner.architecture, num_blocks=num_blocks, block_size=block_size, device=device, dtype=dtype)
    sched = Scheduler(runner, block_manager=bm, kv_cache=kv, enable_prefix_caching=enable_prefix_caching)

    # Warm the prefix cache with request 0, then measure TTFT on requests 1..N.
    warmup_prompt = SHARED_PREFIX + "Warmup question: what is a warp?"
    sched.add_request("warmup", warmup_prompt, max_new_tokens=4, temperature=0.0)
    sched.run()

    ttfts_ms: list[float] = []
    hit_tokens_list: list[int] = []
    for i, suffix in enumerate(SUFFIXES):
        prompt = SHARED_PREFIX + suffix
        sched.add_request(f"req_{i}", prompt, max_new_tokens=8, temperature=0.0)
        _sync(device)
        t0 = time.perf_counter()
        sched.step()  # admission + prefill + first token
        _sync(device)
        ttfts_ms.append((time.perf_counter() - t0) * 1000.0)
        managed = sched.running.get(f"req_{i}") or sched.finished[f"req_{i}"]
        hit_tokens_list.append(managed.prefix_hit_tokens)
        sched.run()

    return {
        "enable_prefix_caching": enable_prefix_caching,
        "requests": len(SUFFIXES),
        "prefix_tokens": len(tokenizer(SHARED_PREFIX, return_tensors="pt")["input_ids"][0]),
        "avg_hit_tokens": round(sum(hit_tokens_list) / len(hit_tokens_list), 1),
        "cache_hits": bm.cache_hits,
        "cache_misses": bm.cache_misses,
        "ttft_p50_ms": round(_percentile(ttfts_ms, 50), 3),
        "ttft_p95_ms": round(_percentile(ttfts_ms, 95), 3),
        "ttft_mean_ms": round(sum(ttfts_ms) / len(ttfts_ms), 3),
    }


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=dtype).to(device).eval()
    runner = Qwen2Runner(MODEL_ID, model, tokenizer)

    off = run_workload(runner, tokenizer, enable_prefix_caching=False, device=device, dtype=dtype)
    on = run_workload(runner, tokenizer, enable_prefix_caching=True, device=device, dtype=dtype)

    payload = {
        "tag": "phase5_prefix_cache",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "model_id": MODEL_ID,
        "device": device,
        "gpu_name": torch.cuda.get_device_name(0) if device == "cuda" else "cpu",
        "dtype": str(dtype),
        "results": [off, on],
    }
    out_path = Path("bench/results/phase5_prefix_cache.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
