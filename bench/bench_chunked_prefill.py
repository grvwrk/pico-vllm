"""Phase 6 benchmark: decode ITL of a running sequence while a long prompt arrives.

Compares full prefill (chunk_size=None) vs chunked prefill (chunk_size=64).
"""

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

RUNNING_PROMPT = "Explain in clear steps how a hash table resolves collisions:"
LONG_PROMPT = (
    "In modern GPU inference serving systems, KV cache memory layout, paging, "
    "continuous batching, prefix sharing, and chunked prefill all interact to "
    "determine both throughput and tail latency across concurrent workloads. "
) * 35  # ~1000+ tokens


def _sync(device: str) -> None:
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize()


def _percentile(values: list[float], p: float) -> float:
    ordered = sorted(values)
    rank = (p / 100.0) * (len(ordered) - 1)
    lo, hi = math.floor(rank), math.ceil(rank)
    return ordered[lo] if lo == hi else ordered[lo] + (rank - lo) * (ordered[hi] - ordered[lo])


def run_case(runner, tokenizer, *, chunk_size: int | None, device: str, dtype: torch.dtype) -> dict:
    num_blocks = 256
    block_size = 16
    bm = BlockManager(num_block=num_blocks)
    kv = KVCache(architecture=runner.architecture, num_blocks=num_blocks, block_size=block_size, device=device, dtype=dtype)
    sched = Scheduler(runner, block_manager=bm, kv_cache=kv, chunk_size=chunk_size)

    long_prompt_tokens = len(tokenizer(LONG_PROMPT, return_tensors="pt")["input_ids"][0])
    sched.add_request("decode_req", RUNNING_PROMPT, max_new_tokens=32, temperature=0.0)

    # Start decode_req and run 3 decode tokens so it is steadily decoding.
    for _ in range(3):
        sched.step()
    _sync(device)
    decode_token_times: list[float] = [time.perf_counter()]
    prev_len = len(sched.running["decode_req"].generated_ids)

    # Now inject the long prompt while decode_req is running.
    sched.add_request("long_req", LONG_PROMPT, max_new_tokens=4, temperature=0.0)

    while "decode_req" in sched.running:
        sched.step()
        cur_m = sched.running.get("decode_req") or sched.finished["decode_req"]
        if len(cur_m.generated_ids) > prev_len:
            _sync(device)
            decode_token_times.append(time.perf_counter())
            prev_len = len(cur_m.generated_ids)

    itls_ms = [
        (decode_token_times[i] - decode_token_times[i - 1]) * 1000.0
        for i in range(1, len(decode_token_times))
    ]
    sched.run(max_steps=200)

    return {
        "chunk_size": chunk_size if chunk_size is not None else "none",
        "long_prompt_tokens": long_prompt_tokens,
        "decode_itls_measured": len(itls_ms),
        "decode_itl_p50_ms": round(_percentile(itls_ms, 50), 3),
        "decode_itl_p95_ms": round(_percentile(itls_ms, 95), 3),
        "decode_itl_max_ms": round(max(itls_ms), 3),
    }


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=dtype).to(device).eval()
    runner = Qwen2Runner(MODEL_ID, model, tokenizer)

    # Warmup.
    run_case(runner, tokenizer, chunk_size=None, device=device, dtype=dtype)
    run_case(runner, tokenizer, chunk_size=64, device=device, dtype=dtype)

    before = run_case(runner, tokenizer, chunk_size=None, device=device, dtype=dtype)
    after = run_case(runner, tokenizer, chunk_size=64, device=device, dtype=dtype)

    payload = {
        "tag": "phase6_chunked_prefill",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "model_id": MODEL_ID,
        "device": device,
        "gpu_name": torch.cuda.get_device_name(0) if device == "cuda" else "cpu",
        "dtype": str(dtype),
        "results": [before, after],
    }
    out_path = Path("bench/results/phase6_chunked_prefill.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
