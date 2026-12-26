"""Phase 2: Reproducible benchmark harness comparing pico-vllm against HF generate.

Measures output throughput (output tokens/s), time to first token (TTFT), and
inter-token latency (ITL p50/p95) at concurrencies 1, 4, 8, 16 on a fixed
prompt set and fixed output length, writing results to bench/results/*.json.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, StoppingCriteria, StoppingCriteriaList

from pico_vllm.core.block_manager import BlockManager
from pico_vllm.core.kv_cache import KVCache
from pico_vllm.engine.scheduler import Scheduler
from pico_vllm.models.qwen2 import Qwen2Runner

MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"

# Fixed 16-prompt set spanning short, medium, and multi-block lengths.
FIXED_PROMPTS = [
    "The capital of France is",
    "Water boils at standard atmospheric pressure at",
    "In computer science, a hash table is a data structure that",
    "The quick brown fox jumps over the lazy dog while the sun sets slowly behind",
    "Write a concise definition of paged attention in transformer inference:",
    "Python is widely used for scientific computing because",
    "A binary search tree maintains the invariant that for every node,",
    "The speed of light in vacuum is approximately",
    "Dynamic batching improves GPU utilization during decoding by",
    "The primary difference between SRAM and DRAM is that",
    "In thermodynamics, the second law states that",
    "A GPU executes warps of threads in lockstep using",
    "Modern compilers optimize inner loops through techniques such as",
    "The Fourier transform decomposes a time-domain signal into",
    "Relational databases ensure atomicity and durability using",
    "Transformers replace recurrence with multi-head self-attention so that",
]


def _sync(device: str) -> None:
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize()


def _percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (p / 100.0) * (len(ordered) - 1)
    lo = math.floor(rank)
    hi = math.ceil(rank)
    if lo == hi:
        return ordered[lo]
    frac = rank - lo
    return ordered[lo] + frac * (ordered[hi] - ordered[lo])


class _StepTimer(StoppingCriteria):
    """Records CUDA-synced wall-clock timestamps after each HF generate step."""

    def __init__(self, device: str, start_time: float):
        self.device = device
        self.start_time = start_time
        self.step_times: list[float] = []

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor, **kwargs) -> bool:
        _sync(self.device)
        self.step_times.append(time.perf_counter())
        return False


def bench_hf(
    model,
    tokenizer,
    prompts: list[str],
    max_new_tokens: int,
    *,
    device: str,
) -> dict:
    orig_padding_side = tokenizer.padding_side
    orig_pad_token_id = tokenizer.pad_token_id
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    try:
        inputs = tokenizer(prompts, return_tensors="pt", padding=True).to(device)
    finally:
        tokenizer.padding_side = orig_padding_side
        tokenizer.pad_token_id = orig_pad_token_id

    prompt_len = inputs["input_ids"].shape[1]
    _sync(device)
    t0 = time.perf_counter()
    timer = _StepTimer(device, t0)
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            min_new_tokens=max_new_tokens,
            do_sample=False,
            temperature=None,
            top_p=None,
            top_k=None,
            repetition_penalty=1.0,
            pad_token_id=tokenizer.eos_token_id,
            eos_token_id=None,
            stopping_criteria=StoppingCriteriaList([timer]),
        )
    _sync(device)
    t1 = time.perf_counter()

    elapsed_s = t1 - t0
    n_seqs = len(prompts)
    output_tokens = int((out.shape[1] - prompt_len) * n_seqs)
    ttfts_ms = [(timer.step_times[0] - t0) * 1000.0] * n_seqs if timer.step_times else []
    itls_ms = [
        (timer.step_times[i] - timer.step_times[i - 1]) * 1000.0
        for i in range(1, len(timer.step_times))
    ]

    return {
        "engine": "hf_generate",
        "concurrency": n_seqs,
        "output_tokens": output_tokens,
        "elapsed_s": round(elapsed_s, 6),
        "throughput_tok_s": round(output_tokens / elapsed_s, 3),
        "ttft_p50_ms": round(_percentile(ttfts_ms, 50), 3),
        "ttft_p95_ms": round(_percentile(ttfts_ms, 95), 3),
        "itl_p50_ms": round(_percentile(itls_ms, 50), 3),
        "itl_p95_ms": round(_percentile(itls_ms, 95), 3),
    }


class _NoEosTokenizer:
    """Thin proxy that disables EOS stopping while delegating everything else."""

    def __init__(self, tokenizer):
        self._tokenizer = tokenizer
        self.eos_token_id = -1

    def __getattr__(self, name):
        return getattr(self._tokenizer, name)

    def __call__(self, *args, **kwargs):
        return self._tokenizer(*args, **kwargs)


def bench_pico(
    runner: Qwen2Runner,
    tokenizer,
    prompts: list[str],
    max_new_tokens: int,
    *,
    device: str,
    dtype: torch.dtype,
    num_blocks: int = 512,
    block_size: int = 16,
    label: str = "pico_vllm",
    use_triton: bool = False,
    chunked_prefill_size: int | None = None,
    enable_prefix_caching: bool = False,
    use_cuda_graphs: bool = False,
    extra_kwargs: dict | None = None,
) -> dict:
    bm_kwargs = {}
    bm = BlockManager(num_block=num_blocks, **bm_kwargs)
    kv_cache = KVCache(
        architecture=runner.architecture,
        num_blocks=num_blocks,
        block_size=block_size,
        device=device,
        dtype=dtype,
    )
    sched_kwargs = {}
    if chunked_prefill_size is not None:
        sched_kwargs["chunk_size"] = chunked_prefill_size
    if use_cuda_graphs:
        sched_kwargs["enable_cuda_graphs"] = True
    if extra_kwargs:
        sched_kwargs.update(extra_kwargs)

    # Support optional backend toggle if installed on runner/paged_attention.
    if hasattr(runner, "use_triton"):
        runner.use_triton = use_triton

    sched = Scheduler(runner, block_manager=bm, kv_cache=kv_cache, **sched_kwargs)
    if sched.cuda_graph_runner is not None:
        # Pre-capture the target bucket before timing so steady-state replay is measured.
        sched.cuda_graph_runner._select_bucket(len(prompts))
    # Prevent early EOS so every run generates the exact fixed output length.
    sched.tokenizer = _NoEosTokenizer(tokenizer)
    for i, prompt in enumerate(prompts):
        sched.add_request(f"req_{i}", prompt, max_new_tokens=max_new_tokens, temperature=0.0)

    prev_len: dict[str, int] = {f"req_{i}": 0 for i in range(len(prompts))}
    token_times: dict[str, list[float]] = {f"req_{i}": [] for i in range(len(prompts))}

    _sync(device)
    t0 = time.perf_counter()
    orig_step_seq = sched._step_sequence
    orig_step_cg = sched._step_decode_batch_cuda_graph

    def _record_new_tokens():
        _sync(device)
        now = time.perf_counter()
        for sid, count in prev_len.items():
            managed = sched.running.get(sid) or sched.finished.get(sid)
            if managed is not None and len(managed.generated_ids) > count:
                token_times[sid].append(now)
                prev_len[sid] = len(managed.generated_ids)

    def timed_step_seq(managed):
        orig_step_seq(managed)
        cur_len = len(managed.generated_ids)
        if cur_len > prev_len[managed.seq_id]:
            _sync(device)
            now = time.perf_counter()
            token_times[managed.seq_id].append(now)
            prev_len[managed.seq_id] = cur_len

    def timed_step_cg(batch):
        orig_step_cg(batch)
        _record_new_tokens()

    sched._step_sequence = timed_step_seq
    sched._step_decode_batch_cuda_graph = timed_step_cg
    finished = sched.run(max_steps=max_new_tokens * len(prompts) + 256)
    _sync(device)
    t1 = time.perf_counter()

    for sid, managed in finished.items():
        if managed.error:
            raise RuntimeError(f"benchmark request {sid} failed: {managed.error}")

    elapsed_s = t1 - t0
    output_tokens = sum(len(m.generated_ids) for m in finished.values())
    ttfts_ms: list[float] = []
    itls_ms: list[float] = []
    for times in token_times.values():
        if times:
            ttfts_ms.append((times[0] - t0) * 1000.0)
            for i in range(1, len(times)):
                itls_ms.append((times[i] - times[i - 1]) * 1000.0)

    return {
        "engine": label,
        "concurrency": len(prompts),
        "output_tokens": output_tokens,
        "elapsed_s": round(elapsed_s, 6),
        "throughput_tok_s": round(output_tokens / elapsed_s, 3),
        "ttft_p50_ms": round(_percentile(ttfts_ms, 50), 3),
        "ttft_p95_ms": round(_percentile(ttfts_ms, 95), 3),
        "itl_p50_ms": round(_percentile(itls_ms, 50), 3),
        "itl_p95_ms": round(_percentile(itls_ms, 95), 3),
    }


def _dtype_from_name(name: str) -> torch.dtype:
    return {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}[name]


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark pico-vllm vs HF generate.")
    parser.add_argument("--model-id", default=MODEL_ID)
    parser.add_argument("--dtype", default="bfloat16", choices=["float32", "float16", "bfloat16"])
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--concurrencies", type=int, nargs="+", default=[1, 4, 8, 16])
    parser.add_argument("--output-tokens", type=int, default=64)
    parser.add_argument("--num-blocks", type=int, default=512)
    parser.add_argument("--block-size", type=int, default=16)
    parser.add_argument("--engines", nargs="+", default=["hf", "pico"], choices=["hf", "pico", "pico_triton", "pico_cuda_graph"])
    parser.add_argument("--tag", default="baseline")
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    dtype = _dtype_from_name(args.dtype)
    tokenizer = AutoTokenizer.from_pretrained(args.model_id)
    model = AutoModelForCausalLM.from_pretrained(args.model_id, dtype=dtype).to(args.device)
    model.eval()
    runner = Qwen2Runner(args.model_id, model, tokenizer)

    # Warmup (1 short prompt) so CUDA kernels and allocators are initialized.
    if "hf" in args.engines:
        bench_hf(model, tokenizer, FIXED_PROMPTS[:1], 4, device=args.device)
    if "pico" in args.engines:
        bench_pico(runner, tokenizer, FIXED_PROMPTS[:1], 4, device=args.device, dtype=dtype, num_blocks=64, block_size=args.block_size)
    if "pico_triton" in args.engines:
        bench_pico(runner, tokenizer, FIXED_PROMPTS[:1], 4, device=args.device, dtype=dtype, num_blocks=64, block_size=args.block_size, use_triton=True, label="pico_vllm_triton")
    if "pico_cuda_graph" in args.engines:
        # Warm up Triton kernels and CUDA allocator once.
        bench_pico(runner, tokenizer, FIXED_PROMPTS[:1], 2, device=args.device, dtype=dtype, num_blocks=args.num_blocks, block_size=args.block_size, use_triton=True, use_cuda_graphs=True, label="warmup")

    rows: list[dict] = []
    for c in args.concurrencies:
        prompts = FIXED_PROMPTS[:c]
        if "hf" in args.engines:
            res = bench_hf(model, tokenizer, prompts, args.output_tokens, device=args.device)
            rows.append(res)
            print(res, flush=True)
        if "pico" in args.engines:
            res = bench_pico(
                runner, tokenizer, prompts, args.output_tokens,
                device=args.device, dtype=dtype,
                num_blocks=args.num_blocks, block_size=args.block_size,
                label="pico_vllm", use_triton=False,
            )
            rows.append(res)
            print(res, flush=True)
        if "pico_triton" in args.engines:
            res = bench_pico(
                runner, tokenizer, prompts, args.output_tokens,
                device=args.device, dtype=dtype,
                num_blocks=args.num_blocks, block_size=args.block_size,
                label="pico_vllm_triton", use_triton=True,
            )
            rows.append(res)
            print(res, flush=True)
        if "pico_cuda_graph" in args.engines:
            # Capture once inside a reusable runner if benchmarking multiple concurrencies?
            # Note: bench_pico creates a fresh KVCache, so capture is included unless cached.
            res = bench_pico(
                runner, tokenizer, prompts, args.output_tokens,
                device=args.device, dtype=dtype,
                num_blocks=args.num_blocks, block_size=args.block_size,
                label="pico_vllm_cuda_graph", use_triton=True, use_cuda_graphs=True,
            )
            rows.append(res)
            print(res, flush=True)

    payload = {
        "tag": args.tag,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "model_id": args.model_id,
        "device": args.device,
        "gpu_name": torch.cuda.get_device_name(0) if args.device.startswith("cuda") and torch.cuda.is_available() else "cpu",
        "torch_version": torch.__version__,
        "dtype": args.dtype,
        "output_tokens_per_request": args.output_tokens,
        "num_blocks": args.num_blocks,
        "block_size": args.block_size,
        "results": rows,
    }

    out_path = Path(args.output) if args.output else Path("bench/results") / f"{args.tag}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
