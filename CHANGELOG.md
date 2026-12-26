# changelog

all measurements recorded on `NVIDIA GeForce RTX 4050 Laptop GPU` (6141 MiB), `torch 2.11.0+cu128`, `transformers 5.16.1`, `triton-windows 3.6.0.post26`, model `Qwen/Qwen2.5-0.5B-Instruct`.

## phase 1: numerical parity test (`b4f800a`)
- added `tests/test_parity.py` comparing greedy decoding against huggingface `generate` across batch sizes 1, 4, 8, multi-block prompts (`>16` tokens), `float32`, and `bfloat16`.
- fixed test setup: qwen2.5 `generation_config.json` defaults to `repetition_penalty=1.1` even when `do_sample=False`; passed `repetition_penalty=1.0` explicitly.
- fixed engine: replaced `repeat_interleave` in `paged_attention` with `scaled_dot_product_attention(..., enable_gqa=...)` to match huggingface's sdpa kernel path.
- measured: first-token max absolute logit diff dropped from `1.8e-5..1.3e-4` (`fp32`) and `0.25..0.70` (`bf16`) to `0.000000e+00` across all `fp32` and `bf16` parity tests, token-for-token equal.

## phase 2: benchmark harness (`aedebe3`)
- added `bench/benchmark.py` (measures output tok/s, ttft p50/p95, itl p50/p95 at concurrency 1/4/8/16 against hf `generate`) and `bench/make_table.py`.
- recorded baseline in `bench/results/baseline.json` (`bfloat16`, 64 output tokens/request):
  - c=1: pico `13.79 tok/s` (itl p50 `71.48 ms`) vs hf `20.51 tok/s` (`47.85 ms`)
  - c=4: pico `14.57 tok/s` (`272.58 ms`) vs hf `88.17 tok/s` (`43.87 ms`)
  - c=8: pico `14.52 tok/s` (`547.45 ms`) vs hf `176.59 tok/s` (`44.89 ms`)
  - c=16: pico `14.91 tok/s` (`1069.54 ms`) vs hf `353.51 tok/s` (`45.10 ms`)

## phase 3: block manager robustness (`5c0409c`)
- added per-block refcounting (`ref_counts`, `retain_block`, `release_block`, `num_free_blocks`), pool size/index validation, and double-free guards in `BlockManager`.
- added tests in `tests/test_block_manager.py`: double-free raises (sequence and block), refcounts never go negative, shared-block lifecycle, graceful exhaustion recovery, and a 2,000-step randomized stress test asserting all blocks free at completion.
- measured: 15/15 tests passing.

## phase 4: fused triton paged-attention decode kernel (`7fc8771`)
- added `src/pico_vllm/core/triton_paged_attention.py` reading k/v directly through the block table with fp32 online softmax (no `gather_kv` copy or gqa expansion).
- kept pytorch path as reference and added `use_triton` flag on `paged_attention` and `Qwen2Runner`.
- added `tests/test_triton_paged_attention.py` (29 tests across `fp16` `atol=2e-3, rtol=2e-3` and `bf16` `atol=2e-2, rtol=2e-2`, random block tables, block sizes 8/16, seq lens 1..129, non-power-of-two head dim).
- parity: `fp32` exact token-for-token on 4/4 prompts (`0.000000e+00` first-token diff); `bf16` exact on 3/4 and flipped only at `MEDIUM_PROMPT` step 4 where hf top-2 margin is `<= 0.5` between tokens `1172` and `3553`.
- benchmark in `bench/results/phase4_triton.json` (`bfloat16`, 64 output tokens/request):
  - c=1: `14.93 -> 17.29 tok/s` (+15.8%), itl p50 `66.58 -> 56.23 ms`
  - c=4: `15.04 -> 17.26 tok/s` (+14.7%), itl p50 `264.00 -> 228.47 ms`
  - c=8: `14.36 -> 17.31 tok/s` (+20.5%), itl p50 `553.50 -> 459.09 ms`
  - c=16: `14.34 -> 15.97 tok/s` (+11.4%), itl p50 `1120.61 -> 986.68 ms`

## phase 5: prefix caching (`d628b91`)
- added chained sha-256 block hashing (`hash_block`), `lookup_prefix_block`, `attach_cached_block`, `register_full_block`, and lru eviction of cached-but-unreferenced blocks in `BlockManager`.
- added bottom-right causal offset masking in `paged_attention` for `1 < q_len < kv_len`.
- wired `enable_prefix_caching` in `Scheduler`, capping reuse at `(prompt_len - 1) // block_size` blocks so at least 1 token runs forward for logits.
- added `tests/test_prefix_caching.py` (chained hash mismatch, refcount sharing, lru eviction order, end-to-end parity, exact-block-boundary prompt).
- benchmark in `bench/results/phase5_prefix_cache.json` (326-token shared prefix, 8 requests, `block_size=16`, `bfloat16`):
  - avg hit tokens: `0.0 -> 320.0` (160 hits, 3 misses)
  - ttft p50: `552.80 -> 95.91 ms` (5.76x faster)
  - ttft p95: `598.92 -> 115.71 ms` (5.18x faster)

## phase 6: scheduler improvements (`a33b4de`)
- added lifo recompute-on-resume preemption (`_preempt`, `_ensure_blocks_for_step`, anti-thrash admission guard) in `Scheduler`.
- added configurable `chunk_size` for chunked prefill mixed with decode steps.
- added `tests/test_scheduler_improvements.py`: tiny 4-block pool preemption test and chunked-prefill parity test (both match unconstrained reference token-for-token).
- benchmark in `bench/results/phase6_chunked_prefill.json` (1,366-token prompt arriving mid-decode, `bfloat16`):
  - `chunk_size=none`: itl p50 `68.51 ms`, p95 `160.08 ms`, max `2153.40 ms`
  - `chunk_size=64`: itl p50 `237.06 ms`, p95 `251.92 ms`, max `255.47 ms` (8.43x lower max stall)

## phase 7: per-sequence sampling and stop conditions (`ef0f09f`)
- extracted `sample_token` into `src/pico_vllm/engine/sampling.py` with `temperature`, `top_k`, `top_p` (always keeps top token), and optional per-sequence `torch.Generator` seeded from `seed`.
- added `finish_reason` (`"stop"` / `"length"` / `"error"`) and `matched_stop` on `ManagedSequence`.
- added `tests/test_sampling.py` verifying independent per-sequence configs, fixed-seed reproducibility inside a mixed batch, eos, max tokens, and stop strings.
- full suite: 70/70 tests passing.

## phase 8: cuda graphs for batched decode (`bf7e534`)
- added batched triton paged-attention decode kernel (`_paged_attn_decode_batched_kernel`) in `src/pico_vllm/core/triton_paged_attention.py`.
- added `BatchedDecodeGraphRunner` in `src/pico_vllm/engine/cuda_graph_decode.py` capturing fixed batch-size buckets `(1, 4, 8, 16)` with masked kv writes so padded rows never overwrite live blocks.
- wired `enable_cuda_graphs` and `cuda_graph_buckets` into `Scheduler`.
- added `tests/test_cuda_graphs.py`: parity passed token-for-token against hf `generate` at batch sizes 1, 3 (padded), 4, and 8 crossing 16-token block boundaries.
- benchmark in `bench/results/phase8_cuda_graphs.json` (`bfloat16`, 64 output tokens/request):
  - c=1: `116.38 tok/s` (itl p50 `7.17 ms`) vs hf `19.60 tok/s` (`50.51 ms`)
  - c=4: `285.29 tok/s` (`8.59 ms`) vs hf `80.45 tok/s` (`48.48 ms`)
  - c=8: `404.35 tok/s` (`8.94 ms`) vs hf `171.15 tok/s` (`47.47 ms`)
  - c=16: `479.10 tok/s` (`10.00 ms`) vs hf `346.27 tok/s` (`45.75 ms`)
