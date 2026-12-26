# pico-vllm Codebase Audit (Phase 0)

Audit performed on commit `5ec4aa6` prior to any code modifications.

## 1. Environment Snapshot

- **OS**: Windows (PowerShell 5.1)
- **GPU hardware**: NVIDIA GeForce RTX 4050 Laptop GPU (6141 MiB VRAM, driver CUDA 13.3); CUDA Toolkits `v12.8` and `v13.1` (`nvcc`) installed on host.
- **Current `.venv` runtime**: Python 3.11.0, `torch 2.13.0+cpu` (`cuda: False`), `transformers 5.16.1`, `fastapi>=0.141.1`, `uvicorn>=0.52.4`, `httpx` installed.
- **Missing from `.venv`**: CUDA-enabled PyTorch build, `triton`, `vllm`.

## 2. Repository Map

```text
pico-vllm/
├── pyproject.toml                  # Dependencies and `pico-vllm` console script
├── src/pico_vllm/
│   ├── config/
│   │   ├── config.yaml             # Hardcoded Qwen2.5-0.5B-Instruct dimensions
│   │   ├── config.py               # Loads config.yaml into module-level `config`
│   │   └── runtime.py              # RuntimeSettings (env + CLI flags for server)
│   ├── core/
│   │   ├── block_manager.py        # BlockManager: free_block_pool set + seq_id -> block list
│   │   ├── kv_cache.py             # KVCache: 5D K/V tensors (layer, block, kv_head, slot, head_dim)
│   │   ├── sequence.py             # Sequence: seq_len + block_indices + append_token()
│   │   └── paged_attention.py      # gather_kv() + GQA repeat_interleave + torch SDPA
│   ├── models/
│   │   ├── base.py                 # ModelArchitecture dataclass & ModelRunner ABC
│   │   ├── registry.py             # ModelRegistry (only Qwen/Qwen2.5-0.5B-Instruct)
│   │   └── qwen2.py                # Qwen2Runner: explicit 24-layer RoPE/GQA/MLP forward
│   ├── engine/
│   │   ├── scheduler.py            # ManagedSequence + Scheduler (continuous batching loop)
│   │   ├── model_wrapper.py        # Compatibility shim wrapping Qwen2Runner
│   │   └── naive_batching.py       # Static batching baseline (run_naive_batch)
│   ├── server/
│   │   ├── scheduler_service.py    # Asyncio loop bridging HTTP handlers to Scheduler
│   │   └── api.py                  # FastAPI app (/health, /generate, /generate/stream, /v1/*)
│   └── ui.py                       # Streamlit chat client
├── scripts/                        # Benchmarks and diagnostics (naive vs continuous, ablations, drift)
├── tests/                          # 8 pytest modules (15 tests total)
└── docs/HOW_IT_WORKS.md            # Existing architecture overview
```

## 3. End-to-End Data Flow

1. **Request ingestion (`server/api.py` -> `server/scheduler_service.py`)**:
   - FastAPI lifespan constructs `Qwen2Runner`, `BlockManager`, `KVCache`, `Scheduler`, and starts `SchedulerService._run()` as an `asyncio.Task`.
   - `/generate`, `/generate/stream`, and `/v1/chat/completions` enqueue prompts into `SchedulerService` (producing a `Future[ManagedSequence]` and optional `asyncio.Queue` of token IDs).
2. **Scheduling (`engine/scheduler.py`)**:
   - `Scheduler.add_request()` tokenizes immediately using `self.tokenizer` and places a `ManagedSequence` (`WAITING`) into `waiting_queue` if `1 <= len(prompt_ids) <= num_blocks * block_size`.
   - `Scheduler.step()` calls `_try_admit()`, then iterates over `list(self.running.items())` sequentially, calling `_step_sequence()` up to `max_batched_tokens`.
   - `_try_admit()` pops waiting sequences FCFS as long as `self.bm.free_block_pool` is non-empty and allocates **one** initial block per admitted sequence.
3. **Model forward pass (`models/qwen2.py`)**:
   - `Qwen2Runner.forward_one_sequence()` processes **one sequence at a time** (no cross-sequence batching).
   - For each of the 24 layers: LayerNorm -> `q_proj`/`k_proj`/`v_proj` -> `_apply_rope` -> per-token loop writing K/V into `KVCache` (allocating new blocks via `block_manager` inside `layer_idx == 0`) -> `paged_attention()` -> `o_proj` + residual -> post-norm + SwiGLU MLP + residual.
   - Final RMSNorm + `lm_head` returns `[vocab_size]` logits for the last token.
4. **Paged attention (`core/paged_attention.py`)**:
   - `gather_kv()` reads each block in `seq.block_indices` for a given layer, concatenates along the token dimension (`torch.cat`), and slices `[:, :seq.seq_len, :]`.
   - `paged_attention()` expands KV heads via `repeat_interleave(num_heads // num_kv_heads, dim=0)` and calls `F.scaled_dot_product_attention(..., is_causal=is_prefill)`.
5. **Sampling & eviction (`engine/scheduler.py`)**:
   - Casts last-token logits to `float32`. Greedy (`argmax`) if `temperature <= 0`, otherwise temperature scaling, optional `top_k`, optional `top_p`, and `torch.multinomial`.
   - Checks EOS, `max_new_tokens`, and custom `stop_sequences` (by re-decoding all `generated_ids` on every step). Evicts finished sequences immediately via `_evict()` and frees blocks.

## 4. Baseline Test Status (Observed at Audit Time)

Running `uv run python -m pytest -v --tb=short` (15 collected items) revealed broken baseline tests:

| Test file | Status | Root cause |
| --- | --- | --- |
| `tests/test_block_manager.py` (3) | PASSED | — |
| `tests/test_generation.py` (1) | PASSED | Explicitly loads model in `float32`, matching `KVCache()` default |
| `tests/test_naive_batch_correctness.py` (1) | PASSED | Explicitly loads model in `float32`, matching `KVCache()` default |
| `tests/test_runtime_settings.py` (3) | PASSED | — |
| `tests/test_sequence.py` (2 pass, 1 fail) | FAILED (`test_written_data_is_retrievable`) | `make_fake_kv()` uses `bfloat16`; `KVCache()` defaults to `float32` -> `RuntimeError: Float did not match BFloat16` |
| `tests/test_kv_cache_equivalence.py` (1) | FAILED | `AutoModelForCausalLM.from_pretrained` loads Qwen2.5 in `bfloat16`; `KVCache()` defaults to `float32` -> `RuntimeError: Float did not match BFloat16` |
| `tests/test_paged_attention.py` (1) | FAILED | Same `bfloat16` vs `float32` mismatch -> `SDPA` rejects `query` (`bfloat16`) vs `key/value` (`float32`) |
| `tests/test_scheduler_service.py` (2) | HUNG (timed out >120s) | `FakeScheduler` emits `SimpleNamespace(seq_id=..., generated_ids=...)` without `.error`; `SchedulerService._resolve_finished()` accesses `managed.error`, crashing the background `_task` with `AttributeError` and leaving futures unresolved |

## 5. Missing Features, Bugs, and Fragilities

### A. Block Exhaustion & Scheduler Fragilities (`engine/scheduler.py`, `core/block_manager.py`)
1. **Eager admission starves/fails queued requests**: `_try_admit()` admits every waiting request as long as at least **1** free block exists (`while self.waiting_queue and self.bm.free_block_pool`). If multiple multi-block prompts arrive under low free blocks, each gets 1 block, exhausting the pool; then `_step_sequence()` detects `missing_blocks > len(free_block_pool)` and fails all of them with `"KV cache is exhausted before this request can grow."` (HTTP 503) instead of waiting or admitting only what can prefill.
2. **No preemption**: Running sequences cannot be suspended/requeued when blocks run out; they are aborted with an error (`managed.error`) and discarded.
3. **No chunked prefill**: A long prompt runs in a single prefill call regardless of `max_batched_tokens` (when `tokens_processed == 0`), blocking all decode requests for the full prefill latency. Furthermore, `paged_attention(..., is_causal=is_prefill)` relies on `q_len == seq.seq_len`, which breaks if prefill is chunked (`q_len < seq.seq_len`).
4. **No prefix caching**: Identical prompt prefixes recompute prefill and duplicate physical blocks.
5. **Token-budget starvation**: `step()` iterates `self.running` in insertion order and breaks once `tokens_processed + token_cost > self.max_batched_tokens`. Late-position sequences in `self.running` can be starved across steps while still holding KV blocks.
6. **Silent `max_steps` termination**: `Scheduler.run(max_steps=1000)` exits silently if `max_steps` is reached before `waiting_queue` and `running` drain.
7. **Unclear `BlockManager` constructor / determinism**: Parameter is named `num_block` (singular) while attribute is `self.num_blocks`; `free_block_pool` is a Python `set`, so `pop()` order is arbitrary; no `num_free_blocks` property or partial-free/refcount support.

### B. Execution & Performance Bottlenecks (`models/qwen2.py`, `core/paged_attention.py`, `core/sequence.py`)
1. **No batched forward pass**: `ModelRunner` only defines `forward_one_sequence()`. `Scheduler.step()` loops over active sequences one at a time, getting zero batching parallelism across linear projections (`q/k/v/o_proj`, MLP, `lm_head`).
2. **Gather-before-attention copy**: `gather_kv()` allocates and concatenates all blocks (`torch.cat`) and `repeat_interleave` materializes expanded GQA heads on every layer and every decode step.
3. **Per-token Python write loop in `Qwen2Runner`**: `for token_index in range(seq_len):` writes K/V one token at a time per layer (24 * `seq_len` individual `kv_cache.write` calls during prefill).
4. **Coupled `Sequence.append_token` / `block_manager.allocate_block`**: `Sequence.append_token` mutates `seq_len` and requires `layer=0` to run first while `layer_idx > 0` bypasses `Sequence` and calls `kv_cache.write` directly using `sequence.seq_len - seq_len + token_index`. Block allocation happens inside `Qwen2Runner.forward_one_sequence` rather than before execution.
5. **Redundant RoPE computation**: `_apply_rope()` allocates `torch.zeros(1, seq_len, hidden_size)` and recomputes `cos, sin` inside every single layer (24x per step) instead of once per step.
6. **Full-sequence `lm_head` on prefill**: `self.model.lm_head(hidden_states)[0, -1, :]` computes `[1, seq_len, vocab_size]` logits across all prompt tokens and discards all but the last token.
7. **No Triton kernels or CUDA graphs**: All ops run in eager PyTorch.

### C. Hardcoded Shapes, Defaults, and Compatibility Issues
1. **`KVCache()` implicit defaults**: When called without arguments, `KVCache()` reads `config/config.yaml` (hardcoded to `Qwen/Qwen2.5-0.5B-Instruct`: 24 layers, 14 heads, 896 hidden, 2 KV heads, 16 block size, 2000 blocks) and leaves `dtype=None` (`float32`), causing dtype errors against native `bfloat16` Qwen weights.
2. **`engine/model_wrapper.py` & `engine/naive_batching.py`**: `model_wrapper.py` hardcodes `"Qwen/Qwen2.5-0.5B-Instruct"` and allocates a new `Qwen2Runner` on every call; `naive_batching.py` hardcodes `KVCache()` (CPU `float32`, Qwen dims) and `torch.tensor([last_token])` without `.to(device)`.
3. **`ModelRegistry`**: Hardcodes only `"Qwen/Qwen2.5-0.5B-Instruct"`.
4. **Tests use `assert False` instead of `pytest.raises`** in `test_block_manager.py` and `test_sequence.py`.

### D. Sampling & Serving Gaps (`engine/scheduler.py`, `server/api.py`, `server/scheduler_service.py`)
1. **Sampling**:
   - No `repetition_penalty`, no per-request `seed`/generator, and executed one sequence at a time (unbatched).
   - `top_p` computes `torch.softmax(sorted_logits, dim=-1)` twice.
   - Stop-string check decodes the entire `generated_ids` list on every step (`O(T^2)` decode cost per request) and does not strip stop strings or distinguish `finish_reason` (`"stop"` vs `"length"`).
2. **Serving**:
   - `SchedulerService._resolve_finished()` crashes on objects without `.error`.
   - `SchedulerService._run()` runs `scheduler.step()` synchronously on the FastAPI event loop thread, blocking health checks, new HTTP requests, and disconnect detection during forward passes.
   - `api.py` lacks `/v1/completions`; `/v1/chat/completions` omits `usage` (breaking `scripts/compare_openai_servers.py` token accounting), hardcodes `"finish_reason": "stop"`, caps `max_tokens <= 512`, and decodes streaming tokens one ID at a time (`tokenizer.decode([token_id])`, which can corrupt multi-byte UTF-8 BPE tokens).
