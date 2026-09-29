# pico-vLLM architecture

This guide describes the checked-in implementation in `src/pico_vllm/`.
The server runs one model, scheduler, block manager, and KV cache for its
entire lifespan. Concurrent HTTP requests join the same scheduler queue.

## Request path

```text
HTTP client
  -> server/api.py                    validate input; JSON or SSE responses
    -> server/scheduler_service.py    enqueue request; await future or stream
      -> engine/scheduler.py          admit, check cache capacity, step requests
        -> models/qwen2.py            Qwen2 prefill/decode forward pass
          -> core/paged_attention.py  gather KV blocks and run attention
            -> core/kv_cache.py       per-layer physical K/V tensors
          -> core/sequence.py         logical sequence length and block order
        -> core/block_manager.py      allocate/release physical blocks
```

`server/api.py` creates the runtime components in its FastAPI lifespan using
`config/runtime.py` and `models/registry.py`. `server/scheduler_service.py`
owns an async task that advances the synchronous scheduler and resolves each
request's future. It yields to HTTP handlers between scheduler iterations.
The model forward pass itself is synchronous and serialized against the
shared model and cache.

## Core modules

- `core/block_manager.py` maps request IDs to ordered block lists and tracks
  the free physical blocks. `allocate_block` raises if called with an empty
  pool; the scheduler checks capacity before invoking the model.
- `core/sequence.py` tracks the sequence length and appends each token's K/V
  vectors into the correct block and slot.
- `core/kv_cache.py` owns the physical key and value tensors. Their dimensions
  are layer, block, KV head, token slot, and head dimension.
- `core/paged_attention.py` gathers a sequence's cached blocks into contiguous
  K/V tensors, accounts for grouped-query attention, and calls PyTorch
  scaled-dot-product attention. It is not a fused paged-attention kernel.
- `models/qwen2.py` implements the supported Qwen2 forward pass with the
  pretrained model's weights. `models/base.py` defines the runner and model
  architecture interfaces; `models/registry.py` selects supported models.
- `engine/scheduler.py` keeps waiting, running, and finished requests. It
  pre-fills prompts and decodes one token per step, sampling greedily when
  temperature is zero or using temperature, top-p, and top-k otherwise.
  EOS, max token count, and custom decoded stop strings finish generation.
- `engine/model_wrapper.py` is a compatibility wrapper for earlier callers;
  production serving uses `models/qwen2.py` through the runner interface.
- `server/scheduler_service.py` bridges HTTP coroutines to the scheduler. A
  disconnected streaming response cancels its request during generator
  cleanup. Since model execution is synchronous, an in-progress forward pass
  cannot be interrupted.

## Capacity and errors

The configured pool holds `kv_cache_blocks * kv_cache_block_size` tokens.
Empty prompts and prompts longer than this total are rejected before queueing
and become HTTP 422 responses. Before every prefill/decode pass, the scheduler
checks whether that step can obtain all needed blocks. If the pool cannot
grow a running request, the scheduler marks that request exhausted, frees its
blocks, and continues other work; the API returns HTTP 503. Requests are not
preempted and resumed. Requests waiting for their initial block stay in the
FCFS queue. `GET /health` reports the waiting depth and active request count.

## Repository layout

```text
src/pico_vllm/config/     runtime settings and packaged defaults
src/pico_vllm/core/       block manager, sequences, KV cache, attention
src/pico_vllm/engine/     scheduler and compatibility/naive engines
src/pico_vllm/models/     runner interfaces and Qwen2 implementation
src/pico_vllm/server/     FastAPI app and async scheduler service
scripts/                  benchmark entry points
tests/                    component and integration checks
docs/                     architecture and project notes
progress/                 implementation log
```

## Current limits

The engine supports one model architecture and one process-local model/cache.
Attention gathers blocks before SDPA rather than using a custom fused kernel.
The scheduler rejects a request that cannot grow under block pressure; it has
no preemption or resume policy. Streaming disconnect cancellation takes effect
after the current synchronous model step returns.
