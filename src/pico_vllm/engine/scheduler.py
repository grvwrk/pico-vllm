"""
scheduler.py

Implements iteration-level continuous batching with optional prefix caching,
recompute-on-resume preemption, chunked prefill, per-sequence sampling, and
stop conditions.
"""

from __future__ import annotations

import torch

from pico_vllm.core.block_manager import BlockManager, hash_block
from pico_vllm.core.kv_cache import KVCache
from pico_vllm.core.sequence import Sequence
from pico_vllm.engine.sampling import sample_token
from pico_vllm.models.base import ModelRunner
from pico_vllm.models.qwen2 import Qwen2Runner


WAITING = "waiting"
RUNNING = "running"
FINISHED = "finished"


class ManagedSequence:
    """Wraps a Sequence with scheduler, sampling, and prefix-cache bookkeeping."""

    def __init__(
        self,
        seq_id,
        prompt_ids,
        max_new_tokens,
        *,
        temperature=0.0,
        top_p=1.0,
        top_k=0,
        stop_sequences=None,
        seed: int | None = None,
    ):
        self.seq_id = seq_id
        self.prompt_ids = prompt_ids
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.top_p = top_p
        self.top_k = top_k
        self.stop_sequences = stop_sequences or []
        self.seed = seed
        self.generator: torch.Generator | None = None
        if seed is not None:
            self.generator = torch.Generator(device=prompt_ids.device)
            self.generator.manual_seed(seed)
        self.generated_ids: list[int] = []
        self.state = WAITING
        self.seq: Sequence | None = None
        self.has_been_prefilled = False
        self.error: str | None = None
        self.finish_reason: str | None = None
        self.matched_stop: str | None = None
        self.prefix_hit_tokens = 0
        self.preemptions = 0


class Scheduler:
    def __init__(
        self,
        model_or_runner,
        tokenizer=None,
        block_manager: BlockManager | None = None,
        kv_cache: KVCache | None = None,
        *,
        max_batched_tokens: int | None = None,
        enable_prefix_caching: bool = False,
        chunk_size: int | None = None,
        enable_cuda_graphs: bool = False,
        cuda_graph_buckets: tuple[int, ...] = (1, 4, 8, 16),
    ):
        if isinstance(model_or_runner, ModelRunner):
            self.runner = model_or_runner
            self.model = self.runner.model
            self.tokenizer = self.runner.tokenizer
        else:
            self.runner = Qwen2Runner("Qwen/Qwen2.5-0.5B-Instruct", model_or_runner, tokenizer)
            self.model = model_or_runner
            self.tokenizer = tokenizer
        if block_manager is None or kv_cache is None:
            raise ValueError("Scheduler requires a block manager and KV cache.")
        if chunk_size is not None and chunk_size < 1:
            raise ValueError(f"chunk_size must be positive, got {chunk_size}.")
        self.bm = block_manager
        self.kv_cache = kv_cache
        self.max_batched_tokens = max_batched_tokens
        self.enable_prefix_caching = enable_prefix_caching
        self.chunk_size = chunk_size
        if enable_prefix_caching:
            self.bm.enable_prefix_caching = True
        self.device = self.runner.device
        self.cuda_graph_runner = None
        if enable_cuda_graphs:
            from pico_vllm.engine.cuda_graph_decode import BatchedDecodeGraphRunner

            self.cuda_graph_runner = BatchedDecodeGraphRunner(
                self.runner, self.kv_cache, buckets=cuda_graph_buckets
            )

        self.waiting_queue: list[ManagedSequence] = []
        self.running: dict[object, ManagedSequence] = {}
        self.finished: dict[object, ManagedSequence] = {}
        self.preemptions: int = 0
        self._block_wait_guard = False

    def add_request(
        self,
        seq_id,
        prompt,
        max_new_tokens,
        *,
        temperature=0.0,
        top_p=1.0,
        top_k=0,
        stop_sequences=None,
        seed: int | None = None,
    ):
        inputs = self.tokenizer(prompt, return_tensors="pt")
        prompt_ids = inputs["input_ids"][0].to(self.device)
        if len(prompt_ids) == 0:
            raise ValueError("Prompt must contain at least one token.")
        if len(prompt_ids) > self.bm.num_blocks * self.kv_cache.block_size:
            raise ValueError(
                f"Prompt is too long for the KV cache ({len(prompt_ids)} tokens; "
                f"capacity is {self.bm.num_blocks * self.kv_cache.block_size})."
            )
        managed = ManagedSequence(
            seq_id,
            prompt_ids,
            max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            stop_sequences=stop_sequences,
            seed=seed,
        )
        self.waiting_queue.append(managed)

    def _context_ids(self, managed: ManagedSequence) -> torch.Tensor:
        """Full token ids to prefill/recompute (prompt + any previously generated tokens)."""
        if not managed.generated_ids:
            return managed.prompt_ids
        gen = torch.tensor(managed.generated_ids, dtype=managed.prompt_ids.dtype, device=self.device)
        return torch.cat([managed.prompt_ids, gen], dim=0)

    def _evict(self, managed: ManagedSequence, finish_reason: str | None = None):
        if managed.seq_id in self.bm.allocated_blocks:
            self.bm.free_blocks(managed.seq_id)
        managed.state = FINISHED
        if finish_reason is not None:
            managed.finish_reason = finish_reason
        self.finished[managed.seq_id] = managed
        self.running.pop(managed.seq_id, None)

    def _preempt(self, victim: ManagedSequence) -> None:
        """Suspend a running sequence by freeing its KV blocks; it will recompute on resume."""
        if victim.seq_id in self.bm.allocated_blocks:
            self.bm.free_blocks(victim.seq_id)
        victim.seq = None
        victim.has_been_prefilled = False
        victim.state = WAITING
        victim.preemptions += 1
        self.preemptions += 1
        self.running.pop(victim.seq_id, None)
        # Re-queue at the back so older surviving sequences finish and release blocks first.
        self.waiting_queue.append(victim)
        self._block_wait_guard = True

    def _ensure_blocks_for_step(self, managed: ManagedSequence, missing_blocks: int) -> bool:
        """Ensure ``missing_blocks`` free blocks exist, preempting LIFO victims if needed."""
        if missing_blocks <= self.bm.num_free_blocks:
            return True

        while missing_blocks > self.bm.num_free_blocks:
            # Pick most-recently-admitted running sequence other than ``managed``.
            candidates = [m for sid, m in self.running.items() if sid != managed.seq_id]
            if not candidates:
                break
            victim = candidates[-1]
            self._preempt(victim)

        return missing_blocks <= self.bm.num_free_blocks

    def _lookup_prefix_hits(self, ctx_ids: torch.Tensor) -> tuple[list[int], list[str]]:
        """Walk full blocks via chained hash and return (hit_blocks, all_full_hashes)."""
        block_size = self.kv_cache.block_size
        ctx_len = int(ctx_ids.shape[0])
        num_full_blocks = ctx_len // block_size
        max_reusable = (ctx_len - 1) // block_size
        tokens = ctx_ids.tolist()

        hashes: list[str] = []
        prev_hash: str | None = None
        for b in range(num_full_blocks):
            chunk = tokens[b * block_size : (b + 1) * block_size]
            h = hash_block(chunk, prev_hash)
            hashes.append(h)
            prev_hash = h

        hit_blocks: list[int] = []
        for b in range(max_reusable):
            blk = self.bm.lookup_prefix_block(hashes[b])
            if blk is None:
                break
            hit_blocks.append(blk)
        return hit_blocks, hashes

    def _try_admit(self):
        block_size = self.kv_cache.block_size
        # If a preemption occurred and sequences are still running, wait until
        # pressure eases (running drains or enough free blocks return) to avoid livelock.
        if self._block_wait_guard and self.running:
            return
        self._block_wait_guard = False

        while self.waiting_queue and self.bm.num_free_blocks > 0:
            managed = self.waiting_queue[0]
            ctx_ids = self._context_ids(managed)
            ctx_len = int(ctx_ids.shape[0])

            # Check whether this sequence's first chunk fits alongside already-running ones.
            if self.running:
                first_tokens = min(ctx_len, self.chunk_size) if self.chunk_size else ctx_len
                needed_blocks = (first_tokens + block_size - 1) // block_size
                if needed_blocks > self.bm.num_free_blocks:
                    # Wait cleanly in queue rather than thrashing already-running work.
                    break

            self.waiting_queue.pop(0)
            if self.enable_prefix_caching and self.bm.enable_prefix_caching:
                hit_blocks, _ = self._lookup_prefix_hits(ctx_ids)
                if hit_blocks:
                    for blk in hit_blocks:
                        self.bm.attach_cached_block(managed.seq_id, blk)
                    seq = Sequence(seq_id=managed.seq_id, initial_block_index=hit_blocks[0])
                    seq.block_indices = list(hit_blocks)
                    seq.seq_len = len(hit_blocks) * block_size
                    managed.seq = seq
                    managed.prefix_hit_tokens = seq.seq_len
                    managed.state = RUNNING
                    self.running[managed.seq_id] = managed
                    continue

            initial_block = self.bm.allocate_block(managed.seq_id)
            managed.seq = Sequence(seq_id=managed.seq_id, initial_block_index=initial_block)
            managed.state = RUNNING
            self.running[managed.seq_id] = managed

    def _register_prompt_prefix_blocks(self, managed: ManagedSequence) -> None:
        if not (self.enable_prefix_caching and self.bm.enable_prefix_caching):
            return
        block_size = self.kv_cache.block_size
        prompt_len = int(managed.prompt_ids.shape[0])
        num_full_blocks = prompt_len // block_size
        if num_full_blocks == 0:
            return
        tokens = managed.prompt_ids.tolist()
        prev_hash: str | None = None
        for b in range(num_full_blocks):
            chunk = tokens[b * block_size : (b + 1) * block_size]
            h = hash_block(chunk, prev_hash)
            self.bm.register_full_block(managed.seq.block_indices[b], h)
            prev_hash = h

    def _finalize_token(self, managed: ManagedSequence, logits: torch.Tensor) -> None:
        next_token = sample_token(
            logits,
            temperature=managed.temperature,
            top_k=managed.top_k,
            top_p=managed.top_p,
            generator=managed.generator,
        )
        managed.generated_ids.append(next_token)

        hit_eos = next_token == self.tokenizer.eos_token_id
        hit_max_len = len(managed.generated_ids) >= managed.max_new_tokens
        hit_stop = False
        if managed.stop_sequences:
            text = self.tokenizer.decode(managed.generated_ids, skip_special_tokens=True)
            for stop in managed.stop_sequences:
                if stop and stop in text:
                    hit_stop = True
                    managed.matched_stop = stop
                    break
        if hit_eos or hit_stop:
            self._evict(managed, finish_reason="stop")
        elif hit_max_len:
            self._evict(managed, finish_reason="length")

    def _step_decode_batch_cuda_graph(self, decode_batch: list[ManagedSequence]) -> None:
        """Execute a group of decode sequences via a single bucketed CUDA graph replay."""
        block_size = self.kv_cache.block_size
        ready: list[ManagedSequence] = []
        for managed in decode_batch:
            if managed.seq_id not in self.running:
                continue
            required_blocks = (managed.seq.seq_len + 1 + block_size - 1) // block_size
            missing = required_blocks - len(managed.seq.block_indices)
            if missing > 0 and not self._ensure_blocks_for_step(managed, missing):
                managed.error = "KV cache is exhausted before this request can grow."
                self._evict(managed, finish_reason="error")
                continue
            if managed.seq_id not in self.running:
                continue
            if managed.seq.seq_len > 0 and managed.seq.seq_len % block_size == 0:
                new_blk = self.bm.allocate_block(managed.seq_id)
                managed.seq.block_indices.append(new_blk)
            ready.append(managed)

        # Drop any sequence that was preempted by a sibling during block allocation.
        ready = [m for m in ready if m.seq_id in self.running]
        if not ready:
            return

        token_ids = [m.generated_ids[-1] for m in ready]
        positions = [m.seq.seq_len for m in ready]
        block_tables = [list(m.seq.block_indices) for m in ready]
        slot_blocks = [m.seq.block_indices[p // block_size] for m, p in zip(ready, positions)]
        slot_offsets = [p % block_size for p in positions]

        logits_batch = self.cuda_graph_runner.decode_batch(
            token_ids, positions, block_tables, slot_blocks, slot_offsets
        )
        for idx, managed in enumerate(ready):
            managed.seq.seq_len += 1
            self._finalize_token(managed, logits_batch[idx])

    def _step_sequence(self, managed: ManagedSequence):
        if managed.seq_id not in self.running:
            return

        is_prefill_phase = not managed.has_been_prefilled
        is_last_chunk = True
        if is_prefill_phase:
            ctx_ids = self._context_ids(managed)
            remaining = int(ctx_ids.shape[0]) - managed.seq.seq_len
            if self.chunk_size is not None and remaining > self.chunk_size:
                step_tokens = self.chunk_size
                is_last_chunk = False
            else:
                step_tokens = remaining
                is_last_chunk = True
            step_input = ctx_ids[managed.seq.seq_len : managed.seq.seq_len + step_tokens]
        else:
            step_tokens = 1
            step_input = None

        required_blocks = (
            managed.seq.seq_len + step_tokens + self.kv_cache.block_size - 1
        ) // self.kv_cache.block_size
        missing_blocks = required_blocks - len(managed.seq.block_indices)
        if missing_blocks > 0 and not self._ensure_blocks_for_step(managed, missing_blocks):
            managed.error = "KV cache is exhausted before this request can grow."
            self._evict(managed, finish_reason="error")
            return

        with torch.no_grad():
            if is_prefill_phase:
                use_prefill_mask = managed.seq.seq_len == 0 or step_tokens > 1
                logits = self.runner.forward_one_sequence(
                    self.kv_cache,
                    self.bm,
                    managed.seq,
                    input_ids=step_input,
                    is_prefill=use_prefill_mask,
                )
                if not is_last_chunk:
                    return
                managed.has_been_prefilled = True
                self._register_prompt_prefix_blocks(managed)
            else:
                last_token = managed.generated_ids[-1]
                next_input = torch.tensor([last_token], device=self.device)
                logits = self.runner.forward_one_sequence(
                    self.kv_cache,
                    self.bm,
                    managed.seq,
                    input_ids=next_input,
                    is_prefill=False,
                )

        self._finalize_token(managed, logits)

    def cancel_request(self, seq_id):
        self.waiting_queue = [m for m in self.waiting_queue if m.seq_id != seq_id]
        managed = self.running.get(seq_id)
        if managed is not None:
            self.bm.free_blocks(seq_id)
            del self.running[seq_id]

    def step(self) -> bool:
        self._try_admit()

        if not self.running:
            return bool(self.waiting_queue)

        if self.cuda_graph_runner is not None:
            prefills = [m for m in self.running.values() if not m.has_been_prefilled]
            decodes = [m for m in self.running.values() if m.has_been_prefilled]
            for managed in prefills:
                if managed.seq_id in self.running:
                    self._step_sequence(managed)
            if decodes:
                max_b = self.cuda_graph_runner.buckets[-1]
                for start in range(0, len(decodes), max_b):
                    self._step_decode_batch_cuda_graph(decodes[start : start + max_b])
            return bool(self.running or self.waiting_queue)

        tokens_processed = 0
        for seq_id in list(self.running.keys()):
            managed = self.running.get(seq_id)
            if managed is None:
                continue
            if not managed.has_been_prefilled:
                remaining = int(self._context_ids(managed).shape[0]) - managed.seq.seq_len
                token_cost = min(remaining, self.chunk_size) if self.chunk_size else remaining
            else:
                token_cost = 1
            if tokens_processed and self.max_batched_tokens is not None and (
                tokens_processed + token_cost > self.max_batched_tokens
            ):
                break
            self._step_sequence(managed)
            tokens_processed += token_cost

        return bool(self.running or self.waiting_queue)

    def run(self, max_steps=1000):
        for _ in range(max_steps):
            if not self.step():
                break

        return self.finished
