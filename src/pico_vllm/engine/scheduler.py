"""
scheduler.py

Implements iteration-level continuous batching, optional prefix caching,
per-sequence sampling, and stop conditions.
"""

from __future__ import annotations

import torch

from pico_vllm.core.block_manager import BlockManager, hash_block
from pico_vllm.core.kv_cache import KVCache
from pico_vllm.core.sequence import Sequence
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
    ):
        self.seq_id = seq_id
        self.prompt_ids = prompt_ids
        self.max_new_tokens = max_new_tokens
        self.temperature, self.top_p, self.top_k = temperature, top_p, top_k
        self.stop_sequences = stop_sequences or []
        self.generated_ids = []
        self.state = WAITING
        self.seq = None
        self.has_been_prefilled = False
        self.error = None
        self.prefix_hit_tokens = 0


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
        self.bm = block_manager
        self.kv_cache = kv_cache
        self.max_batched_tokens = max_batched_tokens
        self.enable_prefix_caching = enable_prefix_caching
        if enable_prefix_caching:
            self.bm.enable_prefix_caching = True
        self.device = self.runner.device

        self.waiting_queue: list[ManagedSequence] = []
        self.running: dict[object, ManagedSequence] = {}
        self.finished: dict[object, ManagedSequence] = {}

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
        )
        self.waiting_queue.append(managed)

    def _evict(self, managed: ManagedSequence):
        self.bm.free_blocks(managed.seq_id)
        managed.state = FINISHED
        self.finished[managed.seq_id] = managed
        del self.running[managed.seq_id]

    def _lookup_prefix_hits(self, prompt_ids: torch.Tensor) -> tuple[list[int], list[str]]:
        """Walk full prompt blocks via chained hash and return (hit_blocks, all_full_hashes)."""
        block_size = self.kv_cache.block_size
        prompt_len = int(prompt_ids.shape[0])
        num_full_blocks = prompt_len // block_size
        # Leave at least 1 token uncached so prefill always runs to produce logits.
        max_reusable = (prompt_len - 1) // block_size
        tokens = prompt_ids.tolist()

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
        while self.waiting_queue and self.bm.free_block_pool:
            managed = self.waiting_queue.pop(0)
            if self.enable_prefix_caching and self.bm.enable_prefix_caching:
                hit_blocks, _ = self._lookup_prefix_hits(managed.prompt_ids)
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

    def _step_sequence(self, managed: ManagedSequence):
        if not managed.has_been_prefilled:
            uncached_prompt = managed.prompt_ids[managed.seq.seq_len :]
            step_tokens = int(uncached_prompt.shape[0])
        else:
            uncached_prompt = None
            step_tokens = 1

        required_blocks = (managed.seq.seq_len + step_tokens + self.kv_cache.block_size - 1) // self.kv_cache.block_size
        missing_blocks = required_blocks - len(managed.seq.block_indices)
        if missing_blocks > len(self.bm.free_block_pool):
            managed.error = "KV cache is exhausted before this request can grow."
            self._evict(managed)
            return

        with torch.no_grad():
            if not managed.has_been_prefilled:
                is_full_prefill = managed.seq.seq_len == 0 or step_tokens > 1
                logits = self.runner.forward_one_sequence(
                    self.kv_cache,
                    self.bm,
                    managed.seq,
                    input_ids=uncached_prompt,
                    is_prefill=is_full_prefill,
                )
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

        logits = logits.float()
        if managed.temperature <= 0:
            next_token = torch.argmax(logits).item()
        else:
            logits = logits / managed.temperature
            if managed.top_k:
                threshold = torch.topk(logits, min(managed.top_k, logits.numel())).values[-1]
                logits[logits < threshold] = -torch.inf
            if managed.top_p < 1:
                sorted_logits, indices = torch.sort(logits, descending=True)
                sorted_probs = torch.softmax(sorted_logits, dim=-1)
                cumulative = sorted_probs.cumsum(dim=-1)
                sorted_logits[cumulative - sorted_probs >= managed.top_p] = -torch.inf
                logits = torch.full_like(logits, -torch.inf).scatter(0, indices, sorted_logits)
            next_token = torch.multinomial(torch.softmax(logits, dim=-1), 1).item()
        managed.generated_ids.append(next_token)

        hit_eos = next_token == self.tokenizer.eos_token_id
        hit_max_len = len(managed.generated_ids) >= managed.max_new_tokens
        hit_stop = False
        if managed.stop_sequences:
            text = self.tokenizer.decode(managed.generated_ids, skip_special_tokens=True)
            hit_stop = any(stop and stop in text for stop in managed.stop_sequences)
        if hit_eos or hit_max_len or hit_stop:
            self._evict(managed)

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

        tokens_processed = 0
        for _, managed in list(self.running.items()):
            token_cost = (
                int(managed.prompt_ids.shape[0]) - managed.seq.seq_len
                if not managed.has_been_prefilled
                else 1
            )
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
