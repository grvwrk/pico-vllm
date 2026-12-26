"""Phase 5: Prefix caching unit and end-to-end parity tests."""

from __future__ import annotations

import pytest
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from pico_vllm.core.block_manager import BlockManager, hash_block
from pico_vllm.core.kv_cache import KVCache
from pico_vllm.engine.scheduler import Scheduler
from pico_vllm.models.qwen2 import Qwen2Runner

MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"

SYSTEM_PREFIX = (
    "You are a concise, technically accurate software engineering assistant. "
    "Always answer using direct factual statements without filler or preamble. "
    "When explaining computer systems concepts, focus on memory layout, "
    "latency, throughput, and concrete invariants. "
)


def test_block_manager_prefix_hash_chain_and_refcounts():
    bm = BlockManager(num_block=8, enable_prefix_caching=True)
    b0 = bm.allocate_block("s1")
    b1 = bm.allocate_block("s1")
    h0 = hash_block([1, 2, 3, 4], None)
    h1 = hash_block([5, 6, 7, 8], h0)
    h1_diff_prev = hash_block([5, 6, 7, 8], hash_block([9, 9, 9, 9], None))

    assert h1 != h1_diff_prev, "Chained hash must depend on previous block hash"

    bm.register_full_block(b0, h0)
    bm.register_full_block(b1, h1)

    # Second sequence shares b0 and b1 while s1 is still active.
    assert bm.lookup_prefix_block(h0) == b0
    bm.attach_cached_block("s2", b0)
    assert bm.ref_counts[b0] == 2
    assert bm.lookup_prefix_block(h1_diff_prev) is None

    # Free s1: b0 stays live (rc=1); b1 drops to 0 and enters LRU cache.
    bm.free_blocks("s1")
    assert bm.ref_counts[b0] == 1
    assert bm.ref_counts[b1] == 0
    assert b1 in bm.cached_free_lru
    assert b1 in bm.free_block_pool

    # Re-hit b1 resurrects it from LRU cache.
    assert bm.lookup_prefix_block(h1) == b1
    bm.attach_cached_block("s3", b1)
    assert bm.ref_counts[b1] == 1
    assert b1 not in bm.cached_free_lru

    bm.free_blocks("s2")
    bm.free_blocks("s3")
    assert bm.num_free_blocks == 8
    assert all(rc == 0 for rc in bm.ref_counts)


def test_block_manager_lru_eviction_order():
    bm = BlockManager(num_block=2, enable_prefix_caching=True)
    b0 = bm.allocate_block("s0")
    h0 = hash_block([1, 2], None)
    bm.register_full_block(b0, h0)
    bm.free_blocks("s0")  # b0 is LRU

    b1 = bm.allocate_block("s1")
    assert b1 != b0, "Allocator should prefer uncached free block b1 before evicting b0"
    h1 = hash_block([3, 4], None)
    bm.register_full_block(b1, h1)
    bm.free_blocks("s1")  # LRU order: [b0, b1]

    # Touch b0 so b1 becomes LRU.
    assert bm.lookup_prefix_block(h0) == b0
    bm.attach_cached_block("s2", b0)
    bm.free_blocks("s2")  # LRU order: [b1, b0]

    # Allocating a new block must evict b1 (LRU), keeping b0 cached.
    b2 = bm.allocate_block("s3")
    assert b2 == b1
    assert bm.cache_evictions == 1
    assert h1 not in bm.block_hashes
    assert bm.block_hashes[h0] == b0

    bm.free_blocks("s3")
    assert bm.num_free_blocks == 2
    assert all(rc == 0 for rc in bm.ref_counts)


def test_prefix_caching_reuses_blocks_and_matches_parity():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float32
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=dtype).to(device).eval()
    runner = Qwen2Runner(MODEL_ID, model, tokenizer)

    q1 = SYSTEM_PREFIX + "What is the capital of France?"
    q2 = SYSTEM_PREFIX + "What is the boiling point of water?"
    prefix_tokens = len(tokenizer(SYSTEM_PREFIX, return_tensors="pt")["input_ids"][0])
    block_size = 16
    assert prefix_tokens >= 2 * block_size, f"Expected >= {2 * block_size} prefix tokens, got {prefix_tokens}"

    # Reference run without prefix caching.
    bm_ref = BlockManager(num_block=64, enable_prefix_caching=False)
    kv_ref = KVCache(architecture=runner.architecture, num_blocks=64, block_size=block_size, device=device, dtype=dtype)
    sched_ref = Scheduler(runner, block_manager=bm_ref, kv_cache=kv_ref, enable_prefix_caching=False)
    sched_ref.add_request("q1", q1, max_new_tokens=16, temperature=0.0)
    sched_ref.add_request("q2", q2, max_new_tokens=16, temperature=0.0)
    res_ref = sched_ref.run()

    # Run with prefix caching: q1 runs first to populate cache, then q2 reuses it.
    bm_pc = BlockManager(num_block=64, enable_prefix_caching=True)
    kv_pc = KVCache(architecture=runner.architecture, num_blocks=64, block_size=block_size, device=device, dtype=dtype)
    sched_pc = Scheduler(runner, block_manager=bm_pc, kv_cache=kv_pc, enable_prefix_caching=True)
    sched_pc.add_request("q1", q1, max_new_tokens=16, temperature=0.0)
    res_pc1 = sched_pc.run()
    assert res_pc1["q1"].prefix_hit_tokens == 0

    sched_pc.add_request("q2", q2, max_new_tokens=16, temperature=0.0)
    res_pc2 = sched_pc.run()
    assert res_pc2["q2"].prefix_hit_tokens >= (prefix_tokens // block_size) * block_size
    assert bm_pc.cache_hits >= prefix_tokens // block_size

    # Parity check: outputs match non-cached run token-for-token.
    assert res_pc2["q1"].generated_ids == res_ref["q1"].generated_ids
    assert res_pc2["q2"].generated_ids == res_ref["q2"].generated_ids

    # Exact-block-boundary prompt: every full block hits, last token still runs.
    toks = tokenizer(q1, return_tensors="pt")["input_ids"][0]
    aligned_prompt = tokenizer.decode(toks[: 2 * block_size])
    aligned_ref = Scheduler(runner, block_manager=bm_ref, kv_cache=kv_ref, enable_prefix_caching=False)
    aligned_ref.add_request("a_ref", aligned_prompt, max_new_tokens=8, temperature=0.0)
    out_ref = aligned_ref.run()["a_ref"].generated_ids

    sched_pc.add_request("a_pc", aligned_prompt, max_new_tokens=8, temperature=0.0)
    out_pc = sched_pc.run()["a_pc"]
    assert out_pc.prefix_hit_tokens == block_size  # leaves last token(s) to compute logits
    assert out_pc.generated_ids == out_ref

    # Refcounts and pool integrity after all requests finish.
    assert bm_pc.num_free_blocks == 64
    assert not bm_pc.allocated_blocks
    assert all(rc == 0 for rc in bm_pc.ref_counts)
