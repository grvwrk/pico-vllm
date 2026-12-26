"""Phase 6 tests: preemption (recompute-on-resume) and chunked prefill."""

from __future__ import annotations

import pytest
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from pico_vllm.core.block_manager import BlockManager
from pico_vllm.core.kv_cache import KVCache
from pico_vllm.engine.scheduler import Scheduler
from pico_vllm.models.qwen2 import Qwen2Runner

MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"


@pytest.fixture(scope="module")
def runner_and_tok():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float32
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=dtype).to(device).eval()
    return Qwen2Runner(MODEL_ID, model, tok), tok, device, dtype


def test_preemption_tiny_block_pool_completes_with_exact_parity(runner_and_tok):
    runner, tok, device, dtype = runner_and_tok
    block_size = 8

    # Craft two prompts that together need more blocks than the tiny pool holds,
    # forcing preemption and recompute-on-resume mid-generation.
    p1 = "The capital of France is"
    p2 = "Water boils at standard atmospheric pressure at"
    p1_len = len(tok(p1, return_tensors="pt")["input_ids"][0])
    p2_len = len(tok(p2, return_tensors="pt")["input_ids"][0])
    max_new = 24  # grows both sequences by 3 blocks each

    # Reference run with plenty of blocks.
    bm_ref = BlockManager(num_block=64)
    kv_ref = KVCache(architecture=runner.architecture, num_blocks=64, block_size=block_size, device=device, dtype=dtype)
    sched_ref = Scheduler(runner, block_manager=bm_ref, kv_cache=kv_ref)
    sched_ref.add_request("s1", p1, max_new_tokens=max_new, temperature=0.0)
    sched_ref.add_request("s2", p2, max_new_tokens=max_new, temperature=0.0)
    ref = sched_ref.run()

    # Tiny pool: holds 4 blocks (32 tokens) total — enough for either sequence alone,
    # since (max(p1_len, p2_len) + max_new) <= 32, but NOT both at full length.
    tiny_blocks = 4
    assert p1_len + max_new <= tiny_blocks * block_size
    assert p2_len + max_new <= tiny_blocks * block_size
    assert (p1_len + max_new) + (p2_len + max_new) > tiny_blocks * block_size

    bm = BlockManager(num_block=tiny_blocks)
    kv = KVCache(architecture=runner.architecture, num_blocks=tiny_blocks, block_size=block_size, device=device, dtype=dtype)
    sched = Scheduler(runner, block_manager=bm, kv_cache=kv)
    sched.add_request("s1", p1, max_new_tokens=max_new, temperature=0.0)
    sched.add_request("s2", p2, max_new_tokens=max_new, temperature=0.0)
    res = sched.run(max_steps=200)

    assert len(res) == 2
    assert sched.preemptions >= 1, "Expected at least one preemption under tiny block pool"
    for sid in ("s1", "s2"):
        assert res[sid].error is None, f"{sid} failed: {res[sid].error}"
        assert res[sid].generated_ids == ref[sid].generated_ids
    assert bm.num_free_blocks == tiny_blocks
    assert all(rc == 0 for rc in bm.ref_counts)


def test_chunked_prefill_matches_full_prefill_parity(runner_and_tok):
    runner, tok, device, dtype = runner_and_tok
    long_prompt = (
        "The quick brown fox jumps over the lazy dog while the sun sets slowly "
        "behind the distant mountains, painting the sky in brilliant shades of "
        "orange, crimson, and violet as evening settles over the quiet valley "
        "and birds return to their nests in the tall pine trees."
    )
    short_prompt = "Python is a programming language known for"

    # Reference without chunking.
    bm_ref = BlockManager(num_block=64)
    kv_ref = KVCache(architecture=runner.architecture, num_blocks=64, block_size=16, device=device, dtype=dtype)
    sched_ref = Scheduler(runner, block_manager=bm_ref, kv_cache=kv_ref, chunk_size=None)
    sched_ref.add_request("short", short_prompt, max_new_tokens=16, temperature=0.0)
    sched_ref.add_request("long", long_prompt, max_new_tokens=16, temperature=0.0)
    ref = sched_ref.run()

    # Chunked prefill (chunk_size=16) mixed with decode steps.
    bm_c = BlockManager(num_block=64)
    kv_c = KVCache(architecture=runner.architecture, num_blocks=64, block_size=16, device=device, dtype=dtype)
    sched_c = Scheduler(runner, block_manager=bm_c, kv_cache=kv_c, chunk_size=16)
    sched_c.add_request("short", short_prompt, max_new_tokens=16, temperature=0.0)
    sched_c.add_request("long", long_prompt, max_new_tokens=16, temperature=0.0)
    res = sched_c.run(max_steps=100)

    assert res["short"].generated_ids == ref["short"].generated_ids
    assert res["long"].generated_ids == ref["long"].generated_ids
    assert bm_c.num_free_blocks == 64
    assert all(rc == 0 for rc in bm_c.ref_counts)
