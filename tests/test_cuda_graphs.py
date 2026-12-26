"""Phase 8 tests: bucketed CUDA-graph batched decode parity vs HF generate."""

from __future__ import annotations

import pytest
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from pico_vllm.core.block_manager import BlockManager
from pico_vllm.core.kv_cache import KVCache
from pico_vllm.core.triton_paged_attention import is_triton_available
from pico_vllm.engine.scheduler import Scheduler
from pico_vllm.models.qwen2 import Qwen2Runner

MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"

PROMPTS = [
    "The capital of France is",
    "Water boils at standard atmospheric pressure at",
    "2 + 2 =",
    (
        "The quick brown fox jumps over the lazy dog while the sun sets slowly "
        "behind the distant mountains, painting the sky in brilliant shades of "
        "orange, crimson, and violet."
    ),
    "Python is a programming language known for",
    "The speed of light in vacuum is approximately",
    "A hash table stores key-value pairs so that",
    "In thermodynamics, entropy measures",
]


@pytest.mark.skipif(not is_triton_available(), reason="CUDA/Triton unavailable")
@pytest.mark.parametrize("batch_size", [1, 3, 4, 8])
def test_cuda_graph_decode_matches_hf_fp32(batch_size):
    device = "cuda"
    dtype = torch.float32
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=dtype).to(device).eval()
    runner = Qwen2Runner(MODEL_ID, model, tok)
    prompts = PROMPTS[:batch_size]
    max_new = 20  # crosses 16-token block boundary on decode

    bm = BlockManager(num_block=256)
    kv = KVCache(architecture=runner.architecture, num_blocks=256, block_size=16, device=device, dtype=dtype)
    sched = Scheduler(
        runner,
        block_manager=bm,
        kv_cache=kv,
        enable_cuda_graphs=True,
        cuda_graph_buckets=(1, 4, 8),
    )
    for i, p in enumerate(prompts):
        sched.add_request(f"s_{i}", p, max_new_tokens=max_new, temperature=0.0)
    finished = sched.run(max_steps=64)

    for i, p in enumerate(prompts):
        inp = tok(p, return_tensors="pt").to(device)
        with torch.no_grad():
            out = model.generate(
                **inp,
                max_new_tokens=max_new,
                do_sample=False,
                temperature=None,
                top_p=None,
                top_k=None,
                repetition_penalty=1.0,
                eos_token_id=tok.eos_token_id,
                pad_token_id=tok.eos_token_id,
            )
        hf_ids = out[0, inp["input_ids"].shape[1] :].tolist()
        assert finished[f"s_{i}"].generated_ids == hf_ids, f"Mismatch for batch={batch_size} s_{i}"

    assert bm.num_free_blocks == 256
    assert all(rc == 0 for rc in bm.ref_counts)
