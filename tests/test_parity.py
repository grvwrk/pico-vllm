"""Phase 1: Numerical parity tests comparing pico-vllm against HuggingFace generate.

Runs greedy decoding with the same model (Qwen/Qwen2.5-0.5B-Instruct), same
device, and same dtype, asserting token-for-token equality and logging the
maximum absolute logit difference on the first generated token.
"""

from __future__ import annotations

import logging

import pytest
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from pico_vllm.core.block_manager import BlockManager
from pico_vllm.core.kv_cache import KVCache
from pico_vllm.engine.scheduler import Scheduler
from pico_vllm.models.qwen2 import Qwen2Runner

logger = logging.getLogger(__name__)

MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
MAX_NEW_TOKENS = 16
BLOCK_SIZE = 16

# Varied lengths: short (<16), exact/near block boundary (16..20),
# and multi-block (>32 tokens, crossing multiple 16-token block boundaries).
SHORT_PROMPT = "The capital of France is"
MEDIUM_PROMPT = (
    "In computer science, a hash table is a data structure that implements "
    "an associative array,"
)
LONG_PROMPT = (
    "The quick brown fox jumps over the lazy dog while the sun sets slowly "
    "behind the distant mountains, painting the sky in brilliant shades of "
    "orange, crimson, and violet as evening settles over the quiet valley "
    "and birds return to their nests in the tall pine trees."
)

PROMPTS_8 = [
    SHORT_PROMPT,
    "Water boils at standard atmospheric pressure at",
    MEDIUM_PROMPT,
    LONG_PROMPT,
    "Write a single sentence describing why paged attention saves GPU memory:",
    "2 + 2 =",
    (
        "The history of modern computing began in the twentieth century with "
        "mechanical calculators, vacuum tubes, transistors, and eventually "
        "integrated circuits that packed billions of switches onto silicon."
    ),
    "Python is a programming language known for",
]


def _get_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


@pytest.fixture(scope="module")
def model_and_tokenizer(request):
    device = _get_device()
    dtype = torch.float32
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=dtype)
    model.to(device)
    model.eval()
    return model, tokenizer, device, dtype


def _hf_greedy_generate(model, tokenizer, prompt: str, max_new_tokens: int, device: str):
    """Run HF greedy generate and return (generated_token_ids, first_token_logits)."""
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    prompt_len = inputs["input_ids"].shape[1]

    with torch.no_grad():
        first_logits = model(**inputs, use_cache=False).logits[0, -1, :].float()
        out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            temperature=None,
            top_p=None,
            top_k=None,
            repetition_penalty=1.0,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.eos_token_id,
        )

    gen_ids = out[0, prompt_len:].tolist()
    return gen_ids, first_logits


def _pico_run_batch(
    model,
    tokenizer,
    prompts: list[str],
    max_new_tokens: int,
    *,
    num_blocks: int = 256,
    block_size: int = BLOCK_SIZE,
    dtype: torch.dtype,
    device: str,
):
    """Run prompts concurrently through Scheduler and capture first-token logits."""
    runner = Qwen2Runner(MODEL_ID, model, tokenizer)
    bm = BlockManager(num_block=num_blocks)
    kv_cache = KVCache(
        architecture=runner.architecture,
        num_blocks=num_blocks,
        block_size=block_size,
        device=device,
        dtype=dtype,
    )

    first_logits: dict[str, torch.Tensor] = {}
    orig_forward = runner.forward_one_sequence

    def spy_forward(kv, bmgr, seq, input_ids, *, is_prefill: bool, intermediates=None):
        logits = orig_forward(kv, bmgr, seq, input_ids, is_prefill=is_prefill, intermediates=intermediates)
        if is_prefill and seq.seq_id not in first_logits:
            first_logits[seq.seq_id] = logits.detach().float().clone()
        return logits

    runner.forward_one_sequence = spy_forward

    sched = Scheduler(runner, block_manager=bm, kv_cache=kv_cache)
    for i, prompt in enumerate(prompts):
        sched.add_request(f"seq_{i}", prompt, max_new_tokens=max_new_tokens, temperature=0.0)

    finished = sched.run(max_steps=max_new_tokens + len(prompts) + 16)
    assert len(finished) == len(prompts), (
        f"Expected {len(prompts)} finished sequences, got {len(finished)}"
    )
    assert len(bm.free_block_pool) == num_blocks, (
        f"Block leak: {len(bm.free_block_pool)}/{num_blocks} free after completion"
    )

    results = {}
    for i in range(len(prompts)):
        sid = f"seq_{i}"
        managed = finished[sid]
        assert managed.error is None, f"Sequence {sid} errored: {managed.error}"
        results[sid] = (managed.generated_ids, first_logits[sid])
    return results


@pytest.mark.parametrize("batch_size", [1, 4, 8])
def test_greedy_parity_vs_hf(model_and_tokenizer, batch_size, capsys):
    model, tokenizer, device, dtype = model_and_tokenizer
    prompts = PROMPTS_8[:batch_size]

    # Confirm our prompt set actually crosses 16-token block boundaries.
    prompt_lens = [len(tokenizer(p, return_tensors="pt")["input_ids"][0]) for p in prompts]
    if batch_size >= 4:
        assert any(n > BLOCK_SIZE for n in prompt_lens), (
            f"Expected at least one prompt > {BLOCK_SIZE} tokens, got {prompt_lens}"
        )

    pico_results = _pico_run_batch(
        model, tokenizer, prompts, MAX_NEW_TOKENS,
        num_blocks=256, block_size=BLOCK_SIZE, dtype=dtype, device=device,
    )

    max_diffs = []
    mismatches = []
    for i, prompt in enumerate(prompts):
        sid = f"seq_{i}"
        hf_ids, hf_logits = _hf_greedy_generate(model, tokenizer, prompt, MAX_NEW_TOKENS, device)
        pico_ids, pico_logits = pico_results[sid]

        max_diff = (pico_logits - hf_logits).abs().max().item()
        max_diffs.append(max_diff)
        logger.info(
            "batch=%d seq=%s prompt_len=%d first_token_max_logit_diff=%.6e",
            batch_size, sid, prompt_lens[i], max_diff,
        )
        print(
            f"[parity fp32 batch={batch_size} {sid} len={prompt_lens[i]}] "
            f"first_token_max_logit_diff={max_diff:.6e}"
        )

        if pico_ids != hf_ids:
            mismatches.append((sid, prompt_lens[i], max_diff, hf_ids, pico_ids))

    assert not mismatches, f"Token mismatch vs HF generate: {mismatches}"


def test_long_prompt_crosses_multiple_block_boundaries(model_and_tokenizer):
    model, tokenizer, device, dtype = model_and_tokenizer
    prompt_len = len(tokenizer(LONG_PROMPT, return_tensors="pt")["input_ids"][0])
    assert prompt_len > 2 * BLOCK_SIZE, f"LONG_PROMPT only {prompt_len} tokens"

    # Choose max_new_tokens so decode also crosses a block boundary.
    max_new_tokens = BLOCK_SIZE + 4
    hf_ids, hf_logits = _hf_greedy_generate(model, tokenizer, LONG_PROMPT, max_new_tokens, device)
    pico_results = _pico_run_batch(
        model, tokenizer, [LONG_PROMPT], max_new_tokens,
        num_blocks=64, block_size=BLOCK_SIZE, dtype=dtype, device=device,
    )
    pico_ids, pico_logits = pico_results["seq_0"]
    max_diff = (pico_logits - hf_logits).abs().max().item()
    print(
        f"[parity fp32 multi-block len={prompt_len} gen={max_new_tokens}] "
        f"first_token_max_logit_diff={max_diff:.6e}"
    )
    assert pico_ids == hf_ids, (
        f"Token mismatch across block boundaries: hf={hf_ids} pico={pico_ids}"
    )


def test_greedy_parity_bfloat16(model_and_tokenizer):
    """Also verify parity in bfloat16 (Qwen2.5 native dtype) on current device."""
    _, tokenizer, device, _ = model_and_tokenizer
    if device == "cpu":
        pytest.skip("bfloat16 parity check runs on CUDA")

    dtype = torch.bfloat16
    bf16_model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=dtype).to(device)
    bf16_model.eval()
    try:
        prompts = [SHORT_PROMPT, MEDIUM_PROMPT, LONG_PROMPT, PROMPTS_8[4]]
        pico_results = _pico_run_batch(
            bf16_model, tokenizer, prompts, MAX_NEW_TOKENS,
            num_blocks=128, block_size=BLOCK_SIZE, dtype=dtype, device=device,
        )
        mismatches = []
        for i, prompt in enumerate(prompts):
            sid = f"seq_{i}"
            hf_ids, hf_logits = _hf_greedy_generate(bf16_model, tokenizer, prompt, MAX_NEW_TOKENS, device)
            pico_ids, pico_logits = pico_results[sid]
            max_diff = (pico_logits - hf_logits).abs().max().item()
            print(
                f"[parity bf16 {sid}] first_token_max_logit_diff={max_diff:.6e}"
            )
            if pico_ids != hf_ids:
                mismatches.append((sid, max_diff, hf_ids, pico_ids))
        assert not mismatches, f"bfloat16 token mismatch vs HF generate: {mismatches}"
    finally:
        del bf16_model
        torch.cuda.empty_cache()
