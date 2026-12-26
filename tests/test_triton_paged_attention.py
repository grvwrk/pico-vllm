"""Phase 4: Kernel-level tests for the fused Triton paged-attention decode kernel.

Compares Triton decode output directly against the PyTorch reference path across
random non-contiguous block tables, varied sequence lengths, and fp16/bf16 dtypes.

Explicit tolerances (fp32 online-softmax accumulation in Triton vs PyTorch SDPA):
- float16:  atol=2e-3, rtol=2e-3
- bfloat16: atol=2e-2, rtol=2e-2
"""

from __future__ import annotations

import math
import random

import pytest
import torch

from pico_vllm.core.kv_cache import KVCache
from pico_vllm.core.paged_attention import paged_attention
from pico_vllm.core.sequence import Sequence
from pico_vllm.core.triton_paged_attention import is_triton_available
from pico_vllm.models.base import ModelArchitecture

TOLERANCES = {
    torch.float16: (2e-3, 2e-3),
    torch.bfloat16: (2e-2, 2e-2),
}


@pytest.mark.skipif(not is_triton_available(), reason="Triton/CUDA unavailable")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("seq_len", [1, 7, 16, 17, 32, 63, 129])
@pytest.mark.parametrize("block_size", [8, 16])
def test_triton_decode_matches_pytorch_reference(dtype, seq_len, block_size):
    torch.manual_seed(42 + seq_len)
    rng = random.Random(123 + seq_len)

    arch = ModelArchitecture(num_layers=2, num_heads=14, hidden_size=14 * 64, num_kv_heads=2)
    num_needed = math.ceil(seq_len / block_size)
    num_blocks = max(64, num_needed * 3)

    kv_cache = KVCache(
        architecture=arch,
        num_blocks=num_blocks,
        block_size=block_size,
        device="cuda",
        dtype=dtype,
    )
    # Fill the entire cache with random values so any out-of-bounds/wrong-block
    # read produces an immediate large error.
    kv_cache.key_cache.normal_(0, 0.5)
    kv_cache.value_cache.normal_(0, 0.5)

    # Random non-contiguous physical block table.
    block_indices = rng.sample(range(num_blocks), num_needed)
    seq = Sequence(seq_id="triton_test", initial_block_index=block_indices[0])
    seq.block_indices = block_indices
    seq.seq_len = seq_len

    query = torch.randn(arch.num_heads, 1, arch.head_dim, device="cuda", dtype=dtype)

    ref = paged_attention(query, kv_cache, layer=1, seq=seq, is_prefill=False, use_triton=False)
    out = paged_attention(query, kv_cache, layer=1, seq=seq, is_prefill=False, use_triton=True)

    assert out.shape == ref.shape
    assert out.dtype == ref.dtype
    atol, rtol = TOLERANCES[dtype]
    max_diff = (out.float() - ref.float()).abs().max().item()
    assert torch.allclose(out, ref, atol=atol, rtol=rtol), (
        f"dtype={dtype} seq_len={seq_len} block_size={block_size}: "
        f"max_diff={max_diff:.6e} exceeded atol={atol}, rtol={rtol}"
    )


@pytest.mark.skipif(not is_triton_available(), reason="Triton/CUDA unavailable")
def test_triton_decode_non_power_of_two_head_dim():
    torch.manual_seed(7)
    arch = ModelArchitecture(num_layers=1, num_heads=6, hidden_size=6 * 48, num_kv_heads=2)
    kv_cache = KVCache(
        architecture=arch,
        num_blocks=16,
        block_size=12,
        device="cuda",
        dtype=torch.float16,
    )
    kv_cache.key_cache.normal_(0, 0.5)
    kv_cache.value_cache.normal_(0, 0.5)

    seq = Sequence(seq_id="np2", initial_block_index=11)
    seq.block_indices = [11, 2, 14]
    seq.seq_len = 29

    query = torch.randn(arch.num_heads, 1, arch.head_dim, device="cuda", dtype=torch.float16)
    ref = paged_attention(query, kv_cache, layer=0, seq=seq, is_prefill=False, use_triton=False)
    out = paged_attention(query, kv_cache, layer=0, seq=seq, is_prefill=False, use_triton=True)

    atol, rtol = TOLERANCES[torch.float16]
    assert torch.allclose(out, ref, atol=atol, rtol=rtol)
