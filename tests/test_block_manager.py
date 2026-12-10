import math

import pytest
import torch

from pico_vllm.core.block_manager import BlockManager
from pico_vllm.core.kv_cache import KVCache
from pico_vllm.core.paged_attention import gather_kv
from pico_vllm.core.sequence import Sequence
from pico_vllm.models.base import ModelArchitecture


def test_no_collision_between_sequences():
    bm = BlockManager(num_block=10)

    blocks_a = [bm.allocate_block("A") for _ in range(3)]
    blocks_b = [bm.allocate_block("B") for _ in range(3)]

    assert set(blocks_a).isdisjoint(set(blocks_b)), "Sequences A and B share a block index!"
    assert bm.allocated_blocks["A"] == blocks_a
    assert bm.allocated_blocks["B"] == blocks_b


def test_pool_exhaustion_raises():
    bm = BlockManager(num_block=3)

    bm.allocate_block("A")
    bm.allocate_block("A")
    bm.allocate_block("A")

    with pytest.raises(RuntimeError):
        bm.allocate_block("A")


def test_freed_blocks_are_reusable():
    bm = BlockManager(num_block=3)

    blocks = [bm.allocate_block("A") for _ in range(3)]
    bm.free_blocks("A")

    assert len(bm.free_block_pool) == 3
    assert "A" not in bm.allocated_blocks

    # should succeed without raising, since blocks were returned
    reused = bm.allocate_block("B")
    assert reused in blocks  # must be one of the originally allocated indices


def test_free_unknown_sequence_raises():
    bm = BlockManager(num_block=4)
    with pytest.raises(RuntimeError):
        bm.free_blocks("missing")


def test_interleaved_allocation_fragmentation_and_reallocation():
    bm = BlockManager(num_block=8)

    # Interleave allocations across 4 sequences so their physical blocks are scattered
    a0 = bm.allocate_block("A")
    b0 = bm.allocate_block("B")
    a1 = bm.allocate_block("A")
    c0 = bm.allocate_block("C")
    b1 = bm.allocate_block("B")
    d0 = bm.allocate_block("D")
    assert len(bm.free_block_pool) == 2

    # Free B and D to create fragmented free slots across the pool
    bm.free_blocks("B")
    bm.free_blocks("D")
    assert len(bm.free_block_pool) == 5

    # Reallocate a multi-block sequence E consuming all remaining 5 blocks
    blocks_e = [bm.allocate_block("E") for _ in range(5)]
    assert len(bm.free_block_pool) == 0
    assert len(set(blocks_e)) == 5
    assert set(blocks_e).isdisjoint({a0, a1, c0})
    assert {b0, b1, d0}.issubset(set(blocks_e))

    # Pool is exhausted again
    with pytest.raises(RuntimeError):
        bm.allocate_block("F")

    # Free A and verify exact capacity is restored for F
    bm.free_blocks("A")
    assert len(bm.free_block_pool) == 2
    blocks_f = [bm.allocate_block("F") for _ in range(2)]
    assert set(blocks_f) == {a0, a1}


@pytest.mark.parametrize("block_size", [4, 16])
@pytest.mark.parametrize("k", [1, 2, 3])
def test_sequences_of_varying_and_boundary_lengths(block_size, k):
    arch = ModelArchitecture(num_layers=2, num_heads=4, hidden_size=32, num_kv_heads=2)
    kv_cache = KVCache(architecture=arch, num_blocks=16, block_size=block_size, dtype=torch.float32)

    for target_len in (k * block_size, k * block_size + 1):
        bm = BlockManager(num_block=16)
        seq = Sequence(seq_id="seq", initial_block_index=bm.allocate_block("seq"))

        expected_keys = []
        expected_vals = []
        for pos in range(target_len):
            k_vec = torch.full((arch.num_kv_heads, arch.head_dim), float(pos + 1))
            v_vec = torch.full((arch.num_kv_heads, arch.head_dim), float(-(pos + 1)))
            expected_keys.append(k_vec)
            expected_vals.append(v_vec)

            new_block = None
            if seq.seq_len > 0 and seq.seq_len % block_size == 0:
                # Verify boundary guard rejects append without a new block
                with pytest.raises(ValueError):
                    seq.append_token(k_vec, v_vec, kv_cache, layer=0)
                new_block = bm.allocate_block("seq")

            seq.append_token(k_vec, v_vec, kv_cache, layer=0, new_block_index=new_block)
            # Write layer 1 into the same block slot as Qwen2Runner does
            slot_block = seq.block_indices[pos // block_size]
            kv_cache.write(1, slot_block, pos % block_size, k_vec * 2, v_vec * 2)

        expected_blocks = math.ceil(target_len / block_size)
        assert seq.seq_len == target_len
        assert len(seq.block_indices) == expected_blocks
        assert len(bm.allocated_blocks["seq"]) == expected_blocks
        assert len(bm.free_block_pool) == 16 - expected_blocks

        gathered_k0, gathered_v0 = gather_kv(kv_cache, layer=0, seq=seq)
        gathered_k1, gathered_v1 = gather_kv(kv_cache, layer=1, seq=seq)
        assert gathered_k0.shape == (arch.num_kv_heads, target_len, arch.head_dim)
        assert gathered_v0.shape == (arch.num_kv_heads, target_len, arch.head_dim)

        ref_k = torch.stack(expected_keys, dim=1)
        ref_v = torch.stack(expected_vals, dim=1)
        assert torch.equal(gathered_k0, ref_k)
        assert torch.equal(gathered_v0, ref_v)
        assert torch.equal(gathered_k1, ref_k * 2)
        assert torch.equal(gathered_v1, ref_v * 2)
