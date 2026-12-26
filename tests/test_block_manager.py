import math
import random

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

    # Pool state must remain consistent after failed allocation.
    assert bm.num_free_blocks == 0
    assert len(bm.allocated_blocks["A"]) == 3
    assert all(rc >= 0 for rc in bm.ref_counts)


def test_freed_blocks_are_reusable():
    bm = BlockManager(num_block=3)

    blocks = [bm.allocate_block("A") for _ in range(3)]
    bm.free_blocks("A")

    assert len(bm.free_block_pool) == 3
    assert "A" not in bm.allocated_blocks
    assert all(rc == 0 for rc in bm.ref_counts)

    reused = bm.allocate_block("B")
    assert reused in blocks


def test_free_unknown_sequence_raises():
    bm = BlockManager(num_block=4)
    with pytest.raises(RuntimeError):
        bm.free_blocks("missing")


def test_double_free_raises_for_sequence_and_block():
    bm = BlockManager(num_block=4)
    blk = bm.allocate_block("A")
    bm.free_blocks("A")

    # Double-freeing a sequence must raise and leave refcounts at 0.
    with pytest.raises(RuntimeError):
        bm.free_blocks("A")
    assert all(rc == 0 for rc in bm.ref_counts)
    assert bm.num_free_blocks == 4

    # Double-freeing an individual block must raise and never go negative.
    with pytest.raises(RuntimeError):
        bm.release_block(blk)
    assert bm.ref_counts[blk] == 0
    assert bm.num_free_blocks == 4


def test_refcounts_never_go_negative_and_shared_block_lifecycle():
    bm = BlockManager(num_block=4)
    blk = bm.allocate_block("A")
    assert bm.ref_counts[blk] == 1

    # Retain block to simulate sharing with B.
    assert bm.retain_block(blk) == 2
    bm.allocated_blocks["B"] = [blk]

    # Freeing A drops refcount to 1 — block must stay allocated.
    bm.free_blocks("A")
    assert bm.ref_counts[blk] == 1
    assert blk not in bm.free_block_pool

    # Freeing B drops refcount to 0 — block returns to free pool.
    bm.free_blocks("B")
    assert bm.ref_counts[blk] == 0
    assert blk in bm.free_block_pool

    # Further release or retain on freed block must fail cleanly.
    with pytest.raises(RuntimeError):
        bm.release_block(blk)
    with pytest.raises(RuntimeError):
        bm.retain_block(blk)
    assert bm.ref_counts[blk] == 0


def test_invalid_pool_size_and_block_index():
    with pytest.raises(ValueError):
        BlockManager(num_block=0)

    bm = BlockManager(num_block=4)
    with pytest.raises(IndexError):
        bm.retain_block(99)
    with pytest.raises(IndexError):
        bm.release_block(-1)


def test_interleaved_allocation_fragmentation_and_reallocation():
    bm = BlockManager(num_block=8)

    a0 = bm.allocate_block("A")
    b0 = bm.allocate_block("B")
    a1 = bm.allocate_block("A")
    c0 = bm.allocate_block("C")
    b1 = bm.allocate_block("B")
    d0 = bm.allocate_block("D")
    assert len(bm.free_block_pool) == 2

    bm.free_blocks("B")
    bm.free_blocks("D")
    assert len(bm.free_block_pool) == 5

    blocks_e = [bm.allocate_block("E") for _ in range(5)]
    assert len(bm.free_block_pool) == 0
    assert len(set(blocks_e)) == 5
    assert set(blocks_e).isdisjoint({a0, a1, c0})
    assert {b0, b1, d0}.issubset(set(blocks_e))

    with pytest.raises(RuntimeError):
        bm.allocate_block("F")

    bm.free_blocks("A")
    assert len(bm.free_block_pool) == 2
    blocks_f = [bm.allocate_block("F") for _ in range(2)]
    assert set(blocks_f) == {a0, a1}


def test_randomized_stress_all_blocks_free_at_end():
    rng = random.Random(2026)
    num_blocks = 32
    bm = BlockManager(num_block=num_blocks)
    active: dict[str, int] = {}  # seq_id -> target blocks
    exhaustion_events = 0
    completed = 0

    for step in range(2000):
        # Randomly spawn new sequences up to moderate concurrency.
        if len(active) < 12 and rng.random() < 0.6:
            sid = f"seq_{step}"
            active[sid] = rng.randint(1, 8)

        if not active:
            continue

        sid = rng.choice(list(active))
        owned = bm.allocated_blocks.get(sid, [])
        if len(owned) < active[sid] and rng.random() < 0.7:
            try:
                bm.allocate_block(sid)
            except RuntimeError:
                exhaustion_events += 1
                # Gracefully free the sequence on exhaustion.
                if sid in bm.allocated_blocks:
                    bm.free_blocks(sid)
                del active[sid]
        else:
            # Complete in random order.
            if sid in bm.allocated_blocks:
                bm.free_blocks(sid)
            del active[sid]
            completed += 1

        # Invariants at every single step.
        assert all(rc >= 0 for rc in bm.ref_counts)
        in_use = sum(1 for rc in bm.ref_counts if rc > 0)
        assert in_use + len(bm.free_block_pool) == num_blocks
        assert set(bm.free_block_pool).isdisjoint(
            {b for blks in bm.allocated_blocks.values() for b in blks}
        )

    # Drain remaining active sequences.
    for sid in list(active):
        if sid in bm.allocated_blocks:
            bm.free_blocks(sid)
        del active[sid]

    assert completed > 100
    assert exhaustion_events > 0, "Expected stress test to hit pool exhaustion at least once"
    assert len(bm.free_block_pool) == num_blocks
    assert not bm.allocated_blocks
    assert all(rc == 0 for rc in bm.ref_counts)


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
                with pytest.raises(ValueError):
                    seq.append_token(k_vec, v_vec, kv_cache, layer=0)
                new_block = bm.allocate_block("seq")

            seq.append_token(k_vec, v_vec, kv_cache, layer=0, new_block_index=new_block)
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
