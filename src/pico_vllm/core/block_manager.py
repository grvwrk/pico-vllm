from __future__ import annotations

import hashlib
from collections import OrderedDict


def hash_block(token_ids: tuple[int, ...] | list[int], prev_hash: str | None = None) -> str:
    """Compute a deterministic chained SHA-256 hash for a full KV block."""
    h = hashlib.sha256()
    if prev_hash is not None:
        h.update(prev_hash.encode("ascii"))
    h.update(b"|")
    h.update(",".join(str(t) for t in token_ids).encode("ascii"))
    return h.hexdigest()


class BlockManager:
    """Manages physical KV-cache blocks with refcounting and optional prefix caching."""

    def __init__(self, num_block: int, *, enable_prefix_caching: bool = False):
        if num_block < 1:
            raise ValueError(f"num_block must be positive, got {num_block}.")
        self.num_blocks = num_block
        self.enable_prefix_caching = enable_prefix_caching
        self.free_block_pool: set[int] = set(range(num_block))
        self.allocated_blocks: dict[object, list[int]] = {}  # seq_id -> list of block indices
        self.ref_counts: list[int] = [0] * num_block

        # Prefix cache state (only populated when enable_prefix_caching=True).
        self.block_hashes: dict[str, int] = {}       # hash -> physical block index
        self.block_to_hash: dict[int, str] = {}      # physical block index -> hash
        self.cached_free_lru: OrderedDict[int, None] = OrderedDict()  # refcount==0 cached blocks, LRU at front
        self.cache_hits: int = 0
        self.cache_misses: int = 0
        self.cache_evictions: int = 0

    @property
    def num_free_blocks(self) -> int:
        return len(self.free_block_pool)

    def _validate_block_index(self, block_index: int) -> None:
        if not (0 <= block_index < self.num_blocks):
            raise IndexError(f"block_index {block_index} out of range (0..{self.num_blocks - 1}).")

    def _pop_free_block(self) -> int:
        """Pop a free block, preferring uncached blocks before LRU-evicting cached ones."""
        if not self.free_block_pool:
            raise RuntimeError("No free blocks available for allocation.")

        if self.enable_prefix_caching:
            # Prefer a block with no cached prefix content.
            if len(self.cached_free_lru) < len(self.free_block_pool):
                for blk in self.free_block_pool:
                    if blk not in self.block_to_hash:
                        self.free_block_pool.remove(blk)
                        return blk
            # All free blocks are cached; evict the least-recently-used one.
            blk, _ = self.cached_free_lru.popitem(last=False)
            self.free_block_pool.remove(blk)
            old_hash = self.block_to_hash.pop(blk, None)
            if old_hash is not None and self.block_hashes.get(old_hash) == blk:
                del self.block_hashes[old_hash]
            self.cache_evictions += 1
            return blk

        return self.free_block_pool.pop()

    def allocate_block(self, seq_id) -> int:
        """Allocate a free block for the given sequence ID with refcount 1."""
        block_index = self._pop_free_block()
        assert self.ref_counts[block_index] == 0, (
            f"Free block {block_index} had nonzero refcount {self.ref_counts[block_index]}."
        )
        self.ref_counts[block_index] = 1
        self.allocated_blocks.setdefault(seq_id, []).append(block_index)
        return block_index

    def lookup_prefix_block(self, block_hash: str) -> int | None:
        """Look up a cached full block by chained hash and retain it on hit."""
        if not self.enable_prefix_caching:
            return None
        blk = self.block_hashes.get(block_hash)
        if blk is None:
            self.cache_misses += 1
            return None
        if self.ref_counts[blk] == 0:
            self.cached_free_lru.pop(blk, None)
            self.free_block_pool.remove(blk)
        self.ref_counts[blk] += 1
        self.cache_hits += 1
        return blk

    def attach_cached_block(self, seq_id, block_index: int) -> None:
        """Record an already-retained cached block as owned by ``seq_id``."""
        self._validate_block_index(block_index)
        if self.ref_counts[block_index] <= 0:
            raise RuntimeError(f"Cannot attach unreferenced block {block_index}.")
        self.allocated_blocks.setdefault(seq_id, []).append(block_index)

    def register_full_block(self, block_index: int, block_hash: str) -> None:
        """Associate a full physical block with its chained content hash."""
        if not self.enable_prefix_caching:
            return
        self._validate_block_index(block_index)
        if block_hash in self.block_hashes:
            return
        old_hash = self.block_to_hash.get(block_index)
        if old_hash is not None and self.block_hashes.get(old_hash) == block_index:
            del self.block_hashes[old_hash]
        self.block_hashes[block_hash] = block_index
        self.block_to_hash[block_index] = block_hash

    def retain_block(self, block_index: int) -> int:
        """Increment the refcount of an already-allocated block."""
        self._validate_block_index(block_index)
        if self.ref_counts[block_index] <= 0:
            raise RuntimeError(
                f"Cannot retain unallocated block {block_index} (refcount={self.ref_counts[block_index]})."
            )
        self.ref_counts[block_index] += 1
        return self.ref_counts[block_index]

    def release_block(self, block_index: int) -> int:
        """Decrement a block's refcount, returning it to the free pool (or LRU cache) at 0."""
        self._validate_block_index(block_index)
        if self.ref_counts[block_index] <= 0:
            raise RuntimeError(
                f"Double-free detected for block {block_index} (refcount is already 0)."
            )
        self.ref_counts[block_index] -= 1
        if self.ref_counts[block_index] == 0:
            self.free_block_pool.add(block_index)
            if self.enable_prefix_caching and block_index in self.block_to_hash:
                self.cached_free_lru[block_index] = None
                self.cached_free_lru.move_to_end(block_index)
        return self.ref_counts[block_index]

    def free_blocks(self, seq_id) -> None:
        """Deallocate all blocks owned by ``seq_id`` and return unreferenced ones to the pool."""
        if seq_id not in self.allocated_blocks:
            raise RuntimeError(f"No blocks allocated for seq_id {seq_id}.")
        blocks = self.allocated_blocks.pop(seq_id)
        for block_index in blocks:
            self.release_block(block_index)
