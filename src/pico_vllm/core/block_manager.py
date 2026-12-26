from __future__ import annotations


class BlockManager:
    """Manages physical KV-cache blocks with per-block reference counting."""

    def __init__(self, num_block: int):
        if num_block < 1:
            raise ValueError(f"num_block must be positive, got {num_block}.")
        self.num_blocks = num_block
        self.free_block_pool: set[int] = set(range(num_block))
        self.allocated_blocks: dict[object, list[int]] = {}  # seq_id -> list of block indices
        self.ref_counts: list[int] = [0] * num_block

    @property
    def num_free_blocks(self) -> int:
        return len(self.free_block_pool)

    def _validate_block_index(self, block_index: int) -> None:
        if not (0 <= block_index < self.num_blocks):
            raise IndexError(f"block_index {block_index} out of range (0..{self.num_blocks - 1}).")

    def allocate_block(self, seq_id) -> int:
        """Allocate a free block for the given sequence ID with refcount 1."""
        if not self.free_block_pool:
            raise RuntimeError("No free blocks available for allocation.")
        block_index = self.free_block_pool.pop()
        assert self.ref_counts[block_index] == 0, (
            f"Free block {block_index} had nonzero refcount {self.ref_counts[block_index]}."
        )
        self.ref_counts[block_index] = 1
        self.allocated_blocks.setdefault(seq_id, []).append(block_index)
        return block_index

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
        """Decrement a block's refcount, returning it to the free pool at 0."""
        self._validate_block_index(block_index)
        if self.ref_counts[block_index] <= 0:
            raise RuntimeError(
                f"Double-free detected for block {block_index} (refcount is already 0)."
            )
        self.ref_counts[block_index] -= 1
        if self.ref_counts[block_index] == 0:
            self.free_block_pool.add(block_index)
        return self.ref_counts[block_index]

    def free_blocks(self, seq_id) -> None:
        """Deallocate all blocks owned by ``seq_id`` and return unreferenced ones to the pool."""
        if seq_id not in self.allocated_blocks:
            raise RuntimeError(f"No blocks allocated for seq_id {seq_id}.")
        blocks = self.allocated_blocks.pop(seq_id)
        for block_index in blocks:
            self.release_block(block_index)
