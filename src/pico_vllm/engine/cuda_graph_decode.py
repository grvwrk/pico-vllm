"""Phase 8: Bucketed CUDA-graph runner for batched Qwen2 decode steps."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from pico_vllm.core.kv_cache import KVCache
from pico_vllm.core.triton_paged_attention import (
    is_triton_available,
    triton_paged_attention_decode_batched,
)
from pico_vllm.models.qwen2 import Qwen2Runner


@dataclass
class _GraphBucket:
    batch_size: int
    graph: torch.cuda.CUDAGraph
    input_ids: torch.Tensor
    positions: torch.Tensor
    block_tables: torch.Tensor
    seq_lens: torch.Tensor
    slot_blocks: torch.Tensor
    slot_offsets: torch.Tensor
    active_mask: torch.Tensor
    out_logits: torch.Tensor


class BatchedDecodeGraphRunner:
    """Captures and replays batched Qwen2 decode steps for fixed batch-size buckets."""

    def __init__(
        self,
        runner: Qwen2Runner,
        kv_cache: KVCache,
        *,
        buckets: tuple[int, ...] = (1, 4, 8, 16),
        max_blocks_per_seq: int = 64,
    ):
        if not is_triton_available():
            raise RuntimeError("CUDA graphs for decode require CUDA and Triton.")
        self.runner = runner
        self.model = runner.model
        self.arch = runner.architecture
        self.kv_cache = kv_cache
        self.device = runner.device
        self.dtype = kv_cache.key_cache.dtype
        self.buckets = tuple(sorted(buckets))
        self.max_blocks_per_seq = max_blocks_per_seq
        self._graphs: dict[int, _GraphBucket] = {}

    def _rotate_half(self, x: torch.Tensor) -> torch.Tensor:
        first, second = x.chunk(2, dim=-1)
        return torch.cat((-second, first), dim=-1)

    def _forward_decode(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        block_tables: torch.Tensor,
        seq_lens: torch.Tensor,
        slot_blocks: torch.Tensor,
        slot_offsets: torch.Tensor,
        active_mask: torch.Tensor,
    ) -> torch.Tensor:
        bsz = input_ids.shape[0]
        arch = self.arch
        hidden = self.model.model.embed_tokens(input_ids).unsqueeze(1)  # (B, 1, H)
        cos, sin = self.model.model.rotary_emb(hidden, positions.unsqueeze(1))
        # cos, sin: (B, 1, head_dim) -> (B, 1, head_dim) broadcasts across heads
        cos = cos.unsqueeze(1)  # (B, 1, 1, head_dim)
        sin = sin.unsqueeze(1)
        mask_kv = active_mask.view(bsz, 1, 1)

        for layer_idx, layer in enumerate(self.model.model.layers):
            residual = hidden
            normed = layer.input_layernorm(hidden)
            q = layer.self_attn.q_proj(normed).view(bsz, 1, arch.num_heads, arch.head_dim).transpose(1, 2)
            k = layer.self_attn.k_proj(normed).view(bsz, 1, arch.num_kv_heads, arch.head_dim).transpose(1, 2)
            v = layer.self_attn.v_proj(normed).view(bsz, 1, arch.num_kv_heads, arch.head_dim).transpose(1, 2)

            q = (q * cos) + (self._rotate_half(q) * sin)
            k = (k * cos) + (self._rotate_half(k) * sin)

            k_new = k[:, :, 0, :]  # (B, num_kv_heads, head_dim)
            v_new = v[:, :, 0, :]
            k_layer = self.kv_cache.key_cache[layer_idx]
            v_layer = self.kv_cache.value_cache[layer_idx]

            # Masked write so padded bucket slots never corrupt live KV entries.
            old_k = k_layer[slot_blocks, :, slot_offsets, :]
            old_v = v_layer[slot_blocks, :, slot_offsets, :]
            k_layer[slot_blocks, :, slot_offsets, :] = torch.where(mask_kv, k_new, old_k)
            v_layer[slot_blocks, :, slot_offsets, :] = torch.where(mask_kv, v_new, old_v)

            attn = triton_paged_attention_decode_batched(
                q[:, :, 0, :],
                k_layer,
                v_layer,
                block_tables,
                seq_lens,
            )
            attn = attn.view(bsz, 1, arch.num_heads * arch.head_dim)
            hidden = residual + layer.self_attn.o_proj(attn)
            residual = hidden
            hidden = residual + layer.mlp(layer.post_attention_layernorm(hidden))

        hidden = self.model.model.norm(hidden)
        return self.model.lm_head(hidden)[:, 0, :]

    def _capture_bucket(self, bucket_size: int) -> _GraphBucket:
        device = self.device
        input_ids = torch.zeros(bucket_size, dtype=torch.long, device=device)
        positions = torch.zeros(bucket_size, dtype=torch.long, device=device)
        block_tables = torch.zeros(
            bucket_size, self.max_blocks_per_seq, dtype=torch.int32, device=device
        )
        seq_lens = torch.ones(bucket_size, dtype=torch.int32, device=device)
        slot_blocks = torch.zeros(bucket_size, dtype=torch.int64, device=device)
        slot_offsets = torch.zeros(bucket_size, dtype=torch.int64, device=device)
        # During warmup/capture keep all writes masked off so cache data is untouched.
        active_mask = torch.zeros(bucket_size, dtype=torch.bool, device=device)

        warmup_stream = torch.cuda.Stream()
        warmup_stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(warmup_stream), torch.no_grad():
            for _ in range(3):
                _ = self._forward_decode(
                    input_ids, positions, block_tables, seq_lens, slot_blocks, slot_offsets, active_mask
                )
        torch.cuda.current_stream().wait_stream(warmup_stream)

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph), torch.no_grad():
            out_logits = self._forward_decode(
                input_ids, positions, block_tables, seq_lens, slot_blocks, slot_offsets, active_mask
            )

        bucket = _GraphBucket(
            batch_size=bucket_size,
            graph=graph,
            input_ids=input_ids,
            positions=positions,
            block_tables=block_tables,
            seq_lens=seq_lens,
            slot_blocks=slot_blocks,
            slot_offsets=slot_offsets,
            active_mask=active_mask,
            out_logits=out_logits,
        )
        self._graphs[bucket_size] = bucket
        return bucket

    def _select_bucket(self, real_batch_size: int) -> _GraphBucket:
        for b in self.buckets:
            if b >= real_batch_size:
                if b not in self._graphs:
                    self._capture_bucket(b)
                return self._graphs[b]
        raise ValueError(
            f"Batch size {real_batch_size} exceeds largest CUDA graph bucket {self.buckets[-1]}."
        )

    def decode_batch(
        self,
        token_ids: list[int],
        positions: list[int],
        block_tables: list[list[int]],
        slot_blocks: list[int],
        slot_offsets: list[int],
    ) -> torch.Tensor:
        """Replay a captured CUDA graph for the given decode batch and return (real_B, vocab)."""
        real_b = len(token_ids)
        if real_b == 0:
            raise ValueError("decode_batch called with empty batch.")
        bucket = self._select_bucket(real_b)
        b = bucket.batch_size

        # Populate static host->device buffers (padded rows stay masked off).
        bt_cpu = torch.zeros(b, self.max_blocks_per_seq, dtype=torch.int32)
        for i, row in enumerate(block_tables):
            if len(row) > self.max_blocks_per_seq:
                raise ValueError(
                    f"Sequence uses {len(row)} blocks, exceeding max_blocks_per_seq={self.max_blocks_per_seq}."
                )
            bt_cpu[i, : len(row)] = torch.tensor(row, dtype=torch.int32)

        inp_cpu = torch.zeros(b, dtype=torch.long)
        pos_cpu = torch.zeros(b, dtype=torch.long)
        len_cpu = torch.ones(b, dtype=torch.int32)
        sb_cpu = torch.zeros(b, dtype=torch.int64)
        so_cpu = torch.zeros(b, dtype=torch.int64)
        act_cpu = torch.zeros(b, dtype=torch.bool)

        inp_cpu[:real_b] = torch.tensor(token_ids, dtype=torch.long)
        pos_cpu[:real_b] = torch.tensor(positions, dtype=torch.long)
        len_cpu[:real_b] = torch.tensor([p + 1 for p in positions], dtype=torch.int32)
        sb_cpu[:real_b] = torch.tensor(slot_blocks, dtype=torch.int64)
        so_cpu[:real_b] = torch.tensor(slot_offsets, dtype=torch.int64)
        act_cpu[:real_b] = True

        bucket.input_ids.copy_(inp_cpu, non_blocking=False)
        bucket.positions.copy_(pos_cpu, non_blocking=False)
        bucket.block_tables.copy_(bt_cpu, non_blocking=False)
        bucket.seq_lens.copy_(len_cpu, non_blocking=False)
        bucket.slot_blocks.copy_(sb_cpu, non_blocking=False)
        bucket.slot_offsets.copy_(so_cpu, non_blocking=False)
        bucket.active_mask.copy_(act_cpu, non_blocking=False)

        bucket.graph.replay()
        return bucket.out_logits[:real_b]
