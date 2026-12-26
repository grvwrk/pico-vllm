"""Fused Triton paged-attention decode kernels (single-sequence and batched).

Reads K and V directly through physical block tables without gathering or
copying blocks into a contiguous buffer or expanding GQA heads.
"""

from __future__ import annotations

import math

import torch

try:
    import triton
    import triton.language as tl

    _TRITON_AVAILABLE = True
except ImportError:
    triton = None
    tl = None
    _TRITON_AVAILABLE = False


def is_triton_available() -> bool:
    return _TRITON_AVAILABLE and torch.cuda.is_available()


if _TRITON_AVAILABLE:

    @triton.jit
    def _paged_attn_decode_kernel(
        q_ptr,
        k_ptr,
        v_ptr,
        block_table_ptr,
        out_ptr,
        seq_len,
        scale,
        stride_qh, stride_qd,
        stride_kb, stride_kh, stride_kt, stride_kd,
        stride_vb, stride_vh, stride_vt, stride_vd,
        stride_oh, stride_od,
        GROUP_SIZE: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
        BLOCK_T: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        q_head = tl.program_id(0)
        kv_head = q_head // GROUP_SIZE

        offs_d = tl.arange(0, BLOCK_D)
        d_mask = offs_d < HEAD_DIM
        offs_t = tl.arange(0, BLOCK_T)

        q = tl.load(
            q_ptr + q_head * stride_qh + offs_d * stride_qd,
            mask=d_mask,
            other=0.0,
        ).to(tl.float32)

        m_i = -float("inf")
        l_i = 0.0
        acc = tl.zeros([BLOCK_D], dtype=tl.float32)

        num_blocks = tl.cdiv(seq_len, BLOCK_SIZE)
        for logical_block in range(0, num_blocks):
            phys_block = tl.load(block_table_ptr + logical_block).to(tl.int64)
            global_tok = logical_block * BLOCK_SIZE + offs_t
            t_mask = (offs_t < BLOCK_SIZE) & (global_tok < seq_len)

            k_ptrs = (
                k_ptr
                + phys_block * stride_kb
                + kv_head * stride_kh
                + offs_t[:, None] * stride_kt
                + offs_d[None, :] * stride_kd
            )
            k = tl.load(k_ptrs, mask=t_mask[:, None] & d_mask[None, :], other=0.0).to(tl.float32)

            qk = tl.sum(k * q[None, :], axis=1) * scale
            qk = tl.where(t_mask, qk, -float("inf"))

            m_ij = tl.max(qk, axis=0)
            m_new = tl.maximum(m_i, m_ij)
            alpha = tl.exp(m_i - m_new)
            p = tl.exp(qk - m_new)
            l_i = l_i * alpha + tl.sum(p, axis=0)

            v_ptrs = (
                v_ptr
                + phys_block * stride_vb
                + kv_head * stride_vh
                + offs_t[:, None] * stride_vt
                + offs_d[None, :] * stride_vd
            )
            v = tl.load(v_ptrs, mask=t_mask[:, None] & d_mask[None, :], other=0.0).to(tl.float32)

            acc = acc * alpha + tl.sum(p[:, None] * v, axis=0)
            m_i = m_new

        out = acc / l_i
        tl.store(
            out_ptr + q_head * stride_oh + offs_d * stride_od,
            out.to(out_ptr.dtype.element_ty),
            mask=d_mask,
        )

    @triton.jit
    def _paged_attn_decode_batched_kernel(
        q_ptr,             # (B, num_q_heads, head_dim)
        k_ptr,             # (num_blocks, num_kv_heads, block_size, head_dim)
        v_ptr,             # (num_blocks, num_kv_heads, block_size, head_dim)
        block_tables_ptr,  # (B, max_blocks) int32
        seq_lens_ptr,      # (B,) int32
        out_ptr,           # (B, num_q_heads, head_dim)
        scale,
        stride_qb, stride_qh, stride_qd,
        stride_kb, stride_kh, stride_kt, stride_kd,
        stride_vb, stride_vh, stride_vt, stride_vd,
        stride_btb, stride_btk,
        stride_ob, stride_oh, stride_od,
        GROUP_SIZE: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
        BLOCK_T: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        batch_idx = tl.program_id(0)
        q_head = tl.program_id(1)
        kv_head = q_head // GROUP_SIZE

        seq_len = tl.load(seq_lens_ptr + batch_idx)
        offs_d = tl.arange(0, BLOCK_D)
        d_mask = offs_d < HEAD_DIM
        offs_t = tl.arange(0, BLOCK_T)

        q = tl.load(
            q_ptr + batch_idx * stride_qb + q_head * stride_qh + offs_d * stride_qd,
            mask=d_mask,
            other=0.0,
        ).to(tl.float32)

        m_i = -float("inf")
        l_i = 0.0
        acc = tl.zeros([BLOCK_D], dtype=tl.float32)

        num_blocks = tl.cdiv(seq_len, BLOCK_SIZE)
        bt_row_ptr = block_tables_ptr + batch_idx * stride_btb
        for logical_block in range(0, num_blocks):
            phys_block = tl.load(bt_row_ptr + logical_block * stride_btk).to(tl.int64)
            global_tok = logical_block * BLOCK_SIZE + offs_t
            t_mask = (offs_t < BLOCK_SIZE) & (global_tok < seq_len)

            k_ptrs = (
                k_ptr
                + phys_block * stride_kb
                + kv_head * stride_kh
                + offs_t[:, None] * stride_kt
                + offs_d[None, :] * stride_kd
            )
            k = tl.load(k_ptrs, mask=t_mask[:, None] & d_mask[None, :], other=0.0).to(tl.float32)

            qk = tl.sum(k * q[None, :], axis=1) * scale
            qk = tl.where(t_mask, qk, -float("inf"))

            m_ij = tl.max(qk, axis=0)
            m_new = tl.maximum(m_i, m_ij)
            alpha = tl.exp(m_i - m_new)
            p = tl.exp(qk - m_new)
            l_i = l_i * alpha + tl.sum(p, axis=0)

            v_ptrs = (
                v_ptr
                + phys_block * stride_vb
                + kv_head * stride_vh
                + offs_t[:, None] * stride_vt
                + offs_d[None, :] * stride_vd
            )
            v = tl.load(v_ptrs, mask=t_mask[:, None] & d_mask[None, :], other=0.0).to(tl.float32)

            acc = acc * alpha + tl.sum(p[:, None] * v, axis=0)
            m_i = m_new

        out = acc / l_i
        tl.store(
            out_ptr + batch_idx * stride_ob + q_head * stride_oh + offs_d * stride_od,
            out.to(out_ptr.dtype.element_ty),
            mask=d_mask,
        )


def triton_paged_attention_decode(
    query: torch.Tensor,
    key_layer: torch.Tensor,
    value_layer: torch.Tensor,
    block_table: torch.Tensor,
    seq_len: int,
) -> torch.Tensor:
    """Compute decode paged attention (q_len == 1) directly via block_table."""
    if not _TRITON_AVAILABLE:
        raise RuntimeError("Triton is not installed; use use_triton=False.")
    if not query.is_cuda:
        raise ValueError("Triton paged attention requires CUDA tensors.")
    if query.shape[1] != 1:
        raise ValueError(f"Decode kernel expects q_len=1, got {query.shape[1]}.")
    if seq_len <= 0:
        raise ValueError(f"seq_len must be positive, got {seq_len}.")

    num_q_heads, _, head_dim = query.shape
    _, num_kv_heads, block_size, _ = key_layer.shape
    if num_q_heads % num_kv_heads != 0:
        raise ValueError(f"num_q_heads ({num_q_heads}) must be divisible by num_kv_heads ({num_kv_heads}).")

    group_size = num_q_heads // num_kv_heads
    q_2d = query[:, 0, :]
    out_2d = torch.empty_like(q_2d)

    block_t = triton.next_power_of_2(block_size)
    block_d = triton.next_power_of_2(head_dim)
    scale = 1.0 / math.sqrt(head_dim)

    _paged_attn_decode_kernel[(num_q_heads,)](
        q_2d,
        key_layer,
        value_layer,
        block_table,
        out_2d,
        seq_len,
        scale,
        q_2d.stride(0), q_2d.stride(1),
        key_layer.stride(0), key_layer.stride(1), key_layer.stride(2), key_layer.stride(3),
        value_layer.stride(0), value_layer.stride(1), value_layer.stride(2), value_layer.stride(3),
        out_2d.stride(0), out_2d.stride(1),
        GROUP_SIZE=group_size,
        BLOCK_SIZE=block_size,
        BLOCK_T=block_t,
        HEAD_DIM=head_dim,
        BLOCK_D=block_d,
        num_warps=4,
    )
    return out_2d.unsqueeze(1)


def triton_paged_attention_decode_batched(
    query: torch.Tensor,
    key_layer: torch.Tensor,
    value_layer: torch.Tensor,
    block_tables: torch.Tensor,
    seq_lens: torch.Tensor,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute batched decode paged attention for shape ``(B, num_q_heads, head_dim)``."""
    if not _TRITON_AVAILABLE:
        raise RuntimeError("Triton is not installed.")
    batch_size, num_q_heads, head_dim = query.shape
    _, num_kv_heads, block_size, _ = key_layer.shape
    group_size = num_q_heads // num_kv_heads
    if out is None:
        out = torch.empty_like(query)

    block_t = triton.next_power_of_2(block_size)
    block_d = triton.next_power_of_2(head_dim)
    scale = 1.0 / math.sqrt(head_dim)

    _paged_attn_decode_batched_kernel[(batch_size, num_q_heads)](
        query,
        key_layer,
        value_layer,
        block_tables,
        seq_lens,
        out,
        scale,
        query.stride(0), query.stride(1), query.stride(2),
        key_layer.stride(0), key_layer.stride(1), key_layer.stride(2), key_layer.stride(3),
        value_layer.stride(0), value_layer.stride(1), value_layer.stride(2), value_layer.stride(3),
        block_tables.stride(0), block_tables.stride(1),
        out.stride(0), out.stride(1), out.stride(2),
        GROUP_SIZE=group_size,
        BLOCK_SIZE=block_size,
        BLOCK_T=block_t,
        HEAD_DIM=head_dim,
        BLOCK_D=block_d,
        num_warps=4,
    )
    return out
