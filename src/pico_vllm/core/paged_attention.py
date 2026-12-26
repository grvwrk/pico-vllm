import torch
from pico_vllm.core.kv_cache import KVCache
from pico_vllm.core.sequence import Sequence
from pico_vllm.core.triton_paged_attention import (
    is_triton_available,
    triton_paged_attention_decode,
)


def gather_kv(kv_cache: KVCache, layer, seq: Sequence):
    """
    Gathers the key and value vectors for a given sequence across all its allocated blocks.
    Returns a tuple of (key_vectors, value_vectors) with shape:
    (num_kv_heads, seq_len, head_dim)
    """
    key_vectors_list = []
    value_vectors_list = []

    for block_index in seq.block_indices:
        key_block, value_block = kv_cache.read(layer, block_index)
        key_vectors_list.append(key_block)
        value_vectors_list.append(value_block)

    key_vectors = torch.cat(key_vectors_list, dim=1)
    value_vectors = torch.cat(value_vectors_list, dim=1)

    key_vectors = key_vectors[:, :seq.seq_len, :]
    value_vectors = value_vectors[:, :seq.seq_len, :]

    return key_vectors, value_vectors


def paged_attention(
    query,
    kv_cache: KVCache,
    layer,
    seq: Sequence,
    is_prefill: bool,
    *,
    use_triton: bool = False,
    block_table: torch.Tensor | None = None,
):
    """
    Runs scaled dot-product attention for a sequence using its paged KV-cache.

    When ``use_triton=True`` and decoding on CUDA (``not is_prefill`` and
    ``query.shape[1] == 1``), dispatches to the fused Triton decode kernel
    that reads K/V directly through the block table without gathering.
    Supports both full prefill (``q_len == kv_len``) and offset/chunked prefill
    (``1 < q_len < kv_len``) via an explicit bottom-right causal mask.
    """
    q_len = query.shape[1]
    if use_triton and not is_prefill and q_len == 1 and query.is_cuda:
        if not is_triton_available():
            raise RuntimeError("use_triton=True requested, but Triton/CUDA is unavailable.")
        if block_table is None:
            block_table = torch.tensor(seq.block_indices, dtype=torch.int32, device=query.device)
        return triton_paged_attention_decode(
            query,
            kv_cache.key_cache[layer],
            kv_cache.value_cache[layer],
            block_table,
            seq.seq_len,
        )

    gathered_keys, gathered_values = gather_kv(kv_cache, layer, seq)
    kv_len = gathered_keys.shape[1]

    attn_mask = None
    use_is_causal = is_prefill
    if is_prefill and q_len != kv_len:
        # Bottom-right causal mask for prefix-cached or chunked prefill:
        # query row i at absolute position (offset + i) attends to keys 0..(offset + i).
        offset = kv_len - q_len
        q_pos = torch.arange(q_len, device=query.device).unsqueeze(1) + offset
        k_pos = torch.arange(kv_len, device=query.device).unsqueeze(0)
        attn_mask = k_pos <= q_pos
        use_is_causal = False

    query = query.unsqueeze(0)
    keys = gathered_keys.unsqueeze(0)
    values = gathered_values.unsqueeze(0)

    output = torch.nn.functional.scaled_dot_product_attention(
        query,
        keys,
        values,
        attn_mask=attn_mask,
        is_causal=use_is_causal,
        enable_gqa=kv_cache.architecture.num_heads != kv_cache.architecture.num_kv_heads,
    )
    return output.squeeze(0)
