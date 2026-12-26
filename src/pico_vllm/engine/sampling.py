"""Per-sequence token sampling helpers."""

from __future__ import annotations

import torch


def sample_token(
    logits: torch.Tensor,
    *,
    temperature: float = 0.0,
    top_k: int = 0,
    top_p: float = 1.0,
    generator: torch.Generator | None = None,
) -> int:
    """Sample a single token ID from 1D logits using per-sequence parameters.

    Args:
        logits: 1D tensor of shape ``(vocab_size,)``.
        temperature: ``<= 0`` selects greedy argmax.
        top_k: ``> 0`` keeps only the top-k highest-logit tokens.
        top_p: ``< 1.0`` applies nucleus sampling (always keeping the top token).
        generator: Optional per-sequence ``torch.Generator`` for reproducibility.
    """
    logits = logits.float()
    if temperature <= 0.0:
        return int(torch.argmax(logits).item())

    scaled = logits / temperature

    if top_k and top_k > 0:
        k = min(top_k, scaled.numel())
        if k == 1:
            return int(torch.argmax(scaled).item())
        threshold = torch.topk(scaled, k).values[-1]
        scaled = torch.where(scaled < threshold, torch.full_like(scaled, -torch.inf), scaled)

    if top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(scaled, descending=True)
        sorted_probs = torch.softmax(sorted_logits, dim=-1)
        cumulative = sorted_probs.cumsum(dim=-1)
        remove = (cumulative - sorted_probs) >= top_p
        # Always retain at least the highest-probability token.
        remove[0] = False
        sorted_logits = sorted_logits.masked_fill(remove, -torch.inf)
        scaled = torch.full_like(scaled, -torch.inf).scatter(0, sorted_indices, sorted_logits)

    probs = torch.softmax(scaled, dim=-1)
    return int(torch.multinomial(probs, num_samples=1, generator=generator).item())
