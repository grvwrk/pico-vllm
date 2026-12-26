"""Phase 7 tests: per-sequence sampling (temperature, top-k, top-p, seed) and stop conditions."""

from __future__ import annotations

import torch

from pico_vllm.core.block_manager import BlockManager
from pico_vllm.core.kv_cache import KVCache
from pico_vllm.engine.sampling import sample_token
from pico_vllm.engine.scheduler import Scheduler
from pico_vllm.models.base import ModelArchitecture, ModelRunner


class _FakeTokenizer:
    eos_token_id = 99
    _vocab = {0: "a", 1: "b", 2: "c", 3: "d", 4: " STOP", 5: "x", 99: "<eos>"}

    def __call__(self, text, return_tensors="pt"):
        ids = [1, 2]
        return {"input_ids": torch.tensor([ids], dtype=torch.long)}

    def decode(self, token_ids, skip_special_tokens=True):
        return "".join(self._vocab.get(t, "?") for t in token_ids)


class _FakeRunner(ModelRunner):
    """Deterministic stub runner returning sequence-specific logit scripts."""

    def __init__(self, scripts: dict[str, list[torch.Tensor]], device: str = "cpu"):
        self.model_id = "fake"
        self.model = torch.nn.Linear(1, 1).to(device)
        self.tokenizer = _FakeTokenizer()
        self.architecture = ModelArchitecture(num_layers=1, num_heads=2, hidden_size=8, num_kv_heads=2)
        self.scripts = scripts
        self._step_idx: dict[str, int] = {}

    def forward_one_sequence(self, kv_cache, block_manager, sequence, input_ids, *, is_prefill: bool):
        sequence.seq_len += int(input_ids.shape[0])
        idx = self._step_idx.get(sequence.seq_id, 0)
        self._step_idx[sequence.seq_id] = idx + 1
        script = self.scripts[sequence.seq_id]
        return script[min(idx, len(script) - 1)].to(self.device)


def test_sample_token_greedy_topk_topp_and_seed_reproducibility():
    logits = torch.tensor([0.1, 2.0, 1.9, 1.8, -5.0])

    # Greedy ignores randomness.
    assert sample_token(logits, temperature=0.0) == 1
    # top_k=1 behaves identically to greedy even with temperature > 0.
    assert sample_token(logits, temperature=1.5, top_k=1) == 1

    # top_k=2 only ever emits indices 1 or 2.
    g = torch.Generator().manual_seed(123)
    seen = {sample_token(logits, temperature=1.0, top_k=2, generator=g) for _ in range(50)}
    assert seen.issubset({1, 2})

    # Very small top_p always retains at least the highest-probability token.
    assert sample_token(logits, temperature=1.0, top_p=1e-6) == 1

    # Fixed seed produces identical sequences across runs.
    g1 = torch.Generator().manual_seed(2026)
    g2 = torch.Generator().manual_seed(2026)
    seq1 = [sample_token(logits, temperature=1.2, top_k=4, top_p=0.95, generator=g1) for _ in range(30)]
    seq2 = [sample_token(logits, temperature=1.2, top_k=4, top_p=0.95, generator=g2) for _ in range(30)]
    assert seq1 == seq2


def test_scheduler_applies_sampling_and_stop_conditions_per_sequence():
    # Uniform-ish logits so sampling choices actually vary.
    flat = torch.tensor([1.0, 1.2, 1.1, 1.0, 0.9, 0.8] + [-10.0] * 94)
    eos_at_2 = [
        torch.tensor([0.0, 5.0] + [-10.0] * 98),   # emits 1
        torch.tensor([-10.0] * 99 + [5.0]),         # emits EOS (99)
    ]
    stop_at_2 = [
        torch.tensor([5.0] + [-10.0] * 99),         # emits 0 ("a")
        torch.tensor([-10.0] * 4 + [5.0] + [-10.0] * 95),  # emits 4 (" STOP")
    ]

    scripts = {
        "greedy": [flat] * 10,
        "seeded_a": [flat] * 10,
        "seeded_b": [flat] * 10,
        "diff_seed": [flat] * 10,
        "topk1": [flat] * 10,
        "eos_seq": eos_at_2,
        "stop_seq": stop_at_2,
    }
    runner = _FakeRunner(scripts)
    bm = BlockManager(num_block=32)
    kv = KVCache(architecture=runner.architecture, num_blocks=32, block_size=16, device="cpu", dtype=torch.float32)
    sched = Scheduler(runner, block_manager=bm, kv_cache=kv)

    # All 7 requests share the SAME scheduler batch with distinct per-sequence configs.
    sched.add_request("greedy", "p", max_new_tokens=6, temperature=0.0)
    sched.add_request("seeded_a", "p", max_new_tokens=8, temperature=1.5, top_k=6, top_p=0.95, seed=777)
    sched.add_request("seeded_b", "p", max_new_tokens=8, temperature=1.5, top_k=6, top_p=0.95, seed=777)
    sched.add_request("diff_seed", "p", max_new_tokens=8, temperature=1.5, top_k=6, top_p=0.95, seed=888)
    sched.add_request("topk1", "p", max_new_tokens=4, temperature=2.0, top_k=1)
    sched.add_request("eos_seq", "p", max_new_tokens=10, temperature=0.0)
    sched.add_request("stop_seq", "p", max_new_tokens=10, temperature=0.0, stop_sequences=["STOP"])

    res = sched.run(max_steps=30)
    assert len(res) == 7

    # Per-sequence greedy and max_new_tokens.
    assert res["greedy"].generated_ids == [1] * 6
    assert res["greedy"].finish_reason == "length"

    # top_k=1 behaves greedily even at temperature=2.0.
    assert res["topk1"].generated_ids == [1] * 4
    assert res["topk1"].finish_reason == "length"

    # Fixed per-sequence seeds reproduce identically even inside a mixed batch.
    assert res["seeded_a"].generated_ids == res["seeded_b"].generated_ids
    assert len(res["seeded_a"].generated_ids) == 8
    assert res["seeded_a"].generated_ids != res["diff_seed"].generated_ids

    # Per-sequence EOS stops early with finish_reason="stop".
    assert res["eos_seq"].generated_ids == [1, 99]
    assert res["eos_seq"].finish_reason == "stop"

    # Per-sequence stop string stops early and records matched_stop.
    assert res["stop_seq"].generated_ids == [0, 4]
    assert res["stop_seq"].finish_reason == "stop"
    assert res["stop_seq"].matched_stop == "STOP"

    # All blocks reclaimed cleanly.
    assert bm.num_free_blocks == 32
    assert all(rc == 0 for rc in bm.ref_counts)
