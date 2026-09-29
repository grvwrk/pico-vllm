"""Measure per-step logit error against HF on identical token prefixes.

Run with: uv run python scripts/measure_logit_drift.py --output results/logit_drift.csv
The generated SVG plots mean and maximum absolute vocabulary-logit deviation.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import torch

from pico_vllm.core.block_manager import BlockManager
from pico_vllm.core.kv_cache import KVCache
from pico_vllm.core.sequence import Sequence
from pico_vllm.models.registry import ModelRegistry

MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
PROMPT = "The capital of France is"
DECODE_STEPS = 24


def measure(dtype: torch.dtype, dtype_name: str, device: str) -> list[dict]:
    runner = ModelRegistry.create(MODEL_ID, device=device, dtype=dtype)
    tokenizer = runner.tokenizer
    prompt_ids = tokenizer(PROMPT, return_tensors="pt")["input_ids"][0].to(device)
    bm = BlockManager(64)
    cache = KVCache(architecture=runner.architecture, num_blocks=64, block_size=16,
                    device=device, dtype=dtype)
    seq = Sequence("drift", bm.allocate_block("drift"))
    prefix = prompt_ids
    rows = []
    with torch.inference_mode():
        for step in range(DECODE_STEPS):
            input_ids = prompt_ids if step == 0 else torch.tensor([generated[-1]], device=device)
            our_layers = []
            ours = runner.forward_one_sequence(cache, bm, seq, input_ids, is_prefill=(step == 0), intermediates=our_layers).float()
            hf_output = runner.model(prefix.unsqueeze(0), use_cache=False, output_hidden_states=True)
            hf = hf_output.logits[0, -1].float()
            difference = (ours - hf).abs()
            rows.append({"dtype": dtype_name, "step": step, "layer": "logits", "mean_abs_error": difference.mean().item(),
                         "max_abs_error": difference.max().item(), "rms_error": difference.square().mean().sqrt().item()})
            for layer_index, our_hidden in enumerate(our_layers):
                layer_difference = (our_hidden[0, -1].float() - hf_output.hidden_states[layer_index + 1][0, -1].float()).abs()
                rows.append({"dtype": dtype_name, "step": step, "layer": layer_index,
                             "mean_abs_error": layer_difference.mean().item(),
                             "max_abs_error": layer_difference.max().item(),
                             "rms_error": layer_difference.square().mean().sqrt().item()})
            next_token = torch.argmax(ours).view(1)
            if step == 0:
                generated = [int(next_token.item())]
            else:
                generated.append(int(next_token.item()))
            prefix = torch.cat((prefix, next_token.to(device)))
    return rows


def write_svg(rows: list[dict], path: Path) -> None:
    colors = {"float32": "#2563eb", "bfloat16": "#dc2626"}
    width, height, left, top, plot_w, plot_h = 900, 520, 90, 55, 750, 360
    values = [float(row[metric]) for row in rows if row["layer"] == "logits"
              for metric in ("max_abs_error", "mean_abs_error")]
    ymax = max(values) * 1.1 if values and max(values) else 1.0
    elements = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
                '<rect width="100%" height="100%" fill="white"/>',
                '<text x="450" y="28" text-anchor="middle" font-family="sans-serif" font-size="19">Paged runner vs HF: logit error by decode step</text>']
    for i in range(5):
        y = top + plot_h * i / 4
        label = ymax * (1 - i / 4)
        elements.append(f'<line x1="{left}" y1="{y:.1f}" x2="{left + plot_w}" y2="{y:.1f}" stroke="#ddd"/>')
        elements.append(f'<text x="{left - 10}" y="{y + 4:.1f}" text-anchor="end" font-family="sans-serif" font-size="12">{label:.4g}</text>')
    for dtype, color in colors.items():
        series = [row for row in rows if row["dtype"] == dtype and row["layer"] == "logits"]
        for metric, dash, label, offset in (("max_abs_error", "", "max", 20),
                                            ("mean_abs_error", " stroke-dasharray=\"5 4\"", "mean", 38)):
            points = []
            for row in series:
                x = left + plot_w * int(row["step"]) / max(1, DECODE_STEPS - 1)
                y = top + plot_h * (1 - float(row[metric]) / ymax)
                points.append(f"{x:.1f},{y:.1f}")
            if points:
                elements.append(f'<polyline fill="none" stroke="{color}" stroke-width="2.5"{dash} points="{" ".join(points)}"/>')
                elements.append(f'<text x="{left + plot_w - 100}" y="{top + (offset if dtype == "float32" else offset + 36)}" fill="{color}" font-family="sans-serif" font-size="13">{dtype} {label}</text>')
    elements += [f'<text x="{left + plot_w / 2}" y="{top + plot_h + 42}" text-anchor="middle" font-family="sans-serif" font-size="14">Decode step</text>',
                 f'<text transform="translate(22 {top + plot_h / 2}) rotate(-90)" text-anchor="middle" font-family="sans-serif" font-size="14">Absolute logit error</text>', '</svg>']
    path.write_text("\n".join(elements), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--output", type=Path, default=Path("results/logit_drift.csv"))
    args = parser.parse_args()
    device = "cuda" if args.device == "auto" and torch.cuda.is_available() else ("cpu" if args.device == "auto" else args.device)
    if device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA requested but unavailable")
    rows = []
    for name, dtype in (("float32", torch.float32), ("bfloat16", torch.bfloat16)):
        print(f"Measuring {name} on {device}", flush=True)
        rows.extend(measure(dtype, name, device))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    svg_path = args.output.with_suffix(".svg")
    write_svg(rows, svg_path)
    for dtype in ("float32", "bfloat16"):
        subset = [row for row in rows if row["dtype"] == dtype]
        print(f"{dtype}: mean max-abs={sum(r['max_abs_error'] for r in subset) / len(subset):.6g}; "
              f"worst max-abs={max(r['max_abs_error'] for r in subset):.6g}")
    print(f"Wrote {args.output} and {svg_path}")


if __name__ == "__main__":
    main()
