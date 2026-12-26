"""Render one or more bench/results/*.json files as a markdown table."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def render_table(paths: list[Path]) -> str:
    lines = [
        "| tag | engine | concurrency | output tok/s | ttft p50 (ms) | ttft p95 (ms) | itl p50 (ms) | itl p95 (ms) |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for path in paths:
        data = json.loads(path.read_text(encoding="utf-8"))
        tag = data.get("tag", path.stem)
        for row in data["results"]:
            lines.append(
                f"| {tag} | {row['engine']} | {row['concurrency']} "
                f"| {row['throughput_tok_s']:.2f} "
                f"| {row['ttft_p50_ms']:.2f} | {row['ttft_p95_ms']:.2f} "
                f"| {row['itl_p50_ms']:.2f} | {row['itl_p95_ms']:.2f} |"
            )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate markdown tables from benchmark JSON files.")
    parser.add_argument("files", nargs="+", type=Path)
    args = parser.parse_args()
    print(render_table(args.files))


if __name__ == "__main__":
    main()
