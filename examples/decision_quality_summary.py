#!/usr/bin/env python3
"""Aggregate per-query decision-quality diagnostics (selection accuracy,
near-oracle rate, regret, gap-closed, help/hurt, pairwise accuracy, Kendall's
tau, selection entropy) from `dataset/router/results/<backbone>/infer_eval_*.json`
into the per-regime tables shown in BENCHMARK.md's "Decision Quality" section.

Usage:
    python examples/decision_quality_summary.py [--backbone Qwen2.5-7B-Instruct]

Reads `dataset/router/results/<backbone>/infer_eval_<dataset>.json` (BM25 only)
for the TREC DL, BEIR, and BRIGHT dataset groups and prints one markdown table
per regime that has data for the backbone.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "dataset" / "router" / "results"

REGIMES = {
    "TREC DL": ["trecdl2019", "trecdl2020", "dlhard"],
    "BEIR": ["scifact", "arguana", "trec-covid", "fiqa", "dbpedia-entity", "trec-news"],
    "BRIGHT": [
        "bright-biology", "bright-earth-science", "bright-economics",
        "bright-psychology", "bright-robotics", "bright-stackoverflow",
        "bright-sustainable-living",
    ],
}

# infer_eval "strategy" -> BENCHMARK.md selector name.
STRATEGY_LABELS = {
    "Oracle": "Oracle (upper bound)",
    "Majority": "Best-single (fixed)",  # "Majority (<method>)", method varies per dataset
    "Random": "Random",
    "Router (bert)": "Supervised",
    "Router (sw_ranking)": "SW-Ranking",
    "Router (mf)": "MF",
    "SoftOracle (Judge)": "LLM-as-judge",
}

ROW_ORDER = [
    "Oracle (upper bound)",
    "Best-single (fixed)",
    "Random",
    "Supervised",
    "SW-Ranking",
    "MF",
    "LLM-as-judge",
]

# (column header, json field, scale, format)
METRICS = [
    ("Entropy", "selection_entropy", 1, "{:.3f}"),
    ("SelAcc", "accuracy", 100, "{:.1f}"),
    ("Near-Or", "near_oracle_005", 100, "{:.1f}"),
    ("Regret", "mean_regret", 1, "{:.3f}"),
    ("GapCl", "gap_closed", 100, "{:.1f}"),
    ("Help", "help_pct", 100, "{:.1f}"),
    ("Hurt", "hurt_pct", 100, "{:.1f}"),
    ("PW-Acc", "pairwise_accuracy_micro", 1, "{:.3f}"),
    ("Kendall tau", "kendall_tau", 1, "{:.3f}"),
]


def load_results(backbone: str, datasets: list[str]) -> dict[str, list[dict]]:
    """Return {strategy_label: [(n, {field: value}), ...]} across datasets."""
    by_label: dict[str, list[tuple[int, dict]]] = {}
    for dataset in datasets:
        path = RESULTS / backbone / f"infer_eval_{dataset}.json"
        if not path.exists():
            continue
        data = json.loads(path.read_text())
        for entry in data["results"]:
            strategy = entry["strategy"]
            base = strategy.split(" (")[0] if strategy.startswith("Majority") else strategy
            label = STRATEGY_LABELS.get(strategy, STRATEGY_LABELS.get(base))
            if label is None:
                continue
            by_label.setdefault(label, []).append((entry["n"], entry))
    return by_label


def weighted_average(entries: list[tuple[int, dict]], field: str) -> float | None:
    total_n = 0
    total = 0.0
    for n, entry in entries:
        value = entry.get(field)
        if value is None or value != value:  # NaN check
            return None
        total += n * value
        total_n += n
    return total / total_n if total_n else None


def print_table(backbone: str, regime: str, by_label: dict[str, list[tuple[int, dict]]]) -> None:
    header = "| Selector | " + " | ".join(m[0] for m in METRICS) + " |"
    sep = "|---|" + "---:|" * len(METRICS)
    print(f"\n#### {backbone} — {regime}\n")
    print(header)
    print(sep)
    for label in ROW_ORDER:
        entries = by_label.get(label)
        if not entries:
            continue
        # SoftOracle (Judge) with zero selection entropy means the judge
        # always picks a single fixed candidate for the whole dataset --
        # the signature of the empty-judge-metrics fallback when the
        # expected `<dataset>_modified_qrels_deepseek/` directory is
        # missing (see docs/REPRODUCTION.md). Treat as unavailable.
        if label == "LLM-as-judge":
            entropy = weighted_average(entries, "selection_entropy")
            if entropy is not None and entropy < 0.0005:
                print(f"| {label} | " + " | ".join(["—"] * len(METRICS)) + " |*")
                continue
        cells = []
        for _, field, scale, fmt in METRICS:
            value = weighted_average(entries, field)
            cells.append(fmt.format(value * scale) if value is not None else "—")
        print(f"| {label} | " + " | ".join(cells) + " |")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backbone", default="Qwen2.5-7B-Instruct")
    args = parser.parse_args()

    for regime, datasets in REGIMES.items():
        by_label = load_results(args.backbone, datasets)
        if not by_label:
            continue
        print_table(args.backbone, regime, by_label)


if __name__ == "__main__":
    main()
