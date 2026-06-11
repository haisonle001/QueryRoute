#!/usr/bin/env python3
"""Load the per-query action-outcome matrix for one backbone/dataset and
compute the reference-policy bounds (Original, Best-single, Oracle, Random)
that appear in BENCHMARK.md.

Usage:
    python load_action_outcome_matrix.py [--backbone Qwen2.5-7B-Instruct] [--dataset bright-sustainable-living]

Dataset ids: trecdl2019, trecdl2020, dlhard, scifact, arguana, trec-covid,
fiqa, dbpedia-entity, trec-news, bright-biology, bright-earth-science,
bright-economics, bright-psychology, bright-robotics, bright-stackoverflow,
bright-sustainable-living.

Reads dataset/judge_labels/<backbone>/eval_<dataset>_methods/eval_00XX.json
(TREC DL datasets use eval19_methods/eval20_methods/eval_dlhard_methods),
where XX in 00-09 is a reformulation candidate and 10 is the original query.
Each file maps query_id -> per-query metrics (BM25 retriever, nDCG@10 etc.).
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
JUDGE_LABELS = ROOT / "dataset" / "judge_labels"

# TREC DL eval directories use short names; BEIR/BRIGHT use eval_<dataset>_methods.
EVAL_DIR_ALIASES = {
    "trecdl2019": "eval19_methods",
    "trecdl2020": "eval20_methods",
    "dlhard": "eval_dlhard_methods",
}

# Index -> candidate id, matches src/evaluation/evaluate_local.py METHOD_MAPPING.
METHOD_MAPPING = {
    0: "csqe",
    1: "genqr",
    2: "genqr_ensemble",
    3: "lamer",
    4: "mugi",
    5: "qa_expand",
    6: "query2doc_cot",
    7: "query2doc_fs",
    8: "query2doc_zs",
    9: "query2e",
    10: "original",
}


def load_matrix(backbone: str, dataset: str, metric: str = "nDCG10") -> dict[str, dict[str, float]]:
    """Return {query_id: {candidate_id: metric_value}}."""
    dir_name = EVAL_DIR_ALIASES.get(dataset, f"eval_{dataset}_methods")
    eval_dir = JUDGE_LABELS / backbone / dir_name
    matrix: dict[str, dict[str, float]] = {}
    for idx, candidate in METHOD_MAPPING.items():
        path = eval_dir / f"eval_{idx:04d}.json"
        per_query = json.loads(path.read_text())
        for qid, metrics in per_query.items():
            matrix.setdefault(qid, {})[candidate] = metrics[metric]
    return matrix


def reference_policies(matrix: dict[str, dict[str, float]]) -> dict[str, float]:
    candidates = list(METHOD_MAPPING.values())

    original = statistics.mean(scores["original"] for scores in matrix.values())
    oracle = statistics.mean(max(scores.values()) for scores in matrix.values())
    random_policy = statistics.mean(
        statistics.mean(scores.values()) for scores in matrix.values()
    )

    best_single, best_single_score = None, -1.0
    for candidate in candidates:
        mean_score = statistics.mean(scores[candidate] for scores in matrix.values())
        if mean_score > best_single_score:
            best_single, best_single_score = candidate, mean_score

    return {
        "Original query": original,
        "Best-single (fixed)": best_single_score,
        "Best-single candidate": best_single,
        "Oracle (upper bound)": oracle,
        "Random": random_policy,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backbone", default="Qwen2.5-7B-Instruct")
    parser.add_argument("--dataset", default="bright-sustainable-living")
    args = parser.parse_args()

    matrix = load_matrix(args.backbone, args.dataset)
    print(f"{args.backbone} / {args.dataset}: {len(matrix)} queries, {len(METHOD_MAPPING)} candidates")

    for name, value in reference_policies(matrix).items():
        if isinstance(value, float):
            print(f"  {name:<22} {value * 100:6.2f}")
        else:
            print(f"  {name:<22} {value}")

    print(
        "\nNote: Original/Best-single/Oracle reproduce BENCHMARK.md exactly. "
        "Random here is the simple mean over all candidates (uniform "
        "expectation); BENCHMARK.md's Random may use a different sampling "
        "procedure and can differ slightly."
    )


if __name__ == "__main__":
    main()
