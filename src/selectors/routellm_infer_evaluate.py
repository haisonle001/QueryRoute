"""
infer_evaluate.py — Load a pre-trained router and evaluate on TREC / BEIR datasets
===================================================================================

Workflow (Paper 3):
  Step 1: Train routers on external data using routellm_routers.py
    python routellm_routers.py \\
        --data_dir /path/to/beir_metrics/ \\
        --queries /path/to/queries.json \\
        --embedding_model BAAI/bge-base-en-v1.5 \\
        --save-dir checkpoints/beir_all/

  Step 2: Evaluate on TREC using this script
    python infer_evaluate.py \\
        --dataset trec2020 \\
        --router-dir checkpoints/beir_all/sw_ranking \\
        --embedding_model BAAI/bge-base-en-v1.5

Output:
    Strategy                    Avg nDCG      PGR   Accuracy  Mean Regret  Strong%
    ─────────────────────────────────────────────────────────────────────────────
    Oracle                        0.7500   1.0000    100.0%       0.0000    ...
    SoftOracle (Judge)            0.6946   0.8809     42.6%       0.0554    ...
    Router (sw_ranking)           0.6800   0.8494     35.0%       0.0700    ...
    Majority (lamer)              0.6200   0.7201     18.0%       0.1300    ...
    Average-method                0.5454   0.5601      9.1%       0.2046    ...
    Worst                         0.2854   0.0000      0.0%       0.4646    ...
"""

import json
import os
import random
import sys
from collections import Counter, defaultdict
from typing import Dict, List, Optional, Tuple

import numpy as np

# ---------------------------------------------------------------------------
# Import evaluate_local.py data loaders (Paper 2)
# ---------------------------------------------------------------------------
EVALUATE_DIR = os.path.dirname(os.path.abspath(__file__))
if EVALUATE_DIR not in sys.path:
    sys.path.insert(0, EVALUATE_DIR)

try:
    from evaluate_local import (
        load_trec2019_query2doc,
        load_trec2020_query2doc,
        load_dlhard_query2doc,
        load_beir_query2doc,
        load_bright_query2doc,
        load_neutral_queries,
        _router_data_basename,
    )
except ImportError:
    try:
        from evaluate import (
            load_trec2019_query2doc,
            load_trec2020_query2doc,
            load_dlhard_query2doc,
            load_beir_query2doc,
            load_bright_query2doc,
            load_neutral_queries,
            _router_data_basename,
        )
    except ImportError as exc:
        print(
            "[ERROR] Cannot import evaluate_local.py or evaluate.py. "
            "Place routellm_infer_evaluate.py in ce_data/router with "
            "evaluate_local.py."
        )
        raise SystemExit(1) from exc

# ---------------------------------------------------------------------------
# Import routellm_routers.py (Paper 3)
# ---------------------------------------------------------------------------
from routellm_routers import (
    METHODS,
    STRONG_METHODS,
    WEAK_METHODS,
    QueryEncoder,
    RandomRouter,
    load_router,
)


# ===========================================================================
# Convert evaluate.py all_eval → per-query baselines
# ===========================================================================

def compute_baselines(
    all_eval: Dict[str, List[list]],
) -> Dict[str, Dict]:
    """
    From all_eval, compute Oracle / SoftOracle / Worst / Avg per query.

    all_eval format: {qid -> [[nDCG10, DCG10, method, cosine, query_text, docs], ...]}
    """
    baselines = {}
    for qid, variants in all_eval.items():
        all_scores = {}
        all_judge_scores = {}
        for v in variants:
            m = v[2]
            ndcg = float(v[0])
            judge_score = float(v[1])
            # keep the best nDCG we have for this method if duplicates exist
            if (m not in all_scores) or (ndcg > all_scores[m]):
                all_scores[m] = ndcg
            if (m not in all_judge_scores) or (judge_score > all_judge_scores[m]):
                all_judge_scores[m] = judge_score

        oracle_idx = max(
            range(len(variants)),
            key=lambda i: (variants[i][0], variants[i][3]),
        )
        oracle = variants[oracle_idx]

        judge_idx = max(
            range(len(variants)),
            key=lambda i: (variants[i][1], variants[i][3]),
        )
        judge = variants[judge_idx]

        ndcgs = [v[0] for v in variants]

        baselines[qid] = {
            "oracle_method": oracle[2],
            "oracle_ndcg": oracle[0],
            "judge_method": judge[2],
            "judge_ndcg": judge[0],
            "worst_ndcg": min(ndcgs),
            "avg_ndcg": sum(ndcgs) / len(ndcgs),
            "all_scores": all_scores,
            "all_judge_scores": all_judge_scores,
            "baseline_method": "original",
            "baseline_ndcg": all_scores.get("original", sum(ndcgs) / len(ndcgs)),
        }
    return baselines


def extract_query_texts(
    all_eval: Dict[str, List[list]],
    neutral_queries: Dict[str, str],
) -> Dict[str, str]:
    """Build {qid -> query_text} from neutral_queries (preferred) or all_eval."""
    texts: Dict[str, str] = {}
    for qid, variants in all_eval.items():
        if qid in neutral_queries:
            texts[qid] = neutral_queries[qid]
        elif variants and variants[0][4]:
            texts[qid] = variants[0][4]
        else:
            texts[qid] = ""
    return texts


def kendall_tau_a(pred_scores: Dict[str, float], true_scores: Dict[str, float]) -> float:
    """Kendall tau-a over methods shared by pred_scores and true_scores."""
    methods = [m for m in METHODS if m in pred_scores and m in true_scores]
    if len(methods) < 2:
        return float("nan")

    concordant = 0
    discordant = 0
    for i, m_a in enumerate(methods):
        for m_b in methods[i + 1:]:
            true_diff = true_scores[m_a] - true_scores[m_b]
            pred_diff = pred_scores[m_a] - pred_scores[m_b]
            if true_diff == 0 or pred_diff == 0:
                continue
            if true_diff * pred_diff > 0:
                concordant += 1
            else:
                discordant += 1

    total = concordant + discordant
    if total == 0:
        return float("nan")
    return (concordant - discordant) / total


def pearson_corr(pred_scores: Dict[str, float], true_scores: Dict[str, float]) -> float:
    """Pearson correlation over methods shared by pred_scores and true_scores."""
    methods = [m for m in METHODS if m in pred_scores and m in true_scores]
    if len(methods) < 2:
        return float("nan")
    pred = np.array([pred_scores[m] for m in methods], dtype=float)
    true = np.array([true_scores[m] for m in methods], dtype=float)
    if np.std(pred) < 1e-12 or np.std(true) < 1e-12:
        return float("nan")
    return float(np.corrcoef(pred, true)[0, 1])


def rankdata_average(values: np.ndarray) -> np.ndarray:
    """Return average ranks for values, handling ties. Smallest value gets rank 0."""
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(len(values), dtype=float)
    sorted_values = values[order]
    i = 0
    while i < len(values):
        j = i + 1
        while j < len(values) and sorted_values[j] == sorted_values[i]:
            j += 1
        avg_rank = (i + j - 1) / 2.0
        ranks[order[i:j]] = avg_rank
        i = j
    return ranks


def spearman_corr(pred_scores: Dict[str, float], true_scores: Dict[str, float]) -> float:
    """Spearman rank correlation over methods shared by pred_scores and true_scores."""
    methods = [m for m in METHODS if m in pred_scores and m in true_scores]
    if len(methods) < 2:
        return float("nan")
    pred = np.array([pred_scores[m] for m in methods], dtype=float)
    true = np.array([true_scores[m] for m in methods], dtype=float)
    pred_ranks = rankdata_average(pred)
    true_ranks = rankdata_average(true)
    if np.std(pred_ranks) < 1e-12 or np.std(true_ranks) < 1e-12:
        return float("nan")
    return float(np.corrcoef(pred_ranks, true_ranks)[0, 1])


def pairwise_ranking_accuracy(
    pred_scores: Dict[str, float],
    true_scores: Dict[str, float],
) -> Tuple[int, int]:
    """Return pairwise ranking correct/total over candidate method pairs."""
    methods = [m for m in METHODS if m in pred_scores and m in true_scores]
    correct = 0
    total = 0
    for i, m_a in enumerate(methods):
        for m_b in methods[i + 1:]:
            true_diff = true_scores[m_a] - true_scores[m_b]
            pred_diff = pred_scores[m_a] - pred_scores[m_b]
            if true_diff == 0:
                continue
            total += 1
            if pred_diff == 0:
                correct += 0.5
            elif true_diff * pred_diff > 0:
                correct += 1
    return correct, total


# ===========================================================================
# Score a strategy's per-query selections
# ===========================================================================

def score_strategy(
    name: str,
    selections: Dict[str, str],
    baselines: Dict[str, Dict],
    qids: List[str],
    prediction_scores: Dict[str, Dict[str, float]] = None,
) -> Dict:
    """Compute aggregate metrics for a strategy's method selections."""
    prediction_scores = prediction_scores or {}
    ndcgs, oracle_ndcgs, worst_ndcgs, avg_ndcgs, baseline_ndcgs = [], [], [], [], []
    correct = 0
    near_oracle = 0
    help_count = 0
    hurt_count = 0
    regrets = []
    method_picks = Counter()
    pair_correct = 0
    pair_total = 0
    pair_acc_per_query = []
    taus = []
    pearsons = []
    spearmans = []

    for qid in qids:
        if qid not in baselines or qid not in selections:
            continue
        b = baselines[qid]
        chosen = selections[qid]
        chosen_ndcg = b["all_scores"].get(chosen, 0.0)
        pred_scores = prediction_scores.get(qid)

        if pred_scores:
            q_pair_correct, q_pair_total = pairwise_ranking_accuracy(
                pred_scores, b["all_scores"],
            )
            if q_pair_total:
                pair_correct += q_pair_correct
                pair_total += q_pair_total
                pair_acc_per_query.append(q_pair_correct / q_pair_total)
            tau = kendall_tau_a(pred_scores, b["all_scores"])
            if np.isfinite(tau):
                taus.append(tau)
            pearson = pearson_corr(pred_scores, b["all_scores"])
            if np.isfinite(pearson):
                pearsons.append(pearson)
            spearman = spearman_corr(pred_scores, b["all_scores"])
            if np.isfinite(spearman):
                spearmans.append(spearman)
        else:
            other_scores = [
                score for method, score in b["all_scores"].items()
                if method != chosen
            ]
            if other_scores:
                wins = sum(chosen_ndcg >= score for score in other_scores)
                pair_correct += wins
                pair_total += len(other_scores)
                pair_acc_per_query.append(wins / len(other_scores))

        ndcgs.append(chosen_ndcg)
        oracle_ndcgs.append(b["oracle_ndcg"])
        worst_ndcgs.append(b["worst_ndcg"])
        avg_ndcgs.append(b["avg_ndcg"])
        baseline_ndcg = b.get("baseline_ndcg", b["all_scores"].get("original", b["avg_ndcg"]))
        baseline_ndcgs.append(baseline_ndcg)
        regret = b["oracle_ndcg"] - chosen_ndcg
        delta_vs_baseline = chosen_ndcg - baseline_ndcg
        regrets.append(regret)
        method_picks[chosen] += 1
        if chosen == b["oracle_method"]:
            correct += 1
        if regret <= 0.05:
            near_oracle += 1
        if delta_vs_baseline > 0.02:
            help_count += 1
        elif delta_vs_baseline < -0.02:
            hurt_count += 1

    n = len(ndcgs)
    if n == 0:
        return {"strategy": name, "n": 0}

    avg_ndcg = sum(ndcgs) / n
    avg_oracle = sum(oracle_ndcgs) / n
    avg_worst = sum(worst_ndcgs) / n
    avg_avg = sum(avg_ndcgs) / n
    avg_baseline = sum(baseline_ndcgs) / n
    gap = avg_oracle - avg_worst
    pgr = (avg_ndcg - avg_worst) / gap if gap > 1e-9 else 1.0
    oracle_baseline_gap = avg_oracle - avg_baseline
    gap_closed = (
        (avg_ndcg - avg_baseline) / oracle_baseline_gap
        if oracle_baseline_gap > 1e-9 else 1.0
    )

    regrets_arr = np.array(regrets)
    strong_picks = sum(v for m, v in method_picks.items() if m in STRONG_METHODS)
    pick_counts = np.array(list(method_picks.values()), dtype=float)
    probs = pick_counts / pick_counts.sum()
    selection_entropy = float(-(probs * np.log2(np.maximum(probs, 1e-12))).sum())
    max_method_share = float(probs.max())

    return {
        "strategy": name,
        "n": n,
        "avg_ndcg": avg_ndcg,
        "avg_oracle": avg_oracle,
        "avg_worst": avg_worst,
        "avg_avg": avg_avg,
        "avg_baseline": avg_baseline,
        "pgr": pgr,
        "accuracy": correct / n,
        "near_oracle_005": near_oracle / n,
        "mean_regret": float(np.mean(regrets_arr)),
        "median_regret": float(np.median(regrets_arr)),
        "p95_regret": float(np.percentile(regrets_arr, 95)),
        "max_regret": float(np.max(regrets_arr)),
        "zero_regret_pct": float(np.mean(regrets_arr == 0.0)),
        "gap_closed": gap_closed,
        "help_pct": help_count / n,
        "hurt_pct": hurt_count / n,
        "strong_pct": strong_picks / n,
        "selection_entropy": selection_entropy,
        "max_method_share": max_method_share,
        "pairwise_accuracy_micro": pair_correct / pair_total if pair_total else 0.0,
        "pairwise_accuracy_macro": float(np.mean(pair_acc_per_query)) if pair_acc_per_query else 0.0,
        "kendall_tau": float(np.mean(taus)) if taus else float("nan"),
        "pearson": float(np.mean(pearsons)) if pearsons else float("nan"),
        "spearman": float(np.mean(spearmans)) if spearmans else float("nan"),
        "method_distribution": dict(method_picks.most_common()),
    }


# ===========================================================================
# Printing
# ===========================================================================

def print_summary_table(results: List[Dict], dataset_label: str) -> None:
    print()
    print("=" * 100)
    print(f"ROUTER EVALUATION — {dataset_label}")
    print("=" * 100)

    print(
        f"{'Strategy':<25} {'Avg nDCG':>10} {'PGR':>8} {'Accuracy':>10} "
        f"{'Mean Regret':>12} {'p95 Regret':>11} {'Strong%':>9}"
    )
    print("-" * 100)

    for r in results:
        if r["n"] == 0:
            continue
        print(
            f"{r['strategy']:<25} {r['avg_ndcg']:>10.4f} {r['pgr']:>8.4f} "
            f"{r['accuracy']:>9.1%} {r['mean_regret']:>12.4f} "
            f"{r['p95_regret']:>11.4f} {r['strong_pct']:>8.1%}"
        )

    if results and results[0]["n"] > 0:
        ref = results[0]
        print("-" * 100)
        print(f"{'Oracle (upper bound)':<25} {ref['avg_oracle']:>10.4f}")
        print(f"{'Average-method':<25} {ref['avg_avg']:>10.4f}")
        print(f"{'Worst (lower bound)':<25} {ref['avg_worst']:>10.4f}")
    print()


def print_method_distribution(results: List[Dict]) -> None:
    print("=" * 80)
    print("METHOD SELECTION DISTRIBUTION")
    print("=" * 80)
    for r in results:
        if r["n"] == 0 or "method_distribution" not in r:
            continue
        dist = r["method_distribution"]
        total = sum(dist.values())
        print(f"\n  [{r['strategy']}]")
        for method, count in sorted(dist.items(), key=lambda x: -x[1]):
            print(f"    {method:<22} {count:>5} ({count / total * 100:>5.1f}%)")


def print_regret_analysis(results: List[Dict]) -> None:
    print()
    print("=" * 80)
    print("REGRET ANALYSIS")
    print("=" * 80)
    print(
        f"{'Strategy':<25} {'Mean':>8} {'Median':>8} {'p95':>8} "
        f"{'Max':>8} {'Zero%':>8}"
    )
    print("-" * 70)
    for r in results:
        if r["n"] == 0:
            continue
        print(
            f"{r['strategy']:<25} {r['mean_regret']:>8.4f} "
            f"{r['median_regret']:>8.4f} {r['p95_regret']:>8.4f} "
            f"{r['max_regret']:>8.4f} {r['zero_regret_pct']:>7.1%}"
        )


def print_decision_quality(results: List[Dict]) -> None:
    print()
    print("=" * 140)
    print("SELECTOR QUALITY DIAGNOSTICS")
    print("=" * 120)
    print(
        "Entropy: selected-method distribution. SelAcc: oracle winner accuracy. "
        "Near-Or: within 0.05 nDCG of oracle. Regret: mean nDCG gap to oracle. "
        "GapCl: oracle-original gap closed. Help/Hurt: delta vs original query "
        "> 0.02 / < -0.02. PW-Acc, tau, Pearson, and Spearman use full "
        "candidate scores when available."
    )
    print(
        f"{'Strategy':<25} {'nDCG':>7} {'Entropy':>8} {'SelAcc':>8} "
        f"{'Near-Or':>8} {'Regret':>8} {'GapCl':>8} {'Help':>7} "
        f"{'Hurt':>7} {'PW-Acc':>8} {'tau':>7} {'Pearson':>8} {'Spearman':>9}"
    )
    print("-" * 140)
    for r in results:
        if r["n"] == 0:
            continue
        tau = r.get("kendall_tau", float("nan"))
        pearson = r.get("pearson", float("nan"))
        spearman = r.get("spearman", float("nan"))
        tau_str = f"{tau:>7.3f}" if np.isfinite(tau) else f"{'n/a':>7}"
        pearson_str = f"{pearson:>8.3f}" if np.isfinite(pearson) else f"{'n/a':>8}"
        spearman_str = f"{spearman:>9.3f}" if np.isfinite(spearman) else f"{'n/a':>9}"
        print(
            f"{r['strategy']:<25} {r['avg_ndcg']:>7.4f} "
            f"{r['selection_entropy']:>8.3f} {r['accuracy']:>7.1%} "
            f"{r['near_oracle_005']:>7.1%} {r['mean_regret']:>8.4f} "
            f"{r['gap_closed']:>7.1%} {r['help_pct']:>6.1%} "
            f"{r['hurt_pct']:>6.1%} {r['pairwise_accuracy_micro']:>7.1%} "
            f"{tau_str} {pearson_str} {spearman_str}"
        )


# ===========================================================================
# Load evaluation dataset
# ===========================================================================

def load_dataset(
    dataset: str,
    model: str = "Qwen2.5-7B-Instruct",
    judge: str = "deepseek",
    beir_dataset_name: str = None,
    retriever: str = "",
) -> Tuple[Dict, Dict[str, str]]:
    """Load all_eval and neutral_queries for a dataset."""
    dataset = dataset.lower()
    if dataset == "trec2019":
        all_eval, all_queries = load_trec2019_query2doc(model=model, judge=judge, retriever=retriever)
    elif dataset == "trec2020":
        all_eval, all_queries = load_trec2020_query2doc(model=model, judge=judge, retriever=retriever)
    elif dataset == "dlhard":
        all_eval, all_queries = load_dlhard_query2doc(model=model, judge=judge, retriever=retriever)
    elif dataset == "beir":
        if not beir_dataset_name:
            raise ValueError("beir_dataset_name required for dataset='beir'")
        all_eval, all_queries = load_beir_query2doc(
            dataset_name=beir_dataset_name, model=model, judge=judge, retriever=retriever,
        )
    elif dataset == "bright":
        if not beir_dataset_name:
            raise ValueError("beir_dataset_name required for dataset='bright' (e.g. bright-biology)")
        if retriever:
            raise ValueError("retriever-specific BRIGHT loading is not implemented in routellm_infer_evaluate.py")
        all_eval, all_queries = load_bright_query2doc(
            dataset_name=beir_dataset_name, model=model, judge=judge,
        )
    else:
        raise ValueError(f"Unknown dataset: {dataset}")

    neutral_queries = load_neutral_queries(dataset, beir_dataset_name)
    return all_eval, neutral_queries

# ===========================================================================
# Main inference pipeline
# ===========================================================================

def run_inference(
    dataset: str,
    router_dirs: List[str],
    model: str = "Qwen2.5-7B-Instruct",
    judge: str = "deepseek",
    beir_dataset_name: str = None,
    retriever: str = "",
    selection_source: str = None,
    # Embedding options (required for SW / MF routers)
    embedding_model: str = None,
    embedding_batch_size: int = 64,
    embedding_cache_path: str = None,
    # Output
    output_dir: str = None,
    seed: int = 42,
) -> Dict:
    """
    Load pre-trained routers and evaluate on a TREC / BEIR dataset.

    Args:
        dataset: trec2019, trec2020, dlhard, beir
        router_dirs: list of paths to saved router checkpoints
                     (output of save_router / routellm_routers.py --save-dir)
        embedding_model: HuggingFace model name for encoding test queries
                         (must match the model used during training)
        embedding_cache_path: optional .npy cache for test embeddings
    """
    dataset_label = _router_data_basename(dataset, beir_dataset_name)

    # ──────────────────────────────────────────────────────
    # 1. Load evaluation data
    # ──────────────────────────────────────────────────────
    print("=" * 80)
    print(f"[1/4] Loading evaluation data: {dataset_label}")
    print("=" * 80)

    all_eval, neutral_queries = load_dataset(
        dataset, model=model, judge=judge,
        beir_dataset_name=beir_dataset_name, retriever=retriever,
    )
    baselines = compute_baselines(all_eval)
    query_texts = extract_query_texts(all_eval, neutral_queries)
    test_qids = sorted(baselines.keys())
    print(f"  {len(test_qids)} test queries")

    if selection_source:
        print(f"\n[transfer] Scoring saved source selections: {selection_source}")
        if not os.path.exists(selection_source):
            raise FileNotFoundError(selection_source)
        with open(selection_source, "r", encoding="utf-8") as f:
            source_payload = json.load(f)
        source_selections = source_payload.get("selections", {})
        if not isinstance(source_selections, dict):
            raise ValueError(f"Invalid selection source: {selection_source}")

        all_selections: Dict[str, Dict[str, str]] = {
            "Oracle": {qid: baselines[qid]["oracle_method"] for qid in test_qids},
            "SoftOracle (Judge)": {qid: baselines[qid]["judge_method"] for qid in test_qids},
        }
        all_prediction_scores: Dict[str, Dict[str, Dict[str, float]]] = {
            "Oracle": {qid: baselines[qid]["all_scores"] for qid in test_qids},
            "SoftOracle (Judge)": {qid: baselines[qid]["all_judge_scores"] for qid in test_qids},
        }
        for strategy, qid_method in source_selections.items():
            # Oracle and SoftOracle are properties of the target eval data.
            # Never replay stale source copies of these rows.
            if strategy in {"Oracle", "SoftOracle (Judge)", "Worst"}:
                continue
            if not isinstance(qid_method, dict):
                continue
            all_selections[strategy] = qid_method

        display_order = ["Oracle", "SoftOracle (Judge)"]
        display_order.extend(sorted(k for k in all_selections if k.startswith("Router (")))
        display_order.extend(k for k in all_selections if k.startswith("Majority ("))
        display_order.extend(["Random"])
        display_order.extend(k for k in all_selections if k not in set(display_order))

        all_results = []
        for strategy_name in display_order:
            if strategy_name in all_selections:
                all_results.append(score_strategy(
                    strategy_name,
                    all_selections[strategy_name],
                    baselines,
                    test_qids,
                    prediction_scores=all_prediction_scores.get(strategy_name),
                ))

        print_summary_table(all_results, dataset_label)
        print_regret_analysis(all_results)
        print_decision_quality(all_results)
        print_method_distribution(all_results)

        per_method_selections = {
            f"Always-{method}": {qid: method for qid in test_qids}
            for method in METHODS
        }
        method_results = []
        for method in METHODS:
            method_results.append(score_strategy(
                f"Always-{method}",
                per_method_selections[f"Always-{method}"],
                baselines,
                test_qids,
            ))
        method_results.sort(key=lambda x: -x["avg_ndcg"])

        if output_dir:
            os.makedirs(output_dir, exist_ok=True)
            suffix = f"_{retriever}" if retriever else ""
            summary = {
                "dataset": dataset_label,
                "retriever": retriever or "bm25",
                "mode": "transfer_from_selection_source",
                "selection_source": selection_source,
                "source_dataset": source_payload.get("dataset"),
                "n_test": len(test_qids),
                "routers_loaded": [],
                "results": [{k: v for k, v in r.items()} for r in all_results],
                "per_method_baselines": [
                    {"method": r["strategy"], "avg_ndcg": r["avg_ndcg"], "pgr": r["pgr"]}
                    for r in method_results
                ],
            }
            out_path = os.path.join(output_dir, f"infer_eval_{dataset_label}{suffix}.json")
            with open(out_path, "w", encoding="utf-8") as f:
                json.dump(summary, f, indent=2, ensure_ascii=False)
            print(f"\nSaved transfer results → {out_path}")

        return {
            "dataset_label": dataset_label,
            "all_results": all_results,
            "all_selections": all_selections,
            "baselines": baselines,
            "test_qids": test_qids,
        }

    # ──────────────────────────────────────────────────────
    # 2. Load pre-trained routers
    # ──────────────────────────────────────────────────────
    print(f"\n[2/4] Loading {len(router_dirs)} pre-trained router(s)")

    routers = {}
    for rdir in router_dirs:
        rdir = rdir.rstrip("/")
        name = os.path.basename(rdir)
        try:
            routers[name] = load_router(rdir)
        except Exception as e:
            print(f"  [WARN] Could not load {rdir}: {e}")
    print(f"  Loaded: {list(routers.keys())}")

    # ──────────────────────────────────────────────────────
    # 3. Encode test queries
    # ──────────────────────────────────────────────────────
    print(f"\n[3/4] Preparing test query embeddings")

    test_texts = [query_texts.get(qid, "") for qid in test_qids]
    test_embeddings = None

    # Detect which router types need embeddings
    from routellm_routers import SWRankingRouter
    try:
        from routellm_routers import MatrixFactorizationRouter
        needs_emb_types = (SWRankingRouter, MatrixFactorizationRouter)
    except ImportError:
        needs_emb_types = (SWRankingRouter,)

    any_needs_emb = any(isinstance(r, needs_emb_types) for r in routers.values())

    if any_needs_emb:
        if embedding_cache_path and os.path.exists(embedding_cache_path):
            print(f"  Loading cached embeddings: {embedding_cache_path}")
            test_embeddings = np.load(embedding_cache_path)
            if test_embeddings.shape[0] != len(test_qids):
                print(
                    f"  [WARN] Cache size mismatch ({test_embeddings.shape[0]} vs "
                    f"{len(test_qids)}). Re-encoding..."
                )
                test_embeddings = None

        if test_embeddings is None and embedding_model:
            print(f"  Encoding {len(test_texts)} queries with {embedding_model}...")
            encoder = QueryEncoder(model_name=embedding_model)
            test_embeddings = encoder.encode(
                test_texts, batch_size=embedding_batch_size,
            )
            if embedding_cache_path:
                os.makedirs(os.path.dirname(embedding_cache_path) or ".", exist_ok=True)
                np.save(embedding_cache_path, test_embeddings)
                print(f"  Cached → {embedding_cache_path}")

        if test_embeddings is None:
            print(
                "  [WARN] No embeddings available. "
                "SW/MF routers will be skipped. "
                "Pass --embedding-model to encode queries."
            )

        if test_embeddings is not None:
            print(f"  Embeddings shape: {test_embeddings.shape}")
    else:
        print("  No embedding-based routers loaded; skipping encoding.")

    # ──────────────────────────────────────────────────────
    # 4. Inference + Evaluate
    # ──────────────────────────────────────────────────────
    print(f"\n[4/4] Running inference and evaluation")

    qid_to_idx = {qid: i for i, qid in enumerate(test_qids)}

    all_selections: Dict[str, Dict[str, str]] = {}
    all_prediction_scores: Dict[str, Dict[str, Dict[str, float]]] = {}

    # --- Baselines ---

    # Oracle
    all_selections["Oracle"] = {
        qid: baselines[qid]["oracle_method"] for qid in test_qids
    }
    all_prediction_scores["Oracle"] = {
        qid: baselines[qid]["all_scores"] for qid in test_qids
    }

    # SoftOracle (Judge)
    all_selections["SoftOracle (Judge)"] = {
        qid: baselines[qid]["judge_method"] for qid in test_qids
    }
    all_prediction_scores["SoftOracle (Judge)"] = {
        qid: baselines[qid]["all_judge_scores"] for qid in test_qids
    }

    # Majority-class (most frequent oracle method)
    oracle_methods = Counter(
        baselines[qid]["oracle_method"] for qid in test_qids
    )
    majority_method = oracle_methods.most_common(1)[0][0]
    all_selections[f"Majority ({majority_method})"] = {
        qid: majority_method for qid in test_qids
    }

    # Random
    rng = random.Random(seed)
    all_selections["Random"] = {
        qid: rng.choice(METHODS) for qid in test_qids
    }

    # Worst
    all_selections["Worst"] = {
        qid: min(baselines[qid]["all_scores"], key=baselines[qid]["all_scores"].get)
        for qid in test_qids
    }

    # Per-method baselines
    per_method_selections = {
        f"Always-{method}": {qid: method for qid in test_qids}
        for method in METHODS
    }

    # --- Router predictions ---
    for router_name, router in routers.items():
        print(f"  Inferring with '{router_name}'...")
        selections = {}
        score_vectors = {}
        skipped = 0

        for qid in test_qids:
            idx = qid_to_idx[qid]
            query_text = test_texts[idx]

            kwargs = {}
            if isinstance(router, needs_emb_types):
                if test_embeddings is not None:
                    kwargs["query_embedding"] = test_embeddings[idx]
                else:
                    skipped += 1
                    continue

            try:
                method_scores = router.calculate_method_scores(query_text, qid, **kwargs)
                predicted = max(method_scores, key=method_scores.get)
                selections[qid] = predicted
                score_vectors[qid] = method_scores
            except Exception as e:
                print(f"    [WARN] {qid}: {e}")
                skipped += 1

        if skipped:
            print(f"    Skipped {skipped} queries (no embeddings)")
        strategy_name = f"Router ({router_name})"
        all_selections[strategy_name] = selections
        all_prediction_scores[strategy_name] = score_vectors

    # ──────────────────────────────────────────────────────
    # Print results
    # ──────────────────────────────────────────────────────

    display_order = ["Oracle", "SoftOracle (Judge)"]
    for name in routers:
        display_order.append(f"Router ({name})")
    display_order.extend([f"Majority ({majority_method})", "Random", "Worst"])

    all_results = []
    for strategy_name in display_order:
        if strategy_name in all_selections:
            r = score_strategy(
                strategy_name,
                all_selections[strategy_name],
                baselines,
                test_qids,
                prediction_scores=all_prediction_scores.get(strategy_name),
            )
            all_results.append(r)

    print_summary_table(all_results, dataset_label)
    print_regret_analysis(all_results)
    print_decision_quality(all_results)
    print_method_distribution(all_results)

    # Per-method baselines table
    print()
    print("=" * 80)
    print("PER-METHOD BASELINES (always pick this method)")
    print("=" * 80)
    print(f"{'Method':<25} {'Avg nDCG':>10} {'PGR':>8}")
    print("-" * 45)
    method_results = []
    for method in METHODS:
        r = score_strategy(
            f"Always-{method}",
            per_method_selections[f"Always-{method}"],
            baselines,
            test_qids,
        )
        method_results.append(r)
    method_results.sort(key=lambda x: -x["avg_ndcg"])
    for r in method_results:
        print(f"{r['strategy']:<25} {r['avg_ndcg']:>10.4f} {r['pgr']:>8.4f}")

    # Save
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        suffix = f"_{retriever}" if retriever else ""
        summary = {
            "dataset": dataset_label,
            "retriever": retriever or "bm25",
            "mode": "inference",
            "n_test": len(test_qids),
            "routers_loaded": list(routers.keys()),
            "results": [{k: v for k, v in r.items()} for r in all_results],
            "per_method_baselines": [
                {"method": r["strategy"], "avg_ndcg": r["avg_ndcg"], "pgr": r["pgr"]}
                for r in method_results
            ],
        }
        out_path = os.path.join(output_dir, f"infer_eval_{dataset_label}{suffix}.json")
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)
        print(f"\nSaved results → {out_path}")

        # Save per-query selections for every strategy so they can be
        # re-evaluated later against different retrieval models (BGE, SPLADE…)
        # Format: {strategy: {qid: method_name}}
        sel_path = os.path.join(output_dir, f"infer_selections_{dataset_label}{suffix}.json")
        with open(sel_path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "dataset": dataset_label,
                    "n_test": len(test_qids),
                    "selections": {
                        strategy: {qid: method for qid, method in qid_method.items()}
                        for strategy, qid_method in all_selections.items()
                    },
                },
                f, indent=2, ensure_ascii=False,
            )
        print(f"Saved selections → {sel_path}")

    return {
        "dataset_label": dataset_label,
        "all_results": all_results,
        "all_selections": all_selections,
        "baselines": baselines,
        "test_qids": test_qids,
    }


# ===========================================================================
# CLI
# ===========================================================================

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description=(
            "Load pre-trained RouteLLM routers and evaluate on TREC / BEIR datasets. "
            "Routers must be trained first using routellm_routers.py --save-dir."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Step 1: Train on BEIR and save checkpoints
  python routellm_routers.py \\
      --data_dir /path/to/beir_metrics/ \\
      --queries /path/to/queries.json \\
      --embedding_model BAAI/bge-base-en-v1.5 \\
      --save-dir checkpoints/beir/

  # Step 2: Evaluate on TREC 2020
  python infer_evaluate.py \\
      --dataset trec2020 \\
      --router-dir checkpoints/beir/sw_ranking \\
      --router-dir checkpoints/beir/mf \\
      --embedding-model BAAI/bge-base-en-v1.5

  # Evaluate on DL-Hard
  python infer_evaluate.py \\
      --dataset dlhard \\
      --router-dir checkpoints/beir/sw_ranking \\
      --embedding-model BAAI/bge-base-en-v1.5

  # Multiple routers at once
  python infer_evaluate.py \\
      --dataset trec2019 \\
      --router-dir checkpoints/beir/sw_ranking \\
      --router-dir checkpoints/beir/mf \\
      --router-dir checkpoints/beir/bert \\
      --embedding-model BAAI/bge-base-en-v1.5 \\
      --output-dir results/
""",
    )

    # Dataset
    parser.add_argument(
        "--dataset", type=str, required=True,
        help="trec2019, trec2020, dlhard, beir",
    )
    parser.add_argument("--beir-dataset-name", type=str, default=None)
    parser.add_argument("--model", type=str, default="Qwen2.5-7B-Instruct")
    parser.add_argument("--judge", type=str, default="deepseek")
    parser.add_argument(
        "--retriever", type=str, default="", choices=["", "ance", "bge", "splade"],
        help="Retriever-specific eval files to score against. Empty means BM25/default.",
    )
    parser.add_argument(
        "--selection-source", type=str, default=None,
        help="Path to infer_selections_<dataset>.json. When set, score those saved choices against --retriever instead of re-running routers.",
    )

    # Routers (can pass multiple)
    parser.add_argument(
        "--router-dir", type=str, action="append", default=[],
        dest="router_dirs",
        help="Path to saved router checkpoint. Can be specified multiple times.",
    )

    # Embeddings
    parser.add_argument(
        "--embedding-model", type=str, default=None,
        help="HuggingFace model for encoding test queries (must match training).",
    )
    parser.add_argument("--embedding-batch-size", type=int, default=64)
    parser.add_argument(
        "--embedding-cache", type=str, default=None,
        help="Path to save/load test embeddings (.npy)",
    )

    # Output
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()

    if not args.router_dirs and not args.selection_source:
        print(
            "[WARN] No --router-dir specified. "
            "Only Oracle/SoftOracle/Majority/Random baselines will be shown.\n"
        )

    run_inference(
        dataset=args.dataset,
        router_dirs=args.router_dirs,
        model=args.model,
        judge=args.judge,
        beir_dataset_name=args.beir_dataset_name,
        retriever=args.retriever,
        selection_source=args.selection_source,
        embedding_model=args.embedding_model,
        embedding_batch_size=args.embedding_batch_size,
        embedding_cache_path=args.embedding_cache,
        output_dir=args.output_dir,
        seed=args.seed,
    )

# python infer_evaluate.py \
#       --dataset trec2019 \
#       --router-dir checkpoints/beir/sw_ranking \
#       --router-dir checkpoints/beir/mf \
#       --router-dir checkpoints/beir/bert \
#       --embedding-model BAAI/bge-large-en \
#       --output-dir results/

# python infer_evaluate.py --dataset trec2020  --router-dir checkpoints/beir/sw_ranking --router-dir checkpoints/beir/mf --router-dir checkpoints/beir/bert --embedding-model BAAI/bge-large-en

# python infer_evaluate.py       --dataset beir --beir-dataset-name fiqa       --router-dir checkpoints/beir/sw_ranking       --router-dir checkpoints/beir/mf       --router-dir checkpoints/beir/bert       --embedding-model BAAI/bge-large-en       --output-dir results/ > fiqa_router.txt

# python infer_evaluate.py       --dataset beir --beir-dataset-name arguana       --router-dir checkpoints/beir/sw_ranking       --router-dir checkpoints/beir/mf       --router-dir checkpoints/beir/bert       --embedding-model BAAI/bge-large-en       --output-dir results/ > arguana_router.txt

# python infer_evaluate.py       --dataset beir --beir-dataset-name trec-covid       --router-dir checkpoints/beir/sw_ranking       --router-dir checkpoints/beir/mf       --router-dir checkpoints/beir/bert       --embedding-model BAAI/bge-large-en       --output-dir results/ > trec-covid_router.txt

# python infer_evaluate.py       --dataset beir --beir-dataset-name trec-news       --router-dir checkpoints/beir/sw_ranking       --router-dir checkpoints/beir/mf       --router-dir checkpoints/beir/bert       --embedding-model BAAI/bge-large-en       --output-dir results/ > trec-news_router.txt

# python infer_evaluate.py       --dataset beir --beir-dataset-name dbpedia-entity       --router-dir checkpoints/beir/sw_ranking       --router-dir checkpoints/beir/mf       --router-dir checkpoints/beir/bert       --embedding-model BAAI/bge-large-en       --output-dir results/ > dbpedia-entity_router.txt


# python infer_evaluate.py       --dataset beir --beir-dataset-name scifact       --router-dir checkpoints/beir/sw_ranking       --router-dir checkpoints/beir/mf       --router-dir checkpoints/beir/bert       --embedding-model BAAI/bge-large-en       --output-dir results/ > scifact_router.txt


# python infer_evaluate.py --dataset trec2019 --router-dir checkpoints/beir2/sw_ranking --router-dir checkpoints/beir2/mf --router-dir checkpoints/beir2/bert --embedding-model BAAI/bge-large-en --output-dir results/ > trec2019_router_v2.txt
