#!/usr/bin/env python3
"""
QPP-based Router for Query Reformulation Methods
=================================================

Integrates pre- and post-retrieval QPP (Query Performance Prediction) signals
into the existing query reformulation routing pipeline.

Routing strategies
------------------
1. **Post-retrieval QPP router** — for every query, compute QPP signals
   (WIG, NQC, Clarity, SMV, …) on each method's top-k retrieved documents
   and pick whichever reformulation produces the highest signal.
   No new retrieval needed — reuses the existing run files.

2. **Pre-retrieval QPP router (select)** — compute index-based features
   (IDF, SCQ, QS, …) for each reformulated query, then pick the method
   whose reformulation scores highest.  Same selection logic as post-QPP,
   but uses only query text + index statistics (no run files required).

All strategies are compared against the Oracle router (max nDCG@10 per
query) and the best single fixed method.

Usage
-----
# Step 1 – compute & cache QPP scores (slow, run once per dataset/model)
python qpp_router.py --dataset trec2019 --model Qwen2.5-7B-Instruct --mode compute

# Step 2 – evaluate all routing strategies (fast)
python qpp_router.py --dataset trec2019 --model Qwen2.5-7B-Instruct --mode evaluate

# One-shot (compute + evaluate)
python qpp_router.py --dataset trec2019 --model all --mode all

# Skip QPP computation and only compare oracle / best-single baselines
python qpp_router.py --dataset trec2019 --model Qwen2.5-7B-Instruct --mode evaluate --no-qpp

Outputs
-------
* Console table: nDCG@10 for each strategy
* Optional JSON/CSV dump: --save-results /path/to/results.json

New flag: --use-original / --use-reformulated (mutually exclusive)

Default is --use-reformulated (what the code already did). Pass --use-original to force all methods to use the neutral original query text during post-retrieval QPP compute.


# Default: post-retrieval QPP uses each method's reformulated query text
python src/qpp_router.py --dataset trec2019 --model deepseek --mode compute

# Ablation: use original query text for all methods (pre-reformulation behaviour)
python src/qpp_router.py --dataset trec2019 --model deepseek --mode compute \
    --use-original --force

# ANCE TREC-DL evaluation
python src/qpp_router.py --dataset trec2019 --model Qwen2.5-7B-Instruct \
    --mode evaluate --retriever ance

Commands to test all methods on DL + BEIR:
"""


import argparse
import json
import math
import multiprocessing
import os
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from tqdm import tqdm

# ---------------------------------------------------------------------------
# Process-pool worker state
# Each spawned worker process initialises its own LuceneIndexReader once via
# _init_worker().  Top-level functions (_worker_token_lookup, etc.) then use
# it without any cross-process communication overhead.
# Using spawn (not fork) is required because the JVM must not be duplicated.
# ---------------------------------------------------------------------------
_W_IR = None   # set inside each worker by _init_worker()


def _init_worker(index_path: str) -> None:
    """Worker initializer: load the Lucene index once per process."""
    global _W_IR
    from pyserini.index import LuceneIndexReader  # noqa: import inside worker
    p = Path(index_path)
    _W_IR = (LuceneIndexReader(str(p)) if p.is_dir()
              else LuceneIndexReader.from_prebuilt_index(index_path))


_MAX_DID = 100_000  # cap posting-list storage; keeps QS/PMI set ops fast for common terms

def _worker_token_lookup(tok: str) -> tuple:
    """Picklable token-stats worker (uses per-process _W_IR)."""
    did = _t2did(tok, _W_IR)
    v, s = _var(tok, _W_IR)
    df, cf = _W_IR.get_term_counts(tok, analyzer=None)
    # Cap stored doc-ID list so main-process set operations in _qs/PMI are O(_MAX_DID),
    # not O(df) which can be millions for common terms.
    if len(did) > _MAX_DID:
        did = did[:_MAX_DID]
    return tok, did, v, s, int(df), int(cf)


def _worker_query_post_qpp(item: tuple) -> tuple:
    """Picklable per-query post-retrieval QPP worker (uses per-process _W_IR).

    item = (qid, text, ranked_k, full_scores, k_top, has_vectors)
      ranked_k    — top-k_top (docid, score) pairs, used only for Clarity (needs doc vectors)
      full_scores — all scores from the run, used for WIG/NQC/SMV/RSD so corpus_score
                    is a true full-list mean, not the same slice as the top-k mean
    """
    qid, text, ranked_k, full_scores, k_top, has_vectors = item
    toks   = _W_IR.analyze(text)
    pids   = [d for d, _ in ranked_k]
    scores_k = [s for _, s in ranked_k]   # truncated — Clarity only
    if not full_scores:
        return qid, None
    d: dict = {}
    if has_vectors:
        try:
            d["clarity-score-k10"]  = _clarity(_rm1(toks, pids, scores_k, _W_IR, 10),  _W_IR)
            d["clarity-score-k100"] = _clarity(_rm1(toks, pids, scores_k, _W_IR, 100), _W_IR)
        except Exception:
            d["clarity-score-k10"]  = 0.0
            d["clarity-score-k100"] = 0.0
    d["wig-norm-k100"], d["wig-no-norm-k100"] = _wig(toks, full_scores, 100)
    d["nqc-norm-k100"], d["nqc-no-norm-k100"] = _nqc(full_scores, 100)
    d["smv-norm-k100"], d["smv-no-norm-k100"] = _smv(full_scores, 100)
    d["sigma-max"]  = _sigma_max(full_scores)
    d["sigma-x0.5"] = _sigma_x(toks, full_scores, 0.5)
    _, d["RSD"] = _smv(full_scores, min(1000, len(full_scores)))
    return qid, d


def _worker_post_method(item: tuple) -> tuple:
    """
    Picklable per-method post-retrieval QPP worker.

    Runs inside a spawned process that already has _W_IR (its own
    LuceneIndexReader) set by _init_worker().  Loads the run file and
    scores every query for one method sequentially.

    item = (idx, method_queries, trec_path_str, k_top)
    Returns (idx, {qid: {signal: value}})
    """
    idx, method_queries, trec_path_str, k_top = item
    # Re-import load_run_file — safe inside a spawned worker
    run: dict = {}
    with open(trec_path_str) as f:
        from collections import defaultdict as _dd
        _run: dict = _dd(list)
        for line in f:
            parts = line.strip().split()
            if len(parts) < 6:
                continue
            qid, _, docid, _, score, _ = parts[:6]
            _run[qid].append((docid, float(score)))
    for qid, lst in _run.items():
        run[qid] = sorted(lst, key=lambda x: x[1], reverse=True)

    has_vectors = False
    for docs in run.values():
        if docs:
            try:
                _W_IR.get_document_vector(docs[0][0])
                has_vectors = True
            except Exception:
                pass
            break

    items = [
        (qid, text, run[qid][:k_top], [s for _, s in run[qid]], k_top, has_vectors)
        for qid, text in method_queries.items()
        if qid in run
    ]
    results = {}
    for item in items:
        qid, d = _worker_query_post_qpp(item)
        if d is not None:
            results[qid] = d
    return idx, results

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent.parent          # /mnt/data/son/Thesis/t5
UMBRELLA_DIR   = BASE_DIR / "ce_data" / "umbrella_eval"
DATA_DIR       = BASE_DIR / "data"
QPP_CACHE_DIR  = BASE_DIR / "ce_data" / "qpp_cache"
BASELINE_DIR   = BASE_DIR / "baseline_querygym"

# MS MARCO passage index.
# Use the custom index path (built with -storeDocVectors) when available so
# Clarity QPP can access document term vectors.  Falls back to the prebuilt
# index (no doc vectors → Clarity disabled) when the custom index is absent.
_CUSTOM_INDEX  = BASE_DIR.parent.parent / "Thesis" / "data" / "msmarco" / "lucene-index-docvec"
MSMARCO_INDEX  = str(_CUSTOM_INDEX) if _CUSTOM_INDEX.is_dir() else "msmarco-v1-passage"

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
METHOD_MAPPING: Dict[int, str] = {
    0:  "csqe",
    1:  "genqr",
    2:  "genqr_ensemble",
    3:  "lamer",
    4:  "mugi",
    5:  "qa_expand",
    6:  "query2doc_cot",
    7:  "query2doc_fs",
    8:  "query2doc_zs",
    9:  "query2e",
    10: "original",
}
METHOD_INDICES = list(range(11))

METHODS = {"lamer", "mugi", "csqe", "query2doc_cot", "query2doc_fs", "query2doc_zs", "original", "genqr", "qa_expand", "query2e", "genqr_ensemble"}

MODELS = [
    # "Qwen2.5-7B-Instruct", "Qwen2.5-7B-Instruct_1", "Qwen2.5-7B-Instruct_2",
    # "llama70b", "llama70b_1", "llama70b_2",
    "deepseek", "deepseek_1", "deepseek_2",
]
# BEIR runs are reformulation-model–specific for queries but share one retrieval
# index; only Qwen2.5-7B-Instruct has BEIR reformulated queries available.
BEIR_MODELS = ["Qwen2.5-7B-Instruct", "Qwen2.5-7B-Instruct_1", "Qwen2.5-7B-Instruct_2"]

# BEIR dataset names
BEIR_DATASETS = [
    "fiqa", "scifact", "trec-covid", "arguana", "dbpedia-entity", "trec-news",
]

# BRIGHT dataset subsets (hyphens match umbrella_eval dir names)
BRIGHT_DATASETS = [
    "bright-biology", "bright-earth-science", "bright-economics",
    "bright-psychology", "bright-robotics", "bright-stackoverflow",
    "bright-sustainable-living",
]

# Map bright dataset key → data/bright subdirectory (underscores)
BRIGHT_DATA_SUBDIR = {
    "bright-biology":            "biology",
    "bright-earth-science":      "earth_science",
    "bright-economics":          "economics",
    "bright-psychology":         "psychology",
    "bright-robotics":           "robotics",
    "bright-stackoverflow":      "stackoverflow",
    "bright-sustainable-living": "sustainable_living",
}

# Pyserini prebuilt index names for each BEIR dataset.
# Pre-retrieval QPP (IDF, SCQ, etc.) must use the matching corpus index —
# using msmarco-v1-passage for a BEIR dataset gives wrong collection stats.
BEIR_INDEX = {
    "fiqa":          "beir-v1.0.0-fiqa.flat",
    "scifact":       "beir-v1.0.0-scifact.flat",
    "trec-covid":    "beir-v1.0.0-trec-covid.flat",
    "arguana":       "beir-v1.0.0-arguana.flat",
    "dbpedia-entity":"beir-v1.0.0-dbpedia-entity.flat",
    "trec-news":     "beir-v1.0.0-trec-news.flat",
}

def _beir_config(name: str) -> dict:
    return {
        "queries_tsv": str(DATA_DIR / name / "neutral_queries.tsv"),
        "beir":        True,
        "trec_dir":    f"trec_{name}_methods",
        "eval_dir":    f"eval_{name}_methods",
        "index":       BEIR_INDEX.get(name),
    }

def _bright_config(name: str) -> dict:
    data_subdir = BRIGHT_DATA_SUBDIR[name]
    return {
        "queries_tsv": str(DATA_DIR / "bright" / data_subdir / "neutral_queries.tsv"),
        "bright":      True,
        "trec_dir":    f"trec_{name}_methods",
        "eval_dir":    f"eval_{name}_methods",
        "index":       str(DATA_DIR / "bright" / data_subdir / "lucene-index"),
    }

DATASET_CONFIG = {
    "trec2019": {
        "queries_tsv": str(DATA_DIR / "trecdl2019" / "neutral_queries.tsv"),
        "eval_dir":    "eval19_methods",
        "trec_dir":    "trecdl19_methods",
    },
    "trec2020": {
        "queries_tsv": str(DATA_DIR / "trecdl2020" / "neutral_queries.tsv"),
        "eval_dir":    "eval20_methods",
        "trec_dir":    "trecdl20_methods",
    },
    "dlhard": {
        "queries_tsv": str(DATA_DIR / "dlhard" / "neutral_queries.tsv"),
        "eval_dir":    "eval_dlhard_methods",
        "trec_dir":    "trec_dlhard_methods",
    },
    **{name: _beir_config(name) for name in BEIR_DATASETS},
    **{name: _bright_config(name) for name in BRIGHT_DATASETS},
}

DL_DATASETS     = ["trec2019", "trec2020", "dlhard"]
ALL_DATASETS    = DL_DATASETS + BEIR_DATASETS + BRIGHT_DATASETS

RETRIEVERS = ("bm25", "ance", "bge", "splade")
RETRIEVER_FILE_STEMS = {
    "bm25":   {"eval": "eval",        "trec": ""},
    "ance":   {"eval": "ance_eval",   "trec": "ance"},
    "bge":    {"eval": "bge_eval",    "trec": "bge"},
    "splade": {"eval": "splade_eval", "trec": "splade"},
}


def _eval_filename(method_idx: int, retriever: str) -> str:
    stem = RETRIEVER_FILE_STEMS[retriever]["eval"]
    return f"{stem}_{method_idx:04d}.json"


def _trec_filename(method_idx: int, retriever: str) -> str:
    stem = RETRIEVER_FILE_STEMS[retriever]["trec"]
    return f"{method_idx:04d}.trec" if not stem else f"{stem}_{method_idx:04d}.trec"

# Post-retrieval QPP signals used for routing.
# Key = short name used in the results table, value = column name in the
# internal per-query dict returned by compute_post_retrieval_qpp().
POST_QPP_SIGNALS = {
    "WIG":              "wig-norm-k100",
    "NQC":              "nqc-norm-k100",
    "Clarity":          "clarity-score-k100",
    "SMV":              "smv-norm-k100",
    "RSD":              "RSD",
    "sigma-max":        "sigma-max",
    "sigma-0.5":        "sigma-x0.5",
    # Neural QPP (loaded from pre-computed files, not computed inline)
    # @1 = top-1 doc only; Mean@k = mean over top-k; W@10 = nDCG-weighted mean
    "BERT-CE@1":        "bert_qpp_cross_encoder",
    "BERT-CE-Mean@3":   "bert_ce_mean3",
    "BERT-CE-Mean@5":   "bert_ce_mean5",
    "BERT-CE-Mean@10":  "bert_ce_mean10",
    "BERT-CE-W@10":     "bert_ce_weighted10",
    "BERT-BI@1":        "bert_qpp_bi_encoder",
    "BERT-BI-Mean@3":   "bert_bi_mean3",
    "BERT-BI-Mean@5":   "bert_bi_mean5",
    "BERT-BI-Mean@10":  "bert_bi_mean10",
    "BERT-BI-W@10":     "bert_bi_weighted10",
    # DM is an adaptation of the archive method
    "DM-adapt":         "dm_score",
}


# ===========================================================================
# QPP metric functions  (replicated from run_qpp_querygym.py to keep this
# script self-contained; all credit to the original QPP implementation)
# ===========================================================================

def _idf(term, ir):
    df, _ = ir.get_term_counts(term, analyzer=None)
    if df == 0:
        return 0.0
    return math.log2(ir.stats()["documents"] / df)


def _scq(term, ir):
    _, cf = ir.get_term_counts(term, analyzer=None)
    if cf == 0:
        return 0.0
    return (1 + math.log2(cf)) * _idf(term, ir)


def _ictf(term, ir):
    _, cf = ir.get_term_counts(term, analyzer=None)
    if cf == 0:
        return 0.0
    return math.log2(ir.stats()["total_terms"] / cf)


def _t2did(term, ir):
    pl = ir.get_postings_list(term, analyzer=None)
    return [] if pl is None else [p.docid for p in pl]


def _qs(qtokens, qtoken2did, ir):
    union = set()
    for t in qtokens:
        union |= set(qtoken2did.get(t, []))
    n = len(union)
    N = ir.stats()["documents"]
    if n == 0:
        return 0.0
    return -math.log2(n / N)


def _var(term, ir):
    pl = ir.get_postings_list(term, analyzer=None)
    if pl is None:
        return 0.0, 0.0
    tf = np.array([p.tf for p in pl])
    tfidf = np.log2(1 + tf) * _idf(term, ir)
    return float(np.var(tfidf)), float(np.std(tfidf))


def _rm1(qtokens, pid_list, score_list, ir, k, mu=1000):
    k = min(k, len(pid_list))
    if k == 0:
        return np.array([], dtype=[("tokens", object), ("token_scores", np.float32)])
    V = []
    doc_len = np.zeros(k)
    for i, pid in enumerate(pid_list[:k]):
        dv = ir.get_document_vector(pid)
        if dv:
            V += list(dv.keys())
            doc_len[i] = sum(dv.values())
    V = list(set(V))
    if not V:
        return np.array([], dtype=[("tokens", object), ("token_scores", np.float32)])
    mat = np.zeros((k, len(V)))
    for i, pid in enumerate(pid_list[:k]):
        dv = ir.get_document_vector(pid) or {}
        for tok, cnt in dv.items():
            if tok in V:
                mat[i, V.index(tok)] = cnt
    sl = np.array(score_list[:k])
    denom = doc_len.copy()
    denom[denom == 0] = 1.0
    p_w_q = (sl / denom) @ mat
    p_w_q /= sl.sum() if sl.sum() > 0 else 1.0
    rm1 = np.array(
        list(zip(V, p_w_q.tolist())),
        dtype=[("tokens", object), ("token_scores", np.float32)],
    )
    return np.sort(rm1, order="token_scores")[::-1]


def _clarity(rm1, ir, term_num=100):
    if len(rm1) == 0:
        return 0.0
    rm1_cut = rm1[:term_num]
    p_w_q = rm1_cut["token_scores"] / (rm1_cut["token_scores"].sum() or 1.0)
    total = ir.stats()["total_terms"]
    p_t_D = np.array(
        [ir.get_term_counts(t, analyzer=None)[1] / total for t in rm1_cut["tokens"]]
    )
    p_t_D[p_t_D == 0] = 1e-12
    return float(np.dot(p_w_q, np.log(p_w_q / p_t_D)))


def _wig(qtokens, scores, k):
    if not scores:
        return 0.0, 0.0
    k = min(k, len(scores))
    corpus = float(np.mean(scores))
    ql = max(len(qtokens), 1)
    norm    = (float(np.mean(scores[:k])) - corpus) / math.sqrt(ql)
    no_norm = float(np.mean(scores[:k])) / math.sqrt(ql)
    return norm, no_norm


def _nqc(scores, k):
    if not scores:
        return 0.0, 0.0
    k = min(k, len(scores))
    corpus = float(np.mean(scores)) or 1e-12
    norm    = float(np.std(scores[:k])) / corpus
    no_norm = float(np.std(scores[:k]))
    return norm, no_norm


def _smv(scores, k):
    if not scores:
        return 0.0, 0.0
    k = min(k, len(scores))
    corpus = float(np.mean(scores)) or 1e-12
    mu = float(np.mean(scores[:k])) or 1e-12
    arr = np.array(scores[:k])
    smv_no = float(np.mean(arr * np.abs(np.log(arr / mu + 1e-12))))
    smv_norm = smv_no / corpus
    return smv_norm, smv_no


def _sigma_max(scores):
    """Maximum std dev across expanding prefixes of the ranked list."""
    if not scores:
        return 0.0
    max_std = 0.0
    buf = []
    for s in scores:
        buf.append(s)
        cur = float(np.std(buf))
        if cur > max_std:
            max_std = cur
    return max_std


def _sigma_x(qtokens, scores, x=0.5):
    """Std dev of scores >= x * top score, normalised by sqrt(ql)."""
    if not scores:
        return 0.0
    top = scores[0]
    filtered = [s for s in scores if s >= top * x]
    if not filtered:
        return 0.0
    ql = max(len(qtokens), 1)
    return float(np.std(filtered)) / math.sqrt(ql)


# ===========================================================================
# Data loading helpers
# ===========================================================================

def load_queries(dataset: str) -> Dict[str, str]:
    """Return {qid: query_text} from neutral_queries.tsv."""
    path = DATASET_CONFIG[dataset]["queries_tsv"]
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Queries file not found: {path}")
    out: Dict[str, str] = {}
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split("\t", maxsplit=1)
            if len(parts) == 2:
                out[str(parts[0])] = parts[1]
    return out


def load_run_file(trec_path: str) -> Dict[str, List[Tuple[str, float]]]:
    """
    Load a TREC run file.
    Returns {qid: [(docid, score), ...]} sorted by score descending.
    """
    run: Dict[str, List[Tuple[str, float]]] = defaultdict(list)
    with open(trec_path) as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 6:
                continue
            qid, _, docid, _, score, _ = parts[:6]
            run[qid].append((docid, float(score)))
    for qid in run:
        run[qid].sort(key=lambda x: x[1], reverse=True)
    return dict(run)


EVAL_METRICS = ["nDCG10", "mAP", "Recall1000"]
SELECTION_ANALYSIS_METRICS = [
    "entropy",
    "sel_acc_pct",
    "near_oracle_pct",
    "mean_regret",
    "gap_close_pct",
    "pairwise_accuracy",
    "pearson",
    "kendall",
    "spearman",
    "help_pct",
    "tie_pct",
    "hurt_pct",
]


# ---------------------------------------------------------------------------
# Dataset helpers (umbrella_eval/{model}/...)
# ---------------------------------------------------------------------------

def _eval_dir(dataset: str, model: str) -> Path:
    """Return the directory containing eval JSON files.

    Always model-specific: umbrella_eval/{model}/{eval_dir}
    Falls back to dl_beir if the model dir doesn't exist (legacy behaviour).
    """
    cfg = DATASET_CONFIG[dataset]
    model_path = UMBRELLA_DIR / model / cfg["eval_dir"]
    if cfg.get("beir") and not model_path.exists():
        return UMBRELLA_DIR / "dl_beir" / cfg["eval_dir"]
    return model_path


def _trec_dir(dataset: str, model: str) -> Path:
    """Return the directory containing TREC run files.

    Always model-specific: umbrella_eval/{model}/{trec_dir}
    Falls back to dl_beir if the model dir doesn't exist (legacy behaviour).
    """
    cfg = DATASET_CONFIG[dataset]
    model_path = UMBRELLA_DIR / model / cfg["trec_dir"]
    if cfg.get("beir") and not model_path.exists():
        return UMBRELLA_DIR / "dl_beir" / cfg["trec_dir"]
    return model_path


# ---------------------------------------------------------------------------
# Unified loaders
# ---------------------------------------------------------------------------

def load_eval_scores(
    dataset: str, model: str, retriever: str = "bm25"
) -> Dict[int, Dict[str, Dict[str, float]]]:
    """
    Load per-query eval metrics for each method from umbrella_eval.

    DL datasets:   umbrella_eval/{model}/{eval_dir}/{retriever-specific eval file}
    BEIR datasets: umbrella_eval/dl_beir/{eval_dir}/{retriever-specific eval file}

    Returns: {method_idx: {qid: {nDCG10, mAP, Recall1000}}}
    """
    eval_d = _eval_dir(dataset, model)
    scores: Dict[int, Dict[str, Dict[str, float]]] = {}
    for idx in METHOD_INDICES:
        path = eval_d / _eval_filename(idx, retriever)
        if not path.is_file():
            continue
        with open(path) as f:
            data = json.load(f)
        scores[idx] = {
            qid: {m: float(rec.get(m) or 0.0) for m in EVAL_METRICS}
            for qid, rec in data.items()
        }
    return scores


def _ndcg(eval_scores: Dict[int, Dict[str, Dict[str, float]]], idx: int, qid: str) -> float:
    """Extract nDCG@10 for a single (method, query) pair."""
    return eval_scores.get(idx, {}).get(qid, {}).get("nDCG10", 0.0)


def _trec_path(
    dataset: str, model: str, method_idx: int, retriever: str = "bm25"
) -> Optional[Path]:
    """Return path to a method's TREC run file, or None if not found."""
    p = _trec_dir(dataset, model) / _trec_filename(method_idx, retriever)
    return p if p.is_file() else None


def load_reformulated_queries(
    dataset: str,
    model: str,
    method_idx: int,
    fallback_queries: Dict[str, str],
) -> Dict[str, str]:
    """
    Load reformulated query text for a specific method.

    For method 10 (original) or if the TSV is missing, falls back to the
    original neutral queries.  Used by post-retrieval QPP so that each
    method's QPP signals are computed against the actual query text that
    produced its run.
    """
    method_name = METHOD_MAPPING[method_idx]
    if method_name == "original":
        return fallback_queries

    # Map dataset key to baseline_querygym subdirectory name
    ds_subdir_map = {
        "trec2019": "2019",
        "trec2020": "2020",
        "dlhard":   "dlhard",
    }
    # BEIR datasets use their own name as subdir
    ds_subdir = ds_subdir_map.get(dataset, dataset)

    tsv_path = (
        BASELINE_DIR / model / method_name / ds_subdir
        / "queries" / "reformulated_queries.tsv"
    )
    if not tsv_path.is_file():
        return fallback_queries

    out: Dict[str, str] = {}
    try:
        import pandas as pd
        df = pd.read_csv(str(tsv_path), sep="\t", header=None, names=["qid", "query"],
                         dtype={"qid": str})
        for _, row in df.iterrows():
            out[str(row["qid"])] = str(row["query"])
    except Exception:
        return fallback_queries
    return out if out else fallback_queries


# ===========================================================================
# QPP computation
# ===========================================================================

def _build_token_stats(
    tokens: set, index_reader, workers: int = 1, index_path: Optional[str] = None
) -> tuple:
    """
    Build posting/variance lookup tables for a set of tokens.

    When workers > 1 and index_path is provided, token lookups run in a
    multiprocessing pool (spawned processes, each with their own JVM/index)
    so Java calls are truly parallel.  Falls back to sequential otherwise.

    Returns: (qtoken2did, qtoken2var, qtoken2std)
    """
    token_list = list(tokens)
    qtoken2did: Dict[str, list] = {}
    qtoken2var: Dict[str, float] = {}
    qtoken2std: Dict[str, float] = {}
    qtoken2df: Dict[str, int] = {}
    qtoken2cf: Dict[str, int] = {}

    if workers > 1 and index_path is not None:
        ctx = multiprocessing.get_context("spawn")
        with ctx.Pool(
            processes=workers,
            initializer=_init_worker,
            initargs=(index_path,),
        ) as pool:
            for tok, did, v, s, df, cf in tqdm(
                pool.imap_unordered(_worker_token_lookup, token_list, chunksize=20),
                total=len(token_list),
                desc="Pre-QPP: token stats",
                leave=True,
            ):
                qtoken2did[tok] = did
                qtoken2var[tok] = v
                qtoken2std[tok] = s
                qtoken2df[tok] = df
                qtoken2cf[tok] = cf
    else:
        for tok in tqdm(token_list, desc="Pre-QPP: token stats", leave=False):
            qtoken2did[tok] = _t2did(tok, index_reader)
            v, s = _var(tok, index_reader)
            qtoken2var[tok] = v
            qtoken2std[tok] = s
            df, cf = index_reader.get_term_counts(tok, analyzer=None)
            qtoken2df[tok] = int(df)
            qtoken2cf[tok] = int(cf)

    return qtoken2did, qtoken2var, qtoken2std, qtoken2df, qtoken2cf


def _score_queries_pre_qpp(
    tokenised: Dict[str, List[str]],
    qtoken2did: Dict[str, list],
    qtoken2var: Dict[str, float],
    qtoken2std: Dict[str, float],
    qtoken2df: Dict[str, int],
    qtoken2cf: Dict[str, int],
    index_reader,
) -> Dict[str, Dict[str, float]]:
    """Score a set of pre-tokenised queries given pre-built token stat tables.

    Uses pre-computed df/cf/did/var/std lookups to avoid any live Java calls
    during scoring (the hot loop).  index_reader is only used for stats().
    """
    from collections import Counter as _Counter
    stats = index_reader.stats()
    N_docs = stats["documents"]
    total_terms = stats["total_terms"]

    # Pre-compute per-token IDF / SCQ / ICTF from cached df/cf (no Java calls).
    def _idf_cached(t):
        df = qtoken2df.get(t, 0)
        return 0.0 if df == 0 else math.log2(N_docs / df)

    def _scq_cached(t):
        cf = qtoken2cf.get(t, 0)
        return 0.0 if cf == 0 else (1 + math.log2(cf)) * _idf_cached(t)

    def _ictf_cached(t):
        cf = qtoken2cf.get(t, 0)
        return 0.0 if cf == 0 else math.log2(total_terms / cf)

    results: Dict[str, Dict[str, float]] = {}
    for qid, toks in tqdm(tokenised.items(), desc="  queries", leave=False):
        if not toks:
            continue
        d: Dict[str, float] = {}
        d["ql"]       = len(toks)
        # Inline QS: reuse cached N_docs, no extra ir.stats() call.
        _union: set = set()
        for _t in toks:
            _union |= set(qtoken2did.get(_t, []))
        _n = len(_union)
        d["QS"] = -math.log2(_n / N_docs) if _n > 0 else 0.0
        idfs = [_idf_cached(t) for t in toks]
        d["IDF-avg"]  = float(np.mean(idfs))
        d["IDF-max"]  = float(max(idfs))
        d["IDF-sum"]  = float(sum(idfs))
        d["IDF-std"]  = float(np.std(idfs))
        scqs = [_scq_cached(t) for t in toks]
        d["SCQ-avg"]  = float(np.mean(scqs))
        d["SCQ-max"]  = float(max(scqs))
        d["SCQ-sum"]  = float(sum(scqs))
        ictfs = [_ictf_cached(t) for t in toks]
        d["avgICTF"]  = float(np.mean(ictfs))
        d["SCS-1"]    = math.log2(1 / len(toks)) + d["avgICTF"]
        qtf = _Counter(toks)
        ql = len(toks)
        scs2 = 0.0
        for t in toks:
            pml = qtf[t] / ql
            cf = qtoken2cf.get(t, 0)
            pcoll = cf / total_terms if total_terms else 1e-12
            if pcoll > 0:
                scs2 += pml * math.log2(pml / pcoll)
        d["SCS-2"]       = scs2
        vars_ = [qtoken2var.get(t, 0.0) for t in toks]
        d["VAR-var-avg"] = float(np.mean(vars_))
        d["VAR-var-max"] = float(max(vars_)) if vars_ else 0.0
        d["VAR-var-sum"] = float(sum(vars_))
        stds_ = [qtoken2std.get(t, 0.0) for t in toks]
        d["VAR-std-avg"] = float(np.mean(stds_))
        d["VAR-std-max"] = float(max(stds_)) if stds_ else 0.0
        d["VAR-std-sum"] = float(sum(stds_))
        # PMI skipped for now — too slow for long reformulated queries.
        d["PMI-avg"] = d["PMI-max"] = d["PMI-sum"] = 0.0
        results[qid] = d
    return results


def compute_pre_retrieval_qpp(
    queries: Dict[str, str],
    index_reader,
    workers: int = 1,
    index_path: Optional[str] = None,
) -> Dict[str, Dict[str, float]]:
    """
    Compute pre-retrieval QPP features for a set of queries.

    Returns: {qid: {feature: value}}
    """
    tokenised: Dict[str, List[str]] = {
        qid: index_reader.analyze(text) for qid, text in queries.items()
    }
    all_tokens: set = {t for toks in tokenised.values() for t in toks}
    qtoken2did, qtoken2var, qtoken2std, qtoken2df, qtoken2cf = _build_token_stats(
        all_tokens, index_reader, workers=workers, index_path=index_path
    )
    return _score_queries_pre_qpp(tokenised, qtoken2did, qtoken2var, qtoken2std, qtoken2df, qtoken2cf, index_reader)


def compute_pre_retrieval_qpp_all_methods(
    queries_per_method: Dict[int, Dict[str, str]],
    index_reader,
    workers: int = 1,
    index_path: Optional[str] = None,
) -> Dict[int, Dict[str, Dict[str, float]]]:
    """
    Compute pre-retrieval QPP for multiple query sets (one per method) sharing
    a single token-stats pass.  This is ~11× faster than calling
    compute_pre_retrieval_qpp() once per method because _t2did() and _var()
    are only called once per unique token across all methods.  Token lookups
    within that shared pass run in a process pool when workers > 1.

    Returns: {method_idx: {qid: {feature: value}}}
    """
    tokenised_per_method: Dict[int, Dict[str, List[str]]] = {}
    all_tokens: set = set()
    for idx, queries in queries_per_method.items():
        tok_map = {qid: index_reader.analyze(text) for qid, text in queries.items()}
        tokenised_per_method[idx] = tok_map
        for toks in tok_map.values():
            all_tokens.update(toks)

    qtoken2did, qtoken2var, qtoken2std, qtoken2df, qtoken2cf = _build_token_stats(
        all_tokens, index_reader, workers=workers, index_path=index_path
    )

    results: Dict[int, Dict[str, Dict[str, float]]] = {}
    method_list = list(tokenised_per_method.items())
    for idx, tok_map in tqdm(method_list, desc="Pre-QPP: scoring methods"):
        results[idx] = _score_queries_pre_qpp(
            tok_map, qtoken2did, qtoken2var, qtoken2std, qtoken2df, qtoken2cf, index_reader
        )
    return results




def _check_doc_vectors(index_reader, sample_run: Dict[str, List[Tuple[str, float]]]) -> bool:
    """Check whether the index stores document vectors (needed for Clarity/RM1)."""
    for qid, docs in sample_run.items():
        if docs:
            try:
                index_reader.get_document_vector(docs[0][0])
                return True
            except Exception:
                return False
    return False


def compute_post_retrieval_qpp(
    queries: Dict[str, str],
    run: Dict[str, List[Tuple[str, float]]],
    index_reader,
    k_top: int = 100,
    workers: int = 1,
    index_path: Optional[str] = None,
) -> Dict[str, Dict[str, float]]:
    """
    Compute post-retrieval QPP signals for one method's run.

    WIG, NQC, SMV only need retrieval scores (always available).
    Clarity needs document vectors in the index — skipped if unavailable.

    When workers > 1 and index_path is provided, per-query scoring runs in a
    process pool (each worker has its own JVM/index — true parallelism).

    Returns: {qid: {signal_name: value}}
    """
    has_vectors = _check_doc_vectors(index_reader, run)
    if not has_vectors:
        print("    [info] Index lacks stored doc vectors — skipping Clarity, using score-based QPP only")

    items = [
        (qid, text, run[qid][:k_top], [s for _, s in run[qid]], k_top, has_vectors)
        for qid, text in queries.items()
        if qid in run
    ]
    results: Dict[str, Dict[str, float]] = {}

    if workers > 1 and index_path is not None:
        ctx = multiprocessing.get_context("spawn")
        with ctx.Pool(
            processes=workers,
            initializer=_init_worker,
            initargs=(index_path,),
        ) as pool:
            for qid, d in tqdm(
                pool.imap_unordered(_worker_query_post_qpp, items, chunksize=4),
                total=len(items),
                desc="Post-QPP",
                leave=False,
            ):
                if d is not None:
                    results[qid] = d
    else:
        for item in tqdm(items, desc="Post-QPP", leave=False):
            qid, text, ranked_k, full_scores, _, _ = item
            toks     = index_reader.analyze(text)
            pids     = [d2 for d2, _ in ranked_k]
            scores_k = [s  for _,  s in ranked_k]
            if not full_scores:
                continue
            d: Dict[str, float] = {}
            if has_vectors:
                try:
                    d["clarity-score-k10"]  = _clarity(_rm1(toks, pids, scores_k, index_reader, 10),  index_reader)
                    d["clarity-score-k100"] = _clarity(_rm1(toks, pids, scores_k, index_reader, 100), index_reader)
                except Exception:
                    d["clarity-score-k10"]  = 0.0
                    d["clarity-score-k100"] = 0.0
            d["wig-norm-k100"], d["wig-no-norm-k100"] = _wig(toks, full_scores, 100)
            d["nqc-norm-k100"], d["nqc-no-norm-k100"] = _nqc(full_scores, 100)
            d["smv-norm-k100"], d["smv-no-norm-k100"] = _smv(full_scores, 100)
            d["sigma-max"]  = _sigma_max(full_scores)
            d["sigma-x0.5"] = _sigma_x(toks, full_scores, 0.5)
            _, d["RSD"] = _smv(full_scores, min(1000, len(full_scores)))
            results[qid] = d
    return results


# ===========================================================================
# Cache helpers
# ===========================================================================

def _cache_dir(dataset: str, model: str, retriever: str = "bm25") -> Path:
    # Keep the legacy BM25 cache layout untouched. Non-BM25 retrievers get
    # their own namespace so post-retrieval / neural caches never collide.
    if retriever == "bm25":
        d = QPP_CACHE_DIR / dataset / model
    else:
        d = QPP_CACHE_DIR / retriever / dataset / model
    d.mkdir(parents=True, exist_ok=True)
    return d


def _cache_path(
    dataset: str,
    model: str,
    kind: str,
    method_idx: int = 0,
    retriever: str = "bm25",
) -> Path:
    d = _cache_dir(dataset, model, retriever)
    if kind == "pre":
        return d / f"pre_qpp_{method_idx:04d}.json"
    return d / f"post_qpp_{method_idx:04d}.json"


def _save_cache(path: Path, data: dict) -> None:
    with open(path, "w") as f:
        json.dump(data, f)


def _load_cache(path: Path) -> Optional[dict]:
    if not path.is_file():
        return None
    try:
        with open(path) as f:
            return json.load(f)
    except json.JSONDecodeError:
        print(f"[warn] Corrupt cache file (truncated write?), deleting: {path}")
        path.unlink()
        return None


# ===========================================================================
# Neural QPP: BERT QPP (post-retrieval) + RV pre-retrieval
# These require transformer models/embeddings and are triggered by --neural-qpp.
# ===========================================================================

BERTQPP_DIR = BASE_DIR / "AlphaIR" / "archive" / "QPP-4-RAG" / "BERTQPP"
MSMARCO_INDEX_NAME = MSMARCO_INDEX  # shared with main index constant


def compute_bert_qpp(
    queries: Dict[str, str],
    run: Dict[str, List[Tuple[str, float]]],
    ce_model_path: Optional[str] = None,
    bi_model_path: Optional[str] = None,
    index_name: Optional[str] = None,
    device: str = "cuda",
) -> Dict[str, Dict[str, float]]:
    """
    Compute BERT-QPP scores (cross-encoder and/or bi-encoder).

    For each query, takes the top-1 retrieved document, retrieves its text
    from the Pyserini index, and scores (query, doc) with the BERT QPP model.

    index_name: Pyserini index name or local path for the dataset corpus.
                Defaults to MSMARCO_INDEX (MS MARCO passages).  Must be the
                correct corpus index for the dataset being processed.

    Requires: sentence-transformers, pyserini LuceneSearcher
    """
    from pyserini.search.lucene import LuceneSearcher

    _idx = index_name or MSMARCO_INDEX_NAME
    searcher = (LuceneSearcher(_idx) if Path(_idx).is_dir()
                else LuceneSearcher.from_prebuilt_index(_idx))

    ce_model, bi_model = None, None
    if ce_model_path:
        from sentence_transformers.cross_encoder import CrossEncoder
        ce_model = CrossEncoder(ce_model_path, num_labels=1, device=device)
    if bi_model_path:
        from sentence_transformers import SentenceTransformer
        bi_model = SentenceTransformer(bi_model_path, device=device)

    # nDCG-style rank weights: w_i = 1/log2(i+1), i is 1-indexed
    _K_MAX = 10
    _rank_weights = np.array([1.0 / np.log2(i + 1) for i in range(1, _K_MAX + 1)])
    _rank_weights_norm = _rank_weights / _rank_weights.sum()

    def _doc_text(docid: str) -> str:
        doc = searcher.doc(docid)
        if not doc or not doc.raw():
            return ""
        dd = json.loads(doc.raw())
        title = dd.get("title", "")
        body = dd.get("text") or dd.get("segment") or dd.get("contents", "")
        return (title + " " + body).strip() if title else body

    def _agg(scores: List[float]) -> Dict[str, float]:
        """Return @1, Mean@3, Mean@5, Mean@10, W@10 from a list of up to 10 scores.
        All values are cast to Python float to ensure JSON serializability."""
        out: Dict[str, float] = {}
        n = len(scores)
        if n == 0:
            return out
        out["@1"] = float(scores[0])
        for k in (3, 5, 10):
            if n >= k:
                out[f"mean{k}"] = float(np.mean(scores[:k]))
        if n >= _K_MAX:
            out["w10"] = float(np.dot(scores[:_K_MAX], _rank_weights_norm))
        return out

    results: Dict[str, Dict[str, float]] = {}
    for qid, qtext in tqdm(queries.items(), desc="BERT-QPP", leave=False):
        if qid not in run or not run[qid]:
            continue

        # Fetch up to K_MAX doc texts
        top_docs = run[qid][:_K_MAX]
        doc_texts = [_doc_text(docid) for docid, _ in top_docs]
        doc_texts = [t for t in doc_texts if t]  # drop empty
        if not doc_texts:
            continue

        d: Dict[str, float] = {}

        if ce_model is not None:
            try:
                pairs = [[qtext, t] for t in doc_texts]
                scores_ce = [float(s) for s in ce_model.predict(pairs)]
                for suffix, val in _agg(scores_ce).items():
                    if suffix == "@1":
                        d["bert_qpp_cross_encoder"] = val
                    elif suffix.startswith("mean"):
                        d[f"bert_ce_mean{suffix[4:]}"] = val
                    elif suffix == "w10":
                        d["bert_ce_weighted10"] = val
            except Exception:
                pass

        if bi_model is not None:
            try:
                q_emb = bi_model.encode(qtext, convert_to_tensor=False)
                d_embs = bi_model.encode(doc_texts, convert_to_tensor=False)
                q_norm = q_emb / (np.linalg.norm(q_emb) + 1e-12)
                d_norms = d_embs / (np.linalg.norm(d_embs, axis=1, keepdims=True) + 1e-12)
                scores_bi = [float(v) for v in d_norms @ q_norm]
                for suffix, val in _agg(scores_bi).items():
                    if suffix == "@1":
                        d["bert_qpp_bi_encoder"] = val
                    elif suffix.startswith("mean"):
                        d[f"bert_bi_mean{suffix[4:]}"] = val
                    elif suffix == "w10":
                        d["bert_bi_weighted10"] = val
            except Exception:
                pass

        if d:
            results[qid] = d
    return results


def compute_rv_pre_all_methods(
    queries_per_method: Dict[int, Dict[str, str]],
    bert_model_name: str = "bert-base-uncased",
    e5_model_name: str = "intfloat/e5-base-v2",
    device: str = "cuda",
    use_e5: bool = True,
) -> Dict[int, Dict[str, Dict[str, float]]]:
    """
    Compute Reciprocal Volume (RV) as a pre-retrieval QPP signal.

    Matches compute_rv_scores.py from the archive (QPP-4-RAG/querygym).

    For each query, all methods' reformulations are embedded with BERT and/or E5.
    For each method, RV is computed using that method's reformulation as anchor
    and all other methods' reformulations as the "document" set.  A tight cluster
    (small hypercube volume) → large RV → the reformulation is central / typical.

    This is a pre-retrieval signal — no run file is needed.

    Returns: {method_idx: {qid: {"rv_bert": float, "rv_e5": float}}}

    Requires: transformers, (optional) sentence-transformers for E5
    """
    from transformers import BertTokenizer, BertModel
    import torch

    tokenizer = BertTokenizer.from_pretrained(bert_model_name)
    bert = BertModel.from_pretrained(bert_model_name)
    bert.to(device)
    bert.eval()

    e5_model = None
    if use_e5:
        try:
            from sentence_transformers import SentenceTransformer
            e5_model = SentenceTransformer(e5_model_name, device=device)
            print(f"[RV-pre] E5 model loaded: {e5_model_name}")
        except Exception as exc:
            print(f"[RV-pre] Could not load E5 model ({e5_model_name}): {exc} — using BERT only")

    def _bert_embed(texts: List[str], batch_size: int = 32) -> np.ndarray:
        parts = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            enc = {k: v.to(device) for k, v in
                   tokenizer(batch, return_tensors="pt", padding=True,
                             truncation=True, max_length=512).items()}
            with torch.no_grad():
                embs = bert(**enc).last_hidden_state.mean(dim=1).cpu().numpy()
            parts.append(embs)
        return np.vstack(parts)

    def _rv(anchor: np.ndarray, others: np.ndarray) -> Optional[float]:
        """Reciprocal Volume of the hypercube spanned by anchor + others."""
        combined = np.vstack([anchor[None], others])
        sides = np.max(combined, axis=0) - np.min(combined, axis=0)
        sides = np.maximum(sides, 1e-10)
        log_sum = float(np.sum(np.log(sides)))
        if log_sum == 0 or not np.isfinite(log_sum):
            return None
        return -1.0 / log_sum

    # Collect all qids present in at least two methods
    all_qids: set = set()
    for q in queries_per_method.values():
        all_qids.update(q.keys())

    results: Dict[int, Dict[str, Dict[str, float]]] = {
        idx: {} for idx in queries_per_method
    }

    for qid in tqdm(all_qids, desc="RV-pre: queries", leave=False):
        # Gather (method_idx, text) pairs for this query
        method_texts: List[Tuple[int, str]] = [
            (idx, queries_per_method[idx][qid])
            for idx in queries_per_method
            if qid in queries_per_method[idx]
        ]
        if len(method_texts) < 2:
            continue  # need at least two reformulations to define a volume

        texts = [t for _, t in method_texts]
        indices = [i for i, _ in method_texts]

        try:
            bert_embs = _bert_embed(texts)
        except Exception:
            continue

        e5_embs: Optional[np.ndarray] = None
        if e5_model is not None:
            try:
                e5_embs = e5_model.encode(
                    texts, batch_size=32,
                    convert_to_numpy=True, show_progress_bar=False
                )
            except Exception:
                pass

        for pos, idx in enumerate(indices):
            d: Dict[str, float] = {}
            others_bert = np.delete(bert_embs, pos, axis=0)
            rv_b = _rv(bert_embs[pos], others_bert)
            if rv_b is not None:
                d["rv_bert"] = rv_b
            if e5_embs is not None:
                others_e5 = np.delete(e5_embs, pos, axis=0)
                rv_e = _rv(e5_embs[pos], others_e5)
                if rv_e is not None:
                    d["rv_e5"] = rv_e
            if d:
                results[idx][qid] = d

    return results




# ===========================================================================
# Compute phase
# ===========================================================================

def run_compute(
    dataset: str,
    model: str,
    force: bool = False,
    gpu: bool = False,
    use_reformulated: bool = True,
    device: str = "cuda",
    workers: int = 4,
    retriever: str = "bm25",
) -> None:
    """Compute and cache pre- and post-retrieval QPP scores.

    With --neural-qpp, also computes BERT QPP and RV pre-retrieval (requires
    transformers, sentence-transformers).  Use --device to select the torch device.

    use_reformulated: if True (default), post-retrieval QPP loads the
    reformulated query text for each method.  If False, original queries are
    used for all methods (reproduces pre-reformulated-query behaviour).
    """
    print(f"\n{'='*60}")
    print(f"Computing QPP scores  dataset={dataset}  model={model}  retriever={retriever}")
    print(f"{'='*60}")

    cfg = DATASET_CONFIG[dataset]

    # Resolve the correct index for this dataset.
    # BEIR datasets must use their own corpus index for meaningful pre-retrieval
    # QPP stats (IDF, SCQ, etc.).  DL datasets use the MS MARCO passage index
    # (custom path with doc vectors if available, otherwise prebuilt).
    dataset_index = cfg.get("index") or MSMARCO_INDEX

    from pyserini.index import LuceneIndexReader
    if Path(dataset_index).is_dir():
        index_reader = LuceneIndexReader(dataset_index)
    else:
        index_reader = LuceneIndexReader.from_prebuilt_index(dataset_index)
    print(f"Index loaded: {dataset_index}")

    queries = load_queries(dataset)
    print(f"Queries loaded: {len(queries)}")

    # ------------------------------------------------------------------
    # Pre-retrieval QPP (index-based)
    # ------------------------------------------------------------------
    # Per-method — uses reformulated query text; pick method with highest
    # feature value per query (pre_qpp_select_router).
    # Build all method query sets first, then score in a single token-stats pass.
    need_compute = [
        idx for idx in METHOD_INDICES
        if not _cache_path(dataset, model, "pre", idx, retriever=retriever).is_file() or force
    ]
    if not need_compute:
        print("[skip] All per-method pre-retrieval QPP caches already exist")
    else:
        queries_per_method: Dict[int, Dict[str, str]] = {}
        for idx in need_compute:
            queries_per_method[idx] = load_reformulated_queries(dataset, model, idx, queries)
        print(f"Computing per-method pre-retrieval QPP for {len(need_compute)} methods "
              f"(single token-stats pass, {workers} worker processes for token lookups) …")
        all_pre_method = compute_pre_retrieval_qpp_all_methods(
            queries_per_method, index_reader, workers=workers, index_path=dataset_index
        )
        for idx, pre_m_scores in all_pre_method.items():
            pre_method_cache = _cache_path(dataset, model, "pre", idx, retriever=retriever)
            _save_cache(pre_method_cache, pre_m_scores)
            print(f"Saved per-method pre QPP {idx:02d} → {pre_method_cache}")

    # ------------------------------------------------------------------
    # Post-retrieval QPP (one run file per method).
    #
    # Parallelism strategy: spawn `workers` processes, each handling one
    # method in full (loads run file, scores all queries).  Each worker has
    # its own JVM+IndexReader so Java calls are truly parallel (no GIL,
    # no JPype lock contention).  Process pool is created ONCE and reused
    # across all methods to amortise the JVM startup cost.
    # ------------------------------------------------------------------
    methods_todo = []
    for idx in METHOD_INDICES:
        post_cache = _cache_path(dataset, model, "post", idx, retriever=retriever)
        if post_cache.is_file() and not force:
            print(f"[skip] Post-retrieval QPP method {idx:02d} ({METHOD_MAPPING[idx]}) already cached")
            continue
        trec_p = _trec_path(dataset, model, idx, retriever=retriever)
        if trec_p is None:
            print(f"[warn] No run file for method {idx} ({METHOD_MAPPING[idx]}), skipping")
            continue
        methods_todo.append(idx)

    if methods_todo:
        # Build picklable task list for the process pool
        method_tasks = []
        for idx in methods_todo:
            trec_p = _trec_path(dataset, model, idx, retriever=retriever)
            mq = (
                load_reformulated_queries(dataset, model, idx, queries)
                if use_reformulated else queries
            )
            method_tasks.append((idx, mq, str(trec_p), 100))

        n_workers = min(workers, len(methods_todo))
        print(f"Computing post-retrieval QPP for {len(methods_todo)} methods "
              f"({n_workers} parallel worker processes) …")

        ctx = multiprocessing.get_context("spawn")
        with ctx.Pool(
            processes=n_workers,
            initializer=_init_worker,
            initargs=(dataset_index,),
        ) as pool:
            for idx, post_scores in tqdm(
                pool.imap_unordered(_worker_post_method, method_tasks),
                total=len(method_tasks),
                desc="Post-QPP methods",
            ):
                post_cache = _cache_path(dataset, model, "post", idx, retriever=retriever)
                _save_cache(post_cache, post_scores)
                print(f"  ✓ method {idx:02d} ({METHOD_MAPPING[idx]}) → {post_cache}")

    # ------------------------------------------------------------------
    # Neural QPP: BERT QPP + RV pre-retrieval
    # ------------------------------------------------------------------
    if gpu:
        _run_gpu_compute(
            dataset,
            model,
            queries,
            force,
            use_reformulated=use_reformulated,
            device=device,
            workers=workers,
            retriever=retriever,
        )

    print("\nCompute phase complete.")


def _run_gpu_compute(
    dataset: str,
    model: str,
    queries: Dict[str, str],
    force: bool,
    use_reformulated: bool = True,
    device: str = "cuda",
    workers: int = 4,
    retriever: str = "bm25",
) -> None:
    """Compute neural QPP scores (BERT QPP, RV pre-retrieval)."""
    cfg = DATASET_CONFIG[dataset]
    dataset_index = cfg.get("index") or MSMARCO_INDEX

    cache_dir = _cache_dir(dataset, model, retriever)

    # ---- RV pre-retrieval (Reciprocal Volume, matches archive compute_rv_scores.py) ----
    # Check if all per-method RV caches already exist
    rv_need = [idx for idx in METHOD_INDICES
               if not (cache_dir / f"rv_pre_{idx:04d}.json").is_file() or force]
    if not rv_need:
        print("[skip] All per-method RV pre-retrieval caches already exist")
    else:
        # Build per-method query sets (reformulated or original)
        queries_per_method: Dict[int, Dict[str, str]] = {}
        for idx in METHOD_INDICES:
            if use_reformulated:
                queries_per_method[idx] = load_reformulated_queries(dataset, model, idx, queries)
            else:
                queries_per_method[idx] = queries
        print(f"Computing RV pre-retrieval QPP for all {len(METHOD_INDICES)} methods (single pass) …")
        rv_all = compute_rv_pre_all_methods(queries_per_method, device=device)
        for idx, rv_scores in rv_all.items():
            rv_cache = cache_dir / f"rv_pre_{idx:04d}.json"
            _save_cache(rv_cache, rv_scores)
            print(f"Saved RV pre method {idx:02d} → {rv_cache}  ({len(rv_scores)} queries)")

    # ---- BERT QPP (per method, post-retrieval) ----
    # Detect BERT QPP model paths
    models_dir = BERTQPP_DIR / "models"
    ce_path = None
    bi_path = None
    for candidate in [
        models_dir / "tuned_model-ce_bert-base-uncased_e1_b8" / "tuned_model-ce_bert-base-uncased_e1_b8",
        models_dir / "tuned_model-ce_bert-base-uncased_e1_b8",
    ]:
        if candidate.is_dir() and (candidate / "config.json").exists():
            ce_path = str(candidate)
            break
    for candidate in [
        models_dir / "tuned_model_bi_bert-base-uncased_e_1_b_8" / "tuned_model-bi_bert-base-uncased_e_1_b_8",
        models_dir / "tuned_model_bi_bert-base-uncased_e_1_b_8",
    ]:
        if candidate.is_dir() and ((candidate / "config.json").exists() or (candidate / "modules.json").exists()):
            bi_path = str(candidate)
            break

    has_bert = ce_path or bi_path
    if has_bert:
        print(f"BERT QPP models: CE={ce_path}  BI={bi_path}")
    else:
        print("[info] No BERT QPP models found — skipping BERT QPP")

    for idx in METHOD_INDICES:
        trec_p = _trec_path(dataset, model, idx, retriever=retriever)
        if trec_p is None:
            continue
        run = load_run_file(str(trec_p))

        if use_reformulated:
            method_queries = load_reformulated_queries(dataset, model, idx, queries)
        else:
            method_queries = queries

        # BERT QPP
        if has_bert:
            bert_cache = cache_dir / f"bert_qpp_{idx:04d}.json"
            if bert_cache.is_file() and not force:
                print(f"[skip] BERT QPP method {idx:02d} already cached")
            else:
                print(f"Computing BERT QPP for method {idx:02d} ({METHOD_MAPPING[idx]}) …")
                bert_scores = compute_bert_qpp(method_queries, run, ce_path, bi_path,
                                              index_name=dataset_index, device=device)
                _save_cache(bert_cache, bert_scores)


# ===========================================================================
# Routing strategies
# ===========================================================================

def _common_queries(eval_scores: Dict[int, Dict[str, float]]) -> List[str]:
    """Queries present in all methods (intersection)."""
    sets = [set(v.keys()) for v in eval_scores.values() if v]
    if not sets:
        return []
    return sorted(set.intersection(*sets))


def oracle_router(eval_scores: Dict[int, Dict[str, float]]) -> Dict[str, int]:
    """Per-query: pick method with highest nDCG@10 (upper bound)."""
    qids = _common_queries(eval_scores)
    choices: Dict[str, int] = {}
    for qid in qids:
        best_idx = max(eval_scores, key=lambda i: _ndcg(eval_scores, i, qid))
        choices[qid] = best_idx
    return choices


def best_single_router(eval_scores: Dict[int, Dict[str, float]]) -> Dict[str, int]:
    """Pick the single globally best method (same for every query)."""
    qids = _common_queries(eval_scores)
    means = {
        idx: float(np.mean([_ndcg(eval_scores, idx, q) for q in qids]))
        for idx in eval_scores
    }
    best_idx = max(means, key=means.__getitem__)
    return {qid: best_idx for qid in qids}


def post_qpp_router(
    eval_scores: Dict[int, Dict[str, float]],
    post_scores_per_method: Dict[int, Dict[str, Dict[str, float]]],
    signal: str = "wig-norm-k100",
) -> Dict[str, int]:
    """
    Per-query: pick method with highest post-retrieval QPP signal.

    eval_scores is used only to determine the query set.
    post_scores_per_method: {method_idx: {qid: {signal: value}}}
    """
    qids = _common_queries(eval_scores)
    choices: Dict[str, int] = {}
    for qid in qids:
        best_idx, best_val = next(iter(eval_scores)), -1e9
        for idx in eval_scores:
            val = post_scores_per_method.get(idx, {}).get(qid, {}).get(signal, -1e9)
            if val > best_val:
                best_val = val
                best_idx = idx
        choices[qid] = best_idx
    return choices


def post_qpp_ensemble_router(
    eval_scores: Dict[int, Dict[str, float]],
    post_scores_per_method: Dict[int, Dict[str, Dict[str, float]]],
    signals: Optional[List[str]] = None,
) -> Dict[str, int]:
    """
    Ensemble: Borda-count over post-retrieval QPP signals.

    For each signal, methods that have a real value for this query are ranked
    ascending (rank 0 = worst score); methods with a missing value receive rank
    -1 (ranked below all present methods) so sparse caches don't inflate their
    Borda score.  Only signals where at least one method has a real value for
    the query contribute to that query's Borda sum.
    """
    if signals is None:
        signals = list(POST_QPP_SIGNALS.values())
    qids = _common_queries(eval_scores)
    choices: Dict[str, int] = {}
    _MISSING = object()  # sentinel
    for qid in qids:
        scores_per_idx: Dict[int, float] = defaultdict(float)
        for sig in signals:
            # Separate methods that have a real value from those that don't
            present = {
                idx: post_scores_per_method.get(idx, {}).get(qid, {}).get(sig, _MISSING)
                for idx in eval_scores
            }
            have_val = {idx: v for idx, v in present.items() if v is not _MISSING}
            if not have_val:
                continue  # signal absent for all methods on this query — skip
            # Rank present methods ascending (rank 0 = worst)
            ranked = sorted(have_val, key=have_val.__getitem__)
            for rank, idx in enumerate(ranked):
                scores_per_idx[idx] += rank
            # Missing methods receive -1 (below all present)
            for idx in present:
                if idx not in have_val:
                    scores_per_idx[idx] += -1
        best_idx = max(scores_per_idx, key=scores_per_idx.__getitem__, default=0)
        choices[qid] = best_idx
    return choices


def pre_qpp_select_router(
    eval_scores: Dict[int, Dict[str, float]],
    pre_scores_per_method: Dict[int, Dict[str, Dict[str, float]]],
    feature: str,
) -> Dict[str, int]:
    """
    Archive-correct pre-QPP selection: for each query, compute the given pre-QPP
    feature on each method's reformulated query, then pick the method with the
    highest feature value.

    This matches the archive's analyze_qpp_oracle_performance.py approach where
    pre-QPP is computed per reformulation, not once on the original query.

    pre_scores_per_method: {method_idx: {qid: {feature: value}}}
    """
    qids = _common_queries(eval_scores)
    choices: Dict[str, int] = {}
    for qid in qids:
        best_idx = max(
            [i for i in METHOD_INDICES if qid in pre_scores_per_method.get(i, {})],
            key=lambda i: pre_scores_per_method[i].get(qid, {}).get(feature, 0.0),
            default=0,
        )
        choices[qid] = best_idx
    return choices


def _true_score_matrix(
    eval_scores: Dict[int, Dict[str, Dict[str, float]]],
) -> Dict[str, Dict[int, float]]:
    """Return per-query true nDCG@10 scores for every method."""
    qids = _common_queries(eval_scores)
    return {
        qid: {
            idx: _ndcg(eval_scores, idx, qid)
            for idx in eval_scores
        }
        for qid in qids
    }


def _post_qpp_score_matrix(
    eval_scores: Dict[int, Dict[str, Dict[str, float]]],
    post_scores_per_method: Dict[int, Dict[str, Dict[str, float]]],
    signal: str,
) -> Dict[str, Dict[int, float]]:
    qids = _common_queries(eval_scores)
    matrix: Dict[str, Dict[int, float]] = {}
    for qid in qids:
        row: Dict[int, float] = {}
        for idx in eval_scores:
            value = post_scores_per_method.get(idx, {}).get(qid, {}).get(signal)
            if value is None:
                continue
            value = float(value)
            if np.isfinite(value):
                row[idx] = value
        matrix[qid] = row
    return matrix


def _post_qpp_ensemble_score_matrix(
    eval_scores: Dict[int, Dict[str, Dict[str, float]]],
    post_scores_per_method: Dict[int, Dict[str, Dict[str, float]]],
    signals: Optional[List[str]] = None,
) -> Dict[str, Dict[int, float]]:
    """
    Borda-count score matrix over post-retrieval QPP signals.

    Higher returned scores are better. Missing values are penalised below all
    present methods for that signal, matching post_qpp_ensemble_router().
    """
    if signals is None:
        signals = list(POST_QPP_SIGNALS.values())

    qids = _common_queries(eval_scores)
    matrix: Dict[str, Dict[int, float]] = {}
    _MISSING = object()
    for qid in qids:
        scores_per_idx: Dict[int, float] = defaultdict(float)
        for sig in signals:
            present = {
                idx: post_scores_per_method.get(idx, {}).get(qid, {}).get(sig, _MISSING)
                for idx in eval_scores
            }
            have_val = {idx: v for idx, v in present.items() if v is not _MISSING}
            if not have_val:
                continue
            ranked = sorted(have_val, key=have_val.__getitem__)
            for rank, idx in enumerate(ranked):
                scores_per_idx[idx] += rank
            for idx in present:
                if idx not in have_val:
                    scores_per_idx[idx] += -1
        matrix[qid] = dict(scores_per_idx)
    return matrix


def _pre_qpp_score_matrix(
    eval_scores: Dict[int, Dict[str, Dict[str, float]]],
    pre_scores_per_method: Dict[int, Dict[str, Dict[str, float]]],
    feature: str,
) -> Dict[str, Dict[int, float]]:
    qids = _common_queries(eval_scores)
    matrix: Dict[str, Dict[int, float]] = {}
    for qid in qids:
        row: Dict[int, float] = {}
        for idx in eval_scores:
            value = pre_scores_per_method.get(idx, {}).get(qid, {}).get(feature)
            if value is None:
                continue
            value = float(value)
            if np.isfinite(value):
                row[idx] = value
        matrix[qid] = row
    return matrix


def _routing_from_score_matrix(
    score_matrix: Dict[str, Dict[int, float]],
    fallback_idx: int,
) -> Dict[str, int]:
    """Pick the highest-scoring method for each query from a score matrix."""
    routing: Dict[str, int] = {}
    for qid, row in score_matrix.items():
        if not row:
            routing[qid] = fallback_idx
            continue
        routing[qid] = max(row, key=row.__getitem__)
    return routing


def _selection_entropy(routing: Dict[str, int]) -> float:
    if not routing:
        return float("nan")
    counts = Counter(routing.values())
    total = float(sum(counts.values()))
    probs = np.array([count / total for count in counts.values()], dtype=float)
    entropy = float(-np.sum(probs * np.log2(probs + 1e-12)))
    return 0.0 if abs(entropy) < 1e-12 else entropy


def _help_tie_hurt_counts(
    selector_routing: Dict[str, int],
    baseline_routing: Dict[str, int],
    eval_scores: Dict[int, Dict[str, Dict[str, float]]],
) -> Tuple[int, int, int]:
    help_count = 0
    tie_count = 0
    hurt_count = 0
    common_qids = sorted(set(selector_routing) & set(baseline_routing))
    for qid in common_qids:
        selector_ndcg = _ndcg(eval_scores, selector_routing[qid], qid)
        baseline_ndcg = _ndcg(eval_scores, baseline_routing[qid], qid)
        delta = selector_ndcg - baseline_ndcg
        if delta > 1e-12:
            help_count += 1
        elif delta < -1e-12:
            hurt_count += 1
        else:
            tie_count += 1
    return help_count, tie_count, hurt_count


def _oracle_gap_close_pct(
    oracle_routing: Dict[str, int],
    selector_routing: Dict[str, int],
    baseline_routing: Dict[str, int],
    eval_scores: Dict[int, Dict[str, Dict[str, float]]],
) -> float:
    common_qids = sorted(set(oracle_routing) & set(selector_routing) & set(baseline_routing))
    if not common_qids:
        return float("nan")
    oracle_mean = float(np.mean([_ndcg(eval_scores, oracle_routing[qid], qid) for qid in common_qids]))
    selector_mean = float(np.mean([_ndcg(eval_scores, selector_routing[qid], qid) for qid in common_qids]))
    baseline_mean = float(np.mean([_ndcg(eval_scores, baseline_routing[qid], qid) for qid in common_qids]))
    denom = oracle_mean - baseline_mean
    if abs(denom) <= 1e-12:
        return float("nan")
    return (selector_mean - baseline_mean) / denom * 100.0


def _pairwise_accuracy_from_score_matrix(
    eval_scores: Dict[int, Dict[str, Dict[str, float]]],
    score_matrix: Dict[str, Dict[int, float]],
) -> float:
    concordant = 0
    discordant = 0
    for qid in _common_queries(eval_scores):
        row = score_matrix.get(qid, {})
        methods = sorted(row)
        for i, left in enumerate(methods):
            for right in methods[i + 1:]:
                true_diff = _ndcg(eval_scores, left, qid) - _ndcg(eval_scores, right, qid)
                if abs(true_diff) <= 1e-12:
                    continue
                pred_diff = row[left] - row[right]
                if (true_diff > 0) == (pred_diff > 0):
                    concordant += 1
                else:
                    discordant += 1
    total = concordant + discordant
    if total == 0:
        return float("nan")
    return concordant / total


def _flatten_score_truth_pairs(
    eval_scores: Dict[int, Dict[str, Dict[str, float]]],
    score_matrix: Dict[str, Dict[int, float]],
) -> Tuple[np.ndarray, np.ndarray]:
    xs: List[float] = []
    ys: List[float] = []
    for qid in _common_queries(eval_scores):
        row = score_matrix.get(qid, {})
        for idx, score in row.items():
            truth = _ndcg(eval_scores, idx, qid)
            if np.isfinite(score) and np.isfinite(truth):
                xs.append(float(score))
                ys.append(float(truth))
    return np.asarray(xs, dtype=float), np.asarray(ys, dtype=float)


def _pearson_corr(xs: np.ndarray, ys: np.ndarray) -> float:
    if xs.size < 2 or ys.size < 2:
        return float("nan")
    if np.allclose(xs, xs[0]) or np.allclose(ys, ys[0]):
        return float("nan")
    return float(np.corrcoef(xs, ys)[0, 1])


def _rankdata_average(arr: np.ndarray) -> np.ndarray:
    """Average ranks for ties, equivalent to scipy.stats.rankdata(method='average')."""
    if arr.size == 0:
        return np.asarray([], dtype=float)
    order = np.argsort(arr, kind="mergesort")
    ranks = np.empty(arr.size, dtype=float)
    start = 0
    while start < arr.size:
        end = start + 1
        while end < arr.size and arr[order[end]] == arr[order[start]]:
            end += 1
        avg_rank = (start + end - 1) / 2.0 + 1.0
        ranks[order[start:end]] = avg_rank
        start = end
    return ranks


def _spearman_corr(xs: np.ndarray, ys: np.ndarray) -> float:
    if xs.size < 2 or ys.size < 2:
        return float("nan")
    try:
        from scipy.stats import spearmanr

        corr, _ = spearmanr(xs, ys)
        return float(corr) if corr is not None else float("nan")
    except Exception:
        return _pearson_corr(_rankdata_average(xs), _rankdata_average(ys))


def _kendall_corr(xs: np.ndarray, ys: np.ndarray) -> float:
    if xs.size < 2 or ys.size < 2:
        return float("nan")
    try:
        from scipy.stats import kendalltau

        corr, _ = kendalltau(xs, ys)
        return float(corr) if corr is not None else float("nan")
    except Exception:
        concordant = 0
        discordant = 0
        tie_x = 0
        tie_y = 0
        n = xs.size
        for i in range(n):
            for j in range(i + 1, n):
                dx = xs[i] - xs[j]
                dy = ys[i] - ys[j]
                if abs(dx) <= 1e-12 and abs(dy) <= 1e-12:
                    continue
                if abs(dx) <= 1e-12:
                    tie_x += 1
                    continue
                if abs(dy) <= 1e-12:
                    tie_y += 1
                    continue
                if (dx > 0) == (dy > 0):
                    concordant += 1
                else:
                    discordant += 1
        denom = math.sqrt((concordant + discordant + tie_x) * (concordant + discordant + tie_y))
        if denom <= 1e-12:
            return float("nan")
        return (concordant - discordant) / denom


def evaluate_selection_analysis(
    routing: Dict[str, int],
    eval_scores: Dict[int, Dict[str, Dict[str, float]]],
    oracle_routing: Dict[str, int],
    original_routing: Optional[Dict[str, int]] = None,
    score_matrix: Optional[Dict[str, Dict[int, float]]] = None,
) -> Dict[str, float]:
    """Decision-quality metrics aligned with evaluate_local.py analysis."""
    common_qids = sorted(set(routing) & set(oracle_routing))
    if original_routing is not None:
        common_qids = sorted(set(common_qids) & set(original_routing))
    if not common_qids:
        return {"n_queries": 0}

    selector_ndcgs = np.asarray(
        [_ndcg(eval_scores, routing[qid], qid) for qid in common_qids],
        dtype=float,
    )
    oracle_ndcgs = np.asarray(
        [_ndcg(eval_scores, oracle_routing[qid], qid) for qid in common_qids],
        dtype=float,
    )
    regrets = oracle_ndcgs - selector_ndcgs
    exact = sum(1 for qid in common_qids if routing[qid] == oracle_routing[qid])

    analysis: Dict[str, float] = {
        "n_queries": len(common_qids),
        "entropy": _selection_entropy({qid: routing[qid] for qid in common_qids}),
        "sel_acc_pct": exact / len(common_qids) * 100.0,
        "near_oracle_pct": float(np.mean(regrets <= 0.05 + 1e-12) * 100.0),
        "mean_regret": float(np.mean(regrets)),
        "pairwise_accuracy": float("nan"),
        "pearson": float("nan"),
        "kendall": float("nan"),
        "spearman": float("nan"),
        "gap_close_pct": float("nan"),
        "help": float("nan"),
        "tie": float("nan"),
        "hurt": float("nan"),
        "help_pct": float("nan"),
        "tie_pct": float("nan"),
        "hurt_pct": float("nan"),
    }

    if original_routing is not None:
        help_count, tie_count, hurt_count = _help_tie_hurt_counts(routing, original_routing, eval_scores)
        analysis["help"] = float(help_count)
        analysis["tie"] = float(tie_count)
        analysis["hurt"] = float(hurt_count)
        analysis["help_pct"] = help_count / len(common_qids) * 100.0
        analysis["tie_pct"] = tie_count / len(common_qids) * 100.0
        analysis["hurt_pct"] = hurt_count / len(common_qids) * 100.0
        analysis["gap_close_pct"] = _oracle_gap_close_pct(
            oracle_routing,
            routing,
            original_routing,
            eval_scores,
        )

    if score_matrix is not None:
        analysis["pairwise_accuracy"] = _pairwise_accuracy_from_score_matrix(eval_scores, score_matrix)
        xs, ys = _flatten_score_truth_pairs(eval_scores, score_matrix)
        analysis["pearson"] = _pearson_corr(xs, ys)
        analysis["kendall"] = _kendall_corr(xs, ys)
        analysis["spearman"] = _spearman_corr(xs, ys)

    return analysis


# ===========================================================================
# Evaluation
# ===========================================================================

def evaluate_router(
    routing: Dict[str, int],
    eval_scores: Dict[int, Dict[str, Dict[str, float]]],
) -> Dict[str, float]:
    """Return mean nDCG@10, MAP, Recall@1000 achieved by a routing decision."""
    accum: Dict[str, List[float]] = {m: [] for m in EVAL_METRICS}
    for qid, idx in routing.items():
        rec = eval_scores.get(idx, {}).get(qid, {})
        for m in EVAL_METRICS:
            accum[m].append(rec.get(m, 0.0))
    if not accum["nDCG10"]:
        return {m: 0.0 for m in EVAL_METRICS} | {"n_queries": 0}
    return {m: float(np.mean(accum[m])) for m in EVAL_METRICS} | {
        "n_queries": len(accum["nDCG10"])
    }


def per_method_stats(
    eval_scores: Dict[int, Dict[str, Dict[str, float]]],
    qids: List[str],
) -> Dict[str, Dict[str, float]]:
    """Mean nDCG@10, MAP, Recall@1000 for every method (fixed, no routing)."""
    out: Dict[str, Dict[str, float]] = {}
    for idx in eval_scores:
        out[METHOD_MAPPING[idx]] = {
            m: float(np.mean([eval_scores[idx].get(q, {}).get(m, 0.0) for q in qids]))
            for m in EVAL_METRICS
        }
    return out


# ===========================================================================
# Evaluate phase
# ===========================================================================

def run_evaluate(
    dataset: str,
    model: str,
    skip_qpp: bool = False,
    retriever: str = "bm25",
) -> Dict[str, dict]:
    """
    Load cached QPP scores, apply all routing strategies, and print a
    comparison table.

    Returns a results dict suitable for JSON serialisation.
    """
    print(f"\n{'='*60}")
    print(f"Evaluating QPP router  dataset={dataset}  model={model}  retriever={retriever}")
    print(f"{'='*60}")

    eval_scores = load_eval_scores(dataset, model, retriever=retriever)
    if not eval_scores:
        print(f"[error] No eval scores found for {dataset}/{model}")
        return {}

    qids = _common_queries(eval_scores)
    print(f"Queries with full coverage: {len(qids)}")

    # ------------------------------------------------------------------
    # Load cached QPP scores
    # ------------------------------------------------------------------
    pre_scores_per_method: Dict[int, Dict[str, Dict[str, float]]] = {}
    post_scores_per_method: Dict[int, Dict[str, Dict[str, float]]] = {}
    qpp_available = False

    if not skip_qpp:
        cache_dir = _cache_dir(dataset, model, retriever)

        # ---- pre-retrieval per-method (reformulated queries) ----
        for idx in METHOD_INDICES:
            loaded = _load_cache(_cache_path(dataset, model, "pre", idx, retriever=retriever))
            if loaded:
                pre_scores_per_method[idx] = loaded
        if pre_scores_per_method:
            print(f"Loaded per-method pre-retrieval QPP for {len(pre_scores_per_method)}/{len(METHOD_INDICES)} methods")

        # ---- post-retrieval (index-based) ----
        for idx in METHOD_INDICES:
            post_cache = _cache_path(dataset, model, "post", idx, retriever=retriever)
            loaded = _load_cache(post_cache)
            if loaded:
                post_scores_per_method[idx] = loaded

            # Merge BERT QPP (post-retrieval neural) into post_scores_per_method
            bert_cache = cache_dir / f"bert_qpp_{idx:04d}.json"
            bert_data = _load_cache(bert_cache)
            if bert_data:
                method_scores = post_scores_per_method.setdefault(idx, {})
                for qid, vals in bert_data.items():
                    method_scores.setdefault(qid, {}).update(vals)

            # Merge RV pre-retrieval (archive-correct DM replacement) into
            # pre_scores_per_method — RV is a pre-retrieval signal.
            rv_cache = cache_dir / f"rv_pre_{idx:04d}.json"
            rv_data = _load_cache(rv_cache)
            if rv_data:
                pre_scores_per_method.setdefault(idx, {})
                for qid, vals in rv_data.items():
                    pre_scores_per_method[idx].setdefault(qid, {}).update(vals)

        n_loaded = len(post_scores_per_method)
        if n_loaded:
            print(f"Loaded post-retrieval QPP for {n_loaded}/{len(METHOD_INDICES)} methods")
            qpp_available = True
        else:
            print("[warn] No post-retrieval QPP caches found — run --mode compute first")

    # ------------------------------------------------------------------
    # Build routing strategies
    # ------------------------------------------------------------------
    strategies: Dict[str, Dict[str, int]] = {}
    strategy_score_matrices: Dict[str, Dict[str, Dict[int, float]] | None] = {}
    fallback_idx = min(eval_scores) if eval_scores else 0

    oracle_score_matrix = _true_score_matrix(eval_scores)
    strategies["Oracle"] = _routing_from_score_matrix(oracle_score_matrix, fallback_idx)
    strategy_score_matrices["Oracle"] = oracle_score_matrix
    strategies["Best-single"] = best_single_router(eval_scores)
    strategy_score_matrices["Best-single"] = None
    original_routing = (
        {qid: 10 for qid in qids if 10 in eval_scores and qid in eval_scores[10]}
        if 10 in eval_scores
        else None
    )

    if qpp_available and post_scores_per_method:
        # Detect which signals are present in the cache.  Scan all queries
        # (not just the first) so signals that exist only for later queries
        # (e.g. sparse BERT/DM caches) are still picked up.
        available_signals: set = set()
        for idx_data in post_scores_per_method.values():
            for qid_data in idx_data.values():
                available_signals.update(qid_data.keys())

        for name, signal in POST_QPP_SIGNALS.items():
            if signal in available_signals:
                strat_name = f"Post-QPP ({name})"
                score_matrix = _post_qpp_score_matrix(eval_scores, post_scores_per_method, signal)
                strategies[strat_name] = _routing_from_score_matrix(score_matrix, fallback_idx)
                strategy_score_matrices[strat_name] = score_matrix
        active_signals = [s for s in POST_QPP_SIGNALS.values() if s in available_signals]
        if len(active_signals) >= 2:
            ensemble_scores = _post_qpp_ensemble_score_matrix(
                eval_scores,
                post_scores_per_method,
                signals=active_signals,
            )
            strategies["Post-QPP (Ensemble)"] = _routing_from_score_matrix(ensemble_scores, fallback_idx)
            strategy_score_matrices["Post-QPP (Ensemble)"] = ensemble_scores

    # Pre-QPP selection: per-query pick method with highest
    # pre-QPP feature on its own reformulated query (pre_scores_per_method).
    # Use the intersection of: methods with pre-QPP caches AND methods with eval scores.
    available_pre_method_idxs = set(pre_scores_per_method.keys()) & set(eval_scores.keys())
    if available_pre_method_idxs:
        def _per_method_feature_usable(feat: str) -> bool:
            """Feature must be present and vary across methods for at least one query.
            Scans all candidate queries (not just first few) to avoid false negatives."""
            all_qids = set.intersection(
                *[set(pre_scores_per_method[i].keys()) for i in available_pre_method_idxs]
            ) if available_pre_method_idxs else set()
            for qid in all_qids:
                vals = {i: pre_scores_per_method[i].get(qid, {}).get(feat)
                        for i in available_pre_method_idxs}
                real = {v for v in vals.values() if v is not None}
                if len(real) > 1:
                    return True
            return False

        for feat in [
            "IDF-avg", "IDF-max", "IDF-sum", "IDF-std",
            "SCQ-avg", "SCQ-max", "SCQ-sum",
            "QS", "ql", "avgICTF",
            "SCS-1", "SCS-2",
            "VAR-var-avg", "VAR-var-max", "VAR-var-sum",
            "VAR-std-avg", "VAR-std-max", "VAR-std-sum",
            "PMI-avg", "PMI-max", "PMI-sum",
            # RV: archive-correct pre-retrieval signal (compute_rv_scores.py)
            "rv_bert", "rv_e5",
        ]:
            if _per_method_feature_usable(feat):
                strat_name = f"Pre-QPP select ({feat})"
                score_matrix = _pre_qpp_score_matrix(
                    eval_scores,
                    {i: pre_scores_per_method[i] for i in available_pre_method_idxs},
                    feature=feat,
                )
                strategies[strat_name] = _routing_from_score_matrix(score_matrix, fallback_idx)
                strategy_score_matrices[strat_name] = score_matrix

    # ------------------------------------------------------------------
    # Evaluate every strategy
    # ------------------------------------------------------------------
    results: Dict[str, dict] = {}

    # Per-method baselines
    fixed = per_method_stats(eval_scores, qids)
    for method_name, method_metrics in sorted(
        fixed.items(), key=lambda x: x[1]["nDCG10"], reverse=True
    ):
        results[f"Fixed ({method_name})"] = {**method_metrics, "n_queries": len(qids)}

    # Routers
    for strat_name, routing in strategies.items():
        metrics = evaluate_router(routing, eval_scores)
        results[strat_name] = metrics
        results[strat_name]["selection_analysis"] = evaluate_selection_analysis(
            routing,
            eval_scores,
            oracle_routing=strategies["Oracle"],
            original_routing=original_routing,
            score_matrix=strategy_score_matrices.get(strat_name),
        )
        # Which methods get selected how often?
        counts = defaultdict(int)
        for idx in routing.values():
            counts[METHOD_MAPPING[idx]] += 1
        results[strat_name]["method_distribution"] = dict(counts)

    # ------------------------------------------------------------------
    # Print table
    # ------------------------------------------------------------------
    oracle_ndcg = results.get("Oracle", {}).get("nDCG10", 1.0) or 1.0
    all_rows = []

    # Routers first, then fixed baselines
    router_names = [k for k in results if not k.startswith("Fixed")]
    fixed_names  = sorted(
        [k for k in results if k.startswith("Fixed")],
        key=lambda k: results[k]["nDCG10"],
        reverse=True,
    )

    for name in router_names + fixed_names:
        m = results[name]
        all_rows.append((
            name,
            m.get("nDCG10", 0.0),
            m.get("nDCG10", 0.0) / oracle_ndcg * 100,
            m.get("mAP", 0.0),
            m.get("Recall1000", 0.0),
        ))

    all_rows.sort(key=lambda r: r[1], reverse=True)

    col_w = max(len(r[0]) for r in all_rows) + 2
    print(f"\n{'Strategy':<{col_w}}  {'nDCG@10':>8}  {'% Oracle':>9}  {'MAP':>7}  {'R@1000':>7}")
    print("-" * (col_w + 40))
    for name, ndcg, pct, map_, rec in all_rows:
        marker = " ◀" if name == "Oracle" else ""
        print(f"{name:<{col_w}}  {ndcg:>8.4f}  {pct:>8.1f}%  {map_:>7.4f}  {rec:>7.4f}{marker}")

    # ------------------------------------------------------------------
    # Selection-analysis table
    # ------------------------------------------------------------------
    def _fmt_sel(value: float, digits: int = 3, pct: bool = False) -> str:
        if value is None or not np.isfinite(value):
            return "   n/a"
        if round(value, digits) == 0:
            value = 0.0
        return f"{value:>{7 if not pct else 8}.{digits}f}"

    ranked_router_names = [name for name, *_ in all_rows if name in router_names]
    selection_rows = []
    for name in ranked_router_names:
        analysis = results[name].get("selection_analysis", {})
        help_tie_hurt = "n/a"
        if np.isfinite(analysis.get("help", float("nan"))):
            help_tie_hurt = (
                f"{int(round(analysis['help']))}/"
                f"{int(round(analysis['tie']))}/"
                f"{int(round(analysis['hurt']))}"
            )
        selection_rows.append(
            (
                name,
                analysis.get("entropy", float("nan")),
                analysis.get("sel_acc_pct", float("nan")),
                analysis.get("near_oracle_pct", float("nan")),
                analysis.get("mean_regret", float("nan")),
                analysis.get("gap_close_pct", float("nan")),
                help_tie_hurt,
                analysis.get("pairwise_accuracy", float("nan")),
                analysis.get("pearson", float("nan")),
                analysis.get("kendall", float("nan")),
                analysis.get("spearman", float("nan")),
            ),
        )

    sel_col_w = max(len(row[0]) for row in selection_rows) + 2 if selection_rows else 20
    print("\nSelection analysis against oracle / original-query baseline:")
    print("  Help/Tie/Hurt counts are measured against the original query method.")
    print(
        f"{'Selector Strategy':<{sel_col_w}}  {'Entropy':>8}  {'SelAcc%':>8}  {'Near-Or%':>9}  "
        f"{'Regret':>8}  {'GapCl%':>8}  {'H/T/H':>11}  {'PW Acc':>8}  "
        f"{'Pearson':>8}  {'Kendall':>8}  {'Spearman':>9}",
    )
    print("-" * (sel_col_w + 101))
    for row in selection_rows:
        (
            name,
            entropy,
            sel_acc,
            near_oracle,
            regret,
            gap_close,
            help_tie_hurt,
            pairwise_acc,
            pearson,
            kendall,
            spearman,
        ) = row
        print(
            f"{name:<{sel_col_w}}  {_fmt_sel(entropy, 2):>8}  {_fmt_sel(sel_acc, 1, pct=True):>8}  "
            f"{_fmt_sel(near_oracle, 1, pct=True):>9}  {_fmt_sel(regret, 3):>8}  "
            f"{_fmt_sel(gap_close, 1, pct=True):>8}  {help_tie_hurt:>11}  "
            f"{_fmt_sel(pairwise_acc, 3):>8}  {_fmt_sel(pearson, 3):>8}  "
            f"{_fmt_sel(kendall, 3):>8}  {_fmt_sel(spearman, 3):>9}",
        )

    # Method distribution for QPP routers
    print("\nMethod distribution for QPP routers:")
    for name in router_names:
        if name == "Oracle" or not results[name].get("method_distribution"):
            continue
        dist = results[name]["method_distribution"]
        top3 = sorted(dist.items(), key=lambda x: x[1], reverse=True)[:3]
        dist_str = ", ".join(f"{m}={c}" for m, c in top3)
        print(f"  {name:<35} top methods: {dist_str}")

    # ------------------------------------------------------------------
    # Save per-query selections so they can be re-evaluated against
    # other retrievers (BGE, SPLADE) without re-running QPP compute.
    # Format: {strategy_name: {qid: method_name}}
    # ------------------------------------------------------------------
    sel_path = _cache_dir(dataset, model, retriever) / "qpp_selections.json"
    selections_out = {
        strat: {qid: METHOD_MAPPING[idx] for qid, idx in routing.items()}
        for strat, routing in strategies.items()
    }
    _save_cache(sel_path, {"dataset": dataset, "model": model, "retriever": retriever,
                           "selections": selections_out})
    print(f"\nSaved per-query selections → {sel_path}")

    return results


# ===========================================================================
# Multi-model aggregation
# ===========================================================================

def _run_one_model(args: tuple) -> tuple:
    """Top-level helper so ProcessPoolExecutor can pickle it."""
    dataset, model, mode, skip_qpp, force, gpu, use_reformulated, device, workers, retriever = args
    results = {}
    if mode in ("compute", "all"):
        run_compute(dataset, model, force=force, gpu=gpu,
                    use_reformulated=use_reformulated, device=device, workers=workers,
                    retriever=retriever)
    if mode in ("evaluate", "all"):
        results = run_evaluate(dataset, model, skip_qpp=skip_qpp, retriever=retriever)
    return model, results


def run_all_models(
    dataset: str,
    models: List[str],
    mode: str,
    skip_qpp: bool,
    force: bool,
    gpu: bool = False,
    use_reformulated: bool = True,
    device: str = "cuda",
    workers: int = 4,
    parallel_models: int = 1,
    retriever: str = "bm25",
) -> None:
    """Run compute/evaluate across multiple models and aggregate.

    parallel_models > 1 spawns that many independent processes, each
    handling one model.  Each process starts its own JVM, so this is
    safe with pyserini/JPype.  Requires ``--parallel-models N``.
    """
    all_results: Dict[str, List[float]] = defaultdict(list)
    all_selection_results: Dict[str, List[float]] = defaultdict(list)

    model_args = [
        (dataset, m, mode, skip_qpp, force, gpu, use_reformulated, device, workers, retriever)
        for m in models
    ]

    def _collect(model, res):
        for strat, metrics in res.items():
            for m in EVAL_METRICS:
                all_results[f"{strat}::{m}"].append(metrics.get(m, 0.0))
            analysis = metrics.get("selection_analysis")
            if not analysis:
                continue
            for key in SELECTION_ANALYSIS_METRICS:
                value = analysis.get(key)
                if value is not None and np.isfinite(value):
                    all_selection_results[f"{strat}::{key}"].append(float(value))

    if parallel_models > 1 and len(models) > 1:
        n_proc = min(parallel_models, len(models))
        print(f"\n[parallel] Running {len(models)} models across {n_proc} processes …")
        ctx = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(max_workers=n_proc, mp_context=ctx) as executor:
            futs = {executor.submit(_run_one_model, a): a[1] for a in model_args}
            for fut in as_completed(futs):
                model, res = fut.result()
                _collect(model, res)
    else:
        for model, args in zip(models, model_args):
            print(f"\n\n{'#'*60}")
            print(f"# model = {model}")
            print(f"{'#'*60}")
            _, res = _run_one_model(args)
            _collect(model, res)

    if len(models) > 1 and all_results:
        print(f"\n{'='*60}")
        print(f"AGGREGATED RESULTS across models: {', '.join(models)}")
        print(f"dataset: {dataset}")
        print(f"{'='*60}")
        # Collect unique strategy names (strip the ::metric suffix)
        strat_names = []
        seen: set = set()
        for key in all_results:
            strat = key.rsplit("::", 1)[0]
            if strat not in seen:
                seen.add(strat)
                strat_names.append(strat)
        rows = []
        for strat in strat_names:
            row = [strat] + [
                float(np.mean(all_results.get(f"{strat}::{m}", [0.0])))
                for m in EVAL_METRICS
            ]
            rows.append(row)
        rows.sort(key=lambda r: r[1], reverse=True)
        col_w = max(len(r[0]) for r in rows) + 2
        print(f"\n{'Strategy':<{col_w}}  {'nDCG@10':>8}  {'MAP':>7}  {'R@1000':>7}")
        print("-" * (col_w + 28))
        for row in rows:
            name, ndcg, map_, rec = row
            print(f"{name:<{col_w}}  {ndcg:>8.4f}  {map_:>7.4f}  {rec:>7.4f}")

        selection_rows = []
        for strat in strat_names:
            if f"{strat}::entropy" not in all_selection_results:
                continue
            help_pct = float(np.mean(all_selection_results.get(f"{strat}::help_pct", [float("nan")])))
            tie_pct = float(np.mean(all_selection_results.get(f"{strat}::tie_pct", [float("nan")])))
            hurt_pct = float(np.mean(all_selection_results.get(f"{strat}::hurt_pct", [float("nan")])))
            selection_rows.append(
                (
                    strat,
                    float(np.mean(all_selection_results.get(f"{strat}::entropy", [float("nan")]))),
                    float(np.mean(all_selection_results.get(f"{strat}::sel_acc_pct", [float("nan")]))),
                    float(np.mean(all_selection_results.get(f"{strat}::near_oracle_pct", [float("nan")]))),
                    float(np.mean(all_selection_results.get(f"{strat}::mean_regret", [float("nan")]))),
                    float(np.mean(all_selection_results.get(f"{strat}::gap_close_pct", [float("nan")]))),
                    f"{help_pct:.1f}/{tie_pct:.1f}/{hurt_pct:.1f}",
                    float(np.mean(all_selection_results.get(f"{strat}::pairwise_accuracy", [float("nan")]))),
                    float(np.mean(all_selection_results.get(f"{strat}::pearson", [float("nan")]))),
                    float(np.mean(all_selection_results.get(f"{strat}::kendall", [float("nan")]))),
                    float(np.mean(all_selection_results.get(f"{strat}::spearman", [float("nan")]))),
                ),
            )

        if selection_rows:
            def _fmt_sel(value: float, digits: int = 3, pct: bool = False) -> str:
                if value is None or not np.isfinite(value):
                    return "   n/a"
                if round(value, digits) == 0:
                    value = 0.0
                return f"{value:>{7 if not pct else 8}.{digits}f}"

            print("\nAggregated selection analysis across models:")
            print("  Help/Tie/Hurt uses averaged percentages against the original query method.")
            print(
                f"{'Selector Strategy':<{col_w}}  {'Entropy':>8}  {'SelAcc%':>8}  {'Near-Or%':>9}  "
                f"{'Regret':>8}  {'GapCl%':>8}  {'H/T/H%':>17}  {'PW Acc':>8}  "
                f"{'Pearson':>8}  {'Kendall':>8}  {'Spearman':>9}",
            )
            print("-" * (col_w + 107))
            selection_rows.sort(key=lambda row: next((r[1] for r in rows if r[0] == row[0]), float("-inf")), reverse=True)
            for row in selection_rows:
                (
                    name,
                    entropy,
                    sel_acc,
                    near_oracle,
                    regret,
                    gap_close,
                    help_tie_hurt_pct,
                    pairwise_acc,
                    pearson,
                    kendall,
                    spearman,
                ) = row
                print(
                    f"{name:<{col_w}}  {_fmt_sel(entropy, 2):>8}  {_fmt_sel(sel_acc, 1, pct=True):>8}  "
                    f"{_fmt_sel(near_oracle, 1, pct=True):>9}  {_fmt_sel(regret, 3):>8}  "
                    f"{_fmt_sel(gap_close, 1, pct=True):>8}  {help_tie_hurt_pct:>17}  "
                    f"{_fmt_sel(pairwise_acc, 3):>8}  {_fmt_sel(pearson, 3):>8}  "
                    f"{_fmt_sel(kendall, 3):>8}  {_fmt_sel(spearman, 3):>9}",
                )


# ===========================================================================
# CLI
# ===========================================================================

def parse_args():
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument(
        "--dataset",
        default=None,
        choices=list(DATASET_CONFIG.keys()) + ["all-dl", "all-beir", "all-bright", "all"],
        help=(
            "Evaluation dataset.  Choices: "
            + ", ".join(list(DATASET_CONFIG.keys()))
            + ".  Shortcuts: all-dl (trec2019+trec2020+dlhard), "
            "all-beir (all BEIR datasets), all-bright (all BRIGHT subsets), all (everything)."
        ),
    )
    p.add_argument(
        "--model",
        default="all",
        help=(
            "Reformulation model to use.  One of: "
            + ", ".join(MODELS)
            + ", or 'all' to aggregate across all nine."
        ),
    )
    p.add_argument(
        "--mode",
        choices=["compute", "evaluate", "all"],
        default="all",
        help=(
            "compute  — compute & cache QPP scores (requires pyserini index).\n"
            "evaluate — load cached QPP scores and print routing comparison table.\n"
            "all      — compute then evaluate."
        ),
    )
    p.add_argument(
        "--no-qpp", dest="skip_qpp", action="store_true",
        help="Evaluate only oracle / best-single baselines (no QPP)",
    )
    p.add_argument(
        "--force", action="store_true",
        help="Recompute QPP even if cache files already exist",
    )
    p.add_argument(
        "--neural-qpp", dest="gpu", action="store_true",
        help=(
            "Also compute neural QPP methods: BERT QPP (cross-encoder + "
            "bi-encoder) and RV pre-retrieval (BERT + E5 embeddings).\n"
            "Requires: transformers, sentence-transformers.\n"
            "Models run on CPU by default; use --device to override.\n"
            "Only used when --mode is 'compute' or 'all'."
        ),
    )
    p.add_argument(
        "--device", default="cuda",
        help="Torch device for neural QPP models (default: cuda, e.g. cuda:0, cuda:1).",
    )
    p.add_argument(
        "--save-results", metavar="PATH",
        help="Save evaluation results JSON to this path",
    )
    p.add_argument(
        "--cache-root",
        default=str(QPP_CACHE_DIR),
        help=(
            "Root directory for QPP caches (default: ce_data/qpp_cache). "
            "Use a different root, e.g. ce_data/qpp_cache_original_query, "
            "to run --use-original without overwriting reformulated-query caches."
        ),
    )
    p.add_argument(
        "--retriever",
        default="bm25",
        choices=RETRIEVERS,
        help=(
            "Retriever family to load from umbrella_eval. "
            "bm25 uses eval_*.json / *.trec, "
            "ance uses ance_eval_*.json / ance_*.trec, "
            "bge uses bge_eval_*.json / bge_*.trec, "
            "splade uses splade_eval_*.json / splade_*.trec."
        ),
    )
    p.add_argument(
        "--workers", type=int, default=4,
        help=(
            "Number of worker PROCESSES for parallel QPP computation (default: 4). "
            "Each worker spawns its own JVM + LuceneIndexReader so Java calls are "
            "truly parallel (not limited by the Python GIL or JPype's internal lock). "
            "Used for: (a) token-stats pass in pre-retrieval QPP, "
            "(b) the 11 post-retrieval method jobs.  "
            "Rule of thumb: set to the number of available CPU cores.  "
            "Memory: each worker loads the index (~1-2 GB for MS MARCO), so "
            "N workers × index_size RAM is required."
        ),
    )
    p.add_argument(
        "--parallel-models", type=int, default=1, metavar="N",
        dest="parallel_models",
        help=(
            "Only relevant with --model all.  Spawn N processes each handling "
            "one model in parallel (default: 1 = sequential).  Each process "
            "also uses --workers internally, so total processes = N × workers. "
            "Has NO EFFECT when a single model is specified."
        ),
    )
    query_grp = p.add_mutually_exclusive_group()
    query_grp.add_argument(
        "--use-reformulated", dest="use_reformulated", action="store_true", default=True,
        help=(
            "Post-retrieval QPP uses the reformulated query text for each method "
            "(default).  More accurate because QPP signals match the actual query "
            "that produced the run."
        ),
    )
    query_grp.add_argument(
        "--use-original", dest="use_reformulated", action="store_false",
        help=(
            "Post-retrieval QPP uses the original (neutral) query text for all "
            "methods, regardless of which reformulation produced the run.  "
            "Use this to reproduce behaviour from before reformulated-query support "
            "was added, or to isolate the effect of query text choice."
        ),
    )
    return p.parse_args()


def main():
    args = parse_args()

    global QPP_CACHE_DIR
    QPP_CACHE_DIR = Path(args.cache_root)

    if args.dataset is None:
        print("Error: --dataset is required. Use one of:", list(DATASET_CONFIG.keys()),
              "or all-dl / all-beir / all")
        sys.exit(1)

    # Expand dataset shortcuts
    if args.dataset == "all-dl":
        datasets = DL_DATASETS
    elif args.dataset == "all-beir":
        datasets = BEIR_DATASETS
    elif args.dataset == "all-bright":
        datasets = BRIGHT_DATASETS
    elif args.dataset == "all":
        datasets = ALL_DATASETS
    else:
        datasets = [args.dataset]

    if args.model == "all":
        # For BEIR-only runs use the smaller BEIR_MODELS list; for DL or mixed
        # runs use the full MODELS list.
        models = BEIR_MODELS if args.dataset in ("all-beir", "all-bright") else MODELS
    else:
        models = [args.model]

    for dataset in datasets:
        if len(models) == 1:
            model = models[0]
            if args.mode in ("compute", "all"):
                run_compute(
                    dataset, model,
                    force=args.force,
                    gpu=args.gpu,
                    use_reformulated=args.use_reformulated,
                    device=args.device,
                    workers=args.workers,
                    retriever=args.retriever,
                )
            if args.mode in ("evaluate", "all"):
                results = run_evaluate(
                    dataset,
                    model,
                    skip_qpp=args.skip_qpp,
                    retriever=args.retriever,
                )
                if args.save_results and len(datasets) == 1:
                    clean = {k: {kk: vv for kk, vv in v.items() if kk != "method_distribution"}
                             for k, v in results.items()}
                    with open(args.save_results, "w") as f:
                        json.dump(clean, f, indent=2)
                    print(f"\nResults saved → {args.save_results}")
        else:
            run_all_models(
                dataset,
                models,
                args.mode,
                skip_qpp=args.skip_qpp,
                force=args.force,
                gpu=args.gpu,
                use_reformulated=args.use_reformulated,
                device=args.device,
                workers=args.workers,
                parallel_models=args.parallel_models,
                retriever=args.retriever,
            )


if __name__ == "__main__":
    main()
