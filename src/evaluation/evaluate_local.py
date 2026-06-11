import json
import os
import re
from collections import Counter, defaultdict
from typing import Dict, List, Set, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Shared mapping from index in eval filename → method name
METHOD_MAPPING: Dict[int, str] = {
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

EVAL_METHOD_RE = re.compile(r"^eval_(\d{4})(?:_cosine)?\.json$")
EVAL_METHOD_COSINE_RE = re.compile(r"^eval_(\d{4})_cosine\.json$")


def _iter_eval_method_files(eval_dir: str) -> List[Tuple[str, str, int, str]]:
    """
    Return method eval files as (file_name, suffix, idx, eval_q_file).

    Some DL eval folders contain `eval_0000_cosine.json` for methods 0-9 and
    `eval_0010.json` for original, while others contain only plain
    `eval_0000.json` ... `eval_0010.json`. Prefer cosine files when both exist
    for an index, but do not drop plain files when they are the only copy.
    """
    file_names = sorted(os.listdir(eval_dir))
    cosine_indices = {
        int(m.group(1))
        for file_name in file_names
        if (m := EVAL_METHOD_COSINE_RE.match(file_name))
    }
    selected = []
    for file_name in file_names:
        if any(x in file_name for x in ["ance", "bge", "splade"]):
            continue
        m = EVAL_METHOD_RE.match(file_name)
        if not m:
            continue
        idx = int(m.group(1))
        if idx not in METHOD_MAPPING:
            continue
        if "_cosine" not in file_name and idx in cosine_indices:
            continue
        suffix = f"{idx:04d}"
        eval_q_file = file_name.replace("_cosine", "")
        selected.append((file_name, suffix, idx, eval_q_file))
    return selected

# Strong/weak expert tiers (aligned with routellm_routers.py)
# Used for RouteLLM-style quality–cost metrics.
WEAK_METHODS = {
    "original",
    "genqr",
    "qa_expand",
    "query2e",
    "genqr_ensemble",
}
STRONG_METHODS = {
    "lamer",
    "mugi",
    "csqe",
    "query2doc_cot",
    "query2doc_fs",
    "query2doc_zs",
}

UMBRELLA_BASE_DIR = "/mnt/data/son/Thesis/t5/ce_data/umbrella_eval"
BASELINE_QUERYGYM_DIR = "/mnt/data/son/Thesis/t5/baseline_querygym"
ROUTER_DATA_DIR = "/mnt/data/son/Thesis/t5/ce_data/router/data"
# Same base as llm_router.py: data/{trecdl2019|trecdl2020|dlhard|fiqa|...}/neutral_queries.tsv
NEUTRAL_QUERIES_BASE_DIR = "/mnt/data/son/Thesis/t5/data"

MSMARCO_QRELS_PATH = "/mnt/data/son/Thesis/data/msmarco/qrels.dev.tsv"
MSMARCO_COLLECTION_PATH = "/mnt/data/son/data/msmarco/collection.tsv"


def _as_float(value, default: float = float("nan")) -> float:
    """Convert metric values from eval JSONs while preserving missing values as NaN."""
    if value is None:
        return default
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _metric(metrics: dict, key: str, default: float = float("nan")) -> float:
    return _as_float(metrics.get(key), default)


def _variant_metrics(variant: list) -> Dict[str, float]:
    """
    Return the metric dictionary attached to a variant.

    Older records only had the first six list fields, so this keeps the analysis
    backward-compatible with any in-memory all_eval structure created elsewhere.
    """
    if len(variant) > 6 and isinstance(variant[6], dict):
        return variant[6]
    return {
        "nDCG10": _as_float(variant[0], 0.0),
        "nDCG20": float("nan"),
        "Recall1000": float("nan"),
        "AP10": float("nan"),
        "AP20": float("nan"),
        "mAP": float("nan"),
        "judge_DCG10": _as_float(variant[1], 0.0),
    }


def _make_eval_record(
    true_metrics: dict,
    judge_metrics: dict,
    method: str,
    cosine_default: float,
    query_text: str,
    docs: List[str],
) -> list:
    """
    Keep the legacy list layout used throughout this file, with a metrics dict
    appended for RQ5 utility-oriented analysis.
    """
    nDCG10 = _metric(true_metrics, "nDCG10", 0.0)
    judge_DCG10 = _metric(judge_metrics, "DCG10", 0.0)
    cosine = _metric(true_metrics, "cosine_similarity", cosine_default)
    metrics = {
        "nDCG10": nDCG10,
        "nDCG20": _metric(true_metrics, "nDCG20"),
        "Recall1000": _metric(true_metrics, "Recall1000"),
        "AP10": _metric(true_metrics, "AP10"),
        "AP20": _metric(true_metrics, "AP20"),
        "mAP": _metric(true_metrics, "mAP"),
        "judge_DCG10": judge_DCG10,
        "judge_DCG20": _metric(judge_metrics, "DCG20"),
        "judge_nDCG10": _metric(judge_metrics, "nDCG10"),
        "judge_nDCG20": _metric(judge_metrics, "nDCG20"),
        "judge_Recall1000": _metric(judge_metrics, "Recall1000"),
    }
    return [nDCG10, judge_DCG10, method, cosine, query_text, docs, metrics]


def _fmt(value: float) -> str:
    if value is None or not np.isfinite(value):
        return "   n/a"
    return f"{value:>7.4f}"


def _nanmean(values: List[float]) -> float:
    arr = np.array(values, dtype=float)
    if arr.size == 0 or np.all(np.isnan(arr)):
        return float("nan")
    return float(np.nanmean(arr))


def _router_data_basename(dataset: str, beir_dataset_name: str | None) -> str:
    """Basename for router classification JSON (e.g. trecdl2019, dlhard, fiqa)."""
    if dataset == "trec2019":
        return "trecdl2019"
    if dataset == "trec2020":
        return "trecdl2020"
    if dataset == "dlhard":
        return "dlhard"
    if dataset in ("beir", "bright") and beir_dataset_name:
        return beir_dataset_name
    return dataset


def load_router_labels(
    dataset: str,
    beir_dataset_name: str | None = None,
) -> Dict[str, dict] | None:
    """
    Load LLM router classification labels from ce_data/router/data.
    Returns qid -> {intent, ambiguous, needs_expansion, verbose, has_jargon, query, ...} or None if missing.
    """
    base = _router_data_basename(dataset, beir_dataset_name)
    path = os.path.join(ROUTER_DATA_DIR, f"classify/{base}_neutral_queries_llm_router_deepseek.json")
    if not os.path.isfile(path):
        return None
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    # Normalize: only include entries that have intent (skip errors)
    return {qid: rec for qid, rec in data.items() if isinstance(rec, dict) and "intent" in rec}


def load_neutral_queries(
    dataset: str,
    beir_dataset_name: str | None = None,
) -> Dict[str, str]:
    """
    Load original (neutral) query text from the same TSV paths used by llm_router.py:
    data/{trecdl2019|trecdl2020|dlhard|fiqa|...}/neutral_queries.tsv (qid \\t query).
    Returns qid -> query text; empty dict if file missing.
    """
    # BRIGHT subsets live at data/bright/{subdir}/neutral_queries.tsv
    if dataset == "bright" and beir_dataset_name:
        data_subdir = BRIGHT_DATA_SUBDIR.get(beir_dataset_name, beir_dataset_name.replace("bright-", ""))
        path = os.path.join(BRIGHT_NEUTRAL_QUERIES_BASE, data_subdir, "neutral_queries.tsv")
    else:
        folder = _router_data_basename(dataset, beir_dataset_name)
        path = os.path.join(NEUTRAL_QUERIES_BASE_DIR, folder, "neutral_queries.tsv")
    if not os.path.isfile(path):
        return {}
    out: Dict[str, str] = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split("\t", maxsplit=1)
            if len(parts) != 2:
                continue
            qid, query = parts
            out[str(qid)] = query.strip()
    return out


def read_document(file_path: str) -> Dict[str, str]:
    """Read MSMARCO-style collection.tsv (docid \\t text)."""
    from tqdm import tqdm

    lines: Dict[str, str] = {}
    with open(file_path, "r", encoding="utf-8") as file:
        for _, line in tqdm(enumerate(file), desc=f"read_document({os.path.basename(file_path)})"):
            doc_id, text = line.strip().split("\t", maxsplit=1)
            lines[doc_id] = text.strip()
    return lines


def read_trec(file_path: str) -> Dict[str, List[str]]:
    """Read MSMARCO qrels.dev.tsv (qid docid ...)."""
    from tqdm import tqdm

    lines: Dict[str, List[str]] = {}
    with open(file_path, "r", encoding="utf-8") as file:
        for _, line in tqdm(enumerate(file), desc=f"read_trec({os.path.basename(file_path)})"):
            parts = line.strip().split()
            if not parts:
                continue
            qid, docid = parts[0], parts[1]
            lines[qid] = lines.get(qid, []) + [docid]
    return lines


def _load_reformulated_queries(
    model: str,
    method: str,
    dataset_subdir: str,
    all_queries: Dict[str, str],
) -> None:
    """
    Populate all_queries with reformulated query text for a given method/dataset,
    if the TSV file exists.
    """
    tsv_path = os.path.join(
        BASELINE_QUERYGYM_DIR,
        model,
        method,
        dataset_subdir,
        "queries",
        "reformulated_queries.tsv",
    )
    print(f"Loading reformulated queries from {tsv_path}")
    try:
        df = pd.read_csv(tsv_path, sep="\t", header=None, names=["qid", "reformulated_query"])
        for qid, query in zip(df["qid"], df["reformulated_query"]):
            qid_str = str(qid)
            if qid_str not in all_queries:
                all_queries[qid_str] = query
    except Exception as e:  # noqa: BLE001
        # Keep behavior similar to the notebook: just log and continue.
        print(e, method)


def load_trec2020_query2doc(
    model: str = "Qwen2.5-7B-Instruct",
    judge: str = "deepseek",
    retriever: str = "",
    variant: str = "",
    skip_methods: Set[int] | None = None,
) -> Tuple[Dict[str, List[list]], Dict[str, str]]:
    """
    Load QUERY2DOC / Modified QREL evaluation for TREC 2020.

    Args:
        retriever: Optional dense retriever variant (e.g., 'ance', 'bge'). When set,
                   uses ``{retriever}_eval_XXXX.json`` files and the
                   ``2020_modified_qrels_{retriever}_{judge}`` directory.
        variant: Optional extra label inserted before the judge name in the qrels
                 folder (e.g., 'lw' → ``2020_modified_qrels_lw_{judge}``).

    Returns:
        all_eval: query_id → list of [nDCG10, DCG10, method, cosine, reformulated_query, docs]
        all_queries: query_id → original/reformulated query text (from baseline_querygym)
    """
    all_eval: Dict[str, List[list]] = defaultdict(list)
    all_qrels: Dict[str, List[str]] = defaultdict(list)
    eval_name: Dict[str, Dict[str, list]] = defaultdict(dict)
    all_queries: Dict[str, str] = {}

    eval_dir = os.path.join(UMBRELLA_BASE_DIR, model, "eval20_methods")
    trec_dir = os.path.join(UMBRELLA_BASE_DIR, model, "trecdl20_methods")
    if retriever:
        qrels_folder = f"2020_modified_qrels_{retriever}_{judge}"
    elif variant:
        qrels_folder = f"2020_modified_qrels_{variant}_{judge}"
    else:
        qrels_folder = f"2020_modified_qrels_{judge}"
    qrels_eval_dir = os.path.join(UMBRELLA_BASE_DIR, model, qrels_folder, "eval")
    qrels_dir = os.path.join(UMBRELLA_BASE_DIR, model, qrels_folder)

    eval_files = sorted(os.listdir(eval_dir)) if retriever else _iter_eval_method_files(eval_dir)
    for item in eval_files:
        if retriever:
            file_name = item
            if not file_name.startswith(f"{retriever}_eval_"):
                continue
            suffix = file_name.replace(f"{retriever}_eval_", "").replace(".json", "")
            idx = int(suffix)
            eval_q_file = file_name.replace(f"{retriever}_", "")
        else:
            file_name, suffix, idx, eval_q_file = item

        if skip_methods and idx in skip_methods:
            continue
        method = METHOD_MAPPING[idx]

        all_qrels_each_method: Dict[str, List[str]] = defaultdict(list)

        # Populate queries for this dataset (2020)
        _load_reformulated_queries(model, method, "2020", all_queries)

        if retriever:
            # Dense qrels are only needed for judge/SoftOracle evidence. Transfer
            # scoring can still use the retriever eval JSONs when qrels are absent.
            qrel_path = os.path.join(qrels_dir, f"{suffix}.qrel")
            try:
                with open(qrel_path, "r", encoding="utf-8") as f_qrel:
                    for line in f_qrel:
                        parts = line.strip().split()
                        if not parts:
                            continue
                        qid, docid = parts[0], parts[2]
                        all_qrels_each_method[qid].append(docid)
                        all_qrels[qid].append(docid)
            except FileNotFoundError:
                pass
        else:
            trec_path = os.path.join(trec_dir, f"{suffix}.trec")
            with open(trec_path, "r", encoding="utf-8") as f_trec:
                for line in f_trec:
                    qid, _, docid, _, _, _ = line.strip().split()
                    all_qrels_each_method[qid].append(docid)
                    all_qrels[qid].append(docid)

        with open(os.path.join(eval_dir, file_name), "r", encoding="utf-8") as f_eval:
            data = json.load(f_eval)
        judge_path = os.path.join(qrels_eval_dir, eval_q_file)
        try:
            with open(judge_path, "r", encoding="utf-8") as f_eval_q:
                data1 = json.load(f_eval_q)
        except FileNotFoundError:
            data1 = {qid: {} for qid in data}

        for query_id in data:
            all_eval[query_id].append(
                _make_eval_record(
                    true_metrics=data[query_id],
                    judge_metrics=data1.get(query_id, {}),
                    method=method,
                    cosine_default=1,
                    query_text=all_queries.get(query_id, ""),
                    docs=all_qrels_each_method.get(query_id, []),
                ),
            )
            eval_name[method][query_id] = [data[query_id]["nDCG10"], data1.get(query_id, {}).get("DCG10", 0.0)]

    for query_id in all_eval:
        all_eval[query_id].sort(key=lambda x: (x[1], x[3]), reverse=True)

    return dict(all_eval), all_queries


def load_dlhard_query2doc(
    model: str = "Qwen2.5-7B-Instruct",
    judge: str = "deepseek",
    retriever: str = "",
    variant: str = "",
    skip_methods: Set[int] | None = None,
) -> Tuple[Dict[str, List[list]], Dict[str, str]]:
    """
    Load QUERY2DOC / Modified QREL evaluation for DLHARD.

    Args:
        retriever: Optional dense retriever variant (e.g., 'ance', 'bge'). When set,
                   uses ``{retriever}_eval_XXXX.json`` files and the
                   ``dlhard_modified_qrels_{retriever}_{judge}`` directory.
        variant: Optional extra label inserted before the judge name in the qrels
                 folder (e.g., 'lw' → ``dlhard_modified_qrels_lw_{judge}``).
    """
    all_eval_hard: Dict[str, List[list]] = defaultdict(list)
    all_qrels: Dict[str, List[str]] = defaultdict(list)
    eval_name: Dict[str, Dict[str, list]] = defaultdict(dict)
    all_queries: Dict[str, str] = {}

    eval_dir = os.path.join(UMBRELLA_BASE_DIR, model, "eval_dlhard_methods")
    trec_dir = os.path.join(UMBRELLA_BASE_DIR, model, "trec_dlhard_methods")
    if retriever:
        qrels_folder = f"dlhard_modified_qrels_{retriever}_{judge}"
    elif variant:
        qrels_folder = f"dlhard_modified_qrels_{variant}_{judge}"
    else:
        qrels_folder = f"dlhard_modified_qrels_{judge}"
    qrels_eval_dir = os.path.join(UMBRELLA_BASE_DIR, model, qrels_folder, "eval")
    qrels_dir = os.path.join(UMBRELLA_BASE_DIR, model, qrels_folder)

    eval_files = sorted(os.listdir(eval_dir)) if retriever else _iter_eval_method_files(eval_dir)
    for item in eval_files:
        if retriever:
            file_name = item
            if not file_name.startswith(f"{retriever}_eval_"):
                continue
            suffix = file_name.replace(f"{retriever}_eval_", "").replace(".json", "")
            idx = int(suffix)
            eval_q_file = file_name.replace(f"{retriever}_", "")
        else:
            file_name, suffix, idx, eval_q_file = item

        if skip_methods and idx in skip_methods:
            continue
        method = METHOD_MAPPING[idx]

        all_qrels_each_method: Dict[str, List[str]] = defaultdict(list)

        _load_reformulated_queries(model, method, "dlhard", all_queries)

        if retriever:
            # Dense qrels are only needed for judge/SoftOracle evidence. Transfer
            # scoring can still use the retriever eval JSONs when qrels are absent.
            qrel_path = os.path.join(qrels_dir, f"{suffix}.qrel")
            try:
                with open(qrel_path, "r", encoding="utf-8") as f_qrel:
                    for line in f_qrel:
                        parts = line.strip().split()
                        if not parts:
                            continue
                        qid, docid = parts[0], parts[2]
                        all_qrels_each_method[qid].append(docid)
                        all_qrels[qid].append(docid)
            except FileNotFoundError:
                pass
        else:
            trec_path = os.path.join(trec_dir, f"{suffix}.trec")
            with open(trec_path, "r", encoding="utf-8") as f_trec:
                for line in f_trec:
                    qid, _, docid, _, _, _ = line.strip().split()
                    all_qrels_each_method[qid].append(docid)
                    all_qrels[qid].append(docid)

        with open(os.path.join(eval_dir, file_name), "r", encoding="utf-8") as f_eval:
            data = json.load(f_eval)
        judge_path = os.path.join(qrels_eval_dir, eval_q_file)
        try:
            with open(judge_path, "r", encoding="utf-8") as f_eval_q:
                data1 = json.load(f_eval_q)
        except FileNotFoundError:
            data1 = {qid: {} for qid in data}

        for query_id in data:
            all_eval_hard[query_id].append(
                _make_eval_record(
                    true_metrics=data[query_id],
                    judge_metrics=data1.get(query_id, {}),
                    method=method,
                    cosine_default=1,
                    query_text=all_queries.get(query_id, ""),
                    docs=all_qrels_each_method.get(query_id, []),
                ),
            )
            eval_name[method][query_id] = [data[query_id]["nDCG10"], data1.get(query_id, {}).get("DCG10", 0.0)]

    for query_id in all_eval_hard:
        all_eval_hard[query_id].sort(key=lambda x: (x[1], x[3]), reverse=True)

    return dict(all_eval_hard), all_queries


def load_trec2019_query2doc(
    model: str = "Qwen2.5-7B-Instruct",
    judge: str = "deepseek",
    retriever: str = "",
    variant: str = "",
    skip_methods: Set[int] | None = None,
) -> Tuple[Dict[str, List[list]], Dict[str, str]]:
    """
    Load QUERY2DOC / Modified QREL evaluation for TREC 2019.
    Uses modified qrels to attach (docid, rel, text) triples.

    Args:
        retriever: Optional dense retriever variant (e.g., 'ance', 'bge'). When set,
                   uses ``{retriever}_eval_XXXX.json`` files and the
                   ``2019_modified_qrels_{retriever}_{judge}`` directory.
        variant: Optional extra label inserted before the judge name in the qrels
                 folder (e.g., 'lw' → ``2019_modified_qrels_lw_{judge}``).
    """
    all_eval: Dict[str, List[list]] = defaultdict(list)
    all_qrels: Dict[str, List[str]] = defaultdict(list)
    eval_name: Dict[str, Dict[str, list]] = defaultdict(dict)
    all_queries: Dict[str, str] = {}

    collection = read_document(MSMARCO_COLLECTION_PATH)
    _ = read_trec(MSMARCO_QRELS_PATH)  # kept for parity with notebook, currently unused

    eval_dir = os.path.join(UMBRELLA_BASE_DIR, model, "eval19_methods")
    trec_dir = os.path.join(UMBRELLA_BASE_DIR, model, "trecdl19_methods")
    if retriever:
        qrels_folder = f"2019_modified_qrels_{retriever}_{judge}"
    elif variant:
        qrels_folder = f"2019_modified_qrels_{variant}_{judge}"
    else:
        qrels_folder = f"2019_modified_qrels_{judge}"
    qrels_dir = os.path.join(UMBRELLA_BASE_DIR, model, qrels_folder)
    qrels_eval_dir = os.path.join(qrels_dir, "eval")

    eval_files = sorted(os.listdir(eval_dir)) if retriever else _iter_eval_method_files(eval_dir)
    for item in eval_files:
        if retriever:
            file_name = item
            if not file_name.startswith(f"{retriever}_eval_"):
                continue
            suffix = file_name.replace(f"{retriever}_eval_", "").replace(".json", "")
            idx = int(suffix)
            eval_q_file = file_name.replace(f"{retriever}_", "")
        else:
            file_name, suffix, idx, eval_q_file = item

        if skip_methods and idx in skip_methods:
            continue
        method = METHOD_MAPPING[idx]

        # all_qrels_each_method stores plain docids from the full TREC run so that
        # write_trec_files produces a complete 1000-doc run (needed for MAP/Recall@1000).
        # The qrel tuples (docid, rel, text) are kept in qrel_display_each_method for
        # the relevance-distribution display inside analyze_oracle_vs_judge.
        all_qrels_each_method: Dict[str, List[str]] = defaultdict(list)
        qrel_display_each_method: Dict[str, List[tuple]] = defaultdict(list)

        _load_reformulated_queries(model, method, "2019", all_queries)

        qrel_path = os.path.join(qrels_dir, f"{suffix}.qrel")
        try:
            with open(qrel_path, "r", encoding="utf-8") as f_qrel:
                for line in f_qrel:
                    qid, _, docid, rel = line.strip().split()
                    qrel_display_each_method[qid].append((docid, rel, collection.get(docid, "")))
                    all_qrels[qid].append(docid)
        except FileNotFoundError:
            pass

        if retriever:
            # Retriever mode: read docids from the qrel file (same as before)
            for qid, docs in qrel_display_each_method.items():
                for doc in docs:
                    all_qrels_each_method[qid].append(doc[0])
        else:
            # Default (BM25) mode: read the full 1000-doc TREC run for complete MAP/Recall
            trec_path = os.path.join(trec_dir, f"{suffix}.trec")
            with open(trec_path, "r", encoding="utf-8") as f_trec:
                for line in f_trec:
                    qid, _, docid, _, _, _ = line.strip().split()
                    all_qrels_each_method[qid].append(docid)

        with open(os.path.join(eval_dir, file_name), "r", encoding="utf-8") as f_eval:
            data = json.load(f_eval)
        judge_path = os.path.join(qrels_eval_dir, eval_q_file)
        try:
            with open(judge_path, "r", encoding="utf-8") as f_eval_q:
                data1 = json.load(f_eval_q)
        except FileNotFoundError:
            data1 = {qid: {} for qid in data}

        for query_id in data:
            all_eval[query_id].append(
                _make_eval_record(
                    true_metrics=data[query_id],
                    judge_metrics=data1.get(query_id, {}),
                    method=method,
                    cosine_default=0,
                    query_text=all_queries.get(query_id, ""),
                    docs=all_qrels_each_method.get(query_id, []),
                ),
            )
            eval_name[method][query_id] = [data[query_id]["nDCG10"], data1.get(query_id, {}).get("DCG10", 0.0)]

    for query_id in all_eval:
        all_eval[query_id].sort(key=lambda x: (x[1], x[3]), reverse=True)

    return dict(all_eval), all_queries


def load_beir_query2doc(
    dataset_name: str,
    model: str = "Qwen2.5-7B-Instruct",
    judge: str = "deepseek",
    variant: str = "",
    retriever: str = "",
    skip_methods: Set[int] | None = None,
) -> Tuple[Dict[str, List[list]], Dict[str, str]]:
    """
    Load QUERY2DOC / Modified QREL evaluation for BEIR datasets (e.g., 'fiqa').

    variant: Optional suffix appended after the judge name in the qrels folder
             (e.g., 'specific' → ``{dataset}_modified_qrels_{judge}_specific``).
    """
    all_eval: Dict[str, List[list]] = defaultdict(list)
    all_qrels: Dict[str, List[str]] = defaultdict(list)
    eval_name: Dict[str, Dict[str, list]] = defaultdict(dict)
    all_queries: Dict[str, str] = {}

    if retriever:
        qrels_folder = (
            f"{dataset_name}_modified_qrels_{retriever}_{judge}_{variant}"
            if variant else f"{dataset_name}_modified_qrels_{retriever}_{judge}"
        )
    else:
        qrels_folder = f"{dataset_name}_modified_qrels_{judge}_{variant}" if variant else f"{dataset_name}_modified_qrels_{judge}"
    eval_dir = os.path.join(UMBRELLA_BASE_DIR, model, f"eval_{dataset_name}_methods")
    trec_dir = os.path.join(UMBRELLA_BASE_DIR, model, f"trec_{dataset_name}_methods")
    qrels_eval_dir = os.path.join(
        UMBRELLA_BASE_DIR,
        model,
        qrels_folder,
        "eval",
    )

    for file_name in sorted(os.listdir(eval_dir)):
        if retriever:
            if not file_name.startswith(f"{retriever}_eval_") or not file_name.endswith(".json"):
                continue
            suffix = file_name.replace(f"{retriever}_eval_", "").replace(".json", "")
            eval_q_file = f"eval_{suffix}.json"
        else:
            if not file_name.startswith("eval_") or not file_name.endswith(".json"):
                continue
            if any(r in file_name for r in ("ance", "bge", "splade")):
                continue
            # If a _cosine variant exists prefer it; skip the plain file to avoid duplicates
            if "_cosine" not in file_name:
                cosine_variant = file_name.replace(".json", "_cosine.json")
                if os.path.exists(os.path.join(eval_dir, cosine_variant)):
                    continue
            suffix = file_name[len("eval_"):-len(".json")].replace("_cosine", "")
            eval_q_file = f"eval_{suffix}.json"

        idx = int(suffix)
        if skip_methods and idx in skip_methods:
            continue
        method = METHOD_MAPPING[idx]

        all_qrels_each_method: Dict[str, List[str]] = defaultdict(list)

        _load_reformulated_queries(model, method, dataset_name, all_queries)

        trec_path = os.path.join(trec_dir, f"{retriever}_{suffix}.trec" if retriever else f"{suffix}.trec")
        with open(trec_path, "r", encoding="utf-8") as f_trec:
            for line in f_trec:
                qid, _, docid, _, _, _ = line.strip().split()
                all_qrels_each_method[qid].append(docid)
                all_qrels[qid].append(docid)

        with open(os.path.join(eval_dir, file_name), "r", encoding="utf-8") as f_eval:
            data = json.load(f_eval)
        judge_path = os.path.join(qrels_eval_dir, eval_q_file)
        try:
            with open(judge_path, "r", encoding="utf-8") as f_eval_q:
                data1 = json.load(f_eval_q)
        except FileNotFoundError as exc:
            if retriever:
                # Dense transfer can score saved choices without dense judge qrels.
                data1 = {qid: {} for qid in data}
            else:
                raise FileNotFoundError(
                    "Missing BEIR judge eval needed for SoftOracle: "
                    f"{judge_path}. Run judge_and_score_run.py for "
                    f"{dataset_name}/{model} before RouteLLM inference."
                ) from exc

        for query_id in data:
            if query_id not in data1 and data1:
                continue
            all_eval[query_id].append(
                _make_eval_record(
                    true_metrics=data[query_id],
                    judge_metrics=data1.get(query_id, {}),
                    method=method,
                    cosine_default=0,
                    query_text=all_queries.get(query_id, ""),
                    docs=all_qrels_each_method.get(query_id, []),
                ),
            )
            eval_name[method][query_id] = [data[query_id]["nDCG10"], data1.get(query_id, {}).get("DCG10", 0.0)]

    for query_id in all_eval:
        all_eval[query_id].sort(key=lambda x: (x[1], x[3]), reverse=True)

    return dict(all_eval), all_queries


BRIGHT_DATA_SUBDIR = {
    "bright-biology":            "biology",
    "bright-earth-science":      "earth_science",
    "bright-economics":          "economics",
    "bright-psychology":         "psychology",
    "bright-robotics":           "robotics",
    "bright-stackoverflow":      "stackoverflow",
    "bright-sustainable-living": "sustainable_living",
}

BRIGHT_NEUTRAL_QUERIES_BASE = "/mnt/data/son/Thesis/t5/data/bright"


def load_bright_query2doc(
    dataset_name: str,
    model: str = "gpt-4.1",
    judge: str = "deepseek",
    skip_methods: Set[int] | None = None,
) -> Tuple[Dict[str, List[list]], Dict[str, str]]:
    """
    Load evaluation data for a BRIGHT subset (e.g. 'bright-biology').

    Mirrors load_beir_query2doc but reads from:
      eval:  umbrella_eval/{model}/eval_{dataset_name}_methods/
      trec:  umbrella_eval/{model}/trec_{dataset_name}_methods/
      judge: umbrella_eval/{model}/{dataset_name}_modified_qrels_{judge}/eval/  (optional)
      queries: baseline_querygym/{model}/bright/outputs/{method}/{data_subdir}/queries/reformulated_queries.tsv
    """
    all_eval: Dict[str, List[list]] = defaultdict(list)
    all_queries: Dict[str, str] = {}

    data_subdir = BRIGHT_DATA_SUBDIR.get(dataset_name, dataset_name.replace("bright-", ""))
    eval_dir = os.path.join(UMBRELLA_BASE_DIR, model, f"eval_{dataset_name}_methods")
    trec_dir = os.path.join(UMBRELLA_BASE_DIR, model, f"trec_{dataset_name}_methods")
    qrels_folder = f"{dataset_name}_modified_qrels_{judge}"
    qrels_eval_dir = os.path.join(UMBRELLA_BASE_DIR, model, qrels_folder, "eval")

    if not os.path.isdir(eval_dir):
        return {}, {}

    for file_name in sorted(os.listdir(eval_dir)):
        # BRIGHT eval dirs have only eval_NNNN.json (no _cosine variants)
        import re as _re
        m = _re.match(r"^eval_(\d{4})\.json$", file_name)
        if not m:
            continue

        idx = int(m.group(1))
        if skip_methods and idx in skip_methods:
            continue
        method = METHOD_MAPPING[idx]

        # Load reformulated queries for this method
        bright_tsv = os.path.join(
            BASELINE_QUERYGYM_DIR, model, "bright", "outputs",
            method, data_subdir, "queries", "reformulated_queries.tsv",
        )
        try:
            df = pd.read_csv(bright_tsv, sep="\t", header=None, names=["qid", "reformulated_query"])
            for qid, query in zip(df["qid"], df["reformulated_query"]):
                qid_str = str(qid)
                if qid_str not in all_queries:
                    all_queries[qid_str] = query
        except Exception:
            pass

        all_qrels_each_method: Dict[str, List[str]] = defaultdict(list)
        trec_suffix = m.group(1)
        trec_path = os.path.join(trec_dir, f"{trec_suffix}.trec")
        try:
            with open(trec_path, "r", encoding="utf-8") as f_trec:
                for line in f_trec:
                    parts = line.strip().split()
                    if len(parts) >= 3:
                        qid, docid = parts[0], parts[2]
                        all_qrels_each_method[qid].append(docid)
        except FileNotFoundError:
            pass

        with open(os.path.join(eval_dir, file_name), "r", encoding="utf-8") as f_eval:
            data = json.load(f_eval)
        judge_path = os.path.join(qrels_eval_dir, file_name)
        try:
            with open(judge_path, "r", encoding="utf-8") as f_eval_q:
                data1 = json.load(f_eval_q)
        except FileNotFoundError:
            data1 = {qid: {} for qid in data}

        for query_id in data:
            all_eval[query_id].append(
                _make_eval_record(
                    true_metrics=data[query_id],
                    judge_metrics=data1.get(query_id, {}),
                    method=method,
                    cosine_default=0,
                    query_text=all_queries.get(query_id, ""),
                    docs=all_qrels_each_method.get(query_id, []),
                ),
            )

    for query_id in all_eval:
        all_eval[query_id].sort(key=lambda x: (x[1], x[3]), reverse=True)

    # Load neutral queries from data/bright/{subdir}/neutral_queries.tsv
    neutral_queries: Dict[str, str] = {}
    nq_path = os.path.join(BRIGHT_NEUTRAL_QUERIES_BASE, data_subdir, "neutral_queries.tsv")
    try:
        with open(nq_path, "r", encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split("\t", maxsplit=1)
                if len(parts) == 2:
                    neutral_queries[str(parts[0])] = parts[1]
        for qid, q in neutral_queries.items():
            if qid not in all_queries:
                all_queries[qid] = q
    except FileNotFoundError:
        pass

    return dict(all_eval), all_queries


def _oracle_choice(variants: List[list]) -> list:
    return variants[max(range(len(variants)), key=lambda i: (variants[i][0], variants[i][3]))]


def _judge_choice(variants: List[list]) -> list:
    return variants[max(range(len(variants)), key=lambda i: (variants[i][1], variants[i][3]))]


def _method_choice(variants: List[list], method: str) -> list | None:
    for variant in variants:
        if variant[2] == method:
            return variant
    return None


def _choice_mean(choices: List[list], metric_key: str) -> float:
    return _nanmean([_variant_metrics(choice).get(metric_key, float("nan")) for choice in choices])


def _best_fixed_method(all_eval: Dict[str, List[list]], metric_key: str = "nDCG10") -> Tuple[str | None, float]:
    method_scores: Dict[str, List[float]] = defaultdict(list)
    for variants in all_eval.values():
        for variant in variants:
            score = _variant_metrics(variant).get(metric_key, float("nan"))
            if np.isfinite(score):
                method_scores[variant[2]].append(score)
    if not method_scores:
        return None, float("nan")
    best_method = max(method_scores, key=lambda m: _nanmean(method_scores[m]))
    return best_method, _nanmean(method_scores[best_method])


def _help_hurt_rates(
    selector_choices: Dict[str, list],
    baseline_choices: Dict[str, list],
    metric_key: str = "nDCG10",
    tol: float = 1e-12,
) -> Tuple[int, int, int, float]:
    helped = hurt = same = 0
    deltas: List[float] = []
    for qid, selector in selector_choices.items():
        baseline = baseline_choices.get(qid)
        if baseline is None:
            continue
        selector_score = _variant_metrics(selector).get(metric_key, float("nan"))
        baseline_score = _variant_metrics(baseline).get(metric_key, float("nan"))
        if not (np.isfinite(selector_score) and np.isfinite(baseline_score)):
            continue
        delta = selector_score - baseline_score
        deltas.append(delta)
        if delta > tol:
            helped += 1
        elif delta < -tol:
            hurt += 1
        else:
            same += 1
    return helped, hurt, same, _nanmean(deltas)


def _oracle_gap_closure(
    oracle_choices: Dict[str, list],
    selector_choices: Dict[str, list],
    baseline_choices: Dict[str, list],
    metric_key: str = "nDCG10",
) -> Tuple[float, float, int]:
    """
    Return aggregate and per-query oracle-gap closure:
    (selector - baseline) / (oracle - baseline).
    """
    oracle_scores: List[float] = []
    selector_scores: List[float] = []
    baseline_scores: List[float] = []
    per_query: List[float] = []

    for qid, oracle in oracle_choices.items():
        selector = selector_choices.get(qid)
        baseline = baseline_choices.get(qid)
        if selector is None or baseline is None:
            continue
        oracle_score = _variant_metrics(oracle).get(metric_key, float("nan"))
        selector_score = _variant_metrics(selector).get(metric_key, float("nan"))
        baseline_score = _variant_metrics(baseline).get(metric_key, float("nan"))
        if not all(np.isfinite(x) for x in [oracle_score, selector_score, baseline_score]):
            continue

        oracle_scores.append(oracle_score)
        selector_scores.append(selector_score)
        baseline_scores.append(baseline_score)
        denom = oracle_score - baseline_score
        if denom > 1e-12:
            per_query.append((selector_score - baseline_score) / denom)

    aggregate_denom = _nanmean(oracle_scores) - _nanmean(baseline_scores)
    aggregate = (
        (_nanmean(selector_scores) - _nanmean(baseline_scores)) / aggregate_denom
        if aggregate_denom > 1e-12
        else float("nan")
    )
    per_query_mean = _nanmean(per_query)
    return aggregate, per_query_mean, len(per_query)


def report_rq5_selector_quality(all_eval: Dict[str, List[list]]) -> None:
    """
    RQ5: decision/utility-oriented selector evaluation.

    Correlation can say whether the judge scores move with true utility, but this
    block asks the routing question directly: did the selector choose a useful
    reformulation, how close was it to oracle, and did it collapse to a fixed
    policy?
    """
    if not all_eval:
        return

    oracle_choices = {qid: _oracle_choice(variants) for qid, variants in all_eval.items()}
    selector_choices = {qid: _judge_choice(variants) for qid, variants in all_eval.items()}

    original_choices = {
        qid: original
        for qid, variants in all_eval.items()
        if (original := _method_choice(variants, "original")) is not None
    }

    best_fixed, best_fixed_mean = _best_fixed_method(all_eval, metric_key="nDCG10")
    best_fixed_choices = {
        qid: choice
        for qid, variants in all_eval.items()
        if best_fixed is not None and (choice := _method_choice(variants, best_fixed)) is not None
    }

    print("\n" + "=" * 80)
    print("RQ5 SELECTOR QUALITY: DECISION-ORIENTED EVALUATION")
    print("=" * 80)

    print("\nRetrieval effectiveness of the selected output")
    print(f"{'Strategy':<30} {'N':>5} {'nDCG@10':>10} {'nDCG@20':>10} {'mAP':>10} {'Recall@1k':>11}")
    print("-" * 84)

    strategy_rows = [
        ("Oracle", list(oracle_choices.values())),
        ("Judge selector", list(selector_choices.values())),
    ]
    if original_choices:
        strategy_rows.append(("Original query", list(original_choices.values())))
    if best_fixed and best_fixed_choices:
        strategy_rows.append((f"Best fixed: {best_fixed}", list(best_fixed_choices.values())))

    for label, choices in strategy_rows:
        ndcg10 = _choice_mean(choices, "nDCG10")
        ndcg20 = _choice_mean(choices, "nDCG20")
        map1000 = _choice_mean(choices, "mAP")
        recall1000 = _choice_mean(choices, "Recall1000")
        print(
            f"{label:<30} {len(choices):>5} "
            f"{_fmt(ndcg10):>10} {_fmt(ndcg20):>10} {_fmt(map1000):>10} {_fmt(recall1000):>11}"
        )

    n_queries = len(selector_choices)
    exact = sum(1 for qid in selector_choices if selector_choices[qid][2] == oracle_choices[qid][2])
    selector_ndcg10 = np.array([_variant_metrics(selector_choices[qid])["nDCG10"] for qid in selector_choices])
    oracle_ndcg10 = np.array([_variant_metrics(oracle_choices[qid])["nDCG10"] for qid in selector_choices])
    regrets = oracle_ndcg10 - selector_ndcg10

    near_abs_001 = int(np.sum(regrets <= 0.01 + 1e-12))
    near_abs_005 = int(np.sum(regrets <= 0.05 + 1e-12))
    near_ratio_095 = int(np.sum(selector_ndcg10 >= 0.95 * oracle_ndcg10 - 1e-12))

    print("\nDecision quality against the nDCG@10 oracle")
    print(f"  Selection accuracy vs oracle: {exact}/{n_queries} ({exact/n_queries*100:.1f}%)")
    print(f"  Near-oracle rate, regret <= 0.01: {near_abs_001}/{n_queries} ({near_abs_001/n_queries*100:.1f}%)")
    print(f"  Near-oracle rate, regret <= 0.05: {near_abs_005}/{n_queries} ({near_abs_005/n_queries*100:.1f}%)")
    print(f"  Near-oracle rate, selected >= 95% of oracle: {near_ratio_095}/{n_queries} ({near_ratio_095/n_queries*100:.1f}%)")
    print(f"  Mean regret:   {float(np.mean(regrets)):.4f}")
    print(f"  Median regret: {float(np.median(regrets)):.4f}")
    print(f"  95th-pct regret: {float(np.percentile(regrets, 95)):.4f}")
    print(f"  Max regret:    {float(np.max(regrets)):.4f}")

    baseline_blocks = []
    if original_choices:
        baseline_blocks.append(("original query", original_choices))
    if best_fixed_choices:
        baseline_blocks.append((f"best fixed ({best_fixed})", best_fixed_choices))

    if baseline_blocks:
        print("\nHelp/hurt and oracle-gap closure, measured by nDCG@10")
        print(
            f"{'Baseline':<24} {'Help':>7} {'Hurt':>7} {'Same':>7} "
            f"{'MeanΔ':>9} {'GapClose(avg)':>14} {'GapClose/q':>12}"
        )
        print("-" * 90)
        for label, baseline in baseline_blocks:
            helped, hurt, same, mean_delta = _help_hurt_rates(selector_choices, baseline)
            agg_close, per_q_close, n_gap = _oracle_gap_closure(oracle_choices, selector_choices, baseline)
            print(
                f"{label:<24} {helped:>7} {hurt:>7} {same:>7} "
                f"{_fmt(mean_delta):>9} {_fmt(agg_close):>14} {_fmt(per_q_close):>12}  (n_gap={n_gap})"
            )

    selection_counts = Counter(choice[2] for choice in selector_choices.values())
    total = sum(selection_counts.values())
    probs = np.array([count / total for count in selection_counts.values()], dtype=float)
    entropy = float(-np.sum(probs * np.log2(probs + 1e-12))) if total else float("nan")
    max_share = float(np.max(probs)) if total else float("nan")

    print("\nMethod selection frequency")
    print(f"  Selection entropy: {entropy:.4f}; max method share: {max_share*100:.1f}%")
    if best_fixed:
        selector_mean = _choice_mean(list(selector_choices.values()), "nDCG10")
        print(
            f"  Best fixed by avg nDCG@10: {best_fixed} ({best_fixed_mean:.4f}); "
            f"selector - best fixed = {selector_mean - best_fixed_mean:+.4f}"
        )
    print(f"{'Method':<24} {'#Selected':>10} {'%Selected':>11}")
    print("-" * 50)
    for method, count in selection_counts.most_common():
        print(f"{method:<24} {count:>10} {count/total*100:>10.1f}%")


def _overlap_doc_id(doc) -> str:
    """Return a stable docid from either a plain docid or a tuple/list record."""
    return str(doc[0] if isinstance(doc, (tuple, list)) else doc)


def _top_unique_docids(docs: List[str], cutoff: int) -> List[str]:
    """Top-k docids, de-duplicated within one method while preserving order."""
    out: List[str] = []
    seen: Set[str] = set()
    for doc in docs:
        docid = _overlap_doc_id(doc)
        if docid in seen:
            continue
        out.append(docid)
        seen.add(docid)
        if len(out) >= cutoff:
            break
    return out


def report_document_overlap_cost(
    all_eval: Dict[str, List[list]],
    cutoffs: Tuple[int, ...] = (10, 5, 3),
    exclude_methods: Set[str] | None = None,
    example_limit: int = 5,
) -> None:
    """
    Estimate judgment cost after de-duplicating documents shared by methods.

    The naive cost is sum(method top-k docs). The effective cost is the number
    of unique docids per query after pooling all selected methods' top-k docs.
    By default this is called with original excluded, matching the 10-method
    reformulation cost model (10 methods x k docs).
    """
    if not all_eval:
        return

    exclude_methods = exclude_methods or set()

    print("\n" + "=" * 80)
    print("DOCUMENT OVERLAP / JUDGMENT COST ESTIMATE")
    print("=" * 80)
    if exclude_methods:
        excluded = ", ".join(sorted(exclude_methods))
        print(f"Excluded methods: {excluded}")
    print("Naive cost = method top-k documents; effective cost = unique docids per query.")

    print(
        f"\n{'Cutoff':<8} {'Queries':>7} {'Methods/q':>10} {'Naive/q':>10} "
        f"{'Unique/q':>10} {'Saved/q':>9} {'Micro reduction':>16}"
    )
    print("-" * 78)

    examples_by_cutoff: Dict[int, List[tuple]] = {}

    for cutoff in cutoffs:
        total_naive = 0
        total_unique = 0
        per_query_methods: List[int] = []
        per_query_naive: List[int] = []
        per_query_unique: List[int] = []
        reused_doc_frequency: Counter[int] = Counter()
        reused_examples: List[tuple] = []

        for query_id, variants in all_eval.items():
            doc_to_methods: Dict[str, Set[str]] = defaultdict(set)
            n_methods = 0
            naive = 0

            for variant in variants:
                method = variant[2]
                if method in exclude_methods:
                    continue
                docs = _top_unique_docids(variant[5], cutoff)
                if not docs:
                    continue
                n_methods += 1
                naive += len(docs)
                for docid in docs:
                    doc_to_methods[docid].add(method)

            if naive == 0:
                continue

            unique = len(doc_to_methods)
            total_naive += naive
            total_unique += unique
            per_query_methods.append(n_methods)
            per_query_naive.append(naive)
            per_query_unique.append(unique)

            for docid, methods in doc_to_methods.items():
                if len(methods) > 1:
                    reused_doc_frequency[len(methods)] += 1
                    reused_examples.append((len(methods), query_id, docid, sorted(methods)))

        n_queries = len(per_query_naive)
        if total_naive == 0 or n_queries == 0:
            print(f"top-{cutoff:<4} {'0':>7} {'n/a':>10} {'n/a':>10} {'n/a':>10} {'n/a':>9} {'n/a':>16}")
            examples_by_cutoff[cutoff] = []
            continue

        saved = total_naive - total_unique
        reduction = saved / total_naive
        avg_methods = float(np.mean(per_query_methods))
        avg_naive = float(np.mean(per_query_naive))
        avg_unique = float(np.mean(per_query_unique))
        avg_saved = avg_naive - avg_unique

        print(
            f"top-{cutoff:<4} {n_queries:>7} {avg_methods:>10.2f} {avg_naive:>10.2f} "
            f"{avg_unique:>10.2f} {avg_saved:>9.2f} {reduction*100:>15.1f}%"
        )

        if reused_doc_frequency:
            reuse_parts = [
                f"{n_methods} methods: {count}"
                for n_methods, count in sorted(reused_doc_frequency.items())
            ]
            print(f"         reused qid-doc pairs by multiplicity: {', '.join(reuse_parts)}")

        reused_examples.sort(key=lambda x: (-x[0], x[1], x[2]))
        examples_by_cutoff[cutoff] = reused_examples[:example_limit]

    for cutoff in cutoffs:
        examples = examples_by_cutoff.get(cutoff, [])
        if not examples:
            continue
        print(f"\nMost reused qid-doc pairs at top-{cutoff}")
        print(f"{'qid':<12} {'docid':<18} {'#methods':>8}  methods")
        print("-" * 72)
        for n_methods, query_id, docid, methods in examples:
            method_str = ", ".join(methods)
            print(f"{query_id:<12} {docid:<18} {n_methods:>8}  {method_str}")


def analyze_oracle_vs_judge(
    all_eval: Dict[str, List[list]],
    all_queries: Dict[str, str] | None = None,
    original_queries: Dict[str, str] | None = None,
) -> None:
    """
    Reproduce the Oracle vs Judge disagreement analysis from the notebook,
    given a prepared all_eval structure.
    original_queries: optional qid -> text from neutral_queries.tsv (same source as llm_router); used for "original_query" when present.
    """
    if all_queries is None:
        all_queries = {}
    orig_map = original_queries or {}

    disagreements: List[dict] = []
    agreements: List[str] = []
    query_comparisons: List[dict] = []

    oracles: List[dict] = []
    judges: List[dict] = []
    worst: List[float] = []
    avg: List[float] = []

    oracle_method_scores: Dict[str, List[float]] = defaultdict(list)
    oracle_method_judges: Dict[str, List[float]] = defaultdict(list)
    judge_method_scores: Dict[str, List[float]] = defaultdict(list)
    judge_method_judges: Dict[str, List[float]] = defaultdict(list)
    all_method_scores: Dict[str, List[float]] = defaultdict(list)
    all_method_judgedcg: Dict[str, List[float]] = defaultdict(list)

    # For RouteLLM-style strong/weak metrics
    strong_best: List[float] = []
    weak_best: List[float] = []
    judge_ndcgs: List[float] = []
    judge_strong_calls = 0

    for query_id, variants in all_eval.items():
        for v in variants:
            all_method_scores[v[2]].append(v[0])
            all_method_judgedcg[v[2]].append(v[1])

        oracle_idx = max(range(len(variants)), key=lambda i: (variants[i][0], variants[i][3]))
        oracle_choice = variants[oracle_idx]

        judge_idx = max(range(len(variants)), key=lambda i: (variants[i][1], variants[i][3]))
        judge_choice = variants[judge_idx]

        # Per-query utilities split by strong/weak tiers
        scores_this_query = {v[2]: v[0] for v in variants}
        strong_scores = [scores_this_query[m] for m in STRONG_METHODS if m in scores_this_query]
        weak_scores = [scores_this_query[m] for m in WEAK_METHODS if m in scores_this_query]
        if strong_scores:
            strong_best.append(max(strong_scores))
        else:
            strong_best.append(max(scores_this_query.values()))
        if weak_scores:
            weak_best.append(max(weak_scores))
        else:
            weak_best.append(min(scores_this_query.values()))
        judge_ndcgs.append(judge_choice[0])
        if judge_choice[2] in STRONG_METHODS:
            judge_strong_calls += 1

        oracles.append(
            {
                "query_id": query_id,
                "query_text": oracle_choice[4],
                "oracle_method": oracle_choice[2],
                "oracle_ndcg": oracle_choice[0],
                "oracle_dcg": oracle_choice[1],
                "oracle_docs": oracle_choice[5],
            },
        )
        judges.append(
            {
                "query_id": query_id,
                "query_text": judge_choice[4],
                "judge_method": judge_choice[2],
                "judge_ndcg": judge_choice[0],
                "judge_dcg": judge_choice[1],
                "judge_docs": judge_choice[5],
            },
        )

        json_record = {
            "query_id": query_id,
            "original_query": orig_map.get(query_id, all_queries.get(query_id, "")),
            "oracle_query_text": oracle_choice[4],
            "judge_query_text": judge_choice[4],
        }
        query_comparisons.append(json_record)

        avg.append(sum(i[0] for i in variants) / len(variants))
        worst.append(min(i[0] for i in variants))

        oracle_method_scores[oracle_choice[2]].append(oracle_choice[0])
        oracle_method_judges[oracle_choice[2]].append(oracle_choice[1])
        judge_method_scores[judge_choice[2]].append(judge_choice[0])
        judge_method_judges[judge_choice[2]].append(judge_choice[1])

        if oracle_choice[2] != judge_choice[2]:
            disagreements.append(
                {
                    "query_id": query_id,
                    "query_text": oracle_choice[4],
                    "oracle_method": oracle_choice[2],
                    "oracle_ndcg": oracle_choice[0],
                    "oracle_dcg": oracle_choice[1],
                    "oracle_docs": oracle_choice[5],
                    "judge_method": judge_choice[2],
                    "judge_ndcg": judge_choice[0],
                    "judge_dcg": judge_choice[1],
                    "judge_docs": judge_choice[5],
                    "ndcg_gap": oracle_choice[0] - judge_choice[0],
                    "all_variants": [(v[2], v[0], v[1], v[3], v[4]) for v in variants],
                },
            )
        else:
            agreements.append(query_id)

    print("=" * 80)
    print("SUMMARY")
    print("=" * 80)
    print(f"Agreements: {len(agreements)}/{len(all_eval)}")
    print(f"Disagreements: {len(disagreements)}/{len(all_eval)}")
    print(f"Agreement Rate: {len(agreements) / len(all_eval) * 100:.2f}%")

    avg_ndcg_gap = (
        sum(d["ndcg_gap"] for d in disagreements) / len(disagreements) if disagreements else 0
    )
    print(f"Avg NDCG Loss on Disagreements: {avg_ndcg_gap:.4f}")

    avg_ndcg_oracle = sum(d["oracle_ndcg"] for d in oracles) / len(oracles) if oracles else 0
    print(f"Avg NDCG of Oracle: {avg_ndcg_oracle:.4f}")

    avg_ndcg_judge = sum(d["judge_ndcg"] for d in judges) / len(judges) if judges else 0
    print(f"Avg NDCG of Judge: {avg_ndcg_judge:.4f}")

    print(f"Avg NDCG of Worst: {sum(worst) / len(worst):.4f}")
    print(f"Avg NDCG of Avg: {sum(avg) / len(avg):.4f}")

    report_rq5_selector_quality(all_eval)
    report_document_overlap_cost(all_eval, exclude_methods={"original"})

    # Pairwise accuracy: fraction of (method_i, method_j) pairs per query where
    # the judge's DCG ordering agrees with the true nDCG ordering.
    # Pairs tied in true nDCG are excluded.
    _pw_concordant = 0
    _pw_discordant = 0
    _pw_per_query: List[float] = []
    for _variants in all_eval.values():
        _qc = _qd = 0
        for _i in range(len(_variants)):
            for _j in range(_i + 1, len(_variants)):
                _true_diff = _variants[_i][0] - _variants[_j][0]
                _judge_diff = _variants[_i][1] - _variants[_j][1]
                if _true_diff == 0:
                    continue
                if (_true_diff > 0) == (_judge_diff > 0):
                    _qc += 1; _pw_concordant += 1
                else:
                    _qd += 1; _pw_discordant += 1
        _tot = _qc + _qd
        if _tot > 0:
            _pw_per_query.append(_qc / _tot)
    _pw_total = _pw_concordant + _pw_discordant
    _pw_overall = _pw_concordant / _pw_total if _pw_total else float("nan")
    _pw_avg_per_q = float(np.mean(_pw_per_query)) if _pw_per_query else float("nan")
    print(f"Pairwise Accuracy (micro, all pairs): {_pw_overall:.4f}")
    print(f"Pairwise Accuracy (macro, avg/query): {_pw_avg_per_q:.4f}")

    # ------------------------------------------------------------------
    # RouteLLM-style quality–cost metrics (SoftOracle as router)
    # ------------------------------------------------------------------
    if strong_best and weak_best and judge_ndcgs:
        strong_arr = np.array(strong_best, dtype=float)
        weak_arr = np.array(weak_best, dtype=float)
        judge_arr = np.array(judge_ndcgs, dtype=float)

        strong_mean = float(np.mean(strong_arr))
        weak_mean = float(np.mean(weak_arr))
        judge_mean = float(np.mean(judge_arr))

        gap_sw = strong_mean - weak_mean
        pgr_judge = (judge_mean - weak_mean) / gap_sw if gap_sw > 1e-9 else 1.0
        judge_cost = judge_strong_calls / len(all_eval) if all_eval else 0.0

        print("\nRouteLLM-style gap metrics (SoftOracle as router over strong/weak tiers):")
        print(f"  Avg strong-oracle utility (best STRONG method): {strong_mean:.4f}")
        print(f"  Avg weak-baseline utility (best WEAK method):  {weak_mean:.4f}")
        print(f"  Avg SoftOracle utility (judge choice):        {judge_mean:.4f}")
        print(f"  PGR(SoftOracle; weak→strong gap):             {pgr_judge:.4f}")
        print(f"  Strong-call rate (cost):                      {judge_cost*100:5.1f}%")


    # ==================================================================
    # ANALYSIS 1a: Oracle Winner Distribution
    # ==================================================================
    print("\n" + "=" * 80)
    print("ANALYSIS 1a: Oracle Winner Distribution")
    print("=" * 80)

    oracle_winner_counts = Counter()
    judge_winner_counts = Counter()
    for query_id, variants in all_eval.items():
        oracle_idx = max(range(len(variants)), key=lambda i: (variants[i][0], variants[i][3]))
        judge_idx = max(range(len(variants)), key=lambda i: (variants[i][1], variants[i][3]))
        oracle_winner_counts[variants[oracle_idx][2]] += 1
        judge_winner_counts[variants[judge_idx][2]] += 1

    total_queries = len(all_eval)
    print(f"\n{'Method':<25} {'#Oracle':>8} {'%Oracle':>8} {'#Judge':>8} {'%Judge':>8}")
    print("-" * 60)
    all_methods_sorted = sorted(
        set(list(oracle_winner_counts.keys()) + list(judge_winner_counts.keys())),
        key=lambda m: -oracle_winner_counts.get(m, 0),
    )
    cumulative_oracle = 0
    for method in all_methods_sorted:
        o_cnt = oracle_winner_counts.get(method, 0)
        j_cnt = judge_winner_counts.get(method, 0)
        cumulative_oracle += o_cnt
        print(
            f"{method:<25} {o_cnt:>8} {o_cnt/total_queries*100:>7.1f}% "
            f"{j_cnt:>8} {j_cnt/total_queries*100:>7.1f}%"
        )
    # Top-K coverage
    print(f"\nTop-K method coverage (Oracle):")
    cumul = 0
    for i, method in enumerate(all_methods_sorted, 1):
        cumul += oracle_winner_counts.get(method, 0)
        print(f"  Top-{i} methods: {cumul}/{total_queries} = {cumul/total_queries*100:.1f}%")
        if cumul == total_queries:
            break

    # Majority-class baseline
    best_method = all_methods_sorted[0]
    best_method_ndcgs = []
    oracle_ndcgs = []
    for query_id, variants in all_eval.items():
        oracle_idx = max(range(len(variants)), key=lambda i: (variants[i][0], variants[i][3]))
        oracle_ndcgs.append(variants[oracle_idx][0])
        for v in variants:
            if v[2] == best_method:
                best_method_ndcgs.append(v[0])
                break
    if best_method_ndcgs:
        print(f"\nMajority-class baseline (always pick '{best_method}'):")
        print(f"  Avg nDCG: {np.mean(best_method_ndcgs):.4f}  (oracle: {np.mean(oracle_ndcgs):.4f})")
        print(f"  Gap to oracle: {np.mean(oracle_ndcgs) - np.mean(best_method_ndcgs):.4f}")

    # Expert utilization metrics (entropy / Gini / dominance)
    def _util_stats(counts: Counter) -> Tuple[float, float, float]:
        if not counts:
            return float("nan"), float("nan"), float("nan")
        total = float(sum(counts.values()))
        probs = np.array([c / total for c in counts.values()], dtype=float)
        entropy = float(-np.sum(probs * np.log2(probs + 1e-12)))
        gini = float(1.0 - np.sum(probs * probs))
        max_share = float(np.max(probs))
        return entropy, gini, max_share

    ent_j, gini_j, max_j = _util_stats(judge_winner_counts)
    ent_o, gini_o, max_o = _util_stats(oracle_winner_counts)

    print("\nExpert utilization (winner distribution across methods):")
    print(f"  Judge winners:  entropy={ent_j:.4f}  gini={gini_j:.4f}  max-share={max_j*100:5.1f}%")
    print(f"  Oracle winners: entropy={ent_o:.4f}  gini={gini_o:.4f}  max-share={max_o*100:5.1f}%")

    # ==================================================================
    # ANALYSIS 1b: Margin Analysis — How much does the winner win by?
    # ==================================================================
    print("\n" + "=" * 80)
    print("ANALYSIS 1b: Margin Analysis (Oracle winner vs second-best)")
    print("=" * 80)

    margins = []
    margins_detail = []
    for query_id, variants in all_eval.items():
        ndcgs_sorted = sorted([v[0] for v in variants], reverse=True)
        if len(ndcgs_sorted) >= 2:
            margin = ndcgs_sorted[0] - ndcgs_sorted[1]
        else:
            margin = 0.0
        margins.append(margin)
        margins_detail.append((query_id, margin, ndcgs_sorted[0]))

    margins_arr = np.array(margins)
    print(f"\nMargin statistics (nDCG gap: oracle_best - second_best):")
    print(f"  Mean:   {np.mean(margins_arr):.4f}")
    print(f"  Median: {np.median(margins_arr):.4f}")
    print(f"  Std:    {np.std(margins_arr):.4f}")
    print(f"  Min:    {np.min(margins_arr):.4f}")
    print(f"  Max:    {np.max(margins_arr):.4f}")

    # Distribution of margins in buckets
    thresholds = [0.0, 0.01, 0.05, 0.10, 0.20, 0.50, 1.0]
    print(f"\nMargin distribution:")
    for i in range(len(thresholds) - 1):
        lo, hi = thresholds[i], thresholds[i + 1]
        count = np.sum((margins_arr >= lo) & (margins_arr < hi))
        print(f"  [{lo:.2f}, {hi:.2f}): {count:>4} queries ({count/total_queries*100:.1f}%)")
    count_exact = np.sum(margins_arr == 0.0)
    print(f"  Exact ties (margin=0): {count_exact} queries ({count_exact/total_queries*100:.1f}%)")

    # Top queries where margin matters most (high cost of wrong routing)
    margins_detail.sort(key=lambda x: -x[1])
    print(f"\nTop 10 highest-margin queries (routing errors most costly here):")
    print(f"  {'QueryID':<15} {'Margin':>8} {'OracleNDCG':>12}")
    for qid, margin, best_ndcg in margins_detail[:10]:
        print(f"  {qid:<15} {margin:>8.4f} {best_ndcg:>12.4f}")

    # ==================================================================
    # ANALYSIS 1c: "Any Good Method" Analysis
    # ==================================================================
    print("\n" + "=" * 80)
    print("ANALYSIS 1c: 'Any Good Method' Analysis")
    print("=" * 80)

    epsilons = [0.01, 0.02, 0.05, 0.10, 0.15, 0.20]
    print(f"\nFor each ε, how many methods are within ε of the oracle per query?")
    print(f"{'ε':<8} {'Avg #good':>10} {'Med #good':>10} {'Min':>5} {'Max':>5} "
          f"{'%queries≥2good':>15} {'%queries≥3good':>15}")
    print("-" * 75)

    # Store detailed results for the most useful epsilon
    for eps in epsilons:
        n_good_per_query = []
        for query_id, variants in all_eval.items():
            best_ndcg = max(v[0] for v in variants)
            n_good = sum(1 for v in variants if v[0] >= best_ndcg - eps)
            n_good_per_query.append(n_good)
        n_good_arr = np.array(n_good_per_query)
        pct_ge2 = np.mean(n_good_arr >= 2) * 100
        pct_ge3 = np.mean(n_good_arr >= 3) * 100
        print(
            f"{eps:<8.2f} {np.mean(n_good_arr):>10.2f} {np.median(n_good_arr):>10.1f} "
            f"{np.min(n_good_arr):>5} {np.max(n_good_arr):>5} "
            f"{pct_ge2:>14.1f}% {pct_ge3:>14.1f}%"
        )

    # Detailed breakdown at ε=0.05: which methods are "good" most often?
    eps_detail = 0.05
    method_good_count = Counter()
    method_total_count = Counter()
    for query_id, variants in all_eval.items():
        best_ndcg = max(v[0] for v in variants)
        for v in variants:
            method_total_count[v[2]] += 1
            if v[0] >= best_ndcg - eps_detail:
                method_good_count[v[2]] += 1

    print(f"\nAt ε={eps_detail}, how often is each method 'good enough'?")
    print(f"{'Method':<25} {'#Good':>8} {'#Total':>8} {'%Good':>8}")
    print("-" * 50)
    for method in sorted(method_good_count.keys(), key=lambda m: -method_good_count[m]):
        g = method_good_count[method]
        t = method_total_count[method]
        print(f"{method:<25} {g:>8} {t:>8} {g/t*100:>7.1f}%")

    # "Avoid the worst" analysis: how often is each method the worst?
    method_worst_count = Counter()
    for query_id, variants in all_eval.items():
        worst_ndcg = min(v[0] for v in variants)
        for v in variants:
            if v[0] == worst_ndcg:
                method_worst_count[v[2]] += 1

    print(f"\nHow often is each method the WORST performer?")
    print(f"{'Method':<25} {'#Worst':>8} {'%Worst':>8}")
    print("-" * 42)
    for method in sorted(method_worst_count.keys(), key=lambda m: -method_worst_count[m]):
        w = method_worst_count[method]
        print(f"{method:<25} {w:>8} {w/total_queries*100:>7.1f}%")

    print("\n" + "=" * 80)
    print("PER-METHOD AVERAGES (based on selection across queries)")
    print("=" * 80)
    all_methods = sorted(
        set(
            list(oracle_method_scores.keys())
            + list(judge_method_scores.keys())
            + list(all_method_scores.keys()),
        ),
    )
    print(
        f"{'Method':<20} {'#Oracle':>8} {'Oracle_NDCG':>14} {'Oracle_DCG':>14} "
        f"{'#Judge':>8} {'Judge_NDCG':>14} {'Judge_DCG':>14} "
        f"{'AllVar_NDCG':>14} {'AllVar_DCG':>14}",
    )
    for method in all_methods:
        oracle_cnt = len(oracle_method_scores[method])
        avg_oracle_ndcg = sum(oracle_method_scores[method]) / oracle_cnt if oracle_cnt else 0
        avg_oracle_dcg = sum(oracle_method_judges[method]) / oracle_cnt if oracle_cnt else 0
        judge_cnt = len(judge_method_scores[method])
        avg_judge_ndcg = sum(judge_method_scores[method]) / judge_cnt if judge_cnt else 0
        avg_judge_dcg = sum(judge_method_judges[method]) / judge_cnt if judge_cnt else 0
        all_cnt = len(all_method_scores[method])
        avg_allvar_ndcg = sum(all_method_scores[method]) / all_cnt if all_cnt else 0
        avg_allvar_dcg = sum(all_method_judgedcg[method]) / all_cnt if all_cnt else 0
        print(
            f"{method:<20} {oracle_cnt:>8} {avg_oracle_ndcg:>14.4f} {avg_oracle_dcg:>14.4f} "
            f"{judge_cnt:>8} {avg_judge_ndcg:>14.4f} {avg_judge_dcg:>14.4f} "
            f"{avg_allvar_ndcg:>14.4f} {avg_allvar_dcg:>14.4f}",
        )

    print("\n" + "=" * 80)
    print("TOP 50 WORST FAILURES (sorted by NDCG gap)")
    print("=" * 80)

    for d in sorted(disagreements, key=lambda x: -x["ndcg_gap"])[:50]:
        rankings = sorted(d["all_variants"], key=lambda x: -x[1])
        methods_ranked = [m[0] for m in rankings]
        try:
            oracle_rank = methods_ranked.index(d["oracle_method"])
            judge_rank = methods_ranked.index(d["judge_method"])
            rank_gap = abs(oracle_rank - judge_rank)
        except ValueError:
            rank_gap = 0

        if rank_gap > 0:
            print(f"\n{'─' * 60}")
            print(f"Query ID: {d['query_id']}")
            print(f"Original Query: {original_queries.get(d['query_id'], '')}")
            if len(d["query_text"]) > 100:
                print(f"Query Text: {d['query_text'][:100]}...")
            else:
                print(f"Query Text: {d['query_text']}")
            print(f"\n  ✓ Oracle chose: {d['oracle_method']}")
            print(f"      NDCG={d['oracle_ndcg']:.4f}, Judge_DCG={d['oracle_dcg']:.4f}")
            print(f"\n  ✗ Judge chose:  {d['judge_method']}")
            print(f"      NDCG={d['judge_ndcg']:.4f}, Judge_DCG={d['judge_dcg']:.4f}")
            print(f"\n  → NDCG Loss: {d['ndcg_gap']:.4f}")
            print(
                f"\n  Oracle rank: {oracle_rank + 1}   "
                f"Judge rank: {judge_rank + 1}   (gap={rank_gap})",
            )

            print(f"\n  All variants ranking:")
            print(f"  {'Method':<20} {'NDCG':>8} {'Judge_DCG':>10} {'Cosine':>8} {'Query':>8}")
            print(f"  {'-' * 50}")
            for method, ndcg, dcg, cosine, query in rankings:
                marker = (
                    " ← Oracle"
                    if method == d["oracle_method"]
                    else (" ← Judge" if method == d["judge_method"] else "")
                )
                print(
                    f" {method:<20} {ndcg:>8.4f} {dcg:>10.4f} {cosine:>8.4f}{marker}",
                )

            # Document distribution (works best for 2019 where docs are (docid, rel, text))
            try:
                print("Oracle docs:", Counter(int(doc[1]) for doc in d["oracle_docs"]))
                print("Judge docs:", Counter(int(doc[1]) for doc in d["judge_docs"]))
            except Exception:  # noqa: BLE001
                # For datasets where docs are simple IDs, this may fail; ignore.
                pass

    print("\n" + "=" * 80)
    print("PATTERN ANALYSIS: Method Confusion Matrix")
    print("=" * 80)

    confusion: Dict[str, Dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for d in disagreements:
        confusion[d["oracle_method"]][d["judge_method"]] += 1

    print("\nOracle → Judge mistakes:")
    for oracle_method in sorted(confusion.keys()):
        for judge_method, count in sorted(
            confusion[oracle_method].items(),
            key=lambda x: -x[1],
        ):
            print(f"  {oracle_method:20s} → {judge_method:20s}: {count} times")

    print("\n" + "=" * 80)
    print("CORRELATION: NDCG vs Judge DCG")
    print("=" * 80)

    all_ndcg: List[float] = []
    all_dcg: List[float] = []
    for variants in all_eval.values():
        for v in variants:
            all_ndcg.append(v[0])
            all_dcg.append(v[1])

    if all_ndcg and all_dcg:
        correlation = float(np.corrcoef(all_ndcg, all_dcg)[0, 1])
        from scipy.stats import kendalltau, spearmanr
        kendalltau, _ = kendalltau(all_ndcg, all_dcg)
        spearmanr, _ = spearmanr(all_ndcg, all_dcg)
    else:
        correlation = float("nan")
        kendalltau = float("nan")
        spearmanr = float("nan")
    print(f"Pearson Correlation (NDCG vs Judge DCG): {correlation:.4f}")
    print(f"Kendall's τ (NDCG vs Judge DCG): {kendalltau:.4f}")
    print(f"Spearman's ρ (NDCG vs Judge DCG): {spearmanr:.4f}")
    print(f"Pairwise Accuracy (micro): {_pw_overall:.4f}  |  Pairwise Accuracy (macro/query): {_pw_avg_per_q:.4f}")
    

    plt.scatter(all_ndcg, all_dcg, alpha=0.3)
    plt.xlabel("Ground Truth NDCG")
    plt.ylabel("LLM Judge DCG")

    # ==================================================================
    # ANALYSIS: Top-k Coverage
    # Is the oracle method (best by true NDCG) within the judge's top-k
    # ranking (ranked by judge DCG)?
    # ==================================================================
    print("\n" + "=" * 80)
    print("TOP-K COVERAGE (is oracle in judge's top-k by judge DCG?)")
    print("=" * 80)

    max_k = 5
    n_queries = len(all_eval)

    print(f"\n{'k':<6} {'Coverage':>10} {'%':>8}")
    print("-" * 28)
    topk_coverage = []
    for k in range(1, max_k + 1):
        count = 0
        for query_id, variants in all_eval.items():
            oracle_method = variants[
                max(range(len(variants)), key=lambda i: (variants[i][0], variants[i][3]))
            ][2]
            judge_ranked = sorted(variants, key=lambda v: (v[1], v[3]), reverse=True)
            if oracle_method in [v[2] for v in judge_ranked[:k]]:
                count += 1
        topk_coverage.append(count)
        pct = count / n_queries * 100 if n_queries else 0.0
        label = "(= judge picks oracle)" if k == 1 else ""
        print(f"  top-{k}  {count:>8}/{n_queries}  {pct:>6.1f}%  {label}")

    # ==================================================================
    # ANALYSIS: Regret of Judge Choice
    # regret = trueNDCG(oracle) - trueNDCG(judge_choice)  per query
    # Reports mean and 95th-percentile.
    # ==================================================================
    print("\n" + "=" * 80)
    print("REGRET OF JUDGE CHOICE  (trueNDCG(oracle) - trueNDCG(judge_choice))")
    print("=" * 80)

    regrets: List[float] = []
    for query_id, variants in all_eval.items():
        oracle_ndcg = variants[
            max(range(len(variants)), key=lambda i: (variants[i][0], variants[i][3]))
        ][0]
        judge_choice_ndcg = variants[
            max(range(len(variants)), key=lambda i: (variants[i][1], variants[i][3]))
        ][0]
        regrets.append(oracle_ndcg - judge_choice_ndcg)

    regrets_arr = np.array(regrets)
    mean_regret = float(np.mean(regrets_arr))
    p95_regret = float(np.percentile(regrets_arr, 95))
    median_regret = float(np.median(regrets_arr))
    max_regret = float(np.max(regrets_arr))
    zero_regret = int(np.sum(regrets_arr == 0.0))

    print(f"\n  Mean regret:          {mean_regret:.4f}")
    print(f"  Median regret:        {median_regret:.4f}")
    print(f"  95th-pct regret:      {p95_regret:.4f}")
    print(f"  Max regret:           {max_regret:.4f}")
    print(f"  Zero-regret queries:  {zero_regret}/{n_queries}  ({zero_regret/n_queries*100:.1f}%  — judge agrees with oracle)")

    # Distribution in buckets
    thresholds_r = [0.0, 0.01, 0.05, 0.10, 0.20, 0.50, 1.0]
    print(f"\n  Regret distribution:")
    for i in range(len(thresholds_r) - 1):
        lo, hi = thresholds_r[i], thresholds_r[i + 1]
        count = int(np.sum((regrets_arr >= lo) & (regrets_arr < hi)))
        print(f"    [{lo:.2f}, {hi:.2f}):  {count:>4} queries  ({count/n_queries*100:.1f}%)")


def _build_oracle_with_labels(
    all_eval: Dict[str, List[list]],
    router_labels: Dict[str, dict],
) -> List[dict]:
    """Build list of {qid, oracle_method, oracle_ndcg, margin, intent, ...} for queries in both all_eval and router_labels."""
    rows = []
    for qid, variants in all_eval.items():
        if qid not in router_labels:
            continue
        labels = router_labels[qid]
        oracle_idx = max(range(len(variants)), key=lambda i: (variants[i][0], variants[i][3]))
        oracle = variants[oracle_idx]
        ndcgs = sorted([v[0] for v in variants], reverse=True)
        margin = (ndcgs[0] - ndcgs[1]) if len(ndcgs) >= 2 else 0.0
        runner_up = None
        runner_ndcg = None
        for v in variants:
            if v[2] != oracle[2] and (runner_ndcg is None or v[0] > runner_ndcg):
                runner_ndcg = v[0]
                runner_up = v[2]
        rows.append({
            "qid": qid,
            "query_text": oracle[4],
            "oracle_method": oracle[2],
            "oracle_ndcg": oracle[0],
            "runner_up_method": runner_up,
            "runner_up_ndcg": runner_ndcg,
            "margin": margin,
            "intent": labels.get("intent", "unknown"),
            "ambiguous": labels.get("ambiguous", False),
            "needs_expansion": labels.get("needs_expansion", False),
            "verbose": labels.get("verbose", False),
            "has_jargon": labels.get("has_jargon", False),
            "all_variants": [(v[2], v[0], v[1]) for v in variants],
        })
    return rows




def property_correlation_tables(
    all_eval: Dict[str, List[list]],
    router_labels: Dict[str, dict],
) -> None:
    """
    Property correlations: e.g. win-rate of each method when ambiguous==True vs False.
    """
    rows = _build_oracle_with_labels(all_eval, router_labels)
    if not rows:
        return

    methods_order = sorted({r["oracle_method"] for r in rows})

    for prop_name, key in [
        ("ambiguous", "ambiguous"),
        ("needs_expansion", "needs_expansion"),
        ("verbose", "verbose"),
        ("has_jargon", "has_jargon"),
    ]:
        print("\n" + "-" * 60)
        print(f"Property: {prop_name}")
        print("-" * 60)
        for val in [True, False]:
            subset = [r for r in rows if r[key] is val]
            if not subset:
                continue
            n = len(subset)
            wins = Counter(r["oracle_method"] for r in subset)
            print(f"\n  {prop_name} == {val}  (n={n})")
            for method in methods_order:
                c = wins.get(method, 0)
                pct = (c / n * 100) if n else 0
                print(f"    {method:<22} {c:>4} wins  ({pct:>5.1f}%)")


def qualitative_examples(
    all_eval: Dict[str, List[list]],
    router_labels: Dict[str, dict],
    all_queries: Dict[str, str],
    dataset_label: str,
    n_per_cell: int = 2,
    original_queries: Dict[str, str] | None = None,
) -> None:
    """
    Cherry-pick illustrative examples for thesis: query, intent, oracle choice, margin.
    original_queries: optional qid -> text from neutral_queries.tsv; used for displayed/saved "original_query" when present.
    """
    rows = _build_oracle_with_labels(all_eval, router_labels)
    if not rows:
        return

    orig_map = original_queries or {}

    # Sort by margin descending for "most decisive" wins
    rows_by_margin = sorted(rows, key=lambda r: -r["margin"])

    print("\n" + "=" * 80)
    print("QUALITATIVE EXAMPLES (high-margin oracle wins)")
    print("=" * 80)

    examples_for_paper = []

    def _orig(qid: str, fallback: str) -> str:
        return orig_map.get(qid, all_queries.get(qid, fallback))

    # 1) Top-K highest-margin overall
    k = min(10, len(rows_by_margin))
    print(f"\nTop {k} highest-margin oracle wins (routing matters most here):\n")
    for r in rows_by_margin[:k]:
        orig = _orig(r["qid"], r["query_text"])
        ex = {
            "qid": r["qid"],
            "original_query": orig,
            "oracle_method": r["oracle_method"],
            "oracle_ndcg": round(r["oracle_ndcg"], 4),
            "runner_up_method": r["runner_up_method"],
            "runner_up_ndcg": round(r["runner_up_ndcg"], 4) if r["runner_up_ndcg"] is not None else None,
            "margin": round(r["margin"], 4),
            "intent": r["intent"],
            "ambiguous": r["ambiguous"],
            "needs_expansion": r["needs_expansion"],
        }
        examples_for_paper.append(ex)
        print(f"  QID: {r['qid']}")
        print(f"  Query: {orig[:100]}{'...' if len(orig) > 100 else ''}")
        print(f"  Intent: {r['intent']}  |  Oracle: {r['oracle_method']} (nDCG={r['oracle_ndcg']:.4f})  |  Runner-up: {r['runner_up_method']} (nDCG={r['runner_up_ndcg']:.4f})  |  margin={r['margin']:.4f}")
        print()

    # 2) Per (intent, oracle_method) pick up to n_per_cell examples
    print("\nRepresentative examples by (intent, oracle method):\n")
    intent_method_seen: Set[Tuple[str, str]] = set()
    for r in rows_by_margin:
        key = (r["intent"], r["oracle_method"])
        if key in intent_method_seen:
            continue
        intent_method_seen.add(key)
        orig = _orig(r["qid"], r["query_text"])
        print(f"  [{r['intent']}] Oracle={r['oracle_method']}: \"{orig[:80]}{'...' if len(orig) > 80 else ''}\" (margin={r['margin']:.3f})")
        if len(intent_method_seen) >= 20:
            break




_TREC_DIR_MAP: Dict[str, str] = {
    "trec2019": "trecdl19_methods",
    "trec2020": "trecdl20_methods",
    "dlhard": "trec_dlhard_methods",
}


def _docid(doc) -> str:
    """Extract docid from either a (docid, rel, text) tuple or a plain string."""
    return doc[0] if isinstance(doc, (tuple, list)) else str(doc)


def report_candidate_pool_metrics(
    dataset: str,
    model: str = "Qwen2.5-7B-Instruct",
    retriever: str = "",
    skip_methods: Set[int] | None = None,
) -> None:
    """
    Print per-method averages of nDCG10, nDCG20, AP10, mAP, and Recall1000
    directly from the eval JSON files (not from the all_eval structure).
    """
    dataset = dataset.lower()
    eval_subdir = {
        "trec2019": "eval19_methods",
        "trec2020": "eval20_methods",
        "dlhard": "eval_dlhard_methods",
    }.get(dataset)
    if eval_subdir is None:
        print(f"[report_candidate_pool_metrics] unsupported dataset: {dataset}")
        return

    eval_dir = os.path.join(UMBRELLA_BASE_DIR, model, eval_subdir)
    method_metrics: Dict[str, Dict[str, List[float]]] = defaultdict(lambda: defaultdict(list))
    metric_keys = ["nDCG10", "nDCG20", "AP10", "mAP", "Recall1000"]

    for file_name in sorted(os.listdir(eval_dir)):
        if retriever:
            if not file_name.startswith(f"{retriever}_eval_"):
                continue
            idx = int(file_name.replace(f"{retriever}_eval_", "").replace(".json", ""))
        else:
            if not file_name.startswith("eval_") or not file_name.endswith(".json"):
                continue
            if any(r in file_name for r in ("ance", "bge", "splade")):
                continue
            if "_cosine" not in file_name:
                cosine_variant = file_name.replace(".json", "_cosine.json")
                if os.path.exists(os.path.join(eval_dir, cosine_variant)):
                    continue
            idx = int(file_name[len("eval_"):-len(".json")].replace("_cosine", ""))

        if skip_methods and idx in skip_methods:
            continue
        method = METHOD_MAPPING[idx]
        with open(os.path.join(eval_dir, file_name), "r", encoding="utf-8") as f:
            data = json.load(f)

        for metrics in data.values():
            for key in metric_keys:
                val = metrics.get(key)
                if val is not None:
                    method_metrics[method][key].append(float(val))

    print("\n" + "=" * 80)
    print("CANDIDATE POOL METRICS (per-method averages across all queries)")
    if skip_methods:
        skipped = ", ".join(
            f"{idx}={METHOD_MAPPING.get(idx, 'unknown')}" for idx in sorted(skip_methods)
        )
        print(f"Skipped methods: {skipped}")
    print("=" * 80)
    print(f"{'Method':<22} {'nDCG10':>10} {'nDCG20':>10} {'AP10':>10} {'mAP':>10} {'Recall1000':>12}")
    print("-" * 78)
    for method in sorted(method_metrics.keys()):
        mm = method_metrics[method]
        ndcg = float(np.mean(mm["nDCG10"])) if mm["nDCG10"] else float("nan")
        ndcg20 = float(np.mean(mm["nDCG20"])) if mm["nDCG20"] else float("nan")
        ap10 = float(np.mean(mm["AP10"])) if mm["AP10"] else float("nan")
        map_ = float(np.mean(mm["mAP"])) if mm["mAP"] else float("nan")
        recall = float(np.mean(mm["Recall1000"])) if mm["Recall1000"] else float("nan")
        print(f"{method:<22} {_fmt(ndcg):>10} {_fmt(ndcg20):>10} {_fmt(ap10):>10} {_fmt(map_):>10} {_fmt(recall):>12}")


def write_trec_files(
    all_eval: Dict[str, List[list]],
    out_dir: str,
    prefix: str = "",
    judge: str = "deepseek",
) -> None:
    """
    Write oracle and judge TREC run files from all_eval.

    - Oracle file: per query, picks the method with the highest nDCG10 (true oracle).
    - Judge file:  per query, picks the method with the highest judge DCG10.

    Filenames:
        ``{prefix}_oracle.trec`` and ``{prefix}_{judge}.trec`` when prefix is set,
        otherwise ``oracle.trec`` and ``{judge}.trec``.

    Args:
        all_eval: loaded eval structure from any load_*_query2doc function.
        out_dir: directory to write trec files into (created if needed).
        prefix: filename prefix, e.g. 'ance' → 'ance_oracle.trec'.
        judge: judge name used in the judge filename.
    """
    os.makedirs(out_dir, exist_ok=True)
    oracle_name = f"{prefix}_oracle.trec" if prefix else "oracle.trec"
    judge_name = f"{prefix}_{judge}.trec" if prefix else f"{judge}.trec"
    oracle_path = os.path.join(out_dir, oracle_name)
    judge_path = os.path.join(out_dir, judge_name)

    with open(oracle_path, "w", encoding="utf-8") as f_oracle, \
         open(judge_path, "w", encoding="utf-8") as f_judge:
        for qid, variants in all_eval.items():
            # Oracle: sorted by true nDCG10 (index 0), cosine as tiebreaker (index 3)
            oracle_idx = max(range(len(variants)), key=lambda i: (variants[i][0], variants[i][3]))
            oracle = variants[oracle_idx]
            cnt, tmp = 0, 1000
            for doc in oracle[5]:
                cnt += 1; tmp -= 1
                f_oracle.write(f"{qid} Q0 {_docid(doc)} {cnt} {tmp} {oracle[2]}\n")

            # Judge: sorted by judge DCG10 (index 1), cosine as tiebreaker (index 3)
            judge_idx = max(range(len(variants)), key=lambda i: (variants[i][1], variants[i][3]))
            judge_choice = variants[judge_idx]
            cnt, tmp = 0, 1000
            for doc in judge_choice[5]:
                cnt += 1; tmp -= 1
                f_judge.write(f"{qid} Q0 {_docid(doc)} {cnt} {tmp} {judge_choice[2]}\n")

    print(f"Written oracle trec: {oracle_path}")
    print(f"Written judge trec:  {judge_path}")


def run_router(
    dataset: str,
    model: str = "Qwen2.5-7B-Instruct",
    judge: str = "deepseek",
    retriever: str = "",
    variant: str = "",
    beir_dataset_name: str | None = None,
    router_stats: bool = True,
    write_trec: bool = False,
    out_trec_dir: str | None = None,
    skip_methods: Set[int] | None = None,
) -> None:
    """
    High-level entry point to reproduce the notebook analysis with flexible choices.

    Args:
        dataset: One of {'trec2019', 'trec2020', 'dlhard', 'beir'}.
        model: Base reformulator model name.
        judge: LLM judge name (used in modified-qrels paths).
        retriever: Optional dense retriever variant (e.g., 'ance', 'bge'). When set,
                   reads ``{retriever}_eval_XXXX.json`` files and uses the
                   ``{dataset}_modified_qrels_{retriever}_{judge}`` directory.
        variant: Optional extra label inserted before the judge name in the qrels
                 folder (e.g., 'lw' → ``{dataset}_modified_qrels_lw_{judge}``).
        beir_dataset_name: Required when dataset == 'beir' (e.g., 'fiqa').
        router_stats: If True and router classification data exists, run intent/property stats and qualitative examples.
        write_trec: If True, write oracle and judge TREC run files.
        out_trec_dir: Directory for TREC output files. Defaults to the dataset's
                      trec methods folder under UMBRELLA_BASE_DIR/model.
    """
    dataset = dataset.lower()
    _BEIR_DATASETS = {"fiqa", "scifact", "arguana", "trec-covid", "dbpedia-entity", "trec-news"}
    if dataset in _BEIR_DATASETS:
        beir_dataset_name = dataset
        dataset = "beir"

    if skip_methods:
        skipped = ", ".join(
            f"{idx}={METHOD_MAPPING.get(idx, 'unknown')}" for idx in sorted(skip_methods)
        )
        print(f"Skipping methods: {skipped}")

    if dataset == "trec2019":
        all_eval, all_queries = load_trec2019_query2doc(model=model, judge=judge, retriever=retriever, variant=variant, skip_methods=skip_methods)
    elif dataset == "trec2020":
        all_eval, all_queries = load_trec2020_query2doc(model=model, judge=judge, retriever=retriever, variant=variant, skip_methods=skip_methods)
    elif dataset == "dlhard":
        all_eval, all_queries = load_dlhard_query2doc(model=model, judge=judge, retriever=retriever, variant=variant, skip_methods=skip_methods)
    elif dataset == "beir":
        if not beir_dataset_name:
            raise ValueError("beir_dataset_name must be provided when dataset=='beir'")
        all_eval, all_queries = load_beir_query2doc(
            dataset_name=beir_dataset_name,
            model=model,
            judge=judge,
            variant=variant,
            skip_methods=skip_methods,
        )
    else:
        raise ValueError("Unsupported dataset. Use one of: 'trec2019', 'trec2020', 'dlhard', 'beir'.")

    # Original query text from same source as llm_router: data/{dataset}/neutral_queries.tsv
    original_queries = load_neutral_queries(dataset, beir_dataset_name)

    # Per-method MAP / nDCG / Recall report (only for datasets with local eval dirs)
    if dataset in _TREC_DIR_MAP:
        report_candidate_pool_metrics(
            dataset=dataset,
            model=model,
            retriever=retriever,
            skip_methods=skip_methods,
        )

    analyze_oracle_vs_judge(
        all_eval=all_eval,
        all_queries=all_queries,
        original_queries=original_queries if original_queries else None,
    )

    # Write oracle and judge TREC run files
    if write_trec and dataset in _TREC_DIR_MAP:
        trec_dir = out_trec_dir or os.path.join(UMBRELLA_BASE_DIR, model, _TREC_DIR_MAP[dataset])
        write_trec_files(
            all_eval=all_eval,
            out_dir=trec_dir,
            prefix=retriever,
            judge=judge,
        )

    # Intent/property analysis and thesis-oriented stats when router labels exist
    if router_stats:
        router_labels = load_router_labels(dataset, beir_dataset_name)
        dataset_label = _router_data_basename(dataset, beir_dataset_name)
        if router_labels:
            property_correlation_tables(all_eval, router_labels)
            qualitative_examples(
                all_eval, router_labels, all_queries, dataset_label,
                original_queries=original_queries if original_queries else None,
            )
        else:
            print("\n[Router stats] No router classification file found; skipping intent/property analysis.")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Oracle vs Judge disagreement analysis router.",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        required=True,
        help="One of {'trec2019', 'trec2020', 'dlhard', 'beir'}.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="Qwen2.5-7B-Instruct",
        help="Reformulator model name (default: Qwen2.5-7B-Instruct).",
    )
    parser.add_argument(
        "--judge",
        type=str,
        default="deepseek",
        help="Judge model name used in modified-qrels paths (default: deepseek).",
    )
    parser.add_argument(
        "--beir-dataset-name",
        type=str,
        default=None,
        help="BEIR dataset name (e.g., 'fiqa'). Required when --dataset beir.",
    )
    parser.add_argument(
        "--retriever",
        type=str,
        default="",
        help="Dense retriever variant (e.g., 'ance', 'bge'). When set, reads "
             "{retriever}_eval_XXXX.json files and the "
             "{dataset}_modified_qrels_{retriever}_{judge} directory. "
             "Leave empty for the default BM25 variant.",
    )
    parser.add_argument(
        "--variant",
        type=str,
        default="",
        help="Extra label inserted before the judge name in the qrels folder "
             "(e.g., 'lw' → {dataset}_modified_qrels_lw_{judge}). "
             "Leave empty to use the default folder name.",
    )
    parser.add_argument(
        "--write-trec",
        action="store_true",
        help="Write oracle and judge TREC run files. "
             "Files are named {retriever}_oracle.trec / {retriever}_{judge}.trec "
             "(or oracle.trec / {judge}.trec for the default BM25 variant).",
    )
    parser.add_argument(
        "--out-trec-dir",
        type=str,
        default=None,
        help="Directory to write TREC run files into. "
             "Defaults to the dataset's trec methods folder "
             "(e.g. .../trecdl19_methods/ for trec2019).",
    )
    parser.add_argument(
        "--no-router-stats",
        action="store_true",
        help="Skip intent/property heatmap and qualitative examples (even if router data exists).",
    )
    parser.add_argument(
        "--skip",
        type=int,
        nargs="+",
        default=None,
        metavar="N",
        help="Method indices to skip (e.g. --skip 3 4 skips lamer and mugi). "
             "Mapping: 0=csqe 1=genqr 2=genqr_ensemble 3=lamer 4=mugi 5=qa_expand "
             "6=query2doc_cot 7=query2doc_fs 8=query2doc_zs 9=query2e 10=original.",
    )

    args = parser.parse_args()
    run_router(
        dataset=args.dataset,
        model=args.model,
        judge=args.judge,
        retriever=args.retriever,
        variant=args.variant,
        beir_dataset_name=args.beir_dataset_name,
        router_stats=not args.no_router_stats,
        write_trec=args.write_trec,
        out_trec_dir=args.out_trec_dir,
        skip_methods=set(args.skip) if args.skip else None,
    )

"""
python /mnt/data/son/Thesis/t5/ce_data/router/evaluate_local.py --dataset trec2019 --model Qwen2.5-7B-Instruct --judge deepseek


python /mnt/data/son/Thesis/t5/ce_data/router/evaluate_local.py --dataset trec2020 
python /mnt/data/son/Thesis/t5/ce_data/router/evaluate_local.py --dataset dlhard


python /mnt/data/son/Thesis/t5/ce_data/router/evaluate_local.py --dataset beir --beir-dataset-name arguana > logs/arguana.txt

python /mnt/data/son/Thesis/t5/ce_data/router/evaluate_local.py --dataset beir --beir-dataset-name trec-covid > logs/trec-covid.txt

python /mnt/data/son/Thesis/t5/ce_data/router/evaluate_local.py --dataset beir --beir-dataset-name trec-news > logs/trec-news.txt

python /mnt/data/son/Thesis/t5/ce_data/router/evaluate_local.py --dataset beir --beir-dataset-name dbpedia-entity > logs/dbpedia-entity.txt

python /mnt/data/son/Thesis/t5/ce_data/router/evaluate_local.py --dataset beir --beir-dataset-name scifact > logs/scifact.txt

python /mnt/data/son/Thesis/t5/ce_data/router/evaluate_local.py --dataset beir --beir-dataset-name fiqa > logs/fiqa.txt




python /mnt/data/son/Thesis/t5/ce_data/router/evaluate_local.py --dataset trec2019 > logs/trec2019.txt

python /mnt/data/son/Thesis/t5/ce_data/router/evaluate_local.py --dataset trec2020 > logs/trec2020.txt

python /mnt/data/son/Thesis/t5/ce_data/router/evaluate_local.py --dataset dlhard > logs/dlhard.txt


python /mnt/data/son/Thesis/t5/ce_data/router/evaluate_local.py --dataset trec2019 > logs/trec2019_dcg20.txt


"""
