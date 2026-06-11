# Artifact Schema

This document describes the on-disk layout and file formats under
`dataset/`, for users loading artifacts directly without re-running any
generation pipeline. See [README.md](../README.md) for the high-level
"Dataset Layout" tree, candidate pool, and artifact contract summary; this
file goes one level deeper into individual file formats.

The full `dataset/` tree is mirrored at
[haisonle001/QueryRoute](https://huggingface.co/datasets/haisonle001/QueryRoute)
on the Hugging Face Hub.

## Candidate index mapping

Several artifact types index the 11-candidate pool by a 2-digit suffix
(`00`-`10`). This mapping is fixed across the whole dataset and matches
`METHOD_MAPPING` in `src/evaluation/evaluate_local.py`:

| Index | Candidate |
|---|---|
| 00 | `csqe` |
| 01 | `genqr` |
| 02 | `genqr_ensemble` |
| 03 | `lamer` |
| 04 | `mugi` |
| 05 | `qa_expand` |
| 06 | `query2doc_cot` |
| 07 | `query2doc_fs` |
| 08 | `query2doc_zs` |
| 09 | `query2e` |
| 10 | `original` |

## `reformulators/<backbone>/<candidate>/<dataset>/`

One directory per (reformulator backbone, candidate, dataset) combination.

```text
queries/
  original_queries.tsv       # qid \t original query text
  reformulated_queries.tsv   # qid \t reformulated query text
runs/
  run.txt                     # BM25 TREC run for the reformulated query
  bge_run.txt                 # BGE dense-retrieval TREC run (where available)
  splade_run.txt              # SPLADE TREC run (where available)
  retrieval_log.txt           # raw Pyserini retrieval stdout/stderr
  reformulated_queries.pyserini.tsv
eval/
  eval_results.json           # corpus-level metrics for this candidate+dataset
  eval_results.txt
  eval_summary.txt
pipeline_summary.txt          # QueryGym + Pyserini pipeline run summary
reformulation_samples.txt     # example raw reformulation outputs
logs/
  pipeline_<timestamp>.log
```

**`runs/*.txt`** are standard 6-column TREC run files:

```
<qid> Q0 <docid> <rank> <score> <tag>
```

**`eval/eval_results.json`** is a flat dict of corpus-level metrics for that
candidate's run on that dataset, e.g.:

```json
{"ndcg_cut_10": 0.7183, "recall_100": 0.0, "recall_1000": 0.0}
```

(`recall_100`/`recall_1000` are sometimes `0.0` placeholders when not
computed for that run — check `eval/eval_summary.txt` for the metrics that
were actually evaluated.)

## `judge_labels/<backbone>/eval_<dataset>_methods/`

This is the **per-query action-outcome matrix**: one JSON file per
candidate index, each mapping `query_id -> per-query metrics` for that
candidate on that dataset/backbone (BM25 retriever unless suffixed).

Directory naming:

| Dataset | Directory |
|---|---|
| `trecdl2019` | `eval19_methods/` |
| `trecdl2020` | `eval20_methods/` |
| `dlhard` | `eval_dlhard_methods/` |
| BEIR (`scifact`, `arguana`, `trec-covid`, `fiqa`, `dbpedia-entity`, `trec-news`) | `eval_<dataset>_methods/` |
| BRIGHT (`bright-biology`, ... `bright-sustainable-living`) | `eval_<dataset>_methods/` |

Files inside each directory:

- `eval_00XX.json` — candidate `XX` (see index mapping above), BM25.
- `eval_00XX_cosine.json` — same candidate, cosine-similarity variant
  (present for some TREC DL / BRIGHT datasets).
- `<retriever>_eval_00XX.json` (e.g. `bge_eval_0000.json`,
  `splade_eval_0000.json`, `ance_eval_0000.json`) — same candidate under a
  different retriever, where available (mainly TREC DL).

Each file is a JSON dict:

```json
{
  "0": {"RR10": 0.0833, "AP10": 0.0, "RR20": 0.0833, "AP20": null,
         "nDCG10": 0.0, "DCG10": null, "nDCG20": null,
         "Recall1000": 0.72, "mAP": 0.0468, "LIWC10": null, "LIWC20": null},
  "1": { ... },
  ...
}
```

Keys are query ids (as strings); `nDCG10` is the per-query nDCG@10 used
throughout BENCHMARK.md. To build the full action-outcome matrix for a
dataset, load `eval_0000.json` through `eval_0010.json` and join on query
id — see
[`examples/load_action_outcome_matrix.py`](../examples/load_action_outcome_matrix.py).

## `judge_labels/<backbone>/<dataset>_modified_qrels_*`

Directories such as `trec-news_modified_qrels_deepseek/`,
`2019_modified_qrels_lw_deepseek/`, `*_modified_qrels_bge_deepseek/`, etc.
contain per-query `.qrel` files used to generate LLM-as-judge
(UMBRELA/DeepSeek-V3-style) relevance labels:

```
<qid> Q0 <docid> <judged_relevance>
```

one file per query (`0000.qrel`, `0001.qrel`, ...). The `_ance`/`_bge`/
`_splade`/`_lw` suffixes indicate which retriever's pooled documents were
judged.

## `qpp_features/qpp_cache_<backbone_id>/`

Per-backbone QPP feature caches, one subdirectory per dataset
(`trec2019`, `trec2020`, `dlhard`, `scifact`, ..., `bright-biology`, ...)
plus top-level files like `qpp_dl_reformulated.txt`,
`qpp_beir_reformulated.txt`, `qpp_bright_reformulated.txt`.

**Caveat:** these `.txt` files are raw captured stdout/stderr from the QPP
scoring pipeline (Lucene index loading messages, tqdm progress bars, and
score output interleaved). They are not clean tabular data — extracting QPP
scores requires parsing out the relevant log lines. Available caches:
`qpp_cache_qwen25_7b`, `qpp_cache_qwen72b`, `qpp_cache_llama70b`,
`qpp_cache_llama8b`, `qpp_cache_gpt41`.

## `router/`

```text
checkpoints/beir/
  bert/        # config.json, model.safetensors, tokenizer files
  mf/          # config.json, model.pt
  sw_ranking/  # config.json, train_data.pkl, train_embeddings.npy
results/<backbone>/
  infer_eval_<dataset>.json          # BM25 selector evaluation summary
  infer_eval_<dataset>_bge.json      # BGE transfer evaluation (TREC DL only)
  infer_eval_<dataset>_splade.json   # SPLADE transfer evaluation (TREC DL only)
  infer_selections_<dataset>.json    # per-query selector decisions
logs/<backbone>/
  ...
```

`infer_eval_*.json` files contain a `"results"` list, one entry per
selector/strategy:

```json
{
  "dataset": "trecdl2019",
  "retriever": "bge",
  "results": [
    {"strategy": "Oracle", "n": 43, "avg_ndcg": 0.805, "pgr": 1.0,
     "accuracy": 1.0, "mean_regret": 0.0, ...},
    {"strategy": "SoftOracle (Judge)", "n": 43, "avg_ndcg": 0.529, ...},
    {"strategy": "Router (bert)", ...},
    {"strategy": "Router (mf)", ...},
    {"strategy": "Router (sw_ranking)", ...},
    {"strategy": "Random", ...}
  ]
}
```

`avg_ndcg` for each strategy is the value reported (as a percentage) in
BENCHMARK.md.

### Decision-quality fields

Each entry in `"results"` also carries selection-behavior diagnostics, used
by the [Decision Quality](../BENCHMARK.md#decision-quality) section of
BENCHMARK.md and reproduced by
[`examples/decision_quality_summary.py`](../examples/decision_quality_summary.py):

| Field | Meaning |
|---|---|
| `accuracy` | Fraction of queries where the selector picks an oracle-best candidate ("SelAcc"). |
| `near_oracle_005` | Fraction of queries within 0.05 nDCG@10 of the oracle ("Near-Or"). |
| `mean_regret`, `median_regret`, `p95_regret`, `max_regret` | Per-query nDCG@10 gap to the oracle ("Regret"; lower is better). |
| `zero_regret_pct` | Fraction of queries with zero regret. |
| `gap_closed` | Fraction of the Original→Oracle nDCG@10 gap recovered ("GapCl"). |
| `help_pct`, `hurt_pct`, `strong_pct` | Fraction of queries better / worse / much-better than the Original query. |
| `selection_entropy` | Entropy of the selector's chosen-candidate distribution ("Entropy"); `0` means the selector always picks the same candidate. |
| `max_method_share` | Share of queries routed to the most-frequently-chosen candidate. |
| `pairwise_accuracy_micro`, `pairwise_accuracy_macro` | Pairwise accuracy of the induced ranking vs. the true per-query utility ordering ("PW-Acc"). |
| `kendall_tau`, `pearson`, `spearman` | Rank/linear correlation between the selector's per-candidate scores and true utility; `null` for fixed policies that don't produce per-candidate scores. |
| `method_distribution` | Dict of `candidate -> fraction of queries routed to it`. |

A top-level `"per_method_baselines"` list (alongside `"results"`) gives the
corpus-level `avg_ndcg` for each fixed candidate, used to derive
`Best-single (fixed)` / `Majority (<method>)`.

**Caveat:** `SoftOracle (Judge)` (`"LLM-as-judge"` in BENCHMARK.md) is
degenerate (`selection_entropy == 0`, identical to `Majority`) for most
backbone/dataset combinations due to a judge-qrels directory naming
mismatch — see
[REPRODUCTION.md#known-caveats](REPRODUCTION.md#known-caveats) for the root
cause and which combinations are affected.

## `oracle_labels/{bm25,bge,splade}/`

These directories currently exist but are **empty**. The oracle label
(per-query best candidate) is derivable directly from the
`judge_labels/<backbone>/eval_<dataset>_methods/eval_00XX.json` action-outcome
matrix by taking, per query, the candidate with the maximum `nDCG10` — see
`examples/load_action_outcome_matrix.py` for a worked example. A future
release may pre-materialize this as standalone label files.
