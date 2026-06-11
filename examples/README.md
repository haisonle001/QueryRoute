# Examples

This directory is for minimal examples showing how to:

1. Load the frozen QueryRoute action-outcome matrix.
2. Emit selector choices for each query.
3. Evaluate choices without regenerating variants, rerunning retrieval, or rebuilding judge labels.

Keep examples small and source-backed so they can run on the public release artifact.

## `load_action_outcome_matrix.py`

Loads the per-query action-outcome matrix for one (backbone, dataset) pair
from `dataset/judge_labels/<backbone>/eval_<dataset>_methods/eval_00XX.json`
and computes the reference-policy bounds (Original query, Best-single
(fixed), Oracle, Random) shown in [BENCHMARK.md](../BENCHMARK.md).

```bash
python3 examples/load_action_outcome_matrix.py \
  --backbone Qwen2.5-7B-Instruct --dataset trecdl2019
```

```text
Qwen2.5-7B-Instruct / trecdl2019: 43 queries, 11 candidates
  Original query          50.58
  Best-single (fixed)     68.73
  Best-single candidate  csqe
  Oracle (upper bound)    77.21
  Random                  57.29
```

Dataset ids: `trecdl2019`, `trecdl2020`, `dlhard`, `scifact`, `arguana`,
`trec-covid`, `fiqa`, `dbpedia-entity`, `trec-news`, and the seven
`bright-*` domains. See
[docs/ARTIFACT_SCHEMA.md](../docs/ARTIFACT_SCHEMA.md) for the file format.

## `decision_quality_summary.py`

Aggregates per-query selection-behavior diagnostics (selection entropy,
selection accuracy, near-oracle rate, regret, gap-closed, help/hurt,
pairwise accuracy, Kendall's tau) from
`dataset/router/results/<backbone>/infer_eval_<dataset>.json` (BM25) into
the per-regime tables shown in the
[Decision Quality](../BENCHMARK.md#decision-quality) section of
BENCHMARK.md.

```bash
python3 examples/decision_quality_summary.py --backbone Qwen2.5-7B-Instruct
```

```text
#### Qwen2.5-7B-Instruct — TREC DL

| Selector | Entropy | SelAcc | Near-Or | Regret | GapCl | Help | Hurt | PW-Acc | Kendall tau |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Oracle (upper bound) | 3.065 | 100.0 | 100.0 | 0.000 | 100.0 | 87.8 | 0.0 | 1.000 | 1.000 |
| Best-single (fixed) | 0.000 | 20.4 | 42.2 | 0.108 | 53.6 | 65.3 | 17.7 | 0.726 | — |
...
```

Prints one table per regime (TREC DL / BEIR / BRIGHT) that has
`infer_eval_*.json` data for the given `--backbone`. `LLM-as-judge` rows
with zero selection entropy are printed as `—` and marked `*` — this is the
fallback-to-`Majority` artifact described in
[docs/REPRODUCTION.md](../docs/REPRODUCTION.md#known-caveats).

