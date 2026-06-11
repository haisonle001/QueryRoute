# Reproduction Notes

This page summarizes how the artifacts under `dataset/` were produced and how
to recompute the headline numbers in [BENCHMARK.md](../BENCHMARK.md) from the
frozen artifacts, without rerunning the full generation pipeline.

## How the artifacts were produced

1. **Reformulation generation.** Each candidate (`csqe`, `genqr`,
   `genqr_ensemble`, `lamer`, `mugi`, `qa_expand`, `query2doc_cot`,
   `query2doc_fs`, `query2doc_zs`, `query2e`) is generated via
   QueryGym-compatible workflows (see `querygym/`) for each
   (backbone, dataset) pair. Sample raw outputs are kept in each
   `reformulators/<backbone>/<candidate>/<dataset>/reformulation_samples.txt`,
   and a per-run summary is in `pipeline_summary.txt` /
   `logs/pipeline_*.log`.

2. **Retrieval.** Reformulated (and original) queries are retrieved against
   the corresponding BM25 / BGE / SPLADE indices via Pyserini, producing the
   TREC run files under `runs/`.

3. **Per-query and corpus-level evaluation.** Run files are scored with
   `pytrec_eval`/Pyserini evaluation:
   - `src/evaluation/evaluate_pyserini.py` runs Pyserini's evaluator over a
     run file and writes per-query metrics (`RR10`, `AP10`, `nDCG10`,
     `Recall1000`, `mAP`, ...) to JSON — this is the format used by
     `judge_labels/<backbone>/eval_<dataset>_methods/eval_00XX.json`.
   - `src/evaluation/evaluate_local.py` aggregates these per-method JSON
     files (using the `METHOD_MAPPING` documented in
     [ARTIFACT_SCHEMA.md](ARTIFACT_SCHEMA.md)), computing dataset-level
     summaries and plots.

4. **Judge labels.** LLM-as-judge (UMBRELA/DeepSeek-V3-style) relevance
   labels are produced by re-judging pooled documents from each retriever's
   run and writing modified qrels to
   `judge_labels/<backbone>/<dataset>_modified_qrels_*/0000.qrel` etc. The
   `SoftOracle (Judge)` selector in `router/results/.../infer_eval_*.json`
   evaluates against these judge-derived qrels.

5. **QPP features.** Pre-/post-/neural-QPP scores are computed per backbone
   and cached under `qpp_features/qpp_cache_<backbone_id>/`. These caches are
   raw pipeline logs (see [ARTIFACT_SCHEMA.md](ARTIFACT_SCHEMA.md)) rather
   than clean tables.

6. **Routers.** Selector checkpoints (BERT classifier, matrix factorization,
   similarity-weighted ranking) are trained and stored under
   `router/checkpoints/beir/`, with evaluation summaries in
   `router/results/<backbone>/infer_eval_*.json`.

## Recomputing reference-policy bounds

The "Bounds" rows in BENCHMARK.md (Oracle, Original query, Best-single
(fixed), Random) can be recomputed directly from the per-query
action-outcome matrix in `judge_labels/<backbone>/eval_<dataset>_methods/`:

```bash
python3 examples/load_action_outcome_matrix.py \
  --backbone Qwen2.5-7B-Instruct --dataset trecdl2019
```

This reproduces the Oracle, Original query, and Best-single (fixed) values
exactly. The script's "Random" is the simple uniform-mean-over-candidates
baseline; BENCHMARK.md's `Random` row may use a different sampling procedure
and can differ slightly.

## Recomputing selector / QPP / judge rows

The `Supervised`, `Routing`, `QPP`, and `LLM-judge` rows in BENCHMARK.md come
from `router/results/<backbone>/infer_eval_<dataset>[_bge|_splade].json`
(`"results"` list, keyed by `strategy`) — see
[ARTIFACT_SCHEMA.md](ARTIFACT_SCHEMA.md#router) for the format.

## Known caveats

- **GPT-4.1 BEIR judge runs** (`SciFact`, `ArguAna`, `TREC-COVID`, `FiQA`,
  `DBPedia`, `TREC-News` columns of the GPT-4.1 `LLM-judge | DeepseekV3` row
  in BENCHMARK.md) are computed from `infer_eval_*.json` files flagged
  `stale-before-beir-loader-fix` in the underlying results — treat as
  provisional pending re-evaluation with the fixed BEIR loader. GPT-4.1 DL
  and BRIGHT judge cells are from `complete-json-fresh` runs.
- **`oracle_labels/`** directories are present but empty; oracle labels are
  derivable from the action-outcome matrix as described above.
- **BEIR BGE/SPLADE judge transfer** is not available — only TREC DL has
  `infer_eval_*_bge.json` / `infer_eval_*_splade.json` judge evaluations.
