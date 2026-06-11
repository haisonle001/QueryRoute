# Changelog

## 2026-06-07 — Initial release

- Froze the QueryRoute action-outcome matrix across 6 reformulator backbones
  (Qwen2.5-7B/72B-Instruct, Llama-3.1-8B/70B-Instruct, gpt-4.1, deepseek),
  11 candidates (original + 10 reformulators), 16 datasets across TREC DL,
  BEIR, and BRIGHT (3,757 queries), and 3 retrievers (BM25, BGE, SPLADE).
- Mirrored `dataset/` (66GB+, 18k+ files) to the Hugging Face Hub:
  [haisonle001/QueryRoute](https://huggingface.co/datasets/haisonle001/QueryRoute).
- Populated [BENCHMARK.md](../BENCHMARK.md) with reference-policy, supervised,
  routing, QPP, and LLM-as-judge results for Qwen2.5-7B-Instruct and GPT-4.1
  across BM25 (TREC DL + BEIR + BRIGHT) and a cross-retriever (BGE/SPLADE)
  summary for Qwen2.5-7B-Instruct.
- Reorganized evaluation utilities under `src/evaluation/`
  (`evaluate_pyserini.py`, `evaluate_local.py`).
- Cleaned up stale per-run metadata files (`evaluation_metadata.json`,
  `pipeline_summary.json`, `retrieval_metadata.json`,
  `reformulation_metadata.json`) from `dataset/reformulators/`.
- Added `docs/ARTIFACT_SCHEMA.md`, `docs/REPRODUCTION.md`, and
  `examples/load_action_outcome_matrix.py`.
