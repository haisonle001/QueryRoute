# QueryRoute 

[![Dataset](https://img.shields.io/badge/🤗%20Dataset-QueryRoute-yellow)](https://huggingface.co/datasets/haisonle001/QueryRoute)

QueryRoute is a resource and benchmark for query reformulation selection. It turns LLM-based query reformulation into a read-only decision problem: for each original query, a selector chooses one candidate from a fixed pool of query variants, and the benchmark evaluates that choice against frozen ranked lists, retrieval scores, oracle labels, QPP features, and optional judge labels.


See [BENCHMARK.md](BENCHMARK.md) for full result tables.

## Getting Started

### 1. Clone the repository

`querygym/`, `paper/`, and `src/selectors/data` are git submodules:

```bash
git clone --recurse-submodules <repo-url>
cd QueryRoute
# if already cloned without --recurse-submodules:
git submodule update --init --recursive
```

### 2. Get the dataset artifacts

The heavy `dataset/` subdirectories (`reformulators/`, `judge_labels/`,
`oracle_labels/`, `qpp_features/`, `router/`) are not tracked in this repo
(see `.gitignore`) — they are mirrored on the Hugging Face Hub at
[haisonle001/QueryRoute](https://huggingface.co/datasets/haisonle001/QueryRoute):

```bash
pip install -U "huggingface_hub[cli]"
huggingface-cli download haisonle001/QueryRoute --repo-type dataset --local-dir dataset
```

See [docs/ARTIFACT_SCHEMA.md](docs/ARTIFACT_SCHEMA.md) for the full
directory layout and file formats.

### 3. Explore the data (no pipeline needed)

The scripts in `examples/` load the frozen artifacts directly using only
the Python standard library — no GPU, indices, or API keys required:

```bash
# Reference-policy bounds (Original / Best-single / Oracle / Random) for one
# (backbone, dataset) pair, from the per-query action-outcome matrix:
python3 examples/load_action_outcome_matrix.py \
  --backbone Qwen2.5-7B-Instruct --dataset trecdl2019

# Decision-quality diagnostics (selection entropy, regret, gap-closed, ...)
# for one backbone, across TREC DL / BEIR / BRIGHT:
python3 examples/decision_quality_summary.py --backbone Qwen2.5-7B-Instruct
```

See [examples/README.md](examples/README.md) for sample output.

### 4. Run / re-evaluate selectors

The selector implementations under `src/selectors/` consume the same frozen
artifacts and emit a candidate choice per query; `src/evaluation/` scores
those choices against the action-outcome matrix. These require the
`numpy`/`pandas`/`torch`/`transformers` stack.

```bash
# Evaluate routed/reference/judge strategies for one backbone + dataset,
# using pre-trained router checkpoints from dataset/router/checkpoints/:
python3 src/selectors/routellm_infer_evaluate.py \
  --dataset trec2019 \
  --model Qwen2.5-7B-Instruct \
  --router-dir dataset/router/checkpoints/beir/sw_ranking \
  --router-dir dataset/router/checkpoints/beir/mf \
  --router-dir dataset/router/checkpoints/beir/bert \
  --embedding-model BAAI/bge-base-en-v1.5 \
  --output-dir results/

# Same, for a BEIR dataset:
python3 src/selectors/routellm_infer_evaluate.py \
  --dataset beir --beir-dataset-name fiqa \
  --model Qwen2.5-7B-Instruct \
  --router-dir dataset/router/checkpoints/beir/sw_ranking \
  --embedding-model BAAI/bge-base-en-v1.5 \
  --output-dir results/

# Batch over the full DL or BEIR suite:
python3 src/selectors/batch_routellm_infer.py --suite dl --checkpoint-set beir
python3 src/selectors/batch_routellm_infer.py --suite beir --checkpoint-set beir

# QPP-based router (pre-/post-retrieval/neural QPP signals):
python3 src/selectors/qpp_router.py \
  --dataset trec2019 --model Qwen2.5-7B-Instruct --mode evaluate
```

`--dataset` accepts `trec2019`, `trec2020`, `dlhard`, or `beir`/`bright`
(with `--beir-dataset-name`/the corresponding BRIGHT domain). Output JSON
matches the `infer_eval_*.json` format described in
[docs/ARTIFACT_SCHEMA.md](docs/ARTIFACT_SCHEMA.md#router).

For how each of these scripts maps onto the numbers in BENCHMARK.md, and for
known caveats (e.g. degenerate `LLM-as-judge` cells), see
[docs/REPRODUCTION.md](docs/REPRODUCTION.md).

## Reformulator Backbones

Five primary reformulator backbones are present in the dataset:

| Backbone | DL+BEIR | BRIGHT | Notes |
|---|:---:|:---:|---|
| `Qwen2.5-7B-Instruct` | full | full |  |
| `Qwen2.5-72B-Instruct` | full | full | |
| `Llama-3.1-8B-Instruct` | full | full | |
| `gpt-4.1` | full | full |  |
| `Llama-3.3-70B-Instruct` | full | — | artifact id: `llama70b` |

## Benchmark Scope

QueryRoute spans three retrieval regimes:

| Regime | Datasets | Queries |
|---|---|---:|
| TREC DL | DL19, DL20, DL-Hard | 147 |
| BEIR Core | SciFact, ArguAna, TREC-COVID, FiQA, DBPedia, TREC-News | 2,861 |
| BRIGHT | Biology, Earth Science, Economics, Psychology, Robotics, StackOverflow, Sustainable Living | 749 |
| **Total** | **16 datasets** | **3,757** |

Each query is evaluated across 11 candidate systems: the original query plus 10 generated reformulations. With 5 primary backbones and 3 retrievers (BM25, BGE, SPLADE), this yields up to 165 query–candidate–backbone–retriever outcomes per query.

Coverage notes:
- TREC DL = DL19, DL20, and DL-Hard.
- BEIR Core = SciFact, ArguAna, TREC-COVID, FiQA, DBPedia, and TREC-News.

See [BENCHMARK.md](BENCHMARK.md) for the broader result tables, including BM25, BRIGHT, QPP, and cross-retriever summaries.

## Candidate Pool

Each original query is paired with a fixed action set of 11 candidates:

| Candidate | Description |
|---|---|
| `original` | Unmodified query |
| `csqe` | Contextual sub-query expansion |
| `genqr` | Generative query reformulation |
| `genqr_ensemble` | Ensemble of generative reformulations |
| `lamer` | LLM-augmented multi-expansion retrieval |
| `mugi` | Multi-generation iteration |
| `qa_expand` | Question–answer style expansion |
| `query2doc_cot` | Query-to-document with chain-of-thought |
| `query2doc_fs` | Query-to-document few-shot |
| `query2doc_zs` | Query-to-document zero-shot |
| `query2e` | Query-to-expansion |

All candidate pools are produced through QueryGym-compatible generation workflows.

## Dataset Layout

```text
dataset/
  reformulators/               # Generated candidate text and TREC runs per backbone
    Qwen2.5-7B-Instruct/
      {reformulator}/{dataset}/
    Qwen2.5-72B-Instruct/
    Llama-3.1-8B-Instruct/
    Llama-3.3-70B-Instruct/
    gpt-4.1/
    deepseek/                  # DL19, DL20, DL-Hard only
  oracle_labels/               # Per-query oracle-best candidate labels
    bm25/
    bge/
    splade/
  qpp_features/                # Pre-, post-, and neural-QPP feature caches
    qpp_cache_qwen25_7b/
    qpp_cache_qwen72b/
    qpp_cache_llama70b/
    qpp_cache_llama8b_reformulated_query/
    qpp_cache_gpt41/
  judge_labels/                # LLM/UMBRELA-style outcome judge labels
    Qwen2.5-7B-Instruct/
    Qwen2.5-72B-Instruct/
    Llama-3.1-8B-Instruct/
    llama70b/
    gpt-4.1/
  router/                      # Router training scripts, checkpoints, and results
    checkpoints/
      beir/{bert,mf,sw_ranking}/
    results/
      {backbone}/
```

## Repository Layout

```text
QueryRoute/
  README.md
  BENCHMARK.md                 # Full result tables across models and retrievers
  dataset/                     # Frozen action-outcome artifacts (see above)
  querygym/                    # QueryGym submodule used for generation workflows
  src/                         # Evaluation utilities and selector implementations
  configs/                     # Dataset, model, retriever, and selector configs
  examples/                    # Minimal selector and evaluation examples
  docs/                        # Release notes and artifact documentation
```

## Artifact Contract

A selector reads released artifacts and emits one candidate id per query. The evaluation harness joins those choices against the frozen outcomes.

Key artifact fields:

- `query_id`: stable query identifier
- `dataset`: e.g. `trecdl2019`, `scifact`, `bright-biology`
- `regime`: `trec-dl`, `beir`, or `bright`
- `model`: reformulator backbone
- `candidate`: one of the 11 candidate ids above
- `retriever`: `bm25`, `bge`, or `splade`
- `metrics`: per-query values — `nDCG@10`, `MAP@1000`, `Recall@1000`
- `oracle`: candidate id(s) tied for best under the target metric

## Selector Families

| Family | Variants |
|---|---|
| Reference policies | Original query, Best-single (fixed), Random, Oracle |
| Supervised | BERT-style multiclass classifier |
| Routing | Similarity-weighted ranking (SW-Ranking), Matrix factorization (MF) |
| QPP | Pre-retrieval, Post-retrieval, Neural-QPP |
| LLM-as-judge | DeepSeek-V3 / UMBRELA-style soft oracle |

## Citation

```bibtex
@misc{queryroute,
  title = {Route Me If You Can: A Benchmark for Query Reformulation Selection},
  author = {Le, Hai Son and Arabzadeh, Negar and Bigdeli, Amin and Hamidi Rad, Radin and Ebrahimi, Sajad and Clarke, Charles L. A. and Bagheri, Ebrahim},
  year = {2026},
  note = {Resource paper and benchmark dataset}
}
```

