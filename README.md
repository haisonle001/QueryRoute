# QueryRoute

QueryRoute is a resource and benchmark for query reformulation selection. It turns LLM-based query reformulation into a read-only decision problem: for each original query, a selector chooses one candidate from a fixed pool of query variants, and the benchmark evaluates that choice against frozen ranked lists, retrieval scores, oracle labels, QPP features, and optional judge labels.

See [BENCHMARK.md](BENCHMARK.md) for full result tables.

## Reformulator Backbones

Six reformulator backbones are present in the dataset:

| Backbone | DL+BEIR | BRIGHT | Notes |
|---|:---:|:---:|---|
| `Qwen2.5-7B-Instruct` | full | full |  |
| `Qwen2.5-72B-Instruct` | full | full | |
| `Llama-3.1-8B-Instruct` | full | full | |
| `gpt-4.1` | full | full |  |
| `Llama-3.3-70B-Instruct` | full | — | |

## Benchmark Scope

QueryRoute spans three retrieval regimes:

| Regime | Datasets | Queries |
|---|---|---:|
| TREC DL | DL19, DL20, DL-Hard | 147 |
| BEIR Core | SciFact, ArguAna, TREC-COVID, FiQA, DBPedia, TREC-News | 2,861 |
| BRIGHT | Biology, Earth Science, Economics, Psychology, Robotics, StackOverflow, Sustainable Living | 749 |
| **Total** | **16 datasets** | **3,757** |

Each query is evaluated across 11 candidate systems: the original query plus 10 generated reformulations. With 5 primary backbones and 3 retrievers (BM25, BGE, SPLADE), this yields up to 165 query–candidate–backbone–retriever outcomes per query.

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

