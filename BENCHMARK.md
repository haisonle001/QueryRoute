# QueryRoute Benchmark Results

All scores are **nDCG@10**.
---

## BM25 — TREC DL + BEIR

Metric: nDCG@10 with BM25 retriever.

### Qwen2.5-7B-Instruct

| Group | Selector | DL19 | DL20 | DL-Hard | DL Avg. | SciFact | ArguAna | COVID | FiQA | DBPedia | News | BEIR Avg. |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Bounds | Oracle (upper bound) | 77.21 | 75.00 | 47.47 | 66.56 | 80.09 | 51.20 | 85.11 | 36.36 | 51.36 | 58.37 | 60.42 |
| Bounds | Original query | 50.58 | 47.96 | 28.50 | 42.35 | 67.89 | 39.70 | 59.47 | 23.61 | 31.80 | 39.52 | 43.67 |
| Bounds | Best-single (fixed) | 68.73 | 63.22 | 35.70 | 55.88 | 71.83 | 43.39 | 74.23 | 24.60 | 40.06 | 47.78 | 50.32 |
| Bounds | Random | 52.21 | 49.72 | 29.28 | 43.74 | 69.81 | 40.57 | 70.85 | 22.96 | 35.33 | 45.88 | 47.57 |
| Supervised | BERT | 68.53 | 60.86 | 33.22 | 54.20 | 71.76 | 40.08 | 67.57 | 22.00 | 37.54 | 45.06 | 47.34 |
| Routing | SW-Ranking | 62.21 | 59.01 | 32.84 | 51.35 | 71.52 | 40.63 | 69.54 | 23.79 | 36.86 | 45.19 | 47.92 |
| Routing | MF | 59.25 | 57.45 | 32.74 | 49.81 | 69.62 | 39.61 | 66.08 | 23.51 | 36.30 | 42.89 | 46.34 |
| QPP | Pre-QPP (best) | 66.05 | 63.26 | 32.80 | 54.04 | 71.83 | 43.17 | 67.84 | 23.91 | 39.96 | 45.80 | 48.75 |
| QPP | Post-QPP (best) | 67.89 | 61.01 | 36.30 | 55.07 | 71.17 | 42.67 | 65.91 | 23.71 | 39.38 | 45.39 | 48.04 |
| QPP | Neural-QPP (best) | 71.66 | 63.17 | 36.19 | 57.01 | 71.45 | 42.31 | 73.37 | 24.78 | 38.86 | 46.14 | 49.49 |
| LLM-judge | DeepseekV3 | 70.12 | 69.46 | 37.94 | 59.17 | 72.31 | 41.75 | 76.22 | 27.54 | 42.41 | 48.92 | 51.53 |

### GPT-4.1

| Group | Selector | DL19 | DL20 | DL-Hard | DL Avg. | SciFact | ArguAna | COVID | FiQA | DBPedia | News | BEIR Avg. |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Bounds | Oracle (upper bound) | 79.77 | 77.60 | 47.21 | 68.19 | 82.09 | 50.61 | 86.67 | 39.15 | 52.06 | 60.90 | 61.91 |
| Bounds | Original query | 50.58 | 47.96 | 28.50 | 42.35 | 67.89 | 39.70 | 59.47 | 23.61 | 31.80 | 39.52 | 43.67 |
| Bounds | Best-single (fixed) | 69.52 | 67.46 | 36.58 | 57.85 | 73.45 | 41.19 | 75.29 | 26.90 | 40.99 | 51.56 | 51.56 |
| Bounds | Random | 63.64 | 58.43 | 33.93 | 52.00 | 71.06 | 40.11 | 68.65 | 25.09 | 38.80 | 50.02 | 48.96 |
| Supervised | BERT | 69.16 | 64.39 | 36.58 | 56.71 | 71.91 | 39.77 | 69.94 | 24.73 | 39.44 | 48.12 | 48.99 |
| Routing | SW-Ranking | 67.93 | 66.52 | 36.71 | 57.05 | 72.41 | 41.19 | 69.98 | 25.67 | 38.73 | 46.22 | 49.03 |
| Routing | MF | 67.24 | 60.81 | 32.93 | 53.66 | 70.56 | 40.14 | 65.94 | 26.13 | 39.17 | 46.98 | 48.15 |
| QPP | Pre-QPP (best) | 64.67 | 63.31 | 37.55 | 55.18 | 73.19 | 40.73 | 76.41 | 25.89 | 38.65 | 49.53 | 50.73 |
| QPP | Post-QPP (best) | 65.49 | 66.20 | 35.33 | 55.67 | 72.86 | 40.95 | 75.68 | 26.30 | 40.93 | 50.59 | 51.22 |
| QPP | Neural-QPP (best) | 69.31 | 68.35 | 36.02 | 57.89 | 73.85 | 42.01 | 73.00 | 28.22 | 40.80 | 50.05 | 51.32 |
| LLM-judge | DeepseekV3 | 68.99 | 65.48 | 36.58 | 57.02 | 72.06 | 39.77 | 69.94 | 24.73 | 38.99 | 47.90 | 48.90* |

---

## BM25 — BRIGHT

Metric: nDCG@10 with BM25 retriever across 7 BRIGHT domains.

### Qwen2.5-7B-Instruct

| Selector | Biology | Earth Sci | Economics | Psychology | Robotics | StackOverflow | Sust. Living | Avg. |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Oracle (upper bound) | 50.39 | 58.29 | 33.36 | 42.78 | 26.12 | 34.83 | 33.59 | 39.91 |
| Original query | 18.24 | 27.91 | 16.45 | 13.42 | 10.91 | 16.26 | 16.13 | 17.05 |
| Best-single (fixed) | 41.72 | 50.01 | 24.19 | 36.27 | 16.96 | 24.87 | 26.27 | 31.47 |
| Random | 32.64 | 38.03 | 18.62 | 23.92 | 13.51 | 21.50 | 21.19 | 24.20 |
| Supervised | 37.72 | 45.63 | 21.65 | 27.49 | 14.72 | 24.00 | 24.16 | 27.91 |
| Sim/MF router | 40.50 | 49.67 | 23.85 | 34.01 | 14.61 | 23.07 | 26.55 | 30.32 |
| QPP (best) | 39.87 | 49.89 | 24.50 | 32.73 | 16.19 | 25.36 | 26.72 | 30.75 |
| LLM-as-judge | 37.72 | 45.63 | 21.65 | 27.49 | 14.72 | 24.00 | 24.16 | 27.91 |

### GPT-4.1

| Selector | Biology | Earth Sci | Economics | Psychology | Robotics | StackOverflow | Sust. Living | Avg. |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Oracle (upper bound) | 55.38 | 60.17 | 34.51 | 48.13 | 24.62 | 36.18 | 32.02 | 41.57 |
| Original query | 18.24 | 27.91 | 16.45 | 13.42 | 10.91 | 16.26 | 16.13 | 17.05 |
| Best-single (fixed) | 47.53 | 50.18 | 29.64 | 40.78 | 18.91 | 27.36 | 26.85 | 34.46 |
| Random | 31.25 | 39.20 | 19.54 | 24.11 | 14.30 | 22.32 | 19.86 | 24.37 |
| Supervised | 31.95 | 45.54 | 20.90 | 26.51 | 13.78 | 21.49 | 20.05 | 25.75 |
| Sim/MF router | 31.52 | 40.70 | 19.88 | 25.80 | 12.11 | 21.82 | 20.22 | 24.58 |
| QPP (best) | 43.57 | 47.56 | 23.85 | 33.42 | 17.66 | 26.62 | 22.24 | 30.70 |
| LLM-as-judge | 31.95 | 45.54 | 20.90 | 26.51 | 13.71 | 21.49 | 20.05 | 25.74 |

---

## Cross-Retriever Summary — Qwen2.5-7B-Instruct

Metric: nDCG@10. Averaged over DL19+DL20+DL-Hard (TREC DL) and BEIR 6-dataset core.

| Selector | TREC DL BM25 | TREC DL BGE | TREC DL SPLADE | BEIR BM25 | BEIR BGE | BEIR SPLADE |
|---|---:|---:|---:|---:|---:|---:|
| Oracle (upper bound) | 66.56 | 68.87 | 72.23 | 60.41 | 67.06 | 58.70 |
| Original query | 42.35 | 58.59 | 61.17 | 43.66 | 56.93 | 52.52 |
| Best-single (fixed) | 55.88 | 59.96 | 54.22 | 50.32 | 58.28 | 31.58 |
| Supervised | 54.21 | 57.19 | 48.29 | 47.33 | 57.51 | 28.00 |
| Sim/MF router | 51.35 | 41.80 | 52.63 | 47.92 | 56.82 | 27.09 |
| QPP (best) | 57.07 | 22.99 | 53.50 | 49.88 | 57.20 | 23.39 |
| LLM-as-judge | 58.8 | 39.55 | 53.45 | 51.52 | 57.1 | 24.7 |

---

## Coverage Matrix

Which backbone × dataset combinations have reformulation artifacts on disk.

### Reformulator Coverage

| Backbone | DL19 | DL20 | DL-Hard | SciFact | ArguAna | COVID | FiQA | DBPedia | News | BRIGHT |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| Qwen2.5-7B-Instruct | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| Qwen2.5-72B-Instruct | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| Llama-3.1-8B-Instruct | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| Llama-3.1-70B-Instruct | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | — |
| GPT-4.1 | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |

### QPP Feature Cache Coverage

| Cache | Backbone | Datasets |
|---|---|---|
| `qpp_cache_qwen25_7b` | Qwen2.5-7B-Instruct | DL+BEIR+BRIGHT |
| `qpp_cache_qwen72b` | Qwen2.5-72B-Instruct | DL+BEIR+BRIGHT |
| `qpp_cache_llama70b` | Llama-3.1-70B-Instruct | DL+BEIR |
| `qpp_cache_llama8b_reformulated_query` | Llama-3.1-8B-Instruct | DL+BEIR+BRIGHT |
| `qpp_cache_gpt41` | GPT-4.1 | DL+BEIR+BRIGHT |

### Judge Label Coverage

| Judge Model | Scope |
|---|---|
| Qwen2.5-7B-Instruct | All 16 datasets, BM25+BGE+SPLADE |
| Llama-3.1-8B-Instruct | All 16 datasets |
| gpt-4.1 | All 16 datasets |
| Llama-3.1-70B-Instruct | DL+BEIR |
| Qwen2.5-72B-Instruct | DL+BEIR |

### Router Checkpoint Coverage

| Retriever regime | Router type |
|---|---|
| BEIR | BERT classifier |
| BEIR | Matrix factorization (MF) |
| BEIR | Similarity-weighted ranking (SW-Ranking) |
