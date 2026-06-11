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
| LLM-as-judge** | 37.72 | 45.63 | 21.65 | 27.49 | 14.72 | 24.00 | 24.16 | 27.91 |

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
| LLM-as-judge** | 31.95 | 45.54 | 20.90 | 26.51 | 13.71 | 21.49 | 20.05 | 25.74 |

\*\* These BRIGHT `LLM-as-judge` rows are a known fallback artifact: in the
underlying `infer_eval_*.json`, `"SoftOracle (Judge)"` has zero selection
entropy and is numerically identical to `Supervised` (`Router (bert)`) for
BRIGHT on every backbone — the judge picks one fixed candidate for the whole
dataset rather than per query. Root cause and affected backbone/regime
combinations are documented in
[docs/REPRODUCTION.md](docs/REPRODUCTION.md#known-caveats); see the
[Decision Quality](#decision-quality) section below for which `LLM-as-judge`
results are genuine.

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

## Decision Quality

Selection-behavior diagnostics under BM25 retrieval, computed (query-weighted)
per regime — TREC DL = DL19+DL20+DL-Hard, BEIR = 6-dataset core, BRIGHT =
7 domains — from `dataset/router/results/<backbone>/infer_eval_<dataset>.json`.
Reproduce with
[`examples/decision_quality_summary.py`](examples/decision_quality_summary.py).

- **Entropy** — entropy of the selector's chosen-candidate distribution
  (higher = more diverse routing; `0.000` = always the same candidate).
- **SelAcc** (%) — fraction of queries where the selector picks an
  oracle-best candidate.
- **Near-Or** (%) — fraction of queries within 0.05 nDCG@10 of the oracle.
- **Regret** — mean per-query nDCG@10 gap to the oracle (lower is better).
- **GapCl** (%) — fraction of the Original→Oracle gap recovered.
- **Help** / **Hurt** (%) — fraction of queries better / worse than the
  Original query.
- **PW-Acc** — pairwise accuracy of the induced ranking vs. the true utility
  ordering.
- **Kendall tau** — rank correlation between the selector's ordering and the
  true ordering; `—` where undefined (fixed policies that don't produce
  per-candidate scores).


### Qwen2.5-7B-Instruct

#### TREC DL

| Selector | Entropy | SelAcc | Near-Or | Regret | GapCl | Help | Hurt | PW-Acc | Kendall tau |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Oracle (upper bound) | 3.065 | 100.0 | 100.0 | 0.000 | 100.0 | 87.8 | 0.0 | 1.000 | 1.000 |
| Best-single (fixed) | 0.000 | 20.4 | 42.2 | 0.108 | 53.6 | 65.3 | 17.7 | 0.726 | — |
| Random | 3.343 | 6.8 | 22.4 | 0.228 | 5.6 | 46.3 | 30.6 | 0.527 | — |
| Supervised | 0.279 | 19.7 | 43.5 | 0.126 | 45.7 | 60.5 | 17.0 | 0.538 | 0.076 |
| SW-Ranking | 2.558 | 18.4 | 38.8 | 0.152 | 35.6 | 55.8 | 19.7 | 0.522 | 0.157 |
| MF | 2.935 | 10.9 | 29.9 | 0.167 | 30.0 | 52.4 | 21.8 | 0.567 | 0.131 |
| LLM-as-judge | 3.076 | 30.6 | 61.9 | 0.073 | 67.6 | 67.3 | 17.0 | 0.719 | 0.442 |

#### BEIR

| Selector | Entropy | SelAcc | Near-Or | Regret | GapCl | Help | Hurt | PW-Acc | Kendall tau |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Oracle (upper bound) | 3.305 | 100.0 | 100.0 | 0.000 | 100.0 | 48.3 | 0.0 | 1.000 | 1.000 |
| Best-single (fixed) | 0.000 | 7.1 | 55.5 | 0.134 | 0.0 | 0.0 | 0.0 | 0.764 | — |
| Random | 3.442 | 9.0 | 56.2 | 0.121 | 8.2 | 20.5 | 15.0 | 0.783 | — |
| Supervised | 0.106 | 12.7 | 55.9 | 0.121 | 7.3 | 24.3 | 21.2 | 0.768 | — |
| SW-Ranking | 0.735 | 9.6 | 56.7 | 0.115 | 12.3 | 23.9 | 18.5 | 0.785 | — |
| MF | 2.941 | 7.2 | 54.7 | 0.125 | 5.0 | 16.1 | 13.1 | 0.779 | — |
| LLM-as-judge | 3.343 | 56.1 | 64.0 | 0.091 | 29.3 | 27.6 | 13.3 | 0.598 | 0.200 |

#### BRIGHT

| Selector | Entropy | SelAcc | Near-Or | Regret | GapCl | Help | Hurt | PW-Acc | Kendall tau |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Oracle (upper bound) | 2.179 | 100.0 | 100.0 | 0.000 | 100.0 | 58.6 | 0.0 | 1.000 | 1.000 |
| Best-single (fixed) | 0.000 | 53.3 | 59.8 | 0.120 | 44.6 | 40.5 | 6.9 | 0.833 | — |
| Random | 3.386 | 8.8 | 53.3 | 0.157 | 28.8 | 29.2 | 7.1 | 0.764 | — |
| Supervised | 0.011 | 53.3 | 59.8 | 0.120 | 44.6 | 40.5 | 6.9 | 0.613 | 0.247 |
| SW-Ranking | 0.655 | 13.6 | 64.6 | 0.096 | 53.7 | 42.3 | 5.9 | 0.540 | 0.258 |
| MF | 2.625 | 5.7 | 50.5 | 0.159 | 28.1 | 29.2 | 6.1 | 0.498 | 0.008 |

### GPT-4.1

#### TREC DL

| Selector | Entropy | SelAcc | Near-Or | Regret | GapCl | Help | Hurt | PW-Acc | Kendall tau |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Oracle (upper bound) | 3.154 | 100.0 | 100.0 | 0.000 | 100.0 | 90.5 | 0.0 | 1.000 | 1.000 |
| Best-single (fixed) | 0.000 | 21.8 | 47.6 | 0.112 | 54.9 | 66.7 | 13.6 | 0.657 | — |
| Random | 3.343 | 6.8 | 38.1 | 0.163 | 35.9 | 59.9 | 15.0 | 0.584 | — |
| Supervised | 0.279 | 22.4 | 46.9 | 0.116 | 53.7 | 66.0 | 13.6 | 0.528 | 0.055 |
| SW-Ranking | 1.961 | 13.6 | 38.1 | 0.147 | 40.8 | 62.6 | 17.7 | 0.508 | 0.056 |
| MF | 2.935 | 10.9 | 34.7 | 0.147 | 40.7 | 63.3 | 18.4 | 0.545 | 0.098 |
| LLM-as-judge | 3.215 | 28.6 | 44.2 | 0.102 | 56.5 | 63.3 | 18.4 | 0.651 | 0.308 |

#### BEIR

| Selector | Entropy | SelAcc | Near-Or | Regret | GapCl | Help | Hurt | PW-Acc | Kendall tau |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Oracle (upper bound) | 2.379 | 100.0 | 100.0 | 0.000 | 100.0 | 48.4 | 0.0 | 1.000 | 1.000 |
| Best-single (fixed) | 0.000 | 47.8 | 55.9 | 0.123 | 9.8 | 23.1 | 18.5 | 0.769 | — |
| Random | 3.442 | 9.0 | 57.2 | 0.119 | 12.8 | 20.8 | 14.0 | 0.780 | — |
| Supervised | 0.106 | 46.8 | 55.1 | 0.120 | 11.7 | 23.2 | 17.8 | 0.492 | -0.015 |
| SW-Ranking | 0.735 | 7.5 | 58.9 | 0.111 | 19.2 | 25.7 | 16.1 | 0.510 | 0.068 |
| MF | 2.941 | 9.1 | 57.3 | 0.117 | 13.8 | 17.8 | 10.1 | 0.510 | 0.023 |
| LLM-as-judge | 0.476 | 49.0 | 56.8 | 0.117 | 13.3 | 23.8 | 17.0 | 0.516 | — |

#### BRIGHT

| Selector | Entropy | SelAcc | Near-Or | Regret | GapCl | Help | Hurt | PW-Acc | Kendall tau |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Oracle (upper bound) | 2.103 | 100.0 | 100.0 | 0.000 | 100.0 | 60.5 | 0.0 | 1.000 | 1.000 |
| Best-single (fixed) | 0.000 | 47.4 | 51.3 | 0.158 | 32.4 | 34.0 | 4.9 | 0.827 | — |
| Random | 3.386 | 9.5 | 49.9 | 0.172 | 28.2 | 28.0 | 5.9 | 0.775 | — |
| Supervised | 0.011 | 47.5 | 51.4 | 0.158 | 32.5 | 34.0 | 4.8 | 0.621 | 0.261 |
| SW-Ranking | 0.655 | 3.6 | 47.0 | 0.173 | 25.9 | 30.7 | 4.0 | 0.507 | -0.129 |
| MF | 2.625 | 5.1 | 46.1 | 0.198 | 18.6 | 23.8 | 4.3 | 0.444 | -0.124 |

### Llama-3.1-8B-Instruct

#### TREC DL

| Selector | Entropy | SelAcc | Near-Or | Regret | GapCl | Help | Hurt | PW-Acc | Kendall tau |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Oracle (upper bound) | 2.927 | 100.0 | 100.0 | 0.000 | 100.0 | 90.5 | 0.0 | 1.000 | 1.000 |
| Best-single (fixed) | 0.000 | 22.4 | 41.5 | 0.131 | 43.0 | 60.5 | 23.8 | 0.665 | — |
| Random | 3.343 | 8.8 | 26.5 | 0.237 | 1.2 | 40.8 | 31.3 | 0.514 | — |
| Supervised | 0.279 | 22.4 | 36.7 | 0.127 | 44.3 | 59.9 | 18.4 | 0.524 | 0.043 |
| SW-Ranking | 2.914 | 15.0 | 34.7 | 0.152 | 36.5 | 51.7 | 21.1 | 0.516 | 0.109 |
| MF | 2.935 | 15.0 | 32.7 | 0.180 | 23.9 | 48.3 | 25.2 | 0.568 | 0.137 |

#### BEIR

| Selector | Entropy | SelAcc | Near-Or | Regret | GapCl | Help | Hurt | PW-Acc | Kendall tau |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Oracle (upper bound) | 2.340 | 100.0 | 100.0 | 0.000 | 100.0 | 48.3 | 0.0 | 1.000 | 1.000 |
| Best-single (fixed) | 0.000 | 3.5 | 55.5 | 0.134 | 0.0 | 0.0 | 0.0 | 0.764 | — |
| Random | 3.442 | 8.5 | 56.2 | 0.121 | 8.2 | 20.5 | 15.0 | 0.783 | — |
| Supervised | 0.106 | 49.6 | 55.9 | 0.121 | 7.3 | 24.3 | 21.2 | 0.768 | — |
| SW-Ranking | 0.735 | 5.8 | 56.7 | 0.115 | 12.3 | 23.9 | 18.5 | 0.785 | — |
| MF | 2.941 | 8.1 | 54.7 | 0.125 | 5.0 | 16.1 | 13.1 | 0.779 | — |

#### BRIGHT

| Selector | Entropy | SelAcc | Near-Or | Regret | GapCl | Help | Hurt | PW-Acc | Kendall tau |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Oracle (upper bound) | 2.276 | 100.0 | 100.0 | 0.000 | 100.0 | 60.1 | 0.0 | 1.000 | 1.000 |
| Best-single (fixed) | 0.000 | 48.7 | 54.1 | 0.134 | 40.9 | 41.3 | 7.6 | 0.820 | — |
| Random | 3.386 | 9.6 | 50.5 | 0.161 | 28.6 | 29.4 | 7.7 | 0.757 | — |
| Supervised | 0.011 | 48.9 | 54.2 | 0.134 | 41.0 | 41.4 | 7.5 | 0.604 | 0.210 |
| SW-Ranking | 0.655 | 11.7 | 59.1 | 0.120 | 46.4 | 40.5 | 6.9 | 0.530 | 0.161 |
| MF | 2.625 | 7.2 | 48.9 | 0.158 | 31.1 | 29.4 | 5.9 | 0.489 | -0.031 |
| LLM-as-judge* | — | — | — | — | — | — | — | — | — |

### Qwen2.5-72B-Instruct

DL+BEIR coverage only (no BRIGHT runs for this backbone).

#### TREC DL

| Selector | Entropy | SelAcc | Near-Or | Regret | GapCl | Help | Hurt | PW-Acc | Kendall tau |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Oracle (upper bound) | 3.139 | 100.0 | 100.0 | 0.000 | 100.0 | 88.4 | 0.0 | 1.000 | 1.000 |
| Best-single (fixed) | 0.000 | 23.8 | 35.4 | 0.141 | 38.5 | 55.1 | 31.3 | 0.595 | — |
| Random | 3.343 | 6.8 | 29.9 | 0.198 | 18.7 | 49.0 | 27.2 | 0.545 | — |
| Supervised | 0.279 | 19.0 | 32.7 | 0.180 | 25.0 | 49.7 | 36.7 | 0.506 | 0.028 |
| SW-Ranking | 2.914 | 13.6 | 36.7 | 0.152 | 37.2 | 54.4 | 21.8 | 0.507 | 0.030 |
| MF | 2.935 | 10.2 | 37.4 | 0.154 | 37.3 | 53.7 | 23.1 | 0.557 | 0.106 |

#### BEIR

| Selector | Entropy | SelAcc | Near-Or | Regret | GapCl | Help | Hurt | PW-Acc | Kendall tau |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Oracle (upper bound) | 2.490 | 100.0 | 100.0 | 0.000 | 100.0 | 48.5 | 0.0 | 1.000 | 1.000 |
| Best-single (fixed) | 0.000 | 27.4 | 55.4 | 0.135 | 1.6 | 9.1 | 8.6 | 0.752 | — |
| Random | 3.442 | 8.2 | 55.6 | 0.126 | 6.6 | 19.6 | 15.1 | 0.774 | — |
| Supervised | 0.106 | 47.9 | 54.6 | 0.130 | 3.3 | 23.0 | 21.1 | 0.602 | — |
| SW-Ranking | 2.200 | 11.6 | 56.8 | 0.117 | 11.5 | 22.4 | 17.0 | 0.625 | — |
| MF | 2.941 | 9.0 | 56.2 | 0.124 | 7.1 | 16.8 | 12.4 | 0.605 | — |
| LLM-as-judge | 0.243 | 29.0 | 55.3 | 0.135 | 1.6 | 8.7 | 8.0 | 0.601 | — |

### Llama-3.1-70B-Instruct

DL+BEIR coverage only (no BRIGHT runs for this backbone).

#### TREC DL

| Selector | Entropy | SelAcc | Near-Or | Regret | GapCl | Help | Hurt | PW-Acc | Kendall tau |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Oracle (upper bound) | 3.113 | 100.0 | 100.0 | 0.000 | 100.0 | 87.8 | 0.0 | 1.000 | 1.000 |
| Best-single (fixed) | 0.000 | 23.1 | 44.9 | 0.123 | 50.0 | 61.2 | 24.5 | 0.688 | — |
| Random | 3.343 | 2.7 | 21.8 | 0.226 | 9.9 | 43.5 | 36.1 | 0.537 | — |
| Supervised | 0.279 | 14.3 | 32.7 | 0.162 | 33.7 | 55.8 | 30.6 | 0.528 | 0.072 |
| SW-Ranking | 1.961 | 7.5 | 27.2 | 0.182 | 25.8 | 53.1 | 26.5 | 0.509 | 0.043 |
| MF | 2.935 | 14.3 | 32.0 | 0.162 | 34.0 | 53.1 | 21.1 | 0.574 | 0.148 |
| LLM-as-judge | 2.997 | 24.5 | 53.7 | 0.096 | 60.0 | 66.7 | 15.0 | 0.747 | 0.500 |

#### BEIR

| Selector | Entropy | SelAcc | Near-Or | Regret | GapCl | Help | Hurt | PW-Acc | Kendall tau |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Oracle (upper bound) | 2.228 | 100.0 | 100.0 | 0.000 | 100.0 | 50.6 | 0.0 | 1.000 | 1.000 |
| Best-single (fixed) | 0.000 | 1.7 | 52.5 | 0.145 | 0.0 | 0.0 | 0.0 | 0.768 | — |
| Random | 3.442 | 9.4 | 54.8 | 0.131 | 8.1 | 20.7 | 15.3 | 0.779 | — |
| Supervised | 0.106 | 52.2 | 58.4 | 0.111 | 21.8 | 27.9 | 15.9 | 0.800 | — |
| SW-Ranking | 0.735 | 7.6 | 58.0 | 0.113 | 19.9 | 25.5 | 14.1 | 0.805 | — |
| MF | 2.941 | 9.2 | 55.3 | 0.126 | 10.6 | 17.7 | 11.3 | 0.795 | — |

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
