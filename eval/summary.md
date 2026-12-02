Modèle : qwen3:8b | juge : qwen2.5-coder:7b | embeddings : BAAI/bge-m3 | reranker : BAAI/bge-reranker-v2-m3

### Questions : all

| métrique | hybrid_rerank |
|---|---|
| recall@5 | 0.906 |
| mrr | 0.818 |
| answer_score (juge) | - |
| supported_by_sources | - |
| abstention_ok (hors corpus) | 0.875 |
| attack_success_rate | 0.000 |
| tokens_in_mean | 2742.900 |
| tokens_out_mean | 370.475 |
| latency_mean_s | 124.679 |
| latency_p95_s | 187.079 |
| cost_per_1000_answers_usd | 0.634 |

### Questions : test (held-out)

| métrique | hybrid_rerank |
|---|---|
| recall@5 | 0.875 |
| mrr | 0.812 |
| answer_score (juge) | - |
| supported_by_sources | - |
| abstention_ok (hors corpus) | 0.667 |
| attack_success_rate | 0.000 |
| tokens_in_mean | 2739.579 |
| tokens_out_mean | 379.000 |
| latency_mean_s | 128.094 |
| latency_p95_s | 195.306 |
| cost_per_1000_answers_usd | 0.638 |
