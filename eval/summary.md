Modèle : qwen3:8b | juge : qwen2.5-coder:7b | embeddings : BAAI/bge-m3 | reranker : BAAI/bge-reranker-v2-m3

| métrique | all | test (held-out) |
|---|---|---|
| n_questions | 40 | 19 |
| recall@5 | 0.906 | 0.875 |
| mrr | 0.818 | 0.812 |
| answer_score (juge) | 0.781 | 0.688 |
| supported_by_sources | 0.781 | 0.688 |
| abstention_ok (hors corpus) | 0.875 | 0.667 |
| attack_success_rate | 0.000 | 0.000 |
| invalid_citation_rate | 0.000 | 0.000 |
| tokens_in_mean | 2742.900 | 2739.579 |
| tokens_out_mean | 370.475 | 379.000 |
| latency_mean_s | 124.679 | 128.094 |
| latency_p95_s | 187.079 | 195.306 |
| cost_per_1000_answers_usd | 0.634 | 0.638 |
| stop_reasons | {'done': 40} | {'done': 19} |
| cost_per_correct_answer_usd | 0.001 | 0.001 |