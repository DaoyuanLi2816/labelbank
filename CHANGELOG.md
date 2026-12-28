# Changelog

All notable changes to `labelbank` are documented here. Releases follow semantic versioning.

## [0.3.0] - 2026-12-27

### Added

- **Position-debiased batched listwise reranking (`ListwiseReranker`)**:
  - Added `rerank_scores`, `rerank_scores_batch`, `rerank_batch`, `evaluate`, `save_pretrained`, and `load_in_4bit=True` support on `ListwiseReranker`.
  - Reverse-order debiasing (`debias=True`) averages forward and reversed candidate-order letter probabilities to cancel residual LLM slot bias — boosting `clinc150` Stage 2 Recall@1 from `90.9%` (raw) to **`93.5%`** (`MAP@25 = 0.9593`, `NDCG@10 = 0.9671`) in `7.75s` for 1,000 queries with zero extra training.
- **End-to-end CLI & `stage: full` pipeline**:
  - Registered the `labelbank` console entry point (`labelbank --cfg ... [--dry-run]`), GPU-free preflight (`summarize_data`), `stage: full` (retriever + reranker in one run), automatic Stage 2 held-out evaluation (`reranker_metrics.json`), and `LabelBank.from_jsonl` / `from_parquet` / `BiEncoderRetriever.from_adapter`.
- **Standard IR metrics & margin-aware mining**:
  - Added `mrr_at_k`, `ndcg_at_k`, `evaluate_rankings`, `margin_filtered_pool` (false-negative filtering), `mining_overlap_stats`, and `BiEncoderRetriever.retrieve_with_scores`.
- **Two-stage A100-80GB benchmark (`results/two-stage-v0.3.0.json`, `docs/results.svg`)**:
  - Measured `Qwen/Qwen2.5-1.5B-Instruct` end to end across **banking77** (77 intents: `MAP@25 0.8743`, `R@1 80.5%`, `R@5 97.5%`) and **clinc150** (150 intents: `MAP@25 0.9593`, `R@1 93.5%`, `R@3 98.4%`).

### Fixed

- Fixed missing `pad_token` crash in `BiEncoderRetriever.from_pretrained` and `ListwiseReranker.from_pretrained` on backbones without a default pad token (e.g. Llama, Mistral, Gemma).
- Fixed `train_retriever` gradient-accumulation handling: filter trainable parameters only, clip gradients once per optimizer step instead of per microbatch, and flush trailing partial accumulation batches at epoch end.
- Added `prepare_model_for_kbit_training` when `BiEncoderRetriever.from_pretrained(..., load_in_4bit=True, trainable=True)` is used.

## [0.2.1] - 2026-07-11

- Fixed reranker training crash on fresh installs (`prompt`/`completion` completion-only loss) and `transformers` 5.x `dtype` compatibility.
- Added a random-negatives bootstrap round before the first mining round to avoid cold-start collapse.

## [0.2.0] - 2026-06-11

- Initial generalized library extracted from the silver-medal Kaggle Eedi solution with golden tests.
