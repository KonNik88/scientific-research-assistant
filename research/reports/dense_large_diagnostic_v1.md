# BGE-large v1 — Diagnostic comparison with BGE-small and BM25

- **Project:** Scientific Research Assistant
- **Experiment date:** 2026-11-15
- **Status:** Diagnostic run completed on CUDA. Console-derived metrics are recorded; full rankings and embeddings were **not** exported. This is not yet a frozen Dense baseline.
- **Model:** `BAAI/bge-large-en-v1.5`
- **Exact model revision:** `d4aa6901d3a41ba39fb536a557fa166f842b0e09`
- **Hardware:** NVIDIA GeForce RTX 2070 SUPER; `batch_size=4`
- **Method:** Same 482 raw-LaTeX source paragraphs and 35 questions; same query prefix as BGE-small, 512 token limit, normalized embeddings, cosine similarity via dot product and deterministic `source_id` tie-breaks. Embedding dimension: 1024. Exactly one paragraph was truncated: `1406.1078v3:paragraph:32822-34589` (526 tokens before truncation).
- **Reproduction script:** `research/spikes/dense_large_diagnostic.py` (CUDA and Hugging Face model access required). The script resolves the current model revision when run; for strict future reproduction, the revision above should be passed explicitly to model loading.

## Results: single annotated evidence paragraph recovery

| Metric | BM25 + Stop/Stem | BGE-small v1.5 | BGE-large v1.5 |
|---|---:|---:|---:|
| Hit@1 | 28/35 (80.00%) | 17/35 (48.57%) | 20/35 (57.14%) |
| Hit@3 | 31/35 (88.57%) | 24/35 (68.57%) | 24/35 (68.57%) |
| Hit@5 | 33/35 (94.29%) | 26/35 (74.29%) | 27/35 (77.14%) |
| Hit@10 | 34/35 (97.14%) | 32/35 (91.43%) | 31/35 (88.57%) |
| MRR@10 | 0.8510 | 0.6203 | 0.6474 |

Compared with BGE-small, BGE-large improves the annotated-source rank for **9** questions, worsens it for **6**, and leaves **20** unchanged. Compared with BM25, BGE-large improves **4**, worsens **12**, and leaves **19** unchanged.

## Diagnostic cases

| QA ID | BM25 rank | BGE-small rank | BGE-large rank |
|---|---:|---:|---:|
| `qa_08_5b_preliminary_0004` — gradient clipping | 1 | 69 | 62 |
| `qa_pilot_0012` — Inception training on modest datasets | 1 | 14 | 14 |
| `qa_pilot_0002` — Batch Normalization limitations | 25 | 14 | **10** |
| `qa_manual_topup_0001` — bidirectional annotation | 4 | 2 | 3 |
| `qa_pilot_0011` — Inception convolution factorization | 2 | 10 | 10 |

**Candidate-union implication:** For this fixed pilot, BM25 top-10 includes the annotated paragraph for 34/35 questions; BGE-large top-10 includes the one missed BM25 paragraph (`qa_pilot_0002`). Therefore the *union* of both top-10 lists includes the **single annotated evidence** for 35/35 questions (in at most 20 candidates per query). This is not independently judged evidence recall, not a ranking metric, and may not generalize.

## Interpretation and limitations

Increasing capacity within the BGE family improves Hit@1 and MRR@10 relative to BGE-small but reduces Hit@10. It does not fix the failure on the exact gradient-clipping comparison. These 35 QA come from only seven papers and have one annotated source paragraph each; there is no exhaustive relevance annotation or held-out evaluation. It would be unsound to tune fusion weights or model selection for maximum score on this pilot.

**Next:** persist a reproducible BGE-large baseline if needed, measure candidate union overlap and novel annotated-evidence coverage, evaluate a cross-encoder reranker, and independently expand evidence assessment. Keep BM25+ as a separate small lexical baseline experiment.
