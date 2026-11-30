# Dense Retrieval Baseline v1 — BGE-small Paragraph-Level Known-Evidence Retrieval

**Project:** Scientific Research Assistant
**Experiment date:** 2026-11-15
**Status:** Reproducible pinned-model Dense v1 run completed; result JSONL and embedding cache saved and read back successfully. **Not an independently validated retrieval benchmark.**
**Repository branch:** `feat/bm25-baseline`
**Last confirmed project commit before dense setup:** `a70125d` (`feat(retrieval): compare BM25 lexical preprocessing variants`).
**Environment note:** CUDA support and `sentence-transformers` were installed after that commit; local changes to `pyproject.toml` and `uv.lock` remain to be reviewed and committed with the Dense baseline.

## 1. Objective

Evaluate one compact **dense bi-encoder retriever** over the same source paragraphs and questions as the frozen BM25 baselines. Determine whether a semantic similarity model recovers the *known annotated source paragraph*, and inspect its errors before testing sparse–dense fusion. This is **known-evidence source recovery**, not a measurement of factual answer accuracy or exhaustive evidence relevance.

## 2. Frozen data and evaluation protocol

- Corpus: **482** `RawParagraph` records from **7 arXiv papers** (230 + 252), searched globally without restricting queries to their known papers.
- Questions: **35** preliminary `combined_candidate` QA records, covering **30 distinct annotated source IDs**; source-evidence verification is not independently complete.
- Input representation: unmodified `raw_latex` from the existing paragraph export. The dense model does not use BM25's stop words or Snowball stemming.
- Source identities and offsets: original `source_id`, `paper_id`, `source_sha256`, and underlying provenance remain unchanged in the source JSONL files.
- Evaluation: single known-source Hit@1, @3, @5, @10; known-source MRR@10. For every question, the relevant rank is the position of its **one annotated source paragraph**. Other sufficient passages may exist but are not exhaustively labeled.

| Input file (under `research/data/qa_pilot/`) | SHA-256 |
|---|---|
| `source_paragraphs.jsonl` | `99a144d1f2f0b8897d9a12fd0d581999b54070c7c3c12f43a6ee0955f4617963` |
| `source_paragraphs_research08_5b.jsonl` | `961015b259f1f9f3c07298d0636a38833f5e9f26b00fa103111cc468c2955445` |
| `qa_combined_candidates_v2.jsonl` | `a380a375bb040ba60a42a89bf6863535a93fada7c600bb9c2038fa138dc800a4` |

## 3. Dense retrieval method

- **Model:** `BAAI/bge-small-en-v1.5`, English bi-encoder; **384-dimensional** embeddings.
- **Exact Hugging Face model snapshot revision:** `5c38ec7c405ec4b44b94cc5a9bb96e735b38267a` (reported by the reproducible local run).
- **Library installed:** `sentence-transformers==6.3.0`; PyTorch **`2.15.0+cu134`** on Windows/Python 3.12. Additional dependencies and precise resolutions are in the local `uv.lock`, to be committed with this experiment.
- **Hardware:** NVIDIA GeForce RTX 2070 SUPER, 8 GB VRAM, computation on `cuda:0`.
- **Document inputs:** raw LaTeX paragraphs, **no query prefix**, `prompt=""`.
- **Question inputs:** the exact prefix `Represent this sentence for searching relevant passages: ` followed by the original question; `prompt=""` to avoid unintended additional prompt injection.
- **Batch size:** 16; `normalize_embeddings=True`, `convert_to_numpy=True`.
- **Similarity:** dot product of L2-normalized question/document embeddings (equivalent to cosine similarity). Rank by descending score, then ascending `source_id` for deterministic tie-breaking.
- **Max input length:** 512 BGE tokens, including special tokens; model truncates longer paragraph inputs at this threshold.

### Input-length audit

- **481/482** paragraphs fit in 512 tokens.
- Only `1406.1078v3:paragraph:32822-34589` requires truncation: **526 → 512**, losing **14 content tokens** at the end. This omits the final contrast about performance *on the test set versus the development set*. This semantic loss is a limitation of the retrieval representation; the original `raw_latex` is preserved.
- **None** of the 35 known QA evidence mappings points to this paragraph.
- All 35 questions **with the BGE prefix** fit within the limit; maximum observed query length: **51** tokens.

## 4. Results: frozen BM25 comparisons versus pinned Dense v1 run

| Known-evidence metric | BM25 baseline | BM25 + minimal stop words + Snowball | BGE-small dense |
|---|---:|---:|---:|
| Hit@1 | 21/35 (**60.00%**) | **28/35 (80.00%)** | 17/35 (**48.57%**) |
| Hit@3 | 29/35 (82.86%) | **31/35 (88.57%)** | 24/35 (68.57%) |
| Hit@5 | 30/35 (85.71%) | **33/35 (94.29%)** | 26/35 (74.29%) |
| Hit@10 | 31/35 (88.57%) | **34/35 (97.14%)** | 32/35 (91.43%) |
| MRR@10 | 0.7207 | **0.8510** | 0.6203 |

Compared **per question** with BM25 + Stop/Stem, the known-source rank under Dense **improved in 3**, **worsened in 15**, and **did not change in 17** cases.

All 32 questions whose annotated source appears in Dense top-10 also have that source in BM25 + Stop/Stem top-10. Consequently, **the Dense model provided zero additional unique known-source Hit@10 successes on this sample**. This does **not** imply that RRF cannot improve Hit@1/MRR or evidence sufficiency, nor does it establish performance on independent questions.

The **three dense known-source misses beyond top-10** were:

| QA ID | BM25 + Stop/Stem rank | Dense rank | Question |
|---|---:|---:|---|
| `qa_08_5b_preliminary_0004` | 1 | **69** | Gradient clipping cutoff 5.0 vs 1.0 |
| `qa_pilot_0012` | 1 | **14** | Inception methods permitting high-quality training on modest datasets |
| `qa_pilot_0002` | 25 | **14** | Two training settings unsuitable for Batch Normalization |

## 5. Qualitative error audit (preliminary, LLM-assisted)

This inspection concerns top-five dense results for the three missed known sources, plus previously audited cases. These are deliberately selected errors, **not** a random sample or independently adjudicated evidence labels. No alternative `S` evidence was identified in the three displayed top-fives; the source excerpts must not be construed as an exhaustive top-10/full-corpus annotation.

### 5.1 Gradient clipping: exact numerical/comparative evidence missed

Question: *which cut-off value, 5.0 or 1.0, produced better single models?* Known source `1508.07909v5:paragraph:19082-19804` clearly contrasts independent experiments with 5.0 and 1.0 and says **the latter** was better in most settings.

- **BM25 + Stop/Stem: rank 1**; **Dense: rank 69**.
- Dense's first candidates concern translation results/compute costs in the Transformer paper, hyperparameter settings, NMT vocabulary, or encoder–decoder context. They are mostly topically related but do not establish the requested cutoff result.
- Plausible explanation: a compact bi-encoder's general semantic similarity signal prioritizes broad translation/model-training context over exact experiment values. This is a hypothesis, not a mechanistically proven cause.

### 5.2 Inception: conflation of computation cost and small training data

Question: what enables high-quality networks to be trained on relatively modest datasets? Known source `1512.00567v3:paragraph:42814-43435` explicitly identifies **lower parameter count plus extra regularization from batch-normalized auxiliary classifiers and label smoothing**.

- **BM25 + Stop/Stem: rank 1**; **Dense: rank 14**.
- Dense's top result prominently describes *relatively modest computation cost* and high-quality Inception, which is not the same as *relatively modest training datasets*.
- The known paragraph also contains a second distinct claim about factorized convolutions and dimension reductions. A single vector represents the whole passage; possible claim dilution is a hypothesis worth testing later via structure-aware units or reranking, not proof that the model has "lost" those facts.

### 5.3 Layer Normalization: correct paper, wrong claim

Question: which two settings are unsuitable for BN, **according to the authors**? Known source `1607.06450v1:paragraph:2989-3607` specifies **online learning** and **very large distributed models requiring small minibatches**.

- **BM25 baseline: rank 14**; **BM25 + Stop/Stem: rank 25**; **Dense: rank 14**.
- Dense top-five results all belong to `1607.06450v1` but discuss robust training with small batches, general normalization properties, or experiments. None of the displayed passages explicitly states both requested settings.
- This illustrates topic/paper identification versus **specific evidence sufficiency**. It does not prove the cause of the ranking error.

### 5.4 Two cases where Dense behaves differently

- **Bidirectional annotation:** `qa_manual_topup_0001` ranks **2** under Dense versus **4** under BM25 + Stop/Stem; the dense top-1 fragment partially discusses annotation context, while the known evidence at rank 2 describes both concatenation and surrounding-word information.
- **RNN input/output sequence length:** `qa_08_5b_recovery_930be22e40ab` known-source rank **8** under Dense versus **5** under BM25 + Stop/Stem. However, Dense rank **2** is `1406.1078v3:paragraph:40940-41582`, preliminarily identified in the prior BM25 evidence audit as an **alternative sufficient** paragraph. This demonstrates a limitation of single-source known-evidence evaluation.

## 6. Interpretation and limitations

1. **Observation:** BM25 + Stop/Stem outperformed BGE-small on every reported *known-source* aggregate metric in this 35-query pilot. Original unprocessed BM25 is weaker on Hit@10 but stronger on Hit@1 and MRR@10 than Dense.
2. **No claim of overall dense inferiority:** Only **one** compact English bi-encoder, one 512-token paragraph representation, and a small development set were tested. There is no comparison yet to larger, domain-specific, late-interaction, or reranker models.
3. **No claim of evidence completeness:** One annotated source paragraph per QA is not an exhaustive relevance set. A top-ranked alternative could be sufficient; source-level Hit@k cannot determine scientific answer faithfulness.
4. **Selection bias:** These 35 questions already informed BM25 preprocessing, and audited examples were selected for difficulty. Do not treat differences as unbiased generalization estimates.
5. **Truncation:** One LaTeX paragraph lost a semantically meaningful final clause in the dense input. Other TeX macros also remain in the dense text; their effect has not been quantified.
6. **Model version provenance:** The first diagnostic run did not record model revision or embeddings. The subsequent local run recorded the exact revision, saved both artifacts, and verified JSONL/NPZ readback. Future reruns should continue to use this revision rather than rely on the current default model branch.
7. **Hardware reproducibility:** GPU/CPU numeric similarities may differ slightly due to floating-point arithmetic; ties are resolved by `source_id` to make ordering rules explicit.

## 7. Reproducibility and follow-up artifacts

The script `research/spikes/dense_baseline.py` reran the fixed protocol using the **recorded Hugging Face revision**, validated the input files, and produced:

- `research/data/retrieval/dense_baseline_v1.jsonl`: 35 QA records with known-evidence rank and cosine score, top-10 details, and the full ordered list of source IDs. Full rankings permit RRF without rerunning BGE.
- `research/data/retrieval/dense_embeddings_v1.npz`: normalized document/query embeddings plus aligned source and QA IDs, model name, pinned revision, prompt and token limit. Intended as a compact research artifact; do not confuse embeddings with original evidence.
- Local output integrity: **Dense readback PASSED**; 35 QA rows and expected aligned embedding shapes were checked. Exact model snapshot: `5c38ec7c405ec4b44b94cc5a9bb96e735b38267a`.
- `dense_baseline_v1.jsonl` SHA-256: `67641c867ed00f6692465c73445d0460a990c07f25a5dff220bcedbfe3d85114`.
- `dense_embeddings_v1.npz` SHA-256: `ff595b2a2c5d1ed7dc5080ecfb8b3f39e5984110d7e65aa1fd35aace236acb21`.
- Reproduced metrics: **Hit@1 17/35; Hit@3 24/35; Hit@5 26/35; Hit@10 32/35; MRR@10 0.6203**. The repeat matches the earlier diagnostic run.

**Command used for the reproducible local run:**

```bash
uv run --locked python -m research.spikes.dense_baseline \
  --output research/data/retrieval/dense_baseline_v1.jsonl \
  --embeddings-output research/data/retrieval/dense_embeddings_v1.npz
```

Both output files are under the ignored `research/data/` tree; stage explicitly with `git add -f` after verifying integrity. The existing `.gitattributes` LF rule applies to retrieval JSONL, not necessarily to binary `.npz` files.

## 8. Next controlled comparison

1. **RRF hybrid:** fuse the **full BM25 Stop/Stem** ranks and **full BGE-small** ranks with **equal weights and fixed `k=60`**, applying the same `source_id` tie-breaking. First evaluate known-source Hit@k/MRR@10 and changes per QA; do not select weights or `k` to optimize the familiar 35 QA.
2. **Complementarity audit:** examine whether any newly top-ranked hybrid passages are truly sufficient, not just better aligned with the single annotated paragraph.
3. **One stronger embedding model:** a separate controlled comparison keeping corpus, questions, evaluation, and text representation constant wherever the model's input protocol permits. Avoid a broad model sweep on the same 35-question development set.
4. **Independent evaluation:** expand QA and evidence annotations (including alternative sufficient passages) before making claims about scientific retrieval or RAG answer quality beyond this pilot.

**Conclusion:** The pinned compact dense baseline ran successfully on the RTX 2070 SUPER, its outputs were saved and read back, and it returns the annotated source in top-10 for 32/35 questions. It ranks exact experimental and contrastive claims substantially worse than lexical Stop/Stem in several salient cases. This is a **useful negative/control result**, not evidence that dense or hybrid methods are intrinsically inferior. The next experiment is fixed-parameter RRF fusion.
