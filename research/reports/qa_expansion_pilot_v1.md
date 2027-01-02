# QA Expansion Pilot v1

**Date:** 2027-01-02
**Model:** Qwen3.5:9B (local Ollama)
**Prompt:** research/prompts/qa_generation_v2.txt

## Results

| Metric | Value |
|---|---:|
| Selected source paragraphs | 15 |
| Selected papers | 3 |
| Initial technical validation passed | 13 |
| Successful retry | 1 |
| Reconstructed failed generation | 1 |
| Final QA candidates | 15 |
| Accepted without revision | 2 |
| Revised from passed generation | 12 |
| Reconstructed from failed generation | 1 |
| Human dataset-level acceptance | 15 |

## Provenance

Candidate dataset:
`qa_expansion_pilot_candidates_v1.jsonl`

SHA-256:
`77e60cd8e6995ac63445dbd9cf1a6273358597b3422cb1a16147cb0148980ca9`

Human review decisions:
`qa_expansion_pilot_human_decisions_v1.jsonl`

SHA-256:
`1e703039fb0609ec783cc9fe86c7da7c088408ba062e8716850c6d17a51d065c`

## Validation and limitations

- Candidate assembly reproduced byte-for-byte on Linux and Windows.
- No paper or QA ID overlap with the historical 35-item QA dataset.
- Evidence coordinates were validated against frozen source paragraphs.
- Generation and candidate artifacts remain immutable.
- Human acceptance is recorded separately after assistant curation.
- This is not a blinded or independently double-annotated gold dataset.
- The existing retrieval benchmark remains unchanged.
- The pilot sample is too small to establish large-scale generation quality.

## Next steps

- Automate bibliography and citation extraction for the existing corpus.
- Build a deduplicated reference acquisition frontier.
- Expand and version the scientific corpus.
- Automate batch QA generation and quality control.
