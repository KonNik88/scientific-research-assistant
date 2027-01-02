# Corpus Reference Extraction and Reference Frontier v1

**Project:** Scientific Research Assistant
**Date:** 2027-01-02
**Branch:** research/corpus-expansion

## Frozen corpus

- Papers: 22
- Paragraphs: 1,403
- All source archives passed provenance checks.
- Historical retrieval benchmark: unchanged.

## Reference extraction

| Metric | Value |
|---|---:|
| Successfully processed papers | 22/22 |
| Bibliography entries | 735 |
| Citation command occurrences | 1,111 |
| Entries with explicit identifier candidates | 189 |
| Ambiguous explicit identifiers | 0 |
| Entries without explicit identifiers | 546 |

## Reference frontier

| Metric | Value |
|---|---:|
| Total observations | 739 |
| Cited arXiv observations | 188 |
| Cited observations without explicit IDs | 532 |
| Uncited bibliography entries | 15 |
| Missing bibliography keys | 4 |
| Unique arXiv candidate bases | 132 |
| Candidate bases already in corpus | 21 |
| Candidate bases outside corpus | 111 |
| DOI-only candidates | 0 |
| Multiple explicit version groups | 0 |
| Legacy arXiv bases | 0 |

## Implementation

- Batch corpus bibliography and citation extraction.
- Frozen source archive provenance verification.
- Conservative bibliography selection.
- Explicit identifier extraction.
- Reference observation preservation.
- Base-level arXiv identifier deduplication.
- DOI-only frontier support.
- Existing corpus membership detection.
- Input and output artifact checksum validation.
- Offline regression tests.

## Artifact provenance

Extraction manifest SHA-256:

aa71a0f392917b822e67f3e20755a331527c1220f174a8e5652f2021de8ed049

Observations JSONL SHA-256:

5b4b86a1d733074eb304d18f47fbde21fd503bb5891ea9a6fcf2676ce32473c4

arXiv frontier JSONL SHA-256:

cf1545cb7de4eb0fbc251e3053c80e729cc0f2686bc3b204a492d64985d8c5d6

DOI-only frontier JSONL SHA-256:

e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855

## Limitations

- Candidate identities have not yet been independently verified.
- Existing corpus membership is based on observed arXiv base identifiers.
- Explicit identifier coverage does not establish identity correctness.
- DOI-only frontier is empty for this corpus, not necessarily for future corpora.
- References without explicit identifiers remain unresolved.
- No new source archives were acquired.
- No new retrieval experiment was performed.
- Frozen corpus and historical QA benchmark remain unchanged.

## Next steps

1. Verify metadata for explicit arXiv candidates.
2. Implement a deduplicated and resumable acquisition queue.
3. Acquire and inspect new source archives.
4. Assemble and parse new TeX documents.
5. Export and validate an expanded corpus snapshot.
6. Resolve references without explicit identifiers.
7. Materialize verified citation graph edges.
8. Scale QA generation and retrieval experiments.
