"""Offline tests for explicit-ID frontier grouping and source provenance."""

from __future__ import annotations

import io
import json
import tarfile
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from research.spikes.build_reference_frontier import (
    build_frontier,
    group_frontier,
    load_observations,
)
from research.spikes.extract_corpus_references import Paper, extract_corpus
from research.spikes.inspect_arxiv_source import save_inspection_report, sha256_file

PAPER = "1706.03762v7"


def observation(
    key: str,
    arxiv: list[str],
    bases: list[str],
    dois: list[str],
    *,
    cited: bool = True,
    status: str = "candidate",
) -> dict[str, Any]:
    return {
        "observation_id": f"{PAPER}:{key}",
        "citing_arxiv_id": PAPER,
        "arxiv_ids": arxiv,
        "arxiv_base_ids": bases,
        "dois": dois,
        "cited": cited,
        "status": status,
        "citation_occurrences": [{"line": 3}] if cited else [],
    }


class TestReferenceFrontier(unittest.TestCase):
    def test_base_dedup_versions_and_doi_overlap(self) -> None:
        doi = "10.1234/example"
        rows = [
            observation("a", ["1406.1078v1"], ["1406.1078"], [doi]),
            observation("b", ["1406.1078v3"], ["1406.1078"], []),
            observation("c", [], [], [doi]),
            observation("d", ["1406.1078v2"], ["1406.1078"], [], cited=False),
            observation("e", ["1706.03762"], ["1706.03762"], []),
            observation("f", ["math/0301001"], ["math/0301001"], []),
            observation(
                "g",
                ["1508.04025", "1701.06538"],
                ["1508.04025", "1701.06538"],
                [],
                status="ambiguous",
            ),
            observation("h", [], [], [], status="no_explicit_id"),
        ]
        arxiv, doi_only = group_frontier({PAPER}, rows)
        self.assertEqual(len(arxiv), 3)
        self.assertEqual(len(doi_only), 1)
        first = arxiv[0]
        self.assertEqual(first["arxiv_base_id"], "1406.1078")
        self.assertEqual(first["observed_arxiv_ids"], ["1406.1078v1", "1406.1078v3"])
        self.assertTrue(first["multiple_explicit_versions"])
        self.assertEqual(first["observation_count"], 2)
        self.assertEqual(first["citation_occurrence_count"], 2)
        self.assertEqual(arxiv[1]["corpus_versions"], [PAPER])
        self.assertTrue(arxiv[2]["legacy_id"])
        self.assertEqual(doi_only[0]["coobserved_arxiv_bases"], ["1406.1078"])
        self.assertEqual(doi_only[0]["verification_status"], "pending")

    def test_end_to_end_and_tamper(self) -> None:
        with TemporaryDirectory() as temp:
            root = Path(temp)
            cache = root / "cache"
            folder = cache / PAPER
            folder.mkdir(parents=True)
            source = folder / "source.bin"
            text = (
                b"\\cite{a,missing} and \\cite{a}\n"
                b"\\nocite{unused}\n"
                b"\\begin{thebibliography}{99}\n"
                b"\\bibitem{a} Work arXiv:1406.1078.\n"
                b"\\bibitem{unused} Work arXiv:1508.04025.\n"
                b"\\end{thebibliography}\n"
            )
            with tarfile.open(source, "w:gz") as archive:
                info = tarfile.TarInfo("main.tex")
                info.size = len(text)
                archive.addfile(info, io.BytesIO(text))
            save_inspection_report(PAPER, source)
            extracted = root / "extracted"
            extract_corpus(
                [Paper(PAPER, "main.tex", sha256_file(source))], cache, extracted
            )
            output = root / "frontier"
            result = build_frontier(extracted, output)
            self.assertEqual(result["observation_count"], 3)
            self.assertEqual(
                result["observation_kinds"],
                {"arxiv": 1, "missing_bibliography": 1, "not_cited": 1},
            )
            self.assertEqual(result["arxiv_candidate_bases"], 1)
            rows = [
                json.loads(line)
                for line in (output / "arxiv_frontier.jsonl").read_text().splitlines()
            ]
            self.assertEqual(rows[0]["citation_occurrence_count"], 2)
            for name, digest in result["file_sha256"].items():
                self.assertEqual(sha256_file(output / name), digest)
            with self.assertRaises(FileExistsError):
                build_frontier(extracted, output)
            path = extracted / PAPER / "identifiers.json"
            path.write_text("{}", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Report hash mismatch"):
                load_observations(extracted)

    def test_incomplete_manifest_rejected(self) -> None:
        with TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "manifest.json").write_text(
                json.dumps(
                    {
                        "method": "corpus-reference-extraction-v1",
                        "paper_count": 1,
                        "results": [{"arxiv_id": PAPER, "status": "failed"}],
                    }
                ),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "Incomplete extraction"):
                load_observations(root)
