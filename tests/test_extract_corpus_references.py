"""Offline orchestration tests using synthetic source archives."""

from __future__ import annotations

import io
import json
import tarfile
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from research.spikes.extract_corpus_references import (
    Paper,
    extract_corpus,
    load_papers,
)
from research.spikes.inspect_arxiv_source import save_inspection_report, sha256_file

PAPER_ID = "1706.03762v7"


def bibliography(keys: list[str]) -> str:
    return (
        "\\begin{thebibliography}{99}\n"
        + "".join(f"\\bibitem{{{key}}} Work arXiv:1406.1078.\n" for key in keys)
        + "\\end{thebibliography}\n"
    )


class TestExtractCorpusReferences(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.cache = self.root / "cache"
        self.folder = self.cache / PAPER_ID
        self.folder.mkdir(parents=True)
        self.output = self.root / "output"

    def source(self, files: dict[str, str]) -> Paper:
        source = self.folder / "source.bin"
        with tarfile.open(source, "w:gz") as archive:
            for name, text in files.items():
                data = text.encode("utf-8")
                info = tarfile.TarInfo(name)
                info.size = len(data)
                archive.addfile(info, io.BytesIO(data))
        save_inspection_report(PAPER_ID, source)
        return Paper(PAPER_ID, "main.tex", sha256_file(source))

    def test_root_bbl_and_unlinked_alternative(self) -> None:
        paper = self.source(
            {
                "main.tex": "\\cite{a,missing}\n\\bibliography{references}",
                "main.bbl": bibliography(["a", "unused"]),
                "other/main.bbl": bibliography(["a", "unused"]),
            }
        )
        old = self.folder / "bibliography.json"
        old.write_text("historical", encoding="utf-8")
        results = extract_corpus([paper], self.cache, self.output)
        row = results[0]
        self.assertEqual(row["status"], "passed")
        self.assertEqual(row["bibliography_file"], "main.bbl")
        self.assertEqual(row["missing_keys"], ["missing"])
        self.assertEqual(row["uncited_keys"], ["unused"])
        self.assertEqual(row["candidate_count"], 2)
        self.assertEqual(len(row["bibliography_candidates"]), 2)
        self.assertEqual(old.read_text(encoding="utf-8"), "historical")
        folder = self.output / PAPER_ID
        for name, digest in row["report_sha256"].items():
            self.assertEqual(sha256_file(folder / name), digest)
        self.assertTrue((self.output / "manifest.json").is_file())
        with self.assertRaises(FileExistsError):
            extract_corpus([paper], self.cache, self.output)

    def test_inline_bibliography(self) -> None:
        paper = self.source({"main.tex": "\\cite{a}\n" + bibliography(["a"])})
        row = extract_corpus([paper], self.cache, self.output)[0]
        self.assertEqual(row["status"], "passed")
        self.assertEqual(row["bibliography_file"], "main.tex")

    def test_unlinked_better_coverage_fails(self) -> None:
        paper = self.source(
            {
                "main.tex": "\\cite{a,b}",
                "main.bbl": bibliography(["a"]),
                "other.bbl": bibliography(["a", "b"]),
            }
        )
        row = extract_corpus([paper], self.cache, self.output)[0]
        self.assertEqual(row["status"], "failed")
        self.assertIn("greater cited-key coverage", row["error"])
        self.assertFalse((self.output / PAPER_ID).exists())

    def test_two_linked_bibliographies_fail(self) -> None:
        paper = self.source(
            {
                "main.tex": "\\cite{a}\n" + bibliography(["a"]),
                "main.bbl": bibliography(["a"]),
            }
        )
        row = extract_corpus([paper], self.cache, self.output)[0]
        self.assertEqual(row["status"], "failed")
        self.assertIn("found 2", row["error"])

    def test_single_unlinked_bibliography_fails(self) -> None:
        paper = self.source(
            {
                "main.tex": "\\cite{a}",
                "other.bbl": bibliography(["a"]),
            }
        )
        row = extract_corpus([paper], self.cache, self.output)[0]
        self.assertEqual(row["status"], "failed")
        self.assertIn("found 0", row["error"])

    def test_frozen_hash_mismatch(self) -> None:
        paper = self.source({"main.tex": "\\cite{a}\n" + bibliography(["a"])})
        wrong = Paper(paper.arxiv_id, paper.main_tex, "0" * 64)
        row = extract_corpus([wrong], self.cache, self.output)[0]
        self.assertEqual(row["status"], "failed")
        self.assertIn("Frozen source hash mismatch", row["error"])

    def test_conflicting_source_manifest(self) -> None:
        path = self.root / "sources.jsonl"
        row = {
            "paper_id": PAPER_ID,
            "source_id": "s1",
            "main_tex": "main.tex",
            "source_sha256": "0" * 64,
        }
        other = {**row, "source_id": "s2", "main_tex": "other.tex"}
        path.write_text(
            json.dumps(row) + "\n" + json.dumps(other) + "\n",
            encoding="utf-8",
        )
        with self.assertRaisesRegex(ValueError, "Conflicting paper provenance"):
            load_papers([path])
