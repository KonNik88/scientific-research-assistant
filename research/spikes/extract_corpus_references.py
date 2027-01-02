"""Extract versioned reference reports for a frozen corpus, without networking."""

from __future__ import annotations

import argparse
import json
import re
import tarfile
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from typing import Any

from research.spikes.extract_reference_identifiers import (
    build_identifier_report,
    load_object,
)
from research.spikes.extract_tex_bibliography import (
    BibItem,
    extract_bibliography,
    mask_tex_comments,
    read_tex_from_tar,
)
from research.spikes.inspect_arxiv_source import (
    PROJECT_ROOT,
    cached_source_is_valid,
    sha256_file,
    validate_arxiv_id,
)
from research.spikes.inspect_tex_citations import (
    build_citation_report,
    inspect_citations,
)

_BIB_START = re.compile(r"\\begin\s*\{thebibliography\}")
Record = dict[str, Any]


@dataclass(frozen=True)
class Paper:
    arxiv_id: str
    main_tex: str
    source_sha256: str


@dataclass(frozen=True)
class Bibliography:
    file: str
    encoding: str
    entries: list[BibItem]

    @property
    def keys(self) -> set[str]:
        return {entry.key for entry in self.entries}


def load_papers(paths: list[Path]) -> list[Paper]:
    """Read the existing paragraph manifests; reject conflicting provenance."""
    papers: dict[str, Paper] = {}
    sources: set[str] = set()
    for path in paths:
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line)
                paper = Paper(
                    validate_arxiv_id(row["paper_id"]),
                    row["main_tex"],
                    row["source_sha256"],
                )
                if (
                    not isinstance(paper.main_tex, str)
                    or not paper.main_tex.endswith(".tex")
                    or not isinstance(paper.source_sha256, str)
                    or not re.fullmatch("[0-9a-f]{64}", paper.source_sha256)
                ):
                    raise ValueError(f"Invalid paper provenance: {paper.arxiv_id}")
                sid = row["source_id"]
                if not isinstance(sid, str) or not sid or sid in sources:
                    raise ValueError(f"Invalid or duplicate source ID: {sid}")
                sources.add(sid)
                if papers.setdefault(paper.arxiv_id, paper) != paper:
                    raise ValueError(f"Conflicting paper provenance: {paper.arxiv_id}")
    if not papers:
        raise ValueError("No source papers")
    return sorted(papers.values(), key=lambda paper: paper.arxiv_id)


def select_bibliography(
    candidates: list[Bibliography],
    main_tex: str,
    scanned: list[str],
    cited: set[str],
) -> Bibliography:
    """Prefer document-linked bibliography, never pick by file count alone.

    A generated BBL is named for the main TeX job, not for the BibTeX database.
    A reachable inline bibliography is also structurally linked. Reject ties
    between linked files and any linked choice with worse cited-key coverage.
    Unlinked alternatives are kept for diagnostics, not silently selected.
    """
    expected_bbl = str(PurePosixPath(main_tex).with_suffix(".bbl"))
    linked = [
        candidate
        for candidate in candidates
        if candidate.file == expected_bbl or candidate.file in scanned
    ]
    if len(linked) != 1:
        raise ValueError(
            f"Expected one document-linked bibliography; found {len(linked)}"
        )
    selected = linked[0]
    if not selected.entries or not cited or not selected.keys & cited:
        raise ValueError("No usable cited-key overlap")
    if any(
        len(candidate.keys & cited) > len(selected.keys & cited)
        for candidate in candidates
    ):
        raise ValueError("Alternative bibliography has greater cited-key coverage")
    return selected


def write_json(path: Path, record: Record) -> None:
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(record, stream, indent=2, ensure_ascii=False)
        stream.write("\n")


def extract_paper(paper: Paper, cache: Path, output: Path) -> Record:
    """Write one complete set of reports, or leave no published paper directory."""
    folder = cache / paper.arxiv_id
    source = folder / "source.bin"
    inspection_path = folder / "inspection.json"
    if not cached_source_is_valid(source, inspection_path, paper.arxiv_id):
        raise ValueError("Invalid cached source")
    if sha256_file(source) != paper.source_sha256:
        raise ValueError("Frozen source hash mismatch")
    inspection = load_object(inspection_path)
    if inspection["archive_format"] != "tar":
        raise ValueError("Unsupported archive format")

    scanned, occurrences = inspect_citations(source, main_tex=paper.main_tex)
    cited = {
        key
        for occurrence in occurrences
        if occurrence.command != "nocite"
        for key in occurrence.keys
    }
    candidates: list[Bibliography] = []
    for field in ("tex_files", "bbl_files"):
        names = inspection[field]
        if not isinstance(names, list) or any(not isinstance(n, str) for n in names):
            raise ValueError(f"Invalid file listing: {field}")
        for name in sorted(set(names)):
            text, encoding = read_tex_from_tar(source, name)
            if not _BIB_START.search(mask_tex_comments(text)):
                continue
            candidates.append(
                Bibliography(
                    name, encoding, extract_bibliography(text, source_file=name)
                )
            )

    selected = select_bibliography(candidates, paper.main_tex, scanned, cited)
    bibliography: Record = {
        "arxiv_id": paper.arxiv_id,
        "source_sha256": paper.source_sha256,
        "source_file": selected.file,
        "encoding": selected.encoding,
        "extraction_method": "tex-thebibliography-v0.1",
        "entry_count": len(selected.entries),
        "entries": [asdict(entry) for entry in selected.entries],
    }
    alternatives = [
        {
            "file": candidate.file,
            "entry_count": len(candidate.entries),
            "matched_cited_keys": len(candidate.keys & cited),
        }
        for candidate in candidates
    ]
    destination = output / paper.arxiv_id
    if destination.exists():
        raise FileExistsError(destination)
    # Stage all three reports together. The reused builders require file inputs.
    with TemporaryDirectory(dir=output) as temp:
        staged = Path(temp) / "reports"
        staged.mkdir()
        bib_path = staged / "bibliography.json"
        cites_path = staged / "citations.json"
        write_json(bib_path, bibliography)
        citations = build_citation_report(
            paper.arxiv_id, source, bib_path, main_tex=paper.main_tex
        )
        write_json(cites_path, dict(citations))
        identifiers = build_identifier_report(bib_path, cites_path)
        write_json(staged / "identifiers.json", dict(identifiers))
        summary: Record = {
            **asdict(paper),
            "status": "passed",
            "bibliography_file": selected.file,
            "bibliography_candidates": alternatives,
            "reference_count": identifiers["reference_count"],
            "candidate_count": identifiers["candidate_count"],
            "ambiguous_count": identifiers["ambiguous_count"],
            "without_explicit_id_count": identifiers["without_explicit_id_count"],
            "citation_occurrence_count": citations["citation_occurrence_count"],
            "unique_cited_keys": len(citations["cited_keys"]),
            "missing_keys": citations["cited_keys_missing_from_bibliography"],
            "uncited_keys": citations["bibliography_keys_without_cite"],
            "report_sha256": {
                path.name: sha256_file(path) for path in sorted(staged.iterdir())
            },
        }
        write_json(staged / "extraction.json", summary)
        staged.rename(destination)
    return summary


def extract_corpus(
    papers: list[Paper],
    cache: Path,
    output: Path,
) -> list[Record]:
    """Run into a new output directory; preserve errors rather than dropping papers."""
    if not papers or len({paper.arxiv_id for paper in papers}) != len(papers):
        raise ValueError("Empty or duplicate paper batch")
    output.mkdir(parents=True, exist_ok=False)
    results: list[Record] = []
    for paper in papers:
        try:
            row = extract_paper(paper, cache, output)
        except (OSError, ValueError, tarfile.TarError) as exc:
            row = {**asdict(paper), "status": "failed", "error": str(exc)}
        results.append(row)
        detail = row.get("bibliography_file", row.get("error"))
        print(f"{paper.arxiv_id}: {row['status']} - {detail}")
    write_json(
        output / "manifest.json",
        {
            "method": "corpus-reference-extraction-v1",
            "paper_count": len(results),
            "status_counts": dict(Counter(row["status"] for row in results)),
            "results": results,
        },
    )
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, action="append", required=True)
    parser.add_argument(
        "--cache", type=Path, default=PROJECT_ROOT / "research/data/arxiv"
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    records = extract_corpus(load_papers(args.source), args.cache, args.output)
    counts = Counter(row["status"] for row in records)
    print(f"Status: {dict(counts)}")
    for key in (
        "reference_count",
        "candidate_count",
        "ambiguous_count",
        "without_explicit_id_count",
        "citation_occurrence_count",
    ):
        print(f"{key}: {sum(row.get(key, 0) for row in records)}")
    print(f"Manifest: {args.output / 'manifest.json'}")
    if counts["failed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
