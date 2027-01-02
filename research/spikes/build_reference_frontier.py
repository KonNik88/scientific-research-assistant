"""Build a deduplicated, unverified reference frontier from corpus reports."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from research.spikes.extract_corpus_references import write_json
from research.spikes.extract_reference_identifiers import (
    build_identifier_report,
    load_object,
    require_keys,
    require_str,
)
from research.spikes.inspect_arxiv_source import sha256_file, validate_arxiv_id
from research.spikes.reference_identifiers import arxiv_base_id

Record = dict[str, Any]


def observation_kind(record: Record) -> str:
    """Only actually cited, unambiguous identifiers enter the frontier."""
    if record["status"] == "missing_bibliography":
        return "missing_bibliography"
    if not record["cited"]:
        return "not_cited"
    if record["status"] == "ambiguous":
        return "ambiguous"
    if record["status"] == "no_explicit_id":
        return "no_explicit_id"
    if record["status"] != "candidate":
        raise ValueError("Unknown identifier status")
    if record["arxiv_base_ids"]:
        return "arxiv"
    if record["dois"]:
        return "doi_only"
    raise ValueError("Candidate without an identifier")


def load_observations(input_dir: Path) -> tuple[set[str], list[Record]]:
    """Verify input report hashes and retain all bibliography/citation observations."""
    manifest = load_object(input_dir / "manifest.json")
    if manifest.get("method") != "corpus-reference-extraction-v1":
        raise ValueError("Unexpected extraction manifest")
    results = manifest.get("results")
    if (
        not isinstance(results, list)
        or not results
        or manifest.get("paper_count") != len(results)
    ):
        raise ValueError("Invalid manifest results")
    papers: set[str] = set()
    observations: list[Record] = []
    for result in results:
        if not isinstance(result, dict) or result.get("status") != "passed":
            raise ValueError("Incomplete extraction; resolve failed papers first")
        paper = validate_arxiv_id(require_str(result, "arxiv_id"))
        if paper in papers:
            raise ValueError(f"Duplicate paper: {paper}")
        papers.add(paper)
        source_hash = require_str(result, "source_sha256")
        folder = input_dir / paper
        hashes = result.get("report_sha256")
        if not isinstance(hashes, dict):
            raise ValueError(f"Missing report hashes: {paper}")
        for name in ("bibliography.json", "citations.json", "identifiers.json"):
            if sha256_file(folder / name) != hashes.get(name):
                raise ValueError(f"Report hash mismatch: {paper}/{name}")
        bib = load_object(folder / "bibliography.json")
        cites = load_object(folder / "citations.json")
        ids = load_object(folder / "identifiers.json")
        for report in (bib, cites, ids):
            if (
                report.get("arxiv_id") != paper
                or report.get("source_sha256") != source_hash
            ):
                raise ValueError(f"Report provenance mismatch: {paper}")
        if (
            build_identifier_report(
                folder / "bibliography.json", folder / "citations.json"
            )
            != ids
        ):
            raise ValueError(f"Identifier report mismatch: {paper}")

        entries = bib["entries"]
        identifier_rows = ids["records"]
        occurrences = cites["occurrences"]
        if not isinstance(entries, list) or not isinstance(identifier_rows, list):
            raise ValueError(f"Invalid bibliography or identifiers: {paper}")
        if not isinstance(occurrences, list):
            raise ValueError(f"Invalid citations: {paper}")
        refs = {entry["key"]: entry for entry in entries}
        by_key: dict[str, list[Record]] = defaultdict(list)
        for occurrence in occurrences:
            if occurrence["command"] == "nocite":
                continue
            for occurrence_key in dict.fromkeys(occurrence["keys"]):
                if not isinstance(occurrence_key, str):
                    raise ValueError(f"Invalid citation key: {paper}")
                by_key[occurrence_key].append(
                    {
                        "source_file": occurrence["source_file"],
                        "line": occurrence["line"],
                        "command": occurrence["command"],
                    }
                )
        if set(by_key) != require_keys(cites, "cited_keys"):
            raise ValueError(f"Cited-key mismatch: {paper}")
        if len(refs) != result["reference_count"] or len(refs) != len(identifier_rows):
            raise ValueError(f"Reference count mismatch: {paper}")

        for identifier in identifier_rows:
            key = require_str(identifier, "key")
            if identifier["cited"] != (key in by_key):
                raise ValueError(f"Cited status mismatch: {paper}/{key}")
            row = {
                **identifier,
                "observation_id": f"{paper}:{key}",
                "citing_arxiv_id": paper,
                "citing_source_sha256": source_hash,
                "raw_tex": refs[key]["raw_tex"],
                "citation_occurrences": by_key.get(key, []),
            }
            row["frontier_kind"] = observation_kind(row)
            observations.append(row)
        missing = set(by_key) - refs.keys()
        if missing != require_keys(cites, "cited_keys_missing_from_bibliography"):
            raise ValueError(f"Missing bibliography key mismatch: {paper}")
        for key in sorted(missing):
            observations.append(
                {
                    "observation_id": f"{paper}:{key}",
                    "citing_arxiv_id": paper,
                    "citing_source_sha256": source_hash,
                    "key": key,
                    "cited": True,
                    "status": "missing_bibliography",
                    "frontier_kind": "missing_bibliography",
                    "raw_tex": None,
                    "arxiv_ids": [],
                    "arxiv_base_ids": [],
                    "dois": [],
                    "citation_occurrences": by_key[key],
                }
            )
    observations.sort(key=lambda row: row["observation_id"])
    if len({row["observation_id"] for row in observations}) != len(observations):
        raise ValueError("Duplicate observation ID")
    return papers, observations


def group_frontier(
    papers: set[str], observations: list[Record]
) -> tuple[list[Record], list[Record]]:
    """Group by exact normalized IDs, never infer DOI/arXiv equivalence."""
    known: dict[str, list[str]] = defaultdict(list)
    arxiv_groups: dict[str, list[Record]] = defaultdict(list)
    doi_groups: dict[str, list[Record]] = defaultdict(list)
    doi_arxiv: dict[str, set[str]] = defaultdict(set)
    for paper in sorted(papers):
        known[arxiv_base_id(paper)].append(paper)
    for row in observations:
        kind = observation_kind(row)
        if kind == "arxiv":
            (base,) = row["arxiv_base_ids"]
            arxiv_groups[base].append(row)
            for doi in row["dois"]:
                doi_arxiv[doi].add(base)
        elif kind == "doi_only":
            (doi,) = row["dois"]
            doi_groups[doi].append(row)

    def evidence(group: list[Record]) -> Record:
        return {
            "observation_ids": sorted(row["observation_id"] for row in group),
            "citing_arxiv_ids": sorted({row["citing_arxiv_id"] for row in group}),
            "observation_count": len(group),
            "citation_occurrence_count": sum(
                len(row["citation_occurrences"]) for row in group
            ),
            "verification_status": "pending",
        }

    arxiv: list[Record] = []
    for base, group in sorted(arxiv_groups.items()):
        requested = sorted({value for row in group for value in row["arxiv_ids"]})
        pinned = [value for value in requested if value != base]
        arxiv.append(
            {
                "arxiv_base_id": base,
                "observed_arxiv_ids": requested,
                "observed_dois": sorted({doi for row in group for doi in row["dois"]}),
                "corpus_versions": known.get(base, []),
                "multiple_explicit_versions": len(pinned) > 1,
                "legacy_id": "/" in base,
                **evidence(group),
            }
        )
    doi_only: list[Record] = [
        {
            "doi": doi,
            "coobserved_arxiv_bases": sorted(doi_arxiv.get(doi, set())),
            **evidence(group),
        }
        for doi, group in sorted(doi_groups.items())
    ]
    return arxiv, doi_only


def write_jsonl(path: Path, rows: list[Record]) -> None:
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def build_frontier(input_dir: Path, output: Path) -> Record:
    papers, observations = load_observations(input_dir)
    arxiv, doi = group_frontier(papers, observations)
    output.mkdir(parents=True, exist_ok=False)
    files = {
        "observations.jsonl": observations,
        "arxiv_frontier.jsonl": arxiv,
        "doi_only_frontier.jsonl": doi,
    }
    for name, rows in files.items():
        write_jsonl(output / name, rows)
    summary = {
        "method": "reference-frontier-v1",
        "input_manifest_sha256": sha256_file(input_dir / "manifest.json"),
        "corpus_papers": len(papers),
        "observation_count": len(observations),
        "observation_kinds": dict(
            sorted(Counter(row["frontier_kind"] for row in observations).items())
        ),
        "arxiv_candidate_bases": len(arxiv),
        "arxiv_bases_in_corpus": sum(bool(row["corpus_versions"]) for row in arxiv),
        "arxiv_bases_outside_corpus": sum(not row["corpus_versions"] for row in arxiv),
        "arxiv_bases_with_multiple_explicit_versions": sum(
            row["multiple_explicit_versions"] for row in arxiv
        ),
        "legacy_arxiv_bases": sum(row["legacy_id"] for row in arxiv),
        "doi_only_candidates": len(doi),
        "doi_only_coobserved_with_arxiv": sum(
            bool(row["coobserved_arxiv_bases"]) for row in doi
        ),
        "file_sha256": {name: sha256_file(output / name) for name in files},
    }
    write_json(output / "manifest.json", summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    summary = build_frontier(args.input, args.output)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"Manifest: {args.output / 'manifest.json'}")


if __name__ == "__main__":
    main()
