import json
from pathlib import Path

import pytest

from sra.corpus import load_corpus


def make_record(source_id: str = "paper:paragraph:10-24") -> dict[str, object]:
    return {
        "source_id": source_id,
        "paper_id": "paper",
        "source_sha256": "a" * 64,
        "main_tex": "main.tex",
        "section_index": 0,
        "section_title_latex": "Introduction",
        "assembled_start": 10,
        "assembled_end": 24,
        "source_spans": [
            {
                "source_file": "main.tex",
                "start_offset": 100,
                "end_offset": 114,
            }
        ],
        "raw_latex": "Neural network",
    }


def write_jsonl(
    path: Path,
    records: list[dict[str, object]],
) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        for record in records:
            stream.write(json.dumps(record) + "\n")


def test_load_corpus_preserves_order(tmp_path: Path) -> None:
    first = tmp_path / "first.jsonl"
    second = tmp_path / "second.jsonl"

    write_jsonl(first, [make_record("source_b")])
    write_jsonl(second, [make_record("source_a")])

    corpus = load_corpus([first, second])

    assert len(corpus) == 2
    assert [paragraph.source_id for paragraph in corpus] == [
        "source_b",
        "source_a",
    ]
    assert corpus[0].raw_latex == "Neural network"
    assert corpus[0].source_spans[0].start_offset == 100


def test_duplicate_source_id_is_rejected(tmp_path: Path) -> None:
    first = tmp_path / "first.jsonl"
    second = tmp_path / "second.jsonl"

    write_jsonl(first, [make_record()])
    write_jsonl(second, [make_record()])

    with pytest.raises(ValueError, match="Duplicate source_id"):
        load_corpus([first, second])


def test_empty_corpus_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "empty.jsonl"
    path.write_text("", encoding="utf-8")

    with pytest.raises(ValueError, match="Empty corpus"):
        load_corpus([path])


def test_invalid_json_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "invalid.jsonl"
    path.write_text("invalid json\n", encoding="utf-8")

    with pytest.raises(ValueError, match="Invalid paragraph"):
        load_corpus([path])


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("assembled_end", 25),
        ("source_sha256", "invalid"),
        ("section_index", "0"),
    ],
)
def test_invalid_paragraph_is_rejected(
    tmp_path: Path,
    field: str,
    value: object,
) -> None:
    path = tmp_path / "invalid.jsonl"
    record = make_record()
    record[field] = value

    write_jsonl(path, [record])

    with pytest.raises(ValueError, match="Invalid paragraph"):
        load_corpus([path])


def test_multiple_source_spans(tmp_path: Path) -> None:
    path = tmp_path / "multispan.jsonl"
    record = make_record()

    record["source_spans"] = [
        {
            "source_file": "main.tex",
            "start_offset": 100,
            "end_offset": 107,
        },
        {
            "source_file": "section.tex",
            "start_offset": 20,
            "end_offset": 27,
        },
    ]

    write_jsonl(path, [record])

    corpus = load_corpus([path])

    assert len(corpus[0].source_spans) == 2
    assert corpus[0].source_spans[1].source_file == "section.tex"
