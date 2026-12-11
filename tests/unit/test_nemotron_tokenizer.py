from __future__ import annotations

from pathlib import Path

import pytest
from tokenizers import Tokenizer

from app.core.config import settings
from app.ingestion.chunking.parent_child import ParentChildBuilder
from app.ingestion.chunking.structure_chunker import OffsetTokenizer, StructureChunker
from app.ingestion.pipeline import IngestionPipeline


TOKENIZER_PATH = (
    Path(__file__).resolve().parents[2]
    / "data"
    / "tokenizers"
    / "nemotron-3.5-embed-1b"
    / "tokenizer.json"
)


def test_configured_production_tokenizer_is_nemotron_35() -> None:
    assert Path(settings.chunk_tokenizer).resolve() == TOKENIZER_PATH
    assert TOKENIZER_PATH.is_file()
    assert TOKENIZER_PATH.with_name("tokenizer_config.json").is_file()


@pytest.fixture(scope="module")
def bundled_tokenizers() -> tuple[OffsetTokenizer, Tokenizer]:
    configured_path = settings.chunk_tokenizer
    settings.chunk_tokenizer = str(TOKENIZER_PATH)
    try:
        offset_tokenizer = IngestionPipeline._load_chunk_tokenizer()
    finally:
        settings.chunk_tokenizer = configured_path
    assert offset_tokenizer is not None
    return offset_tokenizer, Tokenizer.from_file(str(TOKENIZER_PATH))


def test_bundled_nemotron_35_tokenizer_counts_and_unicode_offsets(
    bundled_tokenizers: tuple[OffsetTokenizer, Tokenizer],
) -> None:
    tokenizer, reference = bundled_tokenizers
    examples = [
        ("NVIDIA Nemotron 3.5 preserves exact character offsets.", 14),
        ("Résumé: naïve façade; Unicode 🙂 and Arabic مرحبا.", 14),
        ("## Security policy\n\nRotate credentials every 90 days.", 12),
    ]

    for text, expected_count in examples:
        spans = tokenizer.token_spans(text)
        reference_encoding = reference.encode(text, add_special_tokens=False)

        assert len(spans) == expected_count
        assert spans == reference_encoding.offsets
        assert len(spans) == len(reference_encoding.ids)
        assert all(0 <= start <= end <= len(text) for start, end in spans)
        assert all(text[start:end] for start, end in spans if start < end)

    unicode_spans = tokenizer.token_spans(examples[1][0])
    assert any(
        unicode_spans[index][0] < unicode_spans[index - 1][1]
        for index in range(1, len(unicode_spans))
    )


def test_nemotron_chunking_preserves_structure_offsets_and_parent_limit(
    bundled_tokenizers: tuple[OffsetTokenizer, Tokenizer],
) -> None:
    tokenizer, reference = bundled_tokenizers
    pages = [
        {
            "page_number": 1,
            "text": (
                "# Security handbook\n\n"
                + " ".join(
                    "Résumé guidance says credentials must be rotated regularly."
                    for _ in range(90)
                )
            ),
        },
        {
            "page_number": 2,
            "text": (
                "## Control matrix\n\n"
                "| Control | Owner | Evidence |\n"
                "| --- | --- | --- |\n"
                + "\n".join(
                    f"| Control {index} | Platform | Audit record {index} |"
                    for index in range(70)
                )
            ),
        },
        {
            "page_number": 3,
            "text": (
                "## Example\n\n```python\n"
                + "".join(
                    f"def verify_{index}(record):\n"
                    "    return record.get('status') == 'active'\n"
                    for index in range(50)
                )
                + "```\n"
            ),
        },
    ]
    source_by_page = {page["page_number"]: page["text"] for page in pages}
    chunker = StructureChunker(
        chunk_size_tokens=384,
        chunk_overlap_tokens=38,
        tokenizer=tokenizer,
    )
    chunks = chunker.chunk(
        "\n\n".join(page["text"] for page in pages),
        pages=pages,
    )
    assert chunks
    assert {block_type for chunk in chunks for block_type in chunk["block_types"]} >= {
        "paragraph",
        "table",
        "code",
    }
    assert all(
        chunk["token_count"]
        == len(reference.encode(chunk["text"], add_special_tokens=False).ids)
        <= 384
        for chunk in chunks
    )

    for chunk in chunks:
        assert chunk["source_spans"]
        for span in chunk["source_spans"]:
            page_text = source_by_page[span["page_number"]]
            start = span["start_offset"]
            end = span["end_offset"]
            source = page_text[start:end]
            assert 0 <= start < end <= len(page_text)
            assert source.strip()
            assert source in chunk["text"]

    parents, children = ParentChildBuilder(
        chunker,
        parent_chunk_size_tokens=1536,
    ).build(
        "representative-doc",
        [{**chunk, "chunk_index": index} for index, chunk in enumerate(chunks)],
    )
    assert children
    assert parents
    assert all(parent["token_count"] <= 1536 for parent in parents)


def test_nemotron_chunker_applies_38_token_source_overlap(
    bundled_tokenizers: tuple[OffsetTokenizer, Tokenizer],
) -> None:
    tokenizer, _ = bundled_tokenizers
    chunker = StructureChunker(384, 38, tokenizer)
    text = " ".join(
        "The retrieval system preserves document provenance and source offsets accurately."
        for _ in range(100)
    )

    chunks = chunker.chunk(text)

    assert len(chunks) > 2
    for previous, current in zip(chunks, chunks[1:]):
        previous_span = previous["source_spans"][-1]
        current_span = current["source_spans"][0]
        previous_text = text[previous_span["start_offset"] : previous_span["end_offset"]]
        previous_token_spans = tokenizer.token_spans(previous_text)
        overlap_index = max(0, len(previous_token_spans) - 38)
        expected_start = previous_span["start_offset"] + previous_token_spans[overlap_index][0]
        while text[expected_start].isspace():
            expected_start += 1

        assert previous["token_count"] <= 384
        assert current["source_spans"][0]["start_offset"] == expected_start


def _assert_nemotron_chunk_offsets(
    chunks: list[dict],
    pages: list[dict],
    reference: Tokenizer,
    max_tokens: int,
) -> None:
    source_by_page = {page["page_number"]: page["text"] for page in pages}
    assert chunks
    for chunk in chunks:
        assert chunk["token_count"] == len(
            reference.encode(chunk["text"], add_special_tokens=False).ids
        )
        assert chunk["token_count"] <= max_tokens
        assert chunk["source_spans"]
        for span in chunk["source_spans"]:
            source = source_by_page[span["page_number"]]
            start = span["start_offset"]
            end = span["end_offset"]
            assert 0 <= start < end <= len(source)
            assert source[start:end].strip()
            assert source[start:end] in chunk["text"]


def test_nemotron_tokenizer_preserves_header_and_offsets_for_cross_page_table(
    bundled_tokenizers: tuple[OffsetTokenizer, Tokenizer],
) -> None:
    tokenizer, reference = bundled_tokenizers
    header_lines = ("| Control | Owner | Evidence |", "| --- | --- | --- |")
    header = "\n".join(header_lines)
    pages = [
        {
            "page_number": 6,
            "text": header + "\n| Access | Security | Review 0 |\n| Backup | Platform | Review 1 |",
        },
        {
            "page_number": 7,
            "text": "\n".join(
                f"| Control {index} | Platform | Audit evidence {index} |"
                for index in range(2, 32)
            ),
        },
    ]
    max_tokens = 72
    chunks = StructureChunker(
        chunk_size_tokens=max_tokens,
        chunk_overlap_tokens=0,
        tokenizer=tokenizer,
    ).chunk("\n\n".join(page["text"] for page in pages), pages=pages)

    _assert_nemotron_chunk_offsets(chunks, pages, reference, max_tokens)
    page_seven_chunks = [chunk for chunk in chunks if 7 in chunk["page_numbers"]]
    assert page_seven_chunks
    assert all(
        all(header_line in chunk["text"] for header_line in header_lines)
        for chunk in page_seven_chunks
    )
    assert any(
        span["page_number"] == 6 and span["block_type"] == "table"
        for chunk in page_seven_chunks
        for span in chunk["source_spans"]
    )


def test_nemotron_tokenizer_preserves_nested_list_lines_and_offsets(
    bundled_tokenizers: tuple[OffsetTokenizer, Tokenizer],
) -> None:
    tokenizer, reference = bundled_tokenizers
    list_text = "\n".join(
        line
        for index in range(24)
        for line in (
            f"- Parent {index} describes the overall control.",
            f"  - Child {index} documents the implementation details.",
            f"    - Leaf {index} records the verification evidence.",
        )
    )
    pages = [{"page_number": 9, "text": list_text}]
    max_tokens = 64
    chunks = StructureChunker(
        chunk_size_tokens=max_tokens,
        chunk_overlap_tokens=0,
        tokenizer=tokenizer,
    ).chunk(list_text, pages=pages)

    _assert_nemotron_chunk_offsets(chunks, pages, reference, max_tokens)
    rendered = "\n".join(chunk["text"] for chunk in chunks)
    for index in range(24):
        assert f"- Parent {index} " in rendered
        assert f"  - Child {index} " in rendered
        assert f"    - Leaf {index} " in rendered
    assert all(
        span["block_type"] == "list"
        for chunk in chunks
        for span in chunk["source_spans"]
    )


def test_nemotron_tokenizer_splits_long_unbroken_unicode_with_exact_offsets(
    bundled_tokenizers: tuple[OffsetTokenizer, Tokenizer],
) -> None:
    tokenizer, reference = bundled_tokenizers
    text = "🧪" * 256
    pages = [{"page_number": 11, "text": text}]
    max_tokens = 64
    chunks = StructureChunker(
        chunk_size_tokens=max_tokens,
        chunk_overlap_tokens=0,
        tokenizer=tokenizer,
    ).chunk(text, pages=pages)

    _assert_nemotron_chunk_offsets(chunks, pages, reference, max_tokens)
    source_spans = [chunk["source_spans"][0] for chunk in chunks]
    assert len(source_spans) > 1
    assert source_spans[0]["start_offset"] == 0
    assert source_spans[-1]["end_offset"] == len(text)
    assert all(
        previous["end_offset"] == current["start_offset"]
        for previous, current in zip(source_spans, source_spans[1:])
    )
