from __future__ import annotations

import re
from typing import Any

import pytest

from app.ingestion.chunking.structure_chunker import StructureChunker


TOKEN_PATTERN = re.compile(r"\w+|[^\w\s]", re.UNICODE)


def token_count(text: str) -> int:
    return len(TOKEN_PATTERN.findall(text))


def test_empty_input_returns_no_chunks() -> None:
    class TokenizerMustNotRun:
        def token_spans(self, text: str) -> list[tuple[int, int]]:
            raise AssertionError("The tokenizer must not be called for empty documents.")

    chunker = StructureChunker(tokenizer=TokenizerMustNotRun())

    assert chunker.chunk("") == []
    assert chunker.chunk(" \n\n") == []


def test_chunks_preserve_heading_hierarchy_and_custom_metadata() -> None:
    chunker = StructureChunker(chunk_size_tokens=30, chunk_overlap_tokens=3)
    text = "# Handbook\n\n## Access\n\nUsers request access. Admins approve requests."

    chunks = chunker.chunk(text, metadata={"source_path": "handbook.pdf"})

    assert len(chunks) == 1
    assert chunks[0]["heading_path"] == ["Handbook", "Access"]
    assert chunks[0]["metadata"]["heading_path"] == ["Handbook", "Access"]
    assert chunks[0]["metadata"]["source_path"] == "handbook.pdf"
    assert "# Handbook\n## Access" in chunks[0]["text"]
    assert "Users request access." in chunks[0]["text"]


def test_oversized_paragraph_is_split_and_chunks_obey_limit() -> None:
    chunker = StructureChunker(chunk_size_tokens=12, chunk_overlap_tokens=2)
    words = [f"word{index}" for index in range(50)]
    text = " ".join(words)

    chunks = chunker.chunk(text)

    assert len(chunks) > 1
    assert all(chunk["token_count"] <= 12 for chunk in chunks)
    assert all(chunk["token_count"] == token_count(chunk["text"]) for chunk in chunks)
    reconstructed_tokens = TOKEN_PATTERN.findall(" ".join(chunk["text"] for chunk in chunks))
    assert all(word in reconstructed_tokens for word in words)


def test_configured_overlap_is_applied_between_chunks() -> None:
    chunker = StructureChunker(chunk_size_tokens=8, chunk_overlap_tokens=2)
    text = "one two three four five six seven eight nine ten eleven twelve"

    chunks = chunker.chunk(text)

    assert len(chunks) > 1
    previous_tokens = TOKEN_PATTERN.findall(chunks[0]["text"])
    next_tokens = TOKEN_PATTERN.findall(chunks[1]["text"])
    assert previous_tokens[-2:] == next_tokens[:2]


def test_overlap_spans_point_to_exact_source_even_before_a_short_segment() -> None:
    page_text = "one two three four five six seven eight\n\nend"
    pages = [{"page_number": 9, "text": page_text}]
    chunker = StructureChunker(chunk_size_tokens=8, chunk_overlap_tokens=3)

    chunks = chunker.chunk(page_text, pages=pages)

    assert len(chunks) == 2
    overlap_span = chunks[1]["source_spans"][0]
    assert page_text[overlap_span["start_offset"] : overlap_span["end_offset"]] == "six seven eight"
    assert "end" in chunks[1]["text"]
    for chunk in chunks:
        for span in chunk["source_spans"]:
            source = page_text[span["start_offset"] : span["end_offset"]]
            assert source in chunk["text"]


def test_page_boundaries_are_recorded_in_chunk_metadata() -> None:
    chunker = StructureChunker(chunk_size_tokens=40, chunk_overlap_tokens=4)
    pages: list[dict[str, Any]] = [
        {"page_number": 1, "text": "# Results\n\nFirst page finding."},
        {"page_number": 2, "text": "Second page finding."},
    ]

    chunks = chunker.chunk(
        "\n\n".join(page["text"] for page in pages),
        pages=pages,
    )

    assert len(chunks) == 1
    assert chunks[0]["page_numbers"] == [1, 2]
    assert chunks[0]["metadata"]["page_numbers"] == [1, 2]
    assert chunks[0]["heading_path"] == ["Results"]


def test_page_heading_context_continues_across_pages() -> None:
    chunker = StructureChunker(chunk_size_tokens=40, chunk_overlap_tokens=4)
    pages = [
        {"page_number": 1, "text": "## Security\n\nUse strong passwords."},
        {"page_number": 2, "text": "Rotate credentials regularly."},
    ]

    chunks = chunker.chunk(
        "\n\n".join(page["text"] for page in pages),
        pages=pages,
    )

    assert len(chunks) == 1
    assert chunks[0]["heading_path"] == ["Security"]
    assert chunks[0]["page_numbers"] == [1, 2]
    assert "Rotate credentials regularly." in chunks[0]["text"]


def test_structural_blocks_are_classified_and_source_offsets_are_precise() -> None:
    text = (
        "# Guide\n\n"
        "A paragraph with useful information.\n\n"
        "- First item\n"
        "- Second item\n\n"
        "| Name | Value |\n"
        "| --- | --- |\n"
        "| Region | West |\n\n"
        "```python\n"
        "answer = 42\n"
        "```\n"
    )
    chunker = StructureChunker(chunk_size_tokens=100, chunk_overlap_tokens=0)

    chunks = chunker.chunk(text, metadata={"document_id": "doc-123"})

    assert len(chunks) == 1
    chunk = chunks[0]
    assert chunk["block_types"] == ["paragraph", "list", "table", "code"]
    assert chunk["metadata"]["document_id"] == "doc-123"
    assert chunk["heading_path"] == ["Guide"]
    assert chunk["source_spans"]
    assert all(
        text[span["start_offset"] : span["end_offset"]].strip()
        for span in chunk["source_spans"]
    )
    assert all(span["page_number"] is None for span in chunk["source_spans"])
    assert all(span["start_offset"] < span["end_offset"] for span in chunk["source_spans"])


def test_hugging_face_style_tokenizer_controls_token_budget() -> None:
    class WhitespaceTokenizer:
        name_or_path = "test-whitespace-tokenizer"

        def __call__(
            self,
            text: str,
            *,
            add_special_tokens: bool,
            return_offsets_mapping: bool,
        ) -> dict[str, list[tuple[int, int]]]:
            assert add_special_tokens is False
            assert return_offsets_mapping is True
            offsets = [(match.start(), match.end()) for match in re.finditer(r"\S+", text)]
            return {"offset_mapping": offsets}

    chunker = StructureChunker(
        chunk_size_tokens=2,
        chunk_overlap_tokens=0,
        tokenizer=WhitespaceTokenizer(),
    )
    chunks = chunker.chunk("red/green blue yellow")

    assert [chunk["token_count"] for chunk in chunks] == [2, 1]
    assert all(chunk["tokenizer"] == "test-whitespace-tokenizer" for chunk in chunks)
    assert chunks[0]["text"] == "red/green blue"
    assert chunks[1]["text"] == "yellow"


def test_hugging_face_fast_tokenizer_offsets_and_token_budget() -> None:
    tokenizers = pytest.importorskip("tokenizers")
    tokenizer = tokenizers.Tokenizer(
        tokenizers.models.WordLevel(
            {
                "[UNK]": 0,
                "Résumé": 1,
                "Café": 2,
                "🙂": 3,
                "naïve": 4,
                "text": 5,
                "continues": 6,
                ".": 7,
                "#": 8,
            },
            unk_token="[UNK]",
        )
    )
    tokenizer.pre_tokenizer = tokenizers.pre_tokenizers.Whitespace()
    source = "Résumé Café 🙂 naïve text continues."
    encoded = tokenizer.encode(source, add_special_tokens=False)

    assert source[encoded.offsets[0][0] : encoded.offsets[0][1]] == "Résumé"
    assert source[encoded.offsets[2][0] : encoded.offsets[2][1]] == "🙂"

    chunks = StructureChunker(
        chunk_size_tokens=4,
        chunk_overlap_tokens=0,
        tokenizer=tokenizer,
    ).chunk("# Résumé\n\nCafé 🙂 naïve text continues.")

    assert chunks
    assert all(
        chunk["token_count"]
        == len(tokenizer.encode(chunk["text"], add_special_tokens=False).ids)
        <= 4
        for chunk in chunks
    )


@pytest.mark.parametrize(
    "offsets",
    [
        [(-1, 1)],
        [(0, 6)],
        [(2, 1)],
        [(1, 3), (0, 4)],
        [(0, 1.5)],
        [(0,)],
    ],
)
def test_malformed_tokenizer_offsets_raise_clear_error(offsets: list[Any]) -> None:
    class MalformedTokenizer:
        name = "malformed-offsets"

        def token_spans(self, text: str) -> list[Any]:
            return offsets

    with pytest.raises(ValueError, match="malformed or non-monotonic offsets"):
        StructureChunker(
            chunk_size_tokens=10,
            chunk_overlap_tokens=0,
            tokenizer=MalformedTokenizer(),
        ).chunk("hello")


def test_zero_length_special_token_offsets_are_ignored() -> None:
    class SpecialTokenTokenizer:
        def token_spans(self, text: str) -> list[tuple[int, int]]:
            return [(0, 0), (0, len(text)), (len(text), len(text))]

    chunks = StructureChunker(
        chunk_size_tokens=1,
        chunk_overlap_tokens=0,
        tokenizer=SpecialTokenTokenizer(),
    ).chunk("word")

    assert len(chunks) == 1
    assert chunks[0]["token_count"] == 1


def test_source_offsets_and_page_numbers_follow_split_segments() -> None:
    page_text = "Paragraph one contains a handful of words for splitting."
    pages = [{"page_number": 7, "text": page_text}]
    chunker = StructureChunker(chunk_size_tokens=5, chunk_overlap_tokens=0)

    chunks = chunker.chunk(page_text, pages=pages, metadata={"document_id": "doc-7"})

    assert len(chunks) > 1
    for chunk in chunks:
        assert chunk["page_numbers"] == [7]
        assert chunk["metadata"]["document_id"] == "doc-7"
        for span in chunk["source_spans"]:
            assert span["page_number"] == 7
            assert 0 <= span["start_offset"] < span["end_offset"] <= len(page_text)
            assert page_text[span["start_offset"] : span["end_offset"]].strip()


def test_unicode_tokenizer_offsets_and_rendered_heading_budget() -> None:
    class UnicodeOffsetTokenizer:
        name_or_path = "unicode-offset-test"

        def __call__(
            self,
            text: str,
            *,
            add_special_tokens: bool,
            return_offsets_mapping: bool,
        ) -> dict[str, list[tuple[int, int]]]:
            assert add_special_tokens is False
            assert return_offsets_mapping is True
            offsets = [(0, 0)]
            offsets.extend((match.start(), match.end()) for match in TOKEN_PATTERN.finditer(text))
            return {"offset_mapping": offsets}

    tokenizer = UnicodeOffsetTokenizer()
    chunker = StructureChunker(
        chunk_size_tokens=5,
        chunk_overlap_tokens=0,
        tokenizer=tokenizer,
    )
    page_text = "# Résumé\n\nCafé 🙂 — naïve text continues."

    chunks = chunker.chunk(page_text)

    assert len(chunks) > 1
    for chunk in chunks:
        offsets = tokenizer(chunk["text"], add_special_tokens=False, return_offsets_mapping=True)[
            "offset_mapping"
        ]
        assert chunk["token_count"] == sum(end > start for start, end in offsets)
        assert chunk["token_count"] <= 5
        assert all(
            chunk["text"][start:end]
            for start, end in offsets
            if end > start
        )
    assert "Résumé" in chunks[0]["text"]
    assert any("Café" in chunk["text"] for chunk in chunks)


def test_source_spans_remain_page_local_when_content_crosses_pages() -> None:
    pages = [
        {"page_number": 2, "text": "Shared heading context\n\nFirst-page text."},
        {"page_number": 3, "text": "Second-page text with café."},
    ]
    chunker = StructureChunker(chunk_size_tokens=30, chunk_overlap_tokens=0)

    chunks = chunker.chunk(
        "\n\n".join(page["text"] for page in pages),
        pages=pages,
    )

    assert len(chunks) == 1
    spans = chunks[0]["source_spans"]
    assert {span["page_number"] for span in spans} == {2, 3}
    for span in spans:
        page = next(page for page in pages if page["page_number"] == span["page_number"])
        source_text = page["text"][span["start_offset"] : span["end_offset"]]
        assert source_text.strip()
        assert source_text in chunks[0]["text"]


def test_table_continuation_across_pages_keeps_header_and_original_provenance() -> None:
    pages = [
        {
            "page_number": 4,
            "text": "| Name | Region |\n| --- | --- |\n| Alpha | North |",
        },
        {
            "page_number": 5,
            "text": "| Bravo | South |\n| Charlie | East |\n| Delta | West |",
        },
    ]
    chunker = StructureChunker(chunk_size_tokens=24, chunk_overlap_tokens=0)

    chunks = chunker.chunk(
        "\n\n".join(page["text"] for page in pages),
        pages=pages,
    )

    assert len(chunks) > 1
    for chunk in chunks:
        assert "| Name | Region |" in chunk["text"]
        assert "| --- | --- |" in chunk["text"]
        assert chunk["token_count"] <= 24
        for span in chunk["source_spans"]:
            source_page = next(
                page for page in pages if page["page_number"] == span["page_number"]
            )
            source_text = source_page["text"][span["start_offset"] : span["end_offset"]]
            assert source_text.strip()
            assert source_text in chunk["text"]
    assert any(
        span["page_number"] == 4 and span["block_type"] == "table"
        for chunk in chunks[1:]
        for span in chunk["source_spans"]
    )
    assert any(5 in chunk["page_numbers"] for chunk in chunks)


def test_oversized_table_splits_between_rows_and_repeats_header() -> None:
    text = (
        "| Name | Region |\n"
        "| --- | --- |\n"
        "| Alpha | North |\n"
        "| Bravo | South |\n"
        "| Charlie | East |\n"
        "| Delta | West |\n"
    )
    chunker = StructureChunker(chunk_size_tokens=24, chunk_overlap_tokens=0)

    chunks = chunker.chunk(text)

    assert len(chunks) > 1
    for chunk in chunks:
        assert chunk["token_count"] <= 24
        assert "| Name | Region |" in chunk["text"]
        assert "| --- | --- |" in chunk["text"]
        assert all(
            text[span["start_offset"] : span["end_offset"]].strip()
            for span in chunk["source_spans"]
        )
    assert all(
        row in " ".join(chunk["text"] for chunk in chunks)
        for row in ("| Alpha | North |", "| Bravo | South |", "| Charlie | East |", "| Delta | West |")
    )


def test_table_row_that_cannot_fit_with_header_is_rejected() -> None:
    text = "| Name | Value |\n| --- | --- |\n| " + ("oversized " * 20) + "|\n"
    chunker = StructureChunker(chunk_size_tokens=12, chunk_overlap_tokens=0)

    with pytest.raises(ValueError, match="table row is too large"):
        chunker.chunk(text)


def test_nested_list_items_remain_together_when_they_fit() -> None:
    text = "- Parent\n  - Child\n    - Grandchild\n- Sibling"
    chunker = StructureChunker(chunk_size_tokens=20, chunk_overlap_tokens=0)

    chunks = chunker.chunk(text)

    assert len(chunks) == 1
    assert chunks[0]["block_types"] == ["list"]
    assert chunks[0]["text"].index("- Parent") < chunks[0]["text"].index("- Child")
    assert chunks[0]["text"].index("- Child") < chunks[0]["text"].index("- Grandchild")
    assert "- Sibling" in chunks[0]["text"]


def test_long_fenced_code_chunks_keep_valid_fences_and_source_spans() -> None:
    text = "```python\n" + "".join(f"value_{index} = {index}\n" for index in range(20)) + "```\n"
    chunker = StructureChunker(chunk_size_tokens=15, chunk_overlap_tokens=2)

    chunks = chunker.chunk(text)

    assert len(chunks) > 1
    assert all(chunk["token_count"] <= 15 for chunk in chunks)
    assert all(chunk["text"].startswith("```python\n") for chunk in chunks)
    assert all(chunk["text"].rstrip().endswith("```") for chunk in chunks)
    for chunk in chunks:
        for span in chunk["source_spans"]:
            assert span["block_type"] == "code"
            source = text[span["start_offset"] : span["end_offset"]]
            assert source.strip()
            assert source in chunk["text"]


def test_production_chunker_requires_explicit_tokenizer(monkeypatch: pytest.MonkeyPatch) -> None:
    from app.core.config import settings
    from app.ingestion.pipeline import IngestionPipeline

    monkeypatch.setattr(settings, "chunk_tokenizer", None)

    with pytest.raises(RuntimeError, match="local tokenizer.json path"):
        IngestionPipeline()


def test_production_chunker_allows_explicit_lexical_estimation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.core.config import settings
    from app.ingestion.pipeline import IngestionPipeline

    monkeypatch.setattr(settings, "chunk_tokenizer", "lexical_estimate")

    pipeline = IngestionPipeline()

    assert pipeline.chunker.tokenizer_name == "lexical_estimate"


def test_production_chunker_does_not_resolve_hugging_face_ids(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.core.config import settings
    from app.ingestion.pipeline import IngestionPipeline

    monkeypatch.setattr(settings, "chunk_tokenizer", "nvidia/Nemotron-3-Embed-1B-BF16")

    with pytest.raises(RuntimeError, match="Local CHUNK_TOKENIZER file"):
        IngestionPipeline()


def test_production_chunker_loads_local_tokenizer(monkeypatch: pytest.MonkeyPatch, tmp_path: Any) -> None:
    from tokenizers import Tokenizer, models

    from app.core.config import settings
    from app.ingestion.pipeline import IngestionPipeline

    tokenizer = Tokenizer(models.WordLevel({"[UNK]": 0, "word": 1}, unk_token="[UNK]"))
    tokenizer_path = tmp_path / "tokenizer.json"
    tokenizer.save(str(tokenizer_path))
    monkeypatch.setattr(settings, "chunk_tokenizer", str(tokenizer_path))

    pipeline = IngestionPipeline()

    assert pipeline.chunker.tokenizer is not None
    assert pipeline.chunker.tokenizer_name == tokenizer_path.parent.name
    assert pipeline.chunker.tokenizer.token_spans("word") == [(0, 4)]
    assert pipeline.embedder is not None
    assert pipeline.graph_extractor is not None


@pytest.mark.parametrize(
    ("chunk_size", "overlap"),
    [(0, 0), (10, -1), (10, 10)],
)
def test_invalid_chunk_configuration_is_rejected(chunk_size: int, overlap: int) -> None:
    with pytest.raises(ValueError):
        StructureChunker(chunk_size_tokens=chunk_size, chunk_overlap_tokens=overlap)