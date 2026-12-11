from __future__ import annotations

import re
from dataclasses import dataclass
from operator import index as to_index
from typing import Any, Callable, Protocol


_LEXICAL_TOKEN_PATTERN = re.compile(r"\w+|[^\w\s]", re.UNICODE)
_HEADING_PATTERN = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
_LIST_PATTERN = re.compile(r"^\s*(?:[-+*]|\d+[.)])\s+")
_TABLE_PATTERN = re.compile(r"^\s*\|.*\|\s*$")
_TABLE_SEPARATOR_PATTERN = re.compile(r"^\s*\|?\s*:?-{3,}:?\s*(?:\|\s*:?-{3,}:?\s*)+\|?\s*$")
_FENCE_PATTERN = re.compile(r"^\s*(```+|~~~+)")


class OffsetTokenizer(Protocol):
    """Tokenizer interface that returns token offsets within the input string."""

    def token_spans(self, text: str) -> list[tuple[int, int]]:
        ...


@dataclass(frozen=True)
class _Block:
    text: str
    block_type: str
    heading_path: tuple[tuple[int, str], ...]
    page_number: int | None
    start_offset: int
    end_offset: int
    render_prefix: str = ""
    render_suffix: str = ""
    table_header: tuple[_Segment, ...] | None = None


@dataclass(frozen=True)
class _Segment:
    text: str
    block_type: str
    page_number: int | None
    start_offset: int
    end_offset: int
    render_prefix: str = ""
    render_suffix: str = ""


class _LexicalTokenizer:
    name = "lexical_estimate"

    @staticmethod
    def token_spans(text: str) -> list[tuple[int, int]]:
        return [(match.start(), match.end()) for match in _LEXICAL_TOKEN_PATTERN.finditer(text)]


class StructureChunker:
    """Split Markdown into structural chunks and retain source provenance.

    Token counts use the injected tokenizer when provided; otherwise a lexical
    estimate is used. Token offsets may overlap when multiple tokens map to the
    same source characters, as with byte-fallback tokenization.
    """

    def __init__(
        self,
        chunk_size_tokens: int = 384,
        chunk_overlap_tokens: int = 38,
        tokenizer: OffsetTokenizer | Any | None = None,
    ) -> None:
        if chunk_size_tokens < 1:
            raise ValueError("chunk_size_tokens must be greater than zero.")
        if chunk_overlap_tokens < 0:
            raise ValueError("chunk_overlap_tokens cannot be negative.")
        if chunk_overlap_tokens >= chunk_size_tokens:
            raise ValueError("chunk_overlap_tokens must be smaller than chunk_size_tokens.")

        self.chunk_size_tokens = chunk_size_tokens
        self.chunk_overlap_tokens = chunk_overlap_tokens
        self.tokenizer = tokenizer if tokenizer is not None else _LexicalTokenizer()
        self.tokenizer_name = getattr(
            self.tokenizer,
            "name_or_path",
            getattr(self.tokenizer, "name", self.tokenizer.__class__.__name__),
        )

    def chunk(
        self,
        text: str,
        metadata: dict[str, Any] | None = None,
        pages: list[dict[str, Any]] | None = None,
    ) -> list[dict[str, Any]]:
        source_pages = pages if pages is not None else [{"page_number": None, "text": text}]
        blocks = self._extract_blocks(source_pages)
        if not blocks:
            return []

        chunks: list[dict[str, Any]] = []
        current_heading: tuple[tuple[int, str], ...] | None = None
        current_segments: list[_Segment] = []
        current_is_overlap_only = False

        def body_text(segments: list[_Segment]) -> str:
            return "\n\n".join(
                f"{segment.render_prefix}{segment.text}{segment.render_suffix}"
                for segment in segments
            )

        def heading_prefix(heading_path: tuple[tuple[int, str], ...] | None) -> str:
            if not heading_path:
                return ""
            return "\n".join(f"{'#' * level} {heading}" for level, heading in heading_path)

        def rendered_text(
            segments: list[_Segment],
            heading_path: tuple[tuple[int, str], ...] | None,
        ) -> str:
            body = body_text(segments)
            prefix = heading_prefix(heading_path)
            return f"{prefix}\n\n{body}" if prefix and body else prefix or body

        def segment_for_block(block: _Block, text: str | None = None) -> _Segment:
            segment_text = block.text if text is None else text
            start_offset = block.start_offset
            if text is not None:
                start_offset += block.text.find(text)
            return _Segment(
                text=segment_text,
                block_type=block.block_type,
                page_number=block.page_number,
                start_offset=start_offset,
                end_offset=start_offset + len(segment_text),
                render_prefix=block.render_prefix,
                render_suffix=block.render_suffix,
            )

        def flush() -> None:
            nonlocal current_segments, current_is_overlap_only
            if not current_segments:
                return

            rendered = rendered_text(current_segments, current_heading).strip()
            token_count = self._count_tokens(rendered)
            if token_count > self.chunk_size_tokens:
                raise RuntimeError("Internal chunking error: emitted chunk exceeds configured token limit.")

            heading_path = [heading for _, heading in current_heading or ()]
            source_spans = [
                {
                    "page_number": segment.page_number,
                    "start_offset": segment.start_offset,
                    "end_offset": segment.end_offset,
                    "block_type": segment.block_type,
                }
                for segment in current_segments
            ]
            page_numbers = sorted(
                {span["page_number"] for span in source_spans if span["page_number"] is not None}
            )
            block_types = list(dict.fromkeys(segment.block_type for segment in current_segments))
            chunk_metadata = dict(metadata or {})
            chunk_metadata.update(
                {
                    "heading_path": heading_path,
                    "page_numbers": page_numbers,
                    "source_spans": source_spans,
                    "offset_unit": "unicode_codepoint",
                    "offset_scope": "page_markdown",
                    "block_types": block_types,
                    "tokenizer": str(self.tokenizer_name),
                }
            )
            chunks.append(
                {
                    "text": rendered,
                    "metadata": chunk_metadata,
                    "token_count": token_count,
                    "heading_path": heading_path,
                    "page_numbers": page_numbers,
                    "source_spans": source_spans,
                    "offset_unit": "unicode_codepoint",
                    "offset_scope": "page_markdown",
                    "block_types": block_types,
                    "tokenizer": str(self.tokenizer_name),
                }
            )
            current_segments = []
            current_is_overlap_only = False

        def add_overlap(previous_segments: list[_Segment]) -> None:
            nonlocal current_segments, current_is_overlap_only
            if not self.chunk_overlap_tokens or not previous_segments:
                return
            last_segment = previous_segments[-1]
            spans = self._token_spans(last_segment.text)
            if not spans:
                return
            overlap_start = spans[max(0, len(spans) - self.chunk_overlap_tokens)][0]
            overlap_text = last_segment.text[overlap_start:].strip()
            leading_trim = len(last_segment.text[overlap_start:]) - len(
                last_segment.text[overlap_start:].lstrip()
            )
            absolute_start = last_segment.start_offset + overlap_start + leading_trim
            if overlap_text:
                current_segments = [
                    _Segment(
                        text=overlap_text,
                        block_type=last_segment.block_type,
                        page_number=last_segment.page_number,
                        start_offset=absolute_start,
                        end_offset=last_segment.end_offset,
                        render_prefix=last_segment.render_prefix,
                        render_suffix=last_segment.render_suffix,
                    )
                ]
                current_is_overlap_only = True

        for block in blocks:
            if block.heading_path != current_heading:
                flush()
                current_heading = block.heading_path

            if block.table_header:
                row_segment = segment_for_block(block)
                has_header = all(
                    header_segment in current_segments
                    for header_segment in block.table_header
                )
                table_segments = (
                    current_segments
                    if has_header
                    else [*current_segments, *block.table_header]
                )
                candidate = rendered_text(
                    [*table_segments, row_segment],
                    current_heading,
                )
                if current_segments and self._count_tokens(candidate) > self.chunk_size_tokens:
                    flush()
                    current_segments = list(block.table_header)
                    current_is_overlap_only = False
                elif not has_header:
                    current_segments.extend(block.table_header)

                candidate = rendered_text([*current_segments, row_segment], current_heading)
                if self._count_tokens(candidate) > self.chunk_size_tokens:
                    raise ValueError(
                        "A Markdown table row is too large to fit with its repeated header "
                        "within chunk_size_tokens."
                    )
                current_segments.append(row_segment)
                current_is_overlap_only = False
                continue

            remaining_text = block.text
            remaining_start = block.start_offset

            while remaining_text:
                spans = self._token_spans(remaining_text)
                if not spans:
                    raise ValueError("The configured tokenizer returned no offsets for non-empty text.")

                candidate_segment = _Segment(
                    text=remaining_text,
                    block_type=block.block_type,
                    page_number=block.page_number,
                    start_offset=remaining_start,
                    end_offset=remaining_start + len(remaining_text),
                    render_prefix=block.render_prefix,
                    render_suffix=block.render_suffix,
                )
                candidate = rendered_text(
                    [*current_segments, candidate_segment],
                    current_heading,
                )
                if self._count_tokens(candidate) <= self.chunk_size_tokens:
                    current_segments.append(candidate_segment)
                    current_is_overlap_only = False
                    remaining_text = ""
                    continue

                overlap_segments: list[_Segment] = []
                if current_segments:
                    if current_is_overlap_only:
                        overlap_segments = current_segments.copy()
                    else:
                        previous_segments = current_segments.copy()
                        flush()
                        add_overlap(previous_segments)
                        continue

                if block.block_type == "table":
                    raise ValueError(
                        "A Markdown table row is too large to fit within chunk_size_tokens."
                    )

                split_position = self._largest_fitting_split(
                    remaining_text,
                    remaining_start,
                    block,
                    current_heading,
                    spans,
                    rendered_text,
                    prefix_segments=overlap_segments,
                )
                if split_position is None and overlap_segments:
                    overlap_segments = []
                    split_position = self._largest_fitting_split(
                        remaining_text,
                        remaining_start,
                        block,
                        current_heading,
                        spans,
                        rendered_text,
                    )
                if split_position is None:
                    raise ValueError(
                        "The Markdown heading or structural wrapper is too large "
                        "to fit within chunk_size_tokens."
                    )

                piece = remaining_text[:split_position].rstrip()
                consumed = len(remaining_text[:split_position])
                leading_trim = len(remaining_text[split_position:]) - len(
                    remaining_text[split_position:].lstrip()
                )
                remainder = remaining_text[split_position + leading_trim :]
                piece_end = remaining_start + len(piece)
                if not piece:
                    raise RuntimeError("Tokenizer returned offsets that cannot split the source text.")
                current_segments = overlap_segments.copy()
                current_segments.append(
                    _Segment(
                        text=piece,
                        block_type=block.block_type,
                        page_number=block.page_number,
                        start_offset=remaining_start,
                        end_offset=piece_end,
                        render_prefix=block.render_prefix,
                        render_suffix=block.render_suffix,
                    )
                )
                current_is_overlap_only = False
                remaining_start += consumed + leading_trim
                remaining_text = remainder
                previous_segments = current_segments.copy()
                flush()
                add_overlap(previous_segments)

        flush()
        return chunks

    def _extract_blocks(self, pages: list[dict[str, Any]]) -> list[_Block]:
        blocks: list[_Block] = []
        headings: list[tuple[int, str]] = []
        continued_table_header: tuple[_Segment, ...] | None = None

        for page in pages:
            page_text = str(page.get("text", ""))
            page_number = page.get("page_number")
            page_number = int(page_number) if page_number is not None else None
            lines = page_text.splitlines(keepends=True)
            paragraph: list[str] = []
            paragraph_start = 0
            paragraph_type = "paragraph"
            offset = 0
            page_table_header: tuple[_Segment, ...] | None = None
            page_ends_with_table = False

            def flush_paragraph() -> None:
                nonlocal paragraph_start
                if paragraph:
                    raw_text = "".join(paragraph)
                    block_text = raw_text.strip()
                    if block_text:
                        leading_trim = len(raw_text) - len(raw_text.lstrip())
                        trailing_trim = len(raw_text.rstrip())
                        blocks.append(
                            _Block(
                                text=block_text,
                                block_type=paragraph_type,
                                heading_path=tuple(headings),
                                page_number=page_number,
                                start_offset=paragraph_start + leading_trim,
                                end_offset=paragraph_start + trailing_trim,
                            )
                        )
                    paragraph.clear()
                    paragraph_start = 0

            index = 0
            while index < len(lines):
                line = lines[index]
                line_start = offset
                offset += len(line)
                raw_line = line.rstrip("\r\n")
                stripped = raw_line.strip()

                fence = _FENCE_PATTERN.match(stripped)
                if fence:
                    flush_paragraph()
                    page_ends_with_table = False
                    opening_marker = fence.group(1)
                    body_start = offset
                    body_end = len(page_text)
                    closing_fence = opening_marker
                    closing_index: int | None = None
                    for candidate_index in range(index + 1, len(lines)):
                        candidate_line = lines[candidate_index].rstrip("\r\n").strip()
                        candidate_fence = _FENCE_PATTERN.match(candidate_line)
                        if (
                            candidate_fence
                            and candidate_fence.group(1)[0] == opening_marker[0]
                            and len(candidate_fence.group(1)) >= len(opening_marker)
                            and not candidate_line[len(candidate_fence.group(1)) :].strip()
                        ):
                            closing_index = candidate_index
                            closing_fence = candidate_line
                            break
                    if closing_index is not None:
                        body_end = body_start + sum(
                            len(item) for item in lines[index + 1 : closing_index]
                        )
                    code_text = page_text[body_start:body_end].rstrip("\r\n")
                    if code_text:
                        blocks.append(
                            _Block(
                                text=code_text,
                                block_type="code",
                                heading_path=tuple(headings),
                                page_number=page_number,
                                start_offset=body_start,
                                end_offset=body_start + len(code_text),
                                render_prefix=f"{stripped}\n",
                                render_suffix=f"\n{closing_fence}",
                            )
                        )
                    consumed_lines = (
                        closing_index - index + 1
                        if closing_index is not None
                        else len(lines) - index
                    )
                    offset += sum(len(item) for item in lines[index + 1 : index + consumed_lines])
                    index += consumed_lines
                    continue

                heading = _HEADING_PATTERN.match(stripped)
                if heading:
                    flush_paragraph()
                    page_ends_with_table = False
                    level = len(heading.group(1))
                    headings[:] = [item for item in headings if item[0] < level]
                    headings.append((level, heading.group(2).strip()))
                    index += 1
                    continue

                if not stripped:
                    flush_paragraph()
                    index += 1
                    continue

                block_type = self._line_block_type(stripped)
                if block_type == "table":
                    flush_paragraph()
                    page_ends_with_table = True
                    table_at_page_start = not any(
                        item.strip() for item in lines[:index]
                    )
                    table_lines = [(line, line_start)]
                    while index + 1 < len(lines):
                        next_line = lines[index + 1]
                        next_start = offset
                        next_stripped = next_line.rstrip("\r\n").strip()
                        if self._line_block_type(next_stripped) != "table":
                            break
                        table_lines.append((next_line, next_start))
                        offset += len(next_line)
                        index += 1

                    header_lines: list[_Segment] = []
                    if (
                        len(table_lines) >= 2
                        and _TABLE_SEPARATOR_PATTERN.match(table_lines[1][0].strip())
                    ):
                        for header_line, header_start in table_lines[:2]:
                            header_text = header_line.strip()
                            leading_trim = len(header_line) - len(header_line.lstrip())
                            header_lines.append(
                                _Segment(
                                    text=header_text,
                                    block_type="table",
                                    page_number=page_number,
                                    start_offset=header_start + leading_trim,
                                    end_offset=header_start + leading_trim + len(header_text),
                                )
                            )
                        page_table_header = tuple(header_lines)
                    elif (
                        continued_table_header
                        and table_at_page_start
                    ):
                        page_table_header = continued_table_header
                    for row_index, (table_line, table_start) in enumerate(table_lines):
                        table_text = table_line.strip()
                        leading_trim = len(table_line) - len(table_line.lstrip())
                        is_continuation = (
                            page_table_header is continued_table_header
                            and page_table_header is not None
                            and not header_lines
                        )
                        blocks.append(
                            _Block(
                                text=table_text,
                                block_type="table",
                                heading_path=tuple(headings),
                                page_number=page_number,
                                start_offset=table_start + leading_trim,
                                end_offset=table_start + leading_trim + len(table_text),
                                table_header=(
                                    page_table_header
                                    if page_table_header
                                    and (is_continuation or row_index >= 2)
                                    else None
                                ),
                            )
                        )
                    index += 1
                    continue

                page_ends_with_table = False
                if paragraph and block_type != paragraph_type:
                    flush_paragraph()
                if not paragraph:
                    paragraph_start = line_start
                    paragraph_type = block_type
                paragraph.append(line)
                index += 1

            flush_paragraph()
            continued_table_header = (
                page_table_header if page_ends_with_table else None
            )

        return blocks

    def _largest_fitting_split(
        self,
        text: str,
        source_start: int,
        block: _Block,
        heading_path: tuple[tuple[int, str], ...] | None,
        spans: list[tuple[int, int]],
        render: Callable[
            [list[_Segment], tuple[tuple[int, str], ...] | None],
            str,
        ],
        prefix_segments: list[_Segment] | None = None,
    ) -> int | None:
        low = 1
        high = len(spans)
        best_position: int | None = None

        while low <= high:
            token_count = (low + high) // 2
            position = spans[token_count - 1][1]
            position = self._prefer_structural_boundary(
                text,
                position,
                block.block_type,
            )
            piece = text[:position].rstrip()
            segment = _Segment(
                text=piece,
                block_type=block.block_type,
                page_number=block.page_number,
                start_offset=source_start,
                end_offset=source_start + len(piece),
                render_prefix=block.render_prefix,
                render_suffix=block.render_suffix,
            )
            if piece and self._count_tokens(
                render([*(prefix_segments or []), segment], heading_path)
            ) <= self.chunk_size_tokens:
                best_position = position
                low = token_count + 1
            else:
                high = token_count - 1

        return best_position

    @staticmethod
    def _prefer_structural_boundary(text: str, position: int, block_type: str) -> int:
        if block_type not in {"list", "code"}:
            return position
        line_boundary = text.rfind("\n", 0, position)
        if line_boundary > position // 2:
            return line_boundary + 1
        return position

    @staticmethod
    def _line_block_type(line: str) -> str:
        if _TABLE_SEPARATOR_PATTERN.match(line) or _TABLE_PATTERN.match(line):
            return "table"
        if _LIST_PATTERN.match(line):
            return "list"
        return "paragraph"

    def _token_spans(self, text: str) -> list[tuple[int, int]]:
        if isinstance(self.tokenizer, _LexicalTokenizer):
            return self.tokenizer.token_spans(text)

        token_spans = getattr(self.tokenizer, "token_spans", None)
        if callable(token_spans):
            return self._validate_token_spans(token_spans(text), text)

        encode = getattr(self.tokenizer, "encode", None)
        if callable(encode):
            try:
                encoding = encode(text, add_special_tokens=False)
            except TypeError:
                encoding = encode(text)
            offsets = getattr(encoding, "offsets", None)
            if offsets is not None:
                return self._validate_token_spans(offsets, text)

        if callable(self.tokenizer):
            encoding = self.tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
            offsets = encoding.get("offset_mapping")
            if offsets and isinstance(offsets[0], list):
                offsets = offsets[0]
            if offsets is not None:
                return self._validate_token_spans(offsets, text)

        raise TypeError(
            "tokenizer must provide token_spans(text), encode(text) with offset mappings, "
            "or a Hugging Face callable tokenizer with return_offsets_mapping support."
        )

    @staticmethod
    def _validate_token_spans(
        spans: Any,
        text: str,
    ) -> list[tuple[int, int]]:
        validated: list[tuple[int, int]] = []
        previous_start = 0
        previous_end = 0
        try:
            for span in spans:
                if not isinstance(span, (tuple, list)) or len(span) != 2:
                    raise ValueError
                start = to_index(span[0])
                end = to_index(span[1])
                if start < 0 or end < start or end > len(text):
                    raise ValueError
                if start == end:
                    continue
                if start < previous_start or end < previous_end:
                    raise ValueError
                validated.append((start, end))
                previous_start = start
                previous_end = end
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(
                "The configured tokenizer returned malformed or non-monotonic offsets."
            ) from exc
        return validated

    def _count_tokens(self, text: str) -> int:
        return len(self._token_spans(text))

    def count_tokens(self, text: str) -> int:
        return self._count_tokens(text)


def chunk_text(
    text: str,
    chunk_size_tokens: int = 384,
    chunk_overlap_tokens: int = 38,
    metadata: dict[str, Any] | None = None,
    pages: list[dict[str, Any]] | None = None,
    tokenizer: OffsetTokenizer | Any | None = None,
) -> list[dict[str, Any]]:
    chunker = StructureChunker(
        chunk_size_tokens=chunk_size_tokens,
        chunk_overlap_tokens=chunk_overlap_tokens,
        tokenizer=tokenizer,
    )
    return chunker.chunk(text, metadata=metadata, pages=pages)
