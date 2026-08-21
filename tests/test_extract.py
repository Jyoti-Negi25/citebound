from __future__ import annotations

import io
from itertools import pairwise

import pytest

from citebound.errors import ExtractionFailed, UnsupportedMediaType
from citebound.extract import extract, find_extractor, supported_suffixes
from citebound.extract.docx import DocxExtractor, _heading_level
from citebound.extract.html import HtmlExtractor
from citebound.extract.pdf import PdfExtractor
from citebound.extract.plaintext import MarkdownExtractor, PlainTextExtractor, decode

MARKDOWN = b"""---
title: Ops Runbook
owner: platform
---

# Ops Runbook

Intro paragraph.

## Deploys

### Rollback

Run the rollback script.

```bash
./deploy.sh --rollback \\
  --to previous
```

Underlined heading
------------------

Content under the underlined heading.
"""


class TestDispatch:
    @pytest.mark.parametrize(
        ("filename", "content_type", "expected"),
        [
            ("a.md", "text/markdown", MarkdownExtractor),
            ("a.txt", "text/plain", PlainTextExtractor),
            ("a.html", "text/html", HtmlExtractor),
            ("a.pdf", "application/pdf", PdfExtractor),
            ("a.docx", "", DocxExtractor),
        ],
    )
    def test_by_suffix_and_type(self, filename, content_type, expected):
        assert isinstance(find_extractor(content_type, filename), expected)

    def test_suffix_wins_over_a_vague_content_type(self):
        assert isinstance(find_extractor("application/octet-stream", "x.md"), MarkdownExtractor)

    def test_suffix_wins_over_a_less_specific_content_type(self):
        """A .md sent as text/plain must not lose its heading structure."""
        assert isinstance(find_extractor("text/plain", "notes.md"), MarkdownExtractor)

    def test_unknown_text_type_falls_back_to_plain(self):
        assert isinstance(find_extractor("text/csv", "data.csv"), PlainTextExtractor)

    def test_unknown_binary_is_rejected_with_the_supported_list(self):
        with pytest.raises(UnsupportedMediaType) as excinfo:
            find_extractor("image/png", "photo.png")
        assert ".md" in excinfo.value.detail["supported_suffixes"]

    def test_supported_suffixes_are_sorted_and_unique(self):
        suffixes = supported_suffixes()
        assert suffixes == sorted(set(suffixes))


class TestMarkdown:
    @pytest.fixture
    def result(self):
        return extract(MARKDOWN, filename="runbook.md")

    def test_front_matter_becomes_metadata_and_leaves_the_body(self, result):
        assert result.metadata["owner"] == "platform"
        assert "owner: platform" not in result.text

    def test_h1_becomes_the_title(self, result):
        assert result.title == "Ops Runbook"

    def test_heading_hierarchy_is_recorded(self, result):
        rollback = next(b for b in result.blocks if "rollback script" in b.text)
        assert rollback.heading_path == ("Ops Runbook", "Deploys", "Rollback")

    def test_code_fence_is_one_block_with_its_whitespace_intact(self, result):
        fence = next(b for b in result.blocks if "deploy.sh" in b.text)
        assert fence.text.count("\n") >= 2
        assert "  --to previous" in fence.text

    def test_underlined_heading_is_recognised(self, result):
        content = next(b for b in result.blocks if "under the underlined" in b.text)
        assert content.heading_path[-1] == "Underlined heading"

    def test_the_underline_itself_is_not_content(self, result):
        assert not any(set(b.text.strip()) == {"-"} for b in result.blocks)

    def test_a_dash_run_under_a_list_item_is_a_rule_not_a_heading(self):
        result = extract(b"- an item\n---\n\ntext\n", filename="x.md")
        assert all("an item" not in "".join(b.heading_path) for b in result.blocks)

    def test_unterminated_fence_keeps_its_content(self):
        result = extract(b"# T\n\n```\nnever closed\n", filename="x.md")
        assert any("never closed" in b.text for b in result.blocks)

    def test_empty_document_is_rejected(self):
        with pytest.raises(ExtractionFailed, match="no readable text"):
            extract(b"   \n\n  \n", filename="empty.md")


class TestOffsets:
    """Every block must be findable in the reconstructed text at its offsets."""

    @pytest.mark.parametrize("payload", [MARKDOWN, b"one\n\ntwo\n\nthree"])
    def test_placed_spans_are_exact(self, payload):
        result = extract(payload, filename="x.md")
        text = result.text
        for placed in result.placed():
            assert text[placed.start : placed.end] == placed.block.text

    def test_spans_do_not_overlap_and_advance(self):
        result = extract(MARKDOWN, filename="x.md")
        placed = result.placed()
        assert all(a.end <= b.start for a, b in pairwise(placed))


class TestPlainText:
    def test_paragraphs_become_blocks(self):
        result = extract(b"first para\n\nsecond para", filename="a.txt")
        assert [b.text for b in result.blocks] == ["first para", "second para"]

    def test_title_comes_from_the_filename(self):
        assert extract(b"body", filename="quarterly_report.txt").title == "quarterly report"

    def test_latin1_fallback_never_raises(self):
        assert decode(b"caf\xe9") == "café"

    def test_utf8_is_preferred(self):
        assert decode("café".encode()) == "café"


class TestHtml:
    HTML = b"""<html><head><title>Policy</title>
    <style>.x{color:red}</style></head>
    <body>
      <h1>Policy</h1>
      <p>Top level text.</p>
      <h2>Access</h2>
      <p>Credentials rotate every 90 days.</p>
      <ul><li>First item</li><li>Second item</li></ul>
      <script>alert('no')</script>
      <p>&amp; entities &lt;decoded&gt;</p>
    </body></html>"""

    @pytest.fixture
    def result(self):
        return extract(self.HTML, filename="policy.html")

    def test_title_tag_is_used(self, result):
        assert result.title == "Policy"

    def test_headings_build_the_path(self, result):
        credentials = next(b for b in result.blocks if "Credentials" in b.text)
        assert credentials.heading_path == ("Policy", "Access")

    def test_list_items_are_separate_blocks(self, result):
        texts = [b.text for b in result.blocks]
        assert "First item" in texts and "Second item" in texts

    def test_script_and_style_contents_are_dropped(self, result):
        joined = result.text
        assert "alert" not in joined and "color:red" not in joined

    def test_entities_are_decoded(self, result):
        assert any("& entities <decoded>" in b.text for b in result.blocks)

    def test_empty_body_is_rejected(self):
        with pytest.raises(ExtractionFailed):
            extract(b"<html><body></body></html>", filename="x.html")


class TestPdf:
    @staticmethod
    def make_pdf(pages: list[str]) -> bytes:
        pytest.importorskip("pypdf")
        from pypdf import PdfWriter

        writer = PdfWriter()
        for _ in pages:
            writer.add_blank_page(width=200, height=200)
        buffer = io.BytesIO()
        writer.write(buffer)
        return buffer.getvalue()

    def test_a_pdf_with_no_extractable_text_says_so(self):
        data = self.make_pdf(["", ""])
        with pytest.raises(ExtractionFailed, match="needs OCR"):
            extract(data, filename="scan.pdf")

    def test_a_non_pdf_is_rejected_clearly(self):
        with pytest.raises(ExtractionFailed, match="could not open"):
            extract(b"not a pdf at all", filename="broken.pdf")


class TestDocx:
    @staticmethod
    def make_docx() -> bytes:
        docx = pytest.importorskip("docx")
        document = docx.Document()
        document.add_heading("Employee Handbook", level=1)
        document.add_heading("Leave", level=2)
        document.add_paragraph("Annual leave accrues at two days per month.")
        table = document.add_table(rows=1, cols=2)
        table.rows[0].cells[0].text = "Region"
        table.rows[0].cells[1].text = "Days"
        buffer = io.BytesIO()
        document.save(buffer)
        return buffer.getvalue()

    def test_style_names_become_the_heading_path(self):
        result = extract(self.make_docx(), filename="handbook.docx")
        leave = next(b for b in result.blocks if "Annual leave" in b.text)
        assert leave.heading_path == ("Employee Handbook", "Leave")

    def test_title_comes_from_the_first_heading(self):
        assert extract(self.make_docx(), filename="x.docx").title == "Employee Handbook"

    def test_tables_are_flattened_into_searchable_rows(self):
        result = extract(self.make_docx(), filename="x.docx")
        assert any("Region | Days" in b.text for b in result.blocks)

    @pytest.mark.parametrize(
        ("style", "expected"),
        [("Heading 1", 1), ("Heading 3", 3), ("Title", 1), ("Normal", None), ("", None)],
    )
    def test_heading_level_parsing(self, style, expected):
        assert _heading_level(style) == expected

    def test_a_non_docx_is_rejected_clearly(self):
        with pytest.raises(ExtractionFailed, match="could not open"):
            extract(b"PK not really", filename="broken.docx")
