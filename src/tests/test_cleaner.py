from __future__ import annotations

import pytest

from src.ingestion.cleaner import TextCleaner


@pytest.fixture
def cleaner() -> TextCleaner:
    return TextCleaner()


class TestHTMLStripping:
    def test_strips_basic_html_tags(self, cleaner):
        raw = "<p>Hello World</p>"
        result = cleaner.clean(raw)
        assert "<p>" not in result
        assert "Hello World" in result

    def test_strips_nested_tags(self, cleaner):
        raw = "<div><span class='legal'>§ 1.</span></div>"
        result = cleaner.clean(raw)
        assert "<div>" not in result
        assert "<span" not in result
        assert "§ 1." in result

    def test_strips_script_blocks(self, cleaner):
        raw = "<p>Text</p><script>alert('xss');</script>"
        result = cleaner.clean(raw)
        assert "alert" not in result
        assert "Text" in result

    def test_strips_style_blocks(self, cleaner):
        raw = "<style>body { color: red; }</style><p>Content</p>"
        result = cleaner.clean(raw)
        assert "color" not in result
        assert "Content" in result

    def test_plain_text_unchanged_by_html_step(self, cleaner):
        raw = "§ 1. This is plain text without HTML."
        result = cleaner.clean(raw)
        assert "§ 1. This is plain text without HTML." in result


class TestUnicodeNormalization:
    def test_ligature_fi_normalized(self, cleaner):
        raw = "\ufb01rst"
        result = cleaner.clean(raw)
        assert "fi" in result or "first" in result

    def test_section_sign_preserved(self, cleaner):
        raw = "§ 1. Definitions"
        result = cleaner.clean(raw)
        assert "§" in result

    def test_fullwidth_digits_normalized(self, cleaner):
        raw = "\uff11\uff12\uff13"
        result = cleaner.clean(raw)
        assert "123" in result


class TestTypographyNormalization:
    def test_curly_double_quotes_normalized(self, cleaner):
        raw = "\u201cHello\u201d"
        result = cleaner.clean(raw)
        assert '"Hello"' in result

    def test_curly_single_quotes_normalized(self, cleaner):
        raw = "it\u2019s the law"
        result = cleaner.clean(raw)
        assert "it's the law" in result

    def test_en_dash_normalized(self, cleaner):
        raw = "2020\u20132024"
        result = cleaner.clean(raw)
        assert "2020-2024" in result

    def test_em_dash_normalized(self, cleaner):
        raw = "Contract\u2014Agreement"
        result = cleaner.clean(raw)
        assert "Contract-Agreement" in result

    def test_ellipsis_normalized(self, cleaner):
        raw = "and so on\u2026"
        result = cleaner.clean(raw)
        assert "..." in result

    def test_non_breaking_space_normalized(self, cleaner):
        raw = "Section\u00a01"
        result = cleaner.clean(raw)
        assert "Section 1" in result

    def test_zero_width_space_removed(self, cleaner):
        raw = "Sec\u200btion"
        result = cleaner.clean(raw)
        assert "\u200b" not in result
        assert "Section" in result or "Sec" in result

    def test_section_sign_not_affected_by_typography_step(self, cleaner):
        raw = "§\u00a01. Terms"
        result = cleaner.clean(raw)
        assert "§" in result


class TestWhitespaceNormalization:
    def test_multiple_spaces_collapsed(self, cleaner):
        raw = "This  is     too   many  spaces."
        result = cleaner.clean(raw)
        assert "  " not in result
        assert "This is too many spaces." in result

    def test_trailing_whitespace_stripped_per_line(self, cleaner):
        raw = "Line one   \nLine two   \n"
        result = cleaner.clean(raw)
        for line in result.splitlines():
            assert line == line.rstrip()

    def test_leading_whitespace_stripped_per_line(self, cleaner):
        raw = "   Leading spaces\n   On each line"
        result = cleaner.clean(raw)
        for line in result.splitlines():
            assert line == line.lstrip()

    def test_excessive_blank_lines_collapsed(self, cleaner):
        raw = "Para one.\n\n\n\n\nPara two."
        result = cleaner.clean(raw)
        assert "\n\n\n" not in result
        assert "Para one." in result
        assert "Para two." in result

    def test_empty_string_returns_empty(self, cleaner):
        assert cleaner.clean("") == ""

    def test_whitespace_only_returns_empty(self, cleaner):
        assert cleaner.clean("   \n\n\t  ") == ""

    def test_tabs_in_line_collapsed_to_space(self, cleaner):
        raw = "Word\t\tWord"
        result = cleaner.clean(raw)
        assert "\t" not in result


class TestSectionSignPreservation:
    def test_section_sign_preserved_through_full_pipeline(self, cleaner):
        raw = "<p>§ 1. <strong>Definitions</strong></p>\n\n\n§ 2. Terms"
        result = cleaner.clean(raw)
        assert result.count("§") == 2

    def test_section_sign_with_nbsp(self, cleaner):
        raw = "§\u00a01.\u00a0Parties"
        result = cleaner.clean(raw)
        assert "§" in result
        assert "1." in result
        assert "Parties" in result


class TestCleanDocuments:
    def test_cleans_all_documents_in_list(self, cleaner):
        from langchain_core.documents import Document
        docs = [
            Document(page_content="<p>Hello</p>", metadata={}),
            Document(page_content="§ 2. Terms", metadata={}),
        ]
        result = cleaner.clean_documents(docs)
        assert result[0].page_content == "Hello"
        assert "§" in result[1].page_content

    def test_returns_same_list_object(self, cleaner):
        from langchain_core.documents import Document
        docs = [Document(page_content="Text", metadata={})]
        result = cleaner.clean_documents(docs)
        assert result is docs

    def test_empty_document_list(self, cleaner):
        result = cleaner.clean_documents([])
        assert result == []
