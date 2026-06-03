from __future__ import annotations

import logging
import re
import unicodedata
from typing import List

logger = logging.getLogger(__name__)

_RE_HTML_TAGS = re.compile(r"<[^>]+>", re.DOTALL)
_RE_SCRIPT = re.compile(r"<script[^>]*>.*?</script>", re.IGNORECASE | re.DOTALL)
_RE_STYLE = re.compile(r"<style[^>]*>.*?</style>", re.IGNORECASE | re.DOTALL)
_RE_MULTI_BLANK = re.compile(r"\n{3,}")
_RE_MULTI_SPACE = re.compile(r"[ \t]{2,}")
_EXOTIC_SPACES = str.maketrans({
    "\u00a0": " ",
    "\u2000": " ",
    "\u2001": " ",
    "\u2002": " ",
    "\u2003": " ",
    "\u202f": " ",
    "\u205f": " ",
    "\u3000": " ",
    "\u200b": "",
    "\ufeff": "",
})


class TextCleaner:
    def clean(self, text: str) -> str:
        if not text:
            return ""
        text = self._strip_html(text)
        text = self._normalize_unicode(text)
        text = self._normalize_typography(text)
        text = self._clean_whitespace(text)
        logger.debug("Cleaned text: %d chars", len(text))
        return text

    def clean_documents(self, docs: list) -> list:
        for doc in docs:
            doc.page_content = self.clean(doc.page_content)
        return docs

    def _strip_html(self, text: str) -> str:
        text = _RE_SCRIPT.sub(" ", text)
        text = _RE_STYLE.sub(" ", text)
        text = _RE_HTML_TAGS.sub(" ", text)
        return text

    def _normalize_unicode(self, text: str) -> str:
        return unicodedata.normalize("NFKC", text)

    def _normalize_typography(self, text: str) -> str:
        text = text.replace("\u201c", '"').replace("\u201d", '"')
        text = text.replace("\u2018", "'").replace("\u2019", "'")
        text = text.replace("\u02bc", "'")
        text = text.replace("\u2013", "-")
        text = text.replace("\u2014", "-")
        text = text.replace("\u2015", "-")
        text = text.replace("\u2026", "...")
        text = text.translate(_EXOTIC_SPACES)
        return text

    def _clean_whitespace(self, text: str) -> str:
        lines: List[str] = [line.strip() for line in text.splitlines()]
        text = "\n".join(lines)
        text = _RE_MULTI_SPACE.sub(" ", text)
        text = _RE_MULTI_BLANK.sub("\n\n", text)
        return text.strip()
