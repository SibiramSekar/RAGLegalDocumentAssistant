from __future__ import annotations

import logging
from typing import List

from langchain.text_splitter import RecursiveCharacterTextSplitter

from src.core.config import AppConfig

logger = logging.getLogger(__name__)

_LEGAL_DELIMITERS: List[str] = ["§", "\n\n", "\n", ". ", " ", ""]


def _validate_chunk_params(chunk_size: int, chunk_overlap: int) -> None:
    if not (200 <= chunk_size <= 4000):
        raise ValueError(
            f"chunk_size must be between 200 and 4000 (got {chunk_size}). "
            "See docs/ingestion/12_Chunking.md §Programmatic Validation Guardrails."
        )
    if not (0 <= chunk_overlap <= 1000):
        raise ValueError(
            f"chunk_overlap must be between 0 and 1000 (got {chunk_overlap}). "
            "See docs/ingestion/12_Chunking.md §Programmatic Validation Guardrails."
        )
    if chunk_overlap >= chunk_size:
        raise ValueError(
            f"chunk_overlap ({chunk_overlap}) must be strictly less than "
            f"chunk_size ({chunk_size})."
        )


class TextSplitter:
    def __init__(self, config: AppConfig) -> None:
        _validate_chunk_params(config.chunk_size, config.chunk_overlap)
        self._config = config
        self._splitter = RecursiveCharacterTextSplitter(
            separators=_LEGAL_DELIMITERS,
            chunk_size=config.chunk_size,
            chunk_overlap=config.chunk_overlap,
            length_function=len,
            is_separator_regex=False,
        )
        logger.debug(
            "TextSplitter initialised: size=%d overlap=%d min=%d max=%d",
            config.chunk_size,
            config.chunk_overlap,
            config.min_chunk_length,
            config.max_chunk_length,
        )

    def split(self, text: str) -> List[str]:
        if not text or not text.strip():
            return []

        raw_chunks: List[str] = self._splitter.split_text(text)
        filtered: List[str] = []
        min_len = self._config.min_chunk_length
        max_len = self._config.max_chunk_length

        for chunk in raw_chunks:
            chunk = chunk.strip()
            if not chunk:
                continue
            if len(chunk) < min_len:
                logger.debug(
                    "Discarding short chunk (%d chars < min %d): %r…",
                    len(chunk), min_len, chunk[:40],
                )
                continue
            if len(chunk) > max_len:
                sub_chunks = self._resplit_long_chunk(chunk, max_len)
                for sub in sub_chunks:
                    if len(sub) >= min_len:
                        filtered.append(sub)
                    else:
                        logger.debug(
                            "Sub-chunk too short after resplit (%d chars), discarding",
                            len(sub),
                        )
            else:
                filtered.append(chunk)

        logger.debug(
            "Splitting complete: %d raw → %d filtered chunks",
            len(raw_chunks), len(filtered),
        )
        return filtered

    def split_documents(self, docs: list) -> List[str]:
        all_chunks: List[str] = []
        for doc in docs:
            chunks = self.split(doc.page_content)
            all_chunks.extend(chunks)
        return all_chunks

    def _resplit_long_chunk(self, chunk: str, max_len: int) -> List[str]:
        logger.warning(
            "Chunk exceeds max_chunk_length (%d > %d); re-splitting",
            len(chunk), max_len,
        )
        resplitter = RecursiveCharacterTextSplitter(
            separators=[". ", " ", ""],
            chunk_size=max_len,
            chunk_overlap=0,
            length_function=len,
            is_separator_regex=False,
        )
        sub_chunks = resplitter.split_text(chunk)
        return [s.strip() for s in sub_chunks if s.strip()]
