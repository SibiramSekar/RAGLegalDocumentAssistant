from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from src.core.config import AppConfig

logger = logging.getLogger(__name__)


@dataclass
class ChunkMetadata:
    source_file: str
    page_number: int
    chunk_index: int
    chunk_offset: int
    jurisdiction: str
    document_type: str
    effective_date: Optional[str]
    expiration_date: Optional[str]
    tags: List[str]
    ingestion_timestamp: str
    embedding_model: str
    embedding_provider: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "source_file": self.source_file,
            "page_number": self.page_number,
            "chunk_index": self.chunk_index,
            "chunk_offset": self.chunk_offset,
            "jurisdiction": self.jurisdiction,
            "document_type": self.document_type,
            "effective_date": self.effective_date,
            "expiration_date": self.expiration_date,
            "tags": self.tags,
            "ingestion_timestamp": self.ingestion_timestamp,
            "embedding_model": self.embedding_model,
            "embedding_provider": self.embedding_provider,
        }


class MetadataBuilder:
    def __init__(self, config: AppConfig, llm: Optional[Any] = None) -> None:
        self._config = config
        self._llm = llm
        if llm is not None:
            logger.info("MetadataBuilder: LLM-driven enrichment is enabled")
        else:
            logger.debug("MetadataBuilder: LLM enrichment disabled (llm=None)")

    def build(
        self,
        chunks: List[str],
        source_metadata: Dict[str, Any],
        jurisdiction: Optional[str] = None,
        document_type: Optional[str] = None,
        effective_date: Optional[str] = None,
        expiration_date: Optional[str] = None,
        tags: Optional[List[str]] = None,
    ) -> List[ChunkMetadata]:
        resolved_jurisdiction = jurisdiction or self._config.default_jurisdiction
        resolved_doc_type = document_type or self._config.default_document_type
        resolved_tags = tags or []
        ingestion_ts = datetime.now(tz=timezone.utc).isoformat()
        source_file = str(source_metadata.get("source", "unknown"))
        page_number = int(source_metadata.get("page", 0))

        metadata_list: List[ChunkMetadata] = []
        running_offset = 0

        for idx, chunk in enumerate(chunks):
            meta = ChunkMetadata(
                source_file=source_file,
                page_number=page_number,
                chunk_index=idx,
                chunk_offset=running_offset,
                jurisdiction=resolved_jurisdiction,
                document_type=resolved_doc_type,
                effective_date=effective_date,
                expiration_date=expiration_date,
                tags=list(resolved_tags),
                ingestion_timestamp=ingestion_ts,
                embedding_model=self._config.embedding_model,
                embedding_provider=self._config.embedding_provider,
            )
            metadata_list.append(meta)
            running_offset += len(chunk) + 1

        logger.debug(
            "Built metadata for %d chunks from '%s'",
            len(metadata_list), source_file,
        )
        return metadata_list

    def enrich_with_llm(
        self,
        chunks: List[str],
        metadata_list: List[ChunkMetadata],
    ) -> List[ChunkMetadata]:
        if self._llm is None:
            logger.debug("enrich_with_llm: no LLM configured, skipping enrichment")
            return metadata_list
        logger.warning("enrich_with_llm: LLM enrichment not yet implemented in Phase 1")
        return metadata_list
