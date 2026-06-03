from __future__ import annotations

import argparse
import json
import logging
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.core.config import AppConfig, load_config
from src.ingestion.cleaner import TextCleaner
from src.ingestion.embedder import EmbeddingGenerator
from src.ingestion.metadata import ChunkMetadata, MetadataBuilder
from src.ingestion.parser import DocumentParser
from src.ingestion.splitter import TextSplitter

logger = logging.getLogger(__name__)


@dataclass
class ChunkPayload:
    text: str
    embedding: List[float]
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "text": self.text,
            "embedding": self.embedding,
            "metadata": self.metadata,
        }


class IngestionPipeline:
    def __init__(
        self,
        config: AppConfig,
        parser: Optional[DocumentParser] = None,
        cleaner: Optional[TextCleaner] = None,
        splitter: Optional[TextSplitter] = None,
        metadata_builder: Optional[MetadataBuilder] = None,
        embedder: Optional[EmbeddingGenerator] = None,
    ) -> None:
        self._config = config
        self._parser = parser or DocumentParser(config)
        self._cleaner = cleaner or TextCleaner()
        self._splitter = splitter or TextSplitter(config)
        self._metadata_builder = metadata_builder or MetadataBuilder(config)
        self._embedder = embedder or EmbeddingGenerator(config)

    def run(
        self,
        file_path: str | Path,
        jurisdiction: Optional[str] = None,
        document_type: Optional[str] = None,
        effective_date: Optional[str] = None,
        expiration_date: Optional[str] = None,
        tags: Optional[List[str]] = None,
    ) -> List[ChunkPayload]:
        path = Path(file_path)
        logger.info("=== Ingestion pipeline starting for: %s ===", path.name)

        logger.info("[1/5] Parsing document…")
        documents = self._parser.parse_file(path)
        logger.info("      → %d page(s) parsed", len(documents))

        if not documents:
            logger.warning("No content extracted from %s — pipeline aborted", path)
            return []

        logger.info("[2/5] Cleaning text…")
        documents = self._cleaner.clean_documents(documents)

        logger.info("[3/5] Splitting into chunks…")
        all_chunks: List[str] = []
        all_source_meta: List[Dict[str, Any]] = []

        for doc in documents:
            page_chunks = self._splitter.split(doc.page_content)
            all_chunks.extend(page_chunks)
            all_source_meta.extend([doc.metadata] * len(page_chunks))

        logger.info("      → %d chunks after filtering", len(all_chunks))

        if not all_chunks:
            logger.warning(
                "No valid chunks produced from %s after cleaning and splitting "
                "(all content below min_chunk_length=%d or above max_chunk_length=%d)",
                path.name, self._config.min_chunk_length, self._config.max_chunk_length,
            )
            return []

        logger.info("[4/5] Generating metadata…")
        chunk_metadata: List[ChunkMetadata] = []
        chunk_index = 0

        for i, (chunk, src_meta) in enumerate(zip(all_chunks, all_source_meta)):
            meta_list = self._metadata_builder.build(
                chunks=[chunk],
                source_metadata=src_meta,
                jurisdiction=jurisdiction,
                document_type=document_type,
                effective_date=effective_date,
                expiration_date=expiration_date,
                tags=tags,
            )
            for m in meta_list:
                m.chunk_index = chunk_index
                chunk_index += 1
            chunk_metadata.extend(meta_list)

        logger.info("      → %d metadata objects built", len(chunk_metadata))

        logger.info("[5/5] Generating embeddings…")
        embeddings = self._embedder.embed(all_chunks)
        logger.info("      → %d embedding vectors generated", len(embeddings))

        payloads: List[ChunkPayload] = []
        for chunk, vector, meta in zip(all_chunks, embeddings, chunk_metadata):
            payloads.append(ChunkPayload(
                text=chunk,
                embedding=vector,
                metadata=meta.to_dict(),
            ))

        logger.info("=== Pipeline complete: %d payloads ready for storage ===", len(payloads))
        return payloads


def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m src.ingestion.pipeline",
        description="LDA Ingestion Pipeline — process a document file into chunk payloads.",
    )
    p.add_argument("--file", required=True, help="Path to the document file to ingest.")
    p.add_argument("--jurisdiction", default=None)
    p.add_argument("--document-type", default=None, dest="document_type")
    p.add_argument("--effective-date", default=None, dest="effective_date")
    p.add_argument("--expiration-date", default=None, dest="expiration_date")
    p.add_argument("--tags", nargs="*", default=None)
    p.add_argument("--output", default=None)
    p.add_argument("--dry-run", action="store_true")
    return p


def main(argv: Optional[List[str]] = None) -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    )

    args = _build_arg_parser().parse_args(argv)
    config = load_config()

    if args.dry_run:
        class _ZeroEmbedder:
            def embed(self, chunks: List[str]) -> List[List[float]]:
                return [[0.0] * config.embedding_dimensions for _ in chunks]
        embedder: Any = _ZeroEmbedder()
        pipeline = IngestionPipeline(config=config, embedder=embedder)
    else:
        pipeline = IngestionPipeline(config=config)

    payloads = pipeline.run(
        file_path=args.file,
        jurisdiction=args.jurisdiction,
        document_type=args.document_type,
        effective_date=args.effective_date,
        expiration_date=args.expiration_date,
        tags=args.tags,
    )

    result = [p.to_dict() for p in payloads]
    serialized = json.dumps(result, indent=2, default=str)

    if args.output:
        Path(args.output).write_text(serialized, encoding="utf-8")
        logger.info("Payloads written to %s", args.output)
    else:
        print(serialized)


if __name__ == "__main__":
    main(sys.argv[1:])
