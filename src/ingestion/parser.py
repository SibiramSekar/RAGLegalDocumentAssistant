from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import List

from langchain_core.documents import Document

from src.core.config import AppConfig

logger = logging.getLogger(__name__)


def _load_pdf(file_path: Path) -> List[Document]:
    from langchain_community.document_loaders import PyPDFLoader
    loader = PyPDFLoader(str(file_path))
    docs = loader.load()
    logger.debug("PDF loaded: %d pages from %s", len(docs), file_path)
    return docs


def _load_docx(file_path: Path) -> List[Document]:
    from langchain_community.document_loaders import Docx2txtLoader
    loader = Docx2txtLoader(str(file_path))
    docs = loader.load()
    logger.debug("DOCX loaded: %d document(s) from %s", len(docs), file_path)
    return docs


def _load_txt(file_path: Path) -> List[Document]:
    text = file_path.read_text(encoding="utf-8", errors="replace")
    doc = Document(
        page_content=text,
        metadata={"source": str(file_path), "page": 0},
    )
    logger.debug("TXT loaded: %d chars from %s", len(text), file_path)
    return [doc]


def _load_html(file_path: Path) -> List[Document]:
    from langchain_community.document_loaders import BSHTMLLoader
    loader = BSHTMLLoader(str(file_path), open_encoding="utf-8")
    docs = loader.load()
    logger.debug("HTML loaded: %d document(s) from %s", len(docs), file_path)
    return docs


def _load_json(file_path: Path) -> List[Document]:
    raw_text = file_path.read_text(encoding="utf-8", errors="replace")
    data = json.loads(raw_text)

    def _obj_to_text(obj: dict) -> str:
        parts = []
        for k, v in obj.items():
            if isinstance(v, str):
                parts.append(f"{k}: {v}")
            elif isinstance(v, (int, float, bool)):
                parts.append(f"{k}: {v}")
        return "\n".join(parts)

    docs: List[Document] = []
    if isinstance(data, list):
        for idx, item in enumerate(data):
            if isinstance(item, dict):
                text = _obj_to_text(item)
            else:
                text = str(item)
            docs.append(Document(
                page_content=text,
                metadata={"source": str(file_path), "page": idx, "json_index": idx},
            ))
    elif isinstance(data, dict):
        text = _obj_to_text(data)
        docs.append(Document(
            page_content=text,
            metadata={"source": str(file_path), "page": 0},
        ))
    else:
        docs.append(Document(
            page_content=str(data),
            metadata={"source": str(file_path), "page": 0},
        ))

    logger.debug("JSON loaded: %d document(s) from %s", len(docs), file_path)
    return docs


def _load_markdown(file_path: Path) -> List[Document]:
    try:
        from langchain_community.document_loaders import UnstructuredMarkdownLoader
        loader = UnstructuredMarkdownLoader(str(file_path))
        docs = loader.load()
    except ImportError:
        logger.warning(
            "unstructured not available; falling back to plain-text read for %s",
            file_path,
        )
        docs = _load_txt(file_path)
    logger.debug("Markdown loaded: %d document(s) from %s", len(docs), file_path)
    return docs


_EXTENSION_MAP = {
    ".pdf": _load_pdf,
    ".docx": _load_docx,
    ".doc": _load_docx,
    ".txt": _load_txt,
    ".html": _load_html,
    ".htm": _load_html,
    ".json": _load_json,
    ".md": _load_markdown,
    ".markdown": _load_markdown,
}


class DocumentParser:
    def __init__(self, config: AppConfig) -> None:
        self._config = config

    def parse_file(self, file_path: str | Path) -> List[Document]:
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"Document not found: {path}")

        ext = path.suffix.lower()
        loader_fn = _EXTENSION_MAP.get(ext)

        if loader_fn is None:
            logger.warning(
                "No specific loader for extension '%s'; using plain-text fallback",
                ext,
            )
            loader_fn = _load_txt

        logger.info("Parsing %s with loader for '%s'", path.name, ext or "txt")
        try:
            docs = loader_fn(path)
        except Exception as exc:
            raise ValueError(f"Failed to parse {path}: {exc}") from exc

        for doc in docs:
            doc.metadata.setdefault("source", str(path))
            doc.metadata.setdefault("page", 0)

        return docs

    def parse_text(self, text: str, source_name: str = "in-memory") -> List[Document]:
        doc = Document(
            page_content=text,
            metadata={"source": source_name, "page": 0},
        )
        logger.debug("In-memory text wrapped as Document (%d chars)", len(text))
        return [doc]
