"""Build the knowledge index from `data/`.

Run it on its own: `python ingest.py`. Ingestion is a separate process from
the agent by design -- the index is built once and read many times, and
`knowledge_search` must never trigger embedding of `data/`.

A repeated run costs nothing: chunk ids are derived from provenance, so a
source file whose chunks are already stored is skipped without being
embedded again.
"""

from __future__ import annotations

import hashlib
import json
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pypdf
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langsmith import traceable
from pydantic import ValidationError

import paths
from config import Settings, load_settings
from tracing import configure_tracing

TEXT_SUFFIXES = frozenset({".txt", ".md"})
PDF_SUFFIX = ".pdf"


@dataclass(frozen=True)
class IngestStats:
    """What one ingestion run did.

    Attributes
    ----------
    files, pages, chunks : int
        Source files read, page-level documents loaded, chunks in the index.
    added : int
        Chunks embedded and written this run. Zero means every source file
        was already indexed unchanged -- the cheap case, and the one the
        second run has to hit.
    seconds : float
        Wall time of the run.
    """

    files: int
    pages: int
    chunks: int
    added: int
    seconds: float


@traceable(run_type="chain", name="ingest")
def ingest(settings: Settings, embeddings: Embeddings | None = None) -> IngestStats:
    """Turn the documents in `data_dir` into a searchable index.

    Parameters
    ----------
    settings : Settings
        Validated configuration. `data_dir`, `index_dir`, `collection_name`,
        `chunk_size`, `chunk_overlap` and the embedding fields are read here.
    embeddings : Embeddings, optional
        Embedding backend. Defaults to OpenAI; tests pass a fake one, which
        is what keeps the suite offline.

    Returns
    -------
    IngestStats
        Counts and wall time of the run.

    Raises
    ------
    FileNotFoundError
        If the data directory is missing or holds no supported document.

    Notes
    -----
    `@traceable` is not decoration: `Embeddings` is not a `Runnable` and has
    no callbacks, so without it ingestion emits nothing to LangSmith however
    tracing is configured.
    """
    started = time.perf_counter()
    index_dir = paths.resolve(settings.index_dir)

    documents = _load_documents(paths.resolve(settings.data_dir))
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        add_start_index=True,
    )
    chunks = splitter.split_documents(documents)

    index_dir.mkdir(parents=True, exist_ok=True)
    store = Chroma(
        collection_name=settings.collection_name,
        embedding_function=embeddings or _embeddings(settings),
        persist_directory=str(index_dir),
    )
    added = _synchronize(store, chunks)

    files = len({document.metadata["source"] for document in documents})
    _write_corpus(chunks, paths.corpus_path(index_dir))
    _write_manifest(settings, files, len(chunks), paths.manifest_path(index_dir))

    return IngestStats(
        files=files,
        pages=len(documents),
        chunks=len(chunks),
        added=added,
        seconds=round(time.perf_counter() - started, 2),
    )


def _load_documents(data_dir: Path) -> list[Document]:
    """Read every supported file as one document per page.

    Metadata is rebuilt rather than kept: pypdf hands back a producer, a
    creation date and other values that differ between machines, and Chroma
    rejects the `None`s among them. `source` is the file name, not the full
    path, so a chunk id does not depend on where the repository was cloned.
    """
    if not data_dir.is_dir():
        raise FileNotFoundError(
            f"data directory not found: {data_dir}. Put the source documents "
            "there, or point DATA_DIR at the right place."
        )

    documents: list[Document] = []
    for path in sorted(data_dir.iterdir()):
        suffix = path.suffix.lower()
        if suffix == PDF_SUFFIX:
            documents.extend(_read_pdf(path))
        elif suffix in TEXT_SUFFIXES:
            documents.append(
                Document(
                    page_content=path.read_text(encoding="utf-8"),
                    metadata={"source": path.name, "page": 0},
                )
            )

    if not documents:
        raise FileNotFoundError(f"no .pdf, .txt or .md files in {data_dir}")
    return documents


def _read_pdf(path: Path) -> list[Document]:
    reader = pypdf.PdfReader(str(path))
    return [
        Document(
            page_content=page.extract_text() or "",
            metadata={"source": path.name, "page": number},
        )
        for number, page in enumerate(reader.pages)
    ]


def _chunk_id(chunk: Document) -> str:
    """Derive a stable id from the chunk's provenance and its text.

    Without explicit ids Chroma assigns a fresh UUID on every run and the
    whole corpus is silently duplicated; retrieval then returns the same
    passage several times, with no error anywhere.

    The text belongs in the key as much as the provenance does. An edit that
    does not shift the offsets after it -- a corrected word, a replaced
    sentence -- leaves `source|page|start_index` identical, so a provenance-
    only id makes the changed chunk look like one already in the index and
    the old text stays there for good.
    """
    meta = chunk.metadata
    key = (
        f"{meta['source']}|{meta['page']}|{meta['start_index']}"
        f"|{chunk.page_content}"
    )
    return hashlib.sha256(key.encode("utf-8")).hexdigest()[:32]


def _synchronize(store: Chroma, chunks: list[Document]) -> int:
    """Bring the collection in line with `chunks`, file by file.

    Returns the number of chunks embedded. Chroma embeds everything handed
    to `add_documents`, ids or not, so skipping the unchanged files -- not
    the unchanged chunks -- is what makes a repeated run free. A file whose
    chunk set changed is replaced whole: an edit shifts every offset after
    it, and adding the new chunks without deleting the old ones would leave
    the previous text in the index, matchable and wrong.
    """
    added = 0
    for source, source_chunks in _by_source(chunks).items():
        wanted = [_chunk_id(chunk) for chunk in source_chunks]
        stored = store.get(where={"source": source}, include=[])["ids"]
        if set(stored) == set(wanted):
            continue
        if stored:
            store.delete(ids=stored)
        store.add_documents(source_chunks, ids=wanted)
        added += len(wanted)
    return added


def _by_source(chunks: list[Document]) -> dict[str, list[Document]]:
    grouped: dict[str, list[Document]] = defaultdict(list)
    for chunk in chunks:
        grouped[chunk.metadata["source"]].append(chunk)
    return grouped


def _write_corpus(chunks: list[Document], path: Path) -> None:
    payload = [
        {
            "id": _chunk_id(chunk),
            "text": chunk.page_content,
            "metadata": chunk.metadata,
        }
        for chunk in chunks
    ]
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")


def _write_manifest(
    settings: Settings,
    files: int,
    chunks: int,
    path: Path,
) -> None:
    """Record what the index was built with.

    `retriever.py` refuses an index whose manifest disagrees with the current
    settings. A changed embedding model or a truncated dimension does not
    fail loudly on its own -- it returns plausible nonsense.
    """
    manifest = {
        "embedding_model": settings.embedding_model,
        "embedding_dimensions": settings.embedding_dimensions,
        "collection_name": settings.collection_name,
        "chunk_size": settings.chunk_size,
        "chunk_overlap": settings.chunk_overlap,
        "files": files,
        "chunks": chunks,
    }
    path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def _embeddings(settings: Settings) -> Embeddings:
    arguments: dict[str, Any] = {
        "model": settings.embedding_model,
        "api_key": settings.api_key,
    }
    if settings.embedding_dimensions is not None:
        arguments["dimensions"] = settings.embedding_dimensions
    return OpenAIEmbeddings(**arguments)


def main() -> None:
    try:
        settings = load_settings()
    except ValidationError:
        print("Configuration error: check OPENAI_API_KEY and values in .env.")
        raise SystemExit(1)

    configure_tracing(settings)
    print(f"Reading {paths.resolve(settings.data_dir)}")

    try:
        stats = ingest(settings)
    except FileNotFoundError as error:
        print(f"Ingestion failed: {error}")
        raise SystemExit(1)

    print(
        f"Indexed {stats.chunks} chunks from {stats.pages} pages "
        f"of {stats.files} files in {stats.seconds}s "
        f"({stats.added} embedded this run)."
    )
    print(f"Index: {paths.resolve(settings.index_dir)}")


if __name__ == "__main__":
    main()
