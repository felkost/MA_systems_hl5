"""Two-stage retrieval over the index that `ingest.py` builds.

Stage 1 fuses a semantic arm (Chroma) with a lexical arm (BM25) and aims at
recall: what the funnel drops here cannot be recovered later, because the
reranker only reorders what it was given. Stage 2 is a cross encoder that
reads query and passage together and aims at precision, cutting the fused
candidates down to `rerank_top_n`.

Both stages are LangChain retrievers rather than hand-written functions. That
is a deliberate cost: `BaseRetriever.invoke` emits a LangSmith span with the
query in and the documents out, so the fused candidate list and the reranked
survivors are both visible in a trace. A local `rerank(documents, query)`
would produce the same ranking and no evidence that it did anything.
"""

from __future__ import annotations

import json
import os
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

from langchain_chroma import Chroma
from langchain_classic.retrievers import (
    ContextualCompressionRetriever,
    EnsembleRetriever,
)
from langchain_classic.retrievers.document_compressors import CrossEncoderReranker
from langchain_community.cross_encoders import (
    BaseCrossEncoder,
    HuggingFaceCrossEncoder,
)
from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.retrievers import BaseRetriever
from langchain_openai import OpenAIEmbeddings

import paths
from config import Settings, load_settings

# Manifest fields whose mismatch makes the stored vectors unreadable rather
# than merely stale. `chunk_size` and `chunk_overlap` are recorded next to
# them, but chunks written at one size are still answerable at another -- only
# differently shaped -- so they are provenance, not grounds for refusal.
INCOMPATIBLE_FIELDS = (
    "embedding_model",
    "embedding_dimensions",
    "collection_name",
)

BUILD_HINT = "run `python ingest.py` first"


class IndexMismatchError(RuntimeError):
    """The index on disk cannot answer questions under these settings."""


def configure_model_cache(settings: Settings) -> Path:
    """Point the Hugging Face and torch caches inside the checkout.

    Parameters
    ----------
    settings : Settings
        `model_cache_dir` is read here; a relative value is anchored to the
        project root.

    Returns
    -------
    Path
        The cache root, already created.

    Notes
    -----
    The values are written, not defaulted: an `HF_HOME` left behind by another
    project would otherwise decide where a gigabyte of model lands. Same
    reasoning as `tracing.configure_tracing` overwriting every tracing flag
    instead of trusting what it found -- `Settings` decides, the ambient
    environment does not.

    `HF_HOME` alone cannot carry this, which is why `_cross_encoder` also
    passes `cache_folder` explicitly. `huggingface_hub` computes its cache
    location once, at import, and importing this module already pulls it in
    through `langchain_community.cross_encoders`; anything written here is
    therefore too late for it. `TORCH_HOME` is read on use and does apply, and
    the variables still reach a subprocess or a library imported later, so
    they are worth setting -- just not worth trusting.
    """
    cache = paths.resolve(settings.model_cache_dir)
    cache.mkdir(parents=True, exist_ok=True)
    os.environ["HF_HOME"] = str(cache / "huggingface")
    os.environ["TORCH_HOME"] = str(cache / "torch")
    return cache


def build_retriever(
    settings: Settings,
    embeddings: Embeddings | None = None,
    cross_encoder: BaseCrossEncoder | None = None,
) -> BaseRetriever:
    """Assemble the ensemble and the reranker over an existing index.

    Parameters
    ----------
    settings : Settings
        `retrieval_top_k`, `rerank_top_n` and `ensemble_bm25_weight` shape the
        funnel; `index_dir` and `collection_name` locate the index.
    embeddings : Embeddings, optional
        Query embedder. Defaults to OpenAI; tests pass a scripted one, which
        is what keeps the suite offline.
    cross_encoder : BaseCrossEncoder, optional
        Reranking model. Defaults to `reranker_model` on `reranker_device`;
        passing one here is what stops a test from downloading 1.1 GB.

    Returns
    -------
    BaseRetriever
        A `ContextualCompressionRetriever`, so a trace shows the candidates
        before and after reranking.

    Raises
    ------
    FileNotFoundError
        If the index or the chunk dump is missing.
    IndexMismatchError
        If the index was built with settings that make its vectors unusable,
        or if it holds no chunks at all.

    See Also
    --------
    get_retriever : The cached, zero-argument form the tool layer calls.
    """
    _verify_manifest(settings)
    chunks = _load_chunks(settings)

    semantic = _store(settings, embeddings).as_retriever(
        search_kwargs={"k": settings.retrieval_top_k},
    )
    lexical = BM25Retriever.from_documents(chunks, preprocess_func=_tokenize)
    lexical.k = settings.retrieval_top_k

    ensemble = EnsembleRetriever(
        retrievers=[lexical, semantic],
        weights=[
            settings.ensemble_bm25_weight,
            1 - settings.ensemble_bm25_weight,
        ],
    )
    reranker = CrossEncoderReranker(
        model=cross_encoder or _cross_encoder(settings),
        top_n=settings.rerank_top_n,
    )
    return ContextualCompressionRetriever(
        base_compressor=reranker,
        base_retriever=ensemble,
    )


@lru_cache(maxsize=1)
def get_retriever() -> BaseRetriever:
    """Build the retriever once and hand the same one to every caller.

    Notes
    -----
    Loading the cross encoder takes seconds and reserves about 1.1 GB; doing
    it per tool call would turn a sub-second search into a multi-second one
    and make a three-step run feel broken. The cache is per process, which is
    why `ingest.py` and the agent are separate entry points.
    """
    return build_retriever(load_settings())


def _verify_manifest(settings: Settings) -> dict[str, Any]:
    """Refuse an index these settings cannot read.

    A foreign index does not fail on its own: vectors from another embedding
    model live in another space and still return nearest neighbours, and a
    collection name that does not exist reads as an empty one. Both answer
    plausibly and wrongly, so the manifest is checked rather than trusted.
    """
    path = paths.manifest_path(settings.index_dir)
    if not path.is_file():
        raise FileNotFoundError(f"no index manifest at {path} -- {BUILD_HINT}")

    manifest = json.loads(path.read_text(encoding="utf-8"))
    differing = [
        f"{field} (index {manifest.get(field)!r}, "
        f"settings {getattr(settings, field)!r})"
        for field in INCOMPATIBLE_FIELDS
        if manifest.get(field) != getattr(settings, field)
    ]
    if differing:
        raise IndexMismatchError(
            "index built with different settings: "
            + ", ".join(differing)
            + f" -- restore the values or rebuild it: {BUILD_HINT}"
        )
    return manifest


def _load_chunks(settings: Settings) -> list[Document]:
    """Read the chunk dump the lexical arm scores.

    BM25 works on text and cannot read Chroma's vectors, which is why
    `ingest.py` writes the chunks a second time. The explicit encoding is not
    decoration: `read_text()` uses the process locale, and real PDF text kills
    it at the first non-Latin byte.
    """
    path = paths.corpus_path(settings.index_dir)
    if not path.is_file():
        raise FileNotFoundError(f"no chunk dump at {path} -- {BUILD_HINT}")

    payload = json.loads(path.read_text(encoding="utf-8"))
    if not payload:
        # BM25Retriever.from_documents([]) raises inside rank_bm25, far enough
        # from the cause that the message is no help.
        raise IndexMismatchError(f"the chunk dump at {path} is empty -- {BUILD_HINT}")
    return [
        Document(page_content=chunk["text"], metadata=chunk["metadata"])
        for chunk in payload
    ]


def _store(settings: Settings, embeddings: Embeddings | None) -> Chroma:
    return Chroma(
        collection_name=settings.collection_name,
        embedding_function=embeddings or _embeddings(settings),
        persist_directory=str(paths.resolve(settings.index_dir)),
    )


def _embeddings(settings: Settings) -> Embeddings:
    """Build the query embedder `ingest.py` used for the documents.

    The two modules have to agree on the model and on the truncation, and it
    is the manifest -- not a shared constructor -- that enforces it: the check
    compares what the index recorded against what these settings say, which
    catches a `.env` edit as well as a code change.
    """
    arguments: dict[str, Any] = {
        "model": settings.embedding_model,
        "api_key": settings.api_key,
    }
    if settings.embedding_dimensions is not None:
        arguments["dimensions"] = settings.embedding_dimensions
    return OpenAIEmbeddings(**arguments)


def _cross_encoder(settings: Settings) -> BaseCrossEncoder:
    """Load the reranking model, on the device and in the cache we chose.

    `model_kwargs` here is not Hugging Face's: `HuggingFaceCrossEncoder` hands
    the whole dict to `sentence_transformers.CrossEncoder` as keyword
    arguments, which is what lets `cache_folder` through. That parameter, not
    `HF_HOME`, is what actually decides where the download lands by this point
    -- see `configure_model_cache`.
    """
    cache = configure_model_cache(settings)
    return HuggingFaceCrossEncoder(
        model_name=settings.reranker_model,
        model_kwargs={
            "device": _resolve_device(settings),
            "cache_folder": str(cache / "huggingface"),
        },
    )


def _resolve_device(settings: Settings) -> str:
    """Answer `auto` with what this machine actually has.

    `torch` is imported here rather than at module level because a fixed
    `reranker_device` needs no answer from it, and the import alone costs
    seconds.
    """
    if settings.reranker_device != "auto":
        return settings.reranker_device

    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


def _tokenize(text: str) -> list[str]:
    """Fold case and drop punctuation before BM25 sees the text.

    BM25 matches tokens literally, so without this "seq2seq", "Seq2seq" and
    "seq2seq," are three separate terms -- and rare exact terms are the whole
    reason the lexical arm is there.
    """
    return re.findall(r"\w+", text.lower())
