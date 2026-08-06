"""Configuration read from the environment and `.env`.

Every tunable value lives here. Prompt text lives in `prompts.py`.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Literal

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Validated configuration for one process.

    Notes
    -----
    Only `api_key` and `model_name` need a `validation_alias`. Every other
    field is matched to its upper-case environment variable by name.
    """

    api_key: SecretStr = Field(validation_alias="OPENAI_API_KEY")
    model_name: str = Field(default="gpt-4o-mini", validation_alias="MODEL_NAME")
    prompt_version: str = "v2"

    temperature: float = Field(default=0.0, ge=0.0, le=2.0)

    max_search_results: int = Field(default=5, ge=1, le=10)
    max_search_snippet_length: int = Field(default=500, ge=100, le=2000)
    max_url_content_length: int = Field(default=5000, ge=1000, le=10000)
    http_timeout_seconds: float = Field(default=10.0, ge=1.0, le=60.0)

    # max_tool_calls bounds a run. recursion_limit is a graph-level limit that
    # applies only if the tool-call limit does not stop the run first.
    max_tool_calls: int = Field(default=10, ge=1, le=50)
    recursion_limit: int = Field(default=100, ge=2, le=200)

    output_dir: str = "output"

    embedding_model: str = "text-embedding-3-small"
    # Truncate each embedding vector to this many dimensions. None keeps the
    # model's full width. The value is recorded in the index manifest, because
    # a retriever that reads an index built with a different width returns
    # wrong results instead of an error.
    embedding_dimensions: int | None = Field(default=None, ge=64, le=3072)
    data_dir: str = "data"
    index_dir: str = "index"
    collection_name: str = "knowledge_base"
    chunk_size: int = Field(default=500, ge=100, le=4000)
    chunk_overlap: int = Field(default=100, ge=0, le=1000)

    reranker_model: str = "BAAI/bge-reranker-base"
    # "auto" selects cuda when torch reports a device, cpu otherwise. A
    # Literal, not a str: an unknown value is rejected at startup instead of
    # reaching torch or falling back to the CPU without a warning.
    reranker_device: Literal["auto", "cpu", "cuda"] = "auto"
    # Candidates per ensemble arm, not in total. The reranker only reorders
    # what it receives, so documents missed here cannot be recovered.
    retrieval_top_k: int = Field(default=20, ge=1, le=100)
    rerank_top_n: int = Field(default=3, ge=1, le=20)
    ensemble_bm25_weight: float = Field(default=0.4, ge=0.0, le=1.0)
    model_cache_dir: str = ".cache/models"

    # Below this cross-encoder score the top match is still returned, but
    # flagged: the plan's own example value. The model's actual score scale
    # is unverified until the reranker runs for real (see insights.md).
    rerank_confidence_floor: float = 0.3
    max_knowledge_search_length: int = Field(default=3000, ge=500, le=10000)

    # Read by both evals/upload_dataset.py and evals/run_eval.py, so the two
    # always agree on which LangSmith dataset holds the eval questions.
    eval_dataset_name: str = "research-agent-hl5-eval"

    langsmith_tracing: bool = False
    langsmith_api_key: SecretStr | None = None
    langsmith_endpoint: str = "https://api.smith.langchain.com"
    langsmith_project: str = "research-agent-hl5"
    langsmith_workspace_id: str | None = None

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    @model_validator(mode="after")
    def _overlap_fits_in_a_chunk(self) -> Settings:
        """Reject an overlap that is too large for the chunk size.

        `RecursiveCharacterTextSplitter` raises this error only once it starts
        splitting, which happens after the documents are loaded. Both values
        are already known at startup.
        """
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError(
                f"chunk_overlap ({self.chunk_overlap}) must be smaller than "
                f"chunk_size ({self.chunk_size})"
            )
        return self

    @model_validator(mode="after")
    def _reranker_has_enough_candidates(self) -> Settings:
        """Reject a `rerank_top_n` larger than the candidate pool can hold.

        Each arm returns `retrieval_top_k` documents and the two arms overlap,
        so the merged pool holds between `retrieval_top_k` and twice that
        number. Only above the upper bound can the reranker never filter
        anything. A value between the two bounds is valid on a small corpus.
        """
        pool = 2 * self.retrieval_top_k
        if self.rerank_top_n > pool:
            raise ValueError(
                f"rerank_top_n ({self.rerank_top_n}) exceeds the largest "
                f"possible candidate pool ({pool} = 2 x retrieval_top_k "
                f"{self.retrieval_top_k})"
            )
        return self


_output_dir_override: ContextVar[str | None] = ContextVar(
    "_output_dir_override", default=None
)


@contextmanager
def override_output_dir(path: str) -> Iterator[None]:
    """Redirect every `load_settings()` call in this context to `path`.

    A concurrent LangSmith `evaluate()` run calls `write_report` for several
    dataset examples at once, and `write_report` reads `Settings.output_dir`
    fresh on every call. A lock around it would serialise the whole
    experiment instead of isolating one example from another; a `ContextVar`
    does not, because each example wraps its run in `copy_context().run(...)`.
    """
    token = _output_dir_override.set(path)
    try:
        yield
    finally:
        _output_dir_override.reset(token)


def load_settings() -> Settings:
    """Build `Settings` from the environment and `.env`.

    Returns
    -------
    Settings
        Validated configuration. `output_dir` is replaced with the active
        `override_output_dir` value, if any.

    Raises
    ------
    pydantic.ValidationError
        If a required value is missing or out of range.

    Notes
    -----
    `model_validate({})` is used instead of `Settings()`. The values come from
    the environment, not from arguments, and the constructor form makes mypy
    report the required `api_key` as a missing argument.
    """
    settings = Settings.model_validate({})
    override = _output_dir_override.get()
    if override is None:
        return settings
    return settings.model_copy(update={"output_dir": override})
