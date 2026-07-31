"""Configuration read from the environment and `.env`.

Every tunable value lives here. Prompt text lives in `prompts.py`.
"""

from __future__ import annotations

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Validated configuration for one process.

    Notes
    -----
    Only `api_key` and `model_name` declare a `validation_alias`; every other
    field is matched to its upper-case environment variable by name. Adding
    an alias elsewhere would only create a second spelling to get wrong.
    """

    api_key: SecretStr = Field(validation_alias="OPENAI_API_KEY")
    model_name: str = Field(default="gpt-4o-mini", validation_alias="MODEL_NAME")
    prompt_version: str = "v2"

    temperature: float = Field(default=0.0, ge=0.0, le=2.0)

    max_search_results: int = Field(default=5, ge=1, le=10)
    max_search_snippet_length: int = Field(default=500, ge=100, le=2000)
    max_url_content_length: int = Field(default=5000, ge=1000, le=10000)
    http_timeout_seconds: float = Field(default=10.0, ge=1.0, le=60.0)

    # max_tool_calls is what actually bounds a run; recursion_limit is a
    # graph-level backstop that only fires if the tool-call limit does not.
    max_tool_calls: int = Field(default=10, ge=1, le=50)
    recursion_limit: int = Field(default=100, ge=2, le=200)

    output_dir: str = "output"

    embedding_model: str = "text-embedding-3-small"
    # Matryoshka truncation, measured at stage 7. None keeps the model's
    # native width; the value is part of the index manifest either way,
    # because an index and a retriever that disagree on it return plausible
    # nonsense rather than an error.
    embedding_dimensions: int | None = Field(default=None, ge=64, le=3072)
    data_dir: str = "data"
    index_dir: str = "index"
    collection_name: str = "knowledge_base"
    chunk_size: int = Field(default=500, ge=100, le=4000)
    chunk_overlap: int = Field(default=100, ge=0, le=1000)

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
        """Reject an overlap the splitter cannot honour.

        `RecursiveCharacterTextSplitter` raises on `chunk_overlap >=
        chunk_size` only once it starts splitting -- minutes into an
        ingestion run, after the documents are loaded. The same two numbers
        are known at startup.
        """
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError(
                f"chunk_overlap ({self.chunk_overlap}) must be smaller than "
                f"chunk_size ({self.chunk_size})"
            )
        return self


def load_settings() -> Settings:
    """Build `Settings` from the environment and `.env`.

    Returns
    -------
    Settings
        Validated configuration.

    Raises
    ------
    pydantic.ValidationError
        If a required value is missing or out of range.

    Notes
    -----
    `model_validate({})` rather than `Settings()`: the constructor form makes
    mypy report the required `api_key` as a missing argument, and the values
    arrive from the environment rather than from parameters. Silencing that
    with `# type: ignore` would hide the same class of error elsewhere.
    """
    return Settings.model_validate({})
