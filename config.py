"""Configuration read from the environment and `.env`.

Every tunable value lives here. Prompt text lives in `prompts.py`.
"""

from __future__ import annotations

from pydantic import Field, SecretStr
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
