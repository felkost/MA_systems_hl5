"""The one way this project builds a LangSmith `Client`.

Its own module rather than living in `run_eval.py`: `upload_dataset.py`
needs only this function, and `run_eval.py` pulls in `agent.py` -> `tools.py`
-> `retriever.py` -> `sentence_transformers`/`torch`, a slow import chain for
what the plan calls "pure API calls".
"""

from __future__ import annotations

from langsmith import Client

from config import Settings


def build_langsmith_client(settings: Settings) -> Client:
    """Build a `Client` from `Settings`, never from a bare `Client()`.

    A bare `Client()` reads only `os.environ`, and pydantic-settings parses
    `.env` without exporting anything -- hl4 hit `401 Invalid token` from
    exactly this shortcut: a valid EU key running against the SDK's default
    US endpoint. Not gated on `langsmith_tracing`: uploading a dataset or
    running an experiment is not tracing, and "tracing off" must not become
    an authentication error.

    Raises
    ------
    ValueError
        If no API key is configured -- there is nothing to authenticate with.
    """
    if settings.langsmith_api_key is None:
        raise ValueError("LANGSMITH_API_KEY is not set -- required to reach LangSmith.")
    return Client(
        api_key=settings.langsmith_api_key.get_secret_value(),
        api_url=settings.langsmith_endpoint,
    )
