"""LangSmith tracing: what reaches the platform, and what never does.

`Settings` decides, not the ambient environment, and the decision is written
to `os.environ` because that is the only place the LangSmith SDK reads.
"""

from __future__ import annotations

import os
from typing import Any, cast

from langsmith import utils as langsmith_utils
from pydantic import SecretStr

from config import Settings

# The SDK resolves its enable flag as `TRACING_V2` before `TRACING`, across
# both the LANGSMITH and LANGCHAIN namespaces. Writing one name is not the
# same as owning the decision: a leftover `LANGCHAIN_TRACING_V2=true` from
# some other project keeps tracing alive after this code has said no.
TRACING_FLAGS = (
    "LANGSMITH_TRACING",
    "LANGSMITH_TRACING_V2",
    "LANGCHAIN_TRACING",
    "LANGCHAIN_TRACING_V2",
)

_CREDENTIALS = (
    "LANGSMITH_API_KEY",
    "LANGSMITH_ENDPOINT",
    "LANGSMITH_PROJECT",
    "LANGSMITH_WORKSPACE_ID",
)


def configure_tracing(settings: Settings) -> bool:
    """Export the tracing decision and return it.

    Parameters
    ----------
    settings : Settings
        Configuration for this run. `langsmith_tracing` requests tracing;
        `langsmith_api_key` is what makes it possible.

    Returns
    -------
    bool
        Whether tracing is on. `False` when it was requested without a key —
        a refused request is easier to diagnose than a background thread
        failing on every span.

    Notes
    -----
    pydantic-settings parses `.env` without exporting anything, while the
    SDK reads `os.environ` only. Without this copy a valid key living in
    `.env` produces zero traces, in complete silence.

    Real environment variables still outrank `.env` for `Settings` itself,
    so `LANGSMITH_TRACING=false python main.py` disables tracing for one run.
    """
    api_key = settings.langsmith_api_key if settings.langsmith_tracing else None
    enabled = api_key is not None

    for flag in TRACING_FLAGS:
        os.environ[flag] = "true" if enabled else "false"

    if api_key is not None:
        _export_credentials(settings, api_key)
    else:
        for name in _CREDENTIALS:
            os.environ.pop(name, None)

    # Every LangSmith variable is read once per process and cached, so an
    # assignment made after the SDK's first lookup is invisible without this.
    cast(Any, langsmith_utils.get_env_var).cache_clear()
    return enabled


def _export_credentials(settings: Settings, api_key: SecretStr) -> None:
    os.environ["LANGSMITH_API_KEY"] = api_key.get_secret_value()
    os.environ["LANGSMITH_ENDPOINT"] = settings.langsmith_endpoint
    os.environ["LANGSMITH_PROJECT"] = settings.langsmith_project

    # LangSmith sends this as X-Tenant-Id and rejects an organization-scoped
    # key without it. A personal key ignores it.
    workspace_id = settings.langsmith_workspace_id
    if workspace_id:
        os.environ["LANGSMITH_WORKSPACE_ID"] = workspace_id
    else:
        os.environ.pop("LANGSMITH_WORKSPACE_ID", None)
