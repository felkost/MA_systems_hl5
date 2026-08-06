"""Agent construction.

`config.py` reads and validates configuration, `prompts.py` owns the prompt
text, this module wires them into a graph, and `main.py` drives it.
"""

from __future__ import annotations

from typing import Any

from langchain.agents import create_agent
from langchain.agents.middleware import AgentMiddleware, ToolCallLimitMiddleware
from langchain_core.language_models import BaseChatModel
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph.state import CompiledStateGraph

from config import Settings
from middleware import (
    ForcedReportMiddleware,
    ReadUrlCapMiddleware,
    ReportBudgetMiddleware,
)
from prompts import build_system_prompt
from tools import TOOLS


def create_research_agent(
    settings: Settings,
    model: BaseChatModel | None = None,
) -> CompiledStateGraph:
    """Create the configured research agent graph.

    Parameters
    ----------
    settings : Settings
        Validated configuration for this session.
    model : BaseChatModel, optional
        Chat model to run on. Defaults to a `ChatOpenAI` built from
        `settings`. Passing a model explicitly allows the graph to be built
        without an API call.

    Returns
    -------
    CompiledStateGraph
        A compiled graph that calls the model and the tools in a loop until
        the model answers in prose or the tool-call budget runs out.

    Notes
    -----
    The order of tool calls is the model's decision; nothing here prescribes
    a sequence. The optional middlewares bound the shape of the budget, not
    the order: one caps how many pages a single search may spawn, the other
    holds back the last calls for `write_report`.
    """
    research_model: BaseChatModel
    if model is None:
        research_model = ChatOpenAI(
            model=settings.model_name,
            api_key=settings.api_key,
            temperature=settings.temperature,
        )
    else:
        research_model = model

    # The forced report gets a slot of its own: without it the rescue call
    # would be blocked by the very limit that caused the run to end without a
    # report, which is the one case it exists for.
    run_limit = settings.max_tool_calls + int(settings.force_report_when_missing)

    middleware: list[AgentMiddleware[Any, Any, Any]] = [
        ToolCallLimitMiddleware(run_limit=run_limit, exit_behavior="continue")
    ]
    if settings.force_report_when_missing:
        middleware.append(ForcedReportMiddleware())
    if settings.max_read_url_per_search is not None:
        middleware.append(ReadUrlCapMiddleware(settings.max_read_url_per_search))
    if settings.report_reserve_calls > 0:
        middleware.append(
            ReportBudgetMiddleware(
                max_tool_calls=settings.max_tool_calls,
                reserve=settings.report_reserve_calls,
            )
        )
    return create_agent(
        model=research_model,
        tools=TOOLS,
        system_prompt=build_system_prompt(
            settings.prompt_version,
            settings.max_tool_calls,
        ),
        checkpointer=InMemorySaver(),
        middleware=middleware,
    )
