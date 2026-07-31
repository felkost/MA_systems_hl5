"""Agent construction.

`config.py` reads and validates configuration, `prompts.py` owns the prompt
text, this module wires them into a graph, and `main.py` drives it.
"""

from __future__ import annotations

from langchain.agents import create_agent
from langchain.agents.middleware import ToolCallLimitMiddleware
from langchain_core.language_models import BaseChatModel
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph.state import CompiledStateGraph

from config import Settings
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
        `settings`; tests pass a scripted model instead, which is the only
        reason this parameter exists.

    Returns
    -------
    CompiledStateGraph
        A compiled graph that calls the model and the tools in a loop until
        the model answers in prose or the tool-call budget runs out.

    Notes
    -----
    The order of tool calls is the model's decision. Nothing here prescribes
    a sequence, and nothing should.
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

    middleware = [
        ToolCallLimitMiddleware(
            run_limit=settings.max_tool_calls,
            exit_behavior="continue",
        )
    ]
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
