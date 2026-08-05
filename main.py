"""Interactive REPL.

Prints every tool call with its arguments and every result as it happens,
then the agent's final answer once, after the stream is finished.
"""

from __future__ import annotations

import io
import json
import sys
from typing import Any, cast
from uuid import uuid4

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langgraph.errors import GraphRecursionError
from langgraph.graph.state import CompiledStateGraph
from openai import OpenAIError
from pydantic import ValidationError

from agent import create_research_agent
from config import Settings, load_settings
from telemetry import TelemetryHandler
from tracing import configure_tracing

MAX_ARGUMENT_LENGTH = 80
MAX_RESULT_PREVIEW = 160

# Emoji markers for the step log. A Windows console on a non-UTF-8 code page
# cannot encode them, and `print` raises instead of dropping them.
UTF8_MARKERS = ("\N{WRENCH} Tool call:", "\N{PAPERCLIP} Result:")
ASCII_MARKERS = ("Tool call:", "Result:")


def configure_console() -> tuple[str, str]:
    """Switch stdout to UTF-8 and return the step-log markers to use.

    Returns
    -------
    tuple of str
        The tool-call marker and the result marker: emoji when the console
        accepted UTF-8, plain ASCII when it did not.
    """
    try:
        # sys.stdout is typed as TextIO, which has no reconfigure. The cast is
        # a no-op at runtime, so the except clause below still catches a
        # stream that really lacks the method.
        cast(io.TextIOWrapper, sys.stdout).reconfigure(
            encoding="utf-8",
            errors="replace",
        )
    except (AttributeError, ValueError):
        return ASCII_MARKERS
    return UTF8_MARKERS


def format_tool_call(name: str, arguments: dict[str, Any], marker: str) -> str:
    """Render one tool call as a single log line."""
    rendered = ", ".join(
        f"{key}={_format_argument(value)}" for key, value in arguments.items()
    )
    return f"{marker} {name}({rendered})"


def _format_argument(value: Any) -> str:
    if not isinstance(value, str):
        return repr(value)
    if len(value) > MAX_ARGUMENT_LENGTH:
        value = f"{value[:MAX_ARGUMENT_LENGTH]}..."
    return json.dumps(value, ensure_ascii=False)


def format_tool_result(content: str, marker: str) -> str:
    """Render one tool result as a single log line.

    Long output is prefixed with its full size before truncation, so a large
    page and a short error line stay easy to tell apart.
    """
    text = " ".join(content.split())
    if not text:
        return f"{marker} (empty)"
    if len(text) <= MAX_RESULT_PREVIEW:
        return f"{marker} {text}"
    return f"{marker} [{len(content)} chars] {text[:MAX_RESULT_PREVIEW]}..."


def format_tracing_notice(settings: Settings, enabled: bool) -> str:
    """Say where this session's traces go, or why they go nowhere."""
    if enabled:
        return f"Tracing: LangSmith project {settings.langsmith_project!r}"
    return (
        "Tracing: off - set LANGSMITH_TRACING=true and LANGSMITH_API_KEY "
        "in .env to record tool calls and prompts"
    )


def build_run_config(
    settings: Settings,
    thread_id: str,
    callbacks: list[BaseCallbackHandler] | None = None,
) -> RunnableConfig:
    """Build the config every turn of one session shares.

    Parameters
    ----------
    settings : Settings
        Validated configuration.
    thread_id : str
        Identifier of the conversation. It must stay the same for the whole
        session. A new value for each question makes the agent lose its
        memory, even with a checkpointer attached.
    callbacks : list of BaseCallbackHandler, optional
        Handlers to attach to every run, such as `TelemetryHandler`. Omitted
        by default so a config without telemetry does not carry an empty key.

    Returns
    -------
    RunnableConfig
        Thread, recursion backstop, and the metadata LangSmith attaches to
        the run and to every tool span under it.
    """
    config: RunnableConfig = {
        "configurable": {"thread_id": thread_id},
        "recursion_limit": settings.recursion_limit,
        "run_name": "research_run",
        "metadata": {
            "model": settings.model_name,
            "prompt_version": settings.prompt_version,
            "max_tool_calls": settings.max_tool_calls,
        },
    }
    if callbacks is not None:
        config["callbacks"] = callbacks
    return config


def stream_answer(
    agent: CompiledStateGraph,
    question: str,
    config: RunnableConfig,
    markers: tuple[str, str],
) -> str | None:
    """Run one turn, logging each step, and return the final answer.

    The answer is returned instead of printed: one turn can produce several
    `AIMessage` updates, and printing each one would repeat the same text.
    """
    call_marker, result_marker = markers
    final_answer: str | None = None

    for chunk in agent.stream(
        {"messages": [("user", question)]},
        config=config,
        stream_mode="updates",
    ):
        model_update = chunk.get("model")
        if isinstance(model_update, dict):
            final_answer = _log_model_update(model_update, call_marker, final_answer)

        tools_update = chunk.get("tools")
        if isinstance(tools_update, dict):
            _log_tool_results(tools_update, result_marker)

    return final_answer


def _log_model_update(
    update: dict[str, Any],
    marker: str,
    final_answer: str | None,
) -> str | None:
    for message in update.get("messages", []):
        if not isinstance(message, AIMessage):
            continue
        for call in message.tool_calls:
            print(format_tool_call(call["name"], call["args"], marker))
        if (
            not message.tool_calls
            and isinstance(message.content, str)
            and message.content.strip()
        ):
            final_answer = message.content
    return final_answer


def _log_tool_results(update: dict[str, Any], marker: str) -> None:
    for message in update.get("messages", []):
        if isinstance(message, ToolMessage) and isinstance(message.content, str):
            print(format_tool_result(message.content, marker))


def main() -> None:
    markers = configure_console()
    print("Research Agent (type 'exit' to quit)")
    print("-" * 40)

    try:
        settings = load_settings()
        tracing_enabled = configure_tracing(settings)
        agent = create_research_agent(settings)
    except ValidationError:
        print("Configuration error: check OPENAI_API_KEY and values in .env.")
        return

    print(format_tracing_notice(settings, tracing_enabled))
    session_id = str(uuid4())
    telemetry_handler = TelemetryHandler(settings, session_id)
    config = build_run_config(settings, session_id, callbacks=[telemetry_handler])

    while True:
        try:
            user_input = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if not user_input:
            continue

        if user_input.lower() in ("exit", "quit"):
            print("Goodbye!")
            break

        try:
            final_answer = stream_answer(agent, user_input, config, markers)
        except OpenAIError:
            print(
                "\nAgent error: OpenAI API request failed. "
                "Check the API key and connection."
            )
            continue
        except GraphRecursionError:
            print(
                "\nAgent error: graph recursion limit reached. "
                "Increase RECURSION_LIMIT in .env, and make sure the agent "
                "has a working stop condition."
            )
            continue
        except KeyboardInterrupt:
            print("\nGoodbye!")
            break

        if final_answer is not None:
            print(f"\nAgent: {final_answer}")


if __name__ == "__main__":
    main()
