"""Agent middleware that shapes how a run spends its tool-call budget.

Stage 6's first real evaluation run measured 9 of 12 examples ending without
a report: most spent the whole `max_tool_calls` budget on `web_search` and
`read_url` chains. The two middlewares here are candidate answers to that,
measured against each other through `evals/`.

Neither one decides *what* the agent researches or in which order it calls
its tools -- that stays the model's choice, which is a standing rule of this
project. One caps how many pages a single search may spawn; the other keeps
the opportunity to write a report from being spent on one more page.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

from langchain.agents.middleware import (
    AgentMiddleware,
    ModelRequest,
    ModelResponse,
    ToolCallRequest,
)
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, ToolMessage
from langgraph.types import Command

from prompts import FORCED_REPORT_INSTRUCTION

SEARCH_TOOLS = ("web_search", "knowledge_search")


def _run_tool_call_ids(state: Any) -> list[tuple[str, str | None]]:
    """`(name, id)` of every tool call requested since the last human turn.

    Counting the whole message list instead would break the REPL: `main.py`
    keeps one `thread_id` for a session, so the checkpointed state still
    holds every earlier question's calls, and the second question would look
    like it had already spent the budget.
    """
    messages: Sequence[AnyMessage] = []
    if isinstance(state, dict):
        messages = state.get("messages") or []

    start = 0
    for index, message in enumerate(messages):
        if isinstance(message, HumanMessage):
            start = index + 1

    calls: list[tuple[str, str | None]] = []
    for message in messages[start:]:
        if isinstance(message, AIMessage):
            calls.extend((call["name"], call.get("id")) for call in message.tool_calls)
    return calls


def _tool_name(tool: Any) -> str:
    if isinstance(tool, dict):
        name = tool.get("name")
        return name if isinstance(name, str) else ""
    return getattr(tool, "name", "")


class ReportBudgetMiddleware(AgentMiddleware):
    """Reserve the last calls of a run for writing the report.

    Once fewer than `reserve` calls remain, the model is offered only
    `reserved_tools` on its next turn. It still decides whether to call
    anything and what to put in the report; what it loses is the option to
    spend the last of the budget on one more page.

    Parameters
    ----------
    max_tool_calls : int
        The run's budget, the same number `ToolCallLimitMiddleware` enforces.
    reserve : int
        How many calls at the end of the budget are held back.
    reserved_tools : sequence of str, optional
        Tool names still offered inside the reserve.

    Notes
    -----
    An empty tool list is never bound: if none of `reserved_tools` is
    registered, the request passes through untouched, because a model with
    no tools at all is a worse failure than the one this prevents.
    """

    def __init__(
        self,
        max_tool_calls: int,
        reserve: int,
        reserved_tools: Sequence[str] = ("write_report",),
    ) -> None:
        super().__init__()
        self.max_tool_calls = max_tool_calls
        self.reserve = reserve
        self.reserved_tools = tuple(reserved_tools)

    def wrap_model_call(
        self,
        request: ModelRequest[Any],
        handler: Callable[[ModelRequest[Any]], ModelResponse[Any]],
    ) -> ModelResponse[Any]:
        used = len(_run_tool_call_ids(request.state))
        if self.max_tool_calls - used > self.reserve:
            return handler(request)

        reserved = [
            tool for tool in request.tools if _tool_name(tool) in self.reserved_tools
        ]
        if not reserved:
            return handler(request)
        return handler(request.override(tools=reserved))


class ForcedReportMiddleware(AgentMiddleware):
    """Ask once more for the report when a run is about to end without one.

    When the model answers in prose and no `write_report` call was made in
    this run, the same turn is sent back with `write_report` as the only
    tool and `prompts.FORCED_REPORT_INSTRUCTION` appended. Exactly one extra
    attempt: a model that still answers in prose ends the run, so this can
    never loop.

    Notes
    -----
    Unlike the other two middlewares here, this one does prescribe a step
    rather than only bounding the budget: the project's rule that the model
    chooses the sequence is deliberately relaxed for the deliverable, and for
    nothing else. It still writes nothing itself: the content of the report
    is the model's.

    The instruction is appended to the request only, never to the state. A
    `HumanMessage` written into the conversation would also move the run
    boundary the other two middlewares count from.
    """

    def wrap_model_call(
        self,
        request: ModelRequest[Any],
        handler: Callable[[ModelRequest[Any]], ModelResponse[Any]],
    ) -> ModelResponse[Any]:
        response = handler(request)
        if _requests_a_tool(response) or _wrote_a_report(request.state):
            return response

        reserved = [
            tool for tool in request.tools if _tool_name(tool) == "write_report"
        ]
        if not reserved:
            return response

        return handler(
            request.override(
                messages=[
                    *request.messages,
                    HumanMessage(content=FORCED_REPORT_INSTRUCTION),
                ],
                tools=reserved,
            )
        )


def _requests_a_tool(response: ModelResponse[Any]) -> bool:
    return any(
        isinstance(message, AIMessage) and message.tool_calls
        for message in response.result
    )


def _wrote_a_report(state: Any) -> bool:
    """Whether this run already asked for a report, successful or not.

    A failed `write_report` is deliberately enough to stop the rescue: the
    model saw the error and can retry on its own, and re-asking would push it
    at a tool that just refused.
    """
    return any(name == "write_report" for name, _ in _run_tool_call_ids(state))


class ReadUrlCapMiddleware(AgentMiddleware):
    """Cap how many pages one search may be followed up with.

    Stage 6 saw up to seven `read_url` calls on the results of a single
    `web_search`, which is what exhausted the budget. Past the cap the call
    is answered with an error string instead of being executed -- the same
    shape every tool in `tools.py` uses for a failure, so the model reads it
    and reacts rather than seeing an exception.

    Parameters
    ----------
    max_reads_per_search : int
        Pages that may be opened before the next search.
    """

    def __init__(self, max_reads_per_search: int) -> None:
        super().__init__()
        self.max_reads_per_search = max_reads_per_search

    def wrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], ToolMessage | Command[Any]],
    ) -> ToolMessage | Command[Any]:
        call = request.tool_call
        if call["name"] != "read_url":
            return handler(request)

        if self._reads_since_last_search(request) < self.max_reads_per_search:
            return handler(request)

        return ToolMessage(
            content=(
                f"ERROR: read_url budget spent. You have already opened "
                f"{self.max_reads_per_search} pages since your last search. "
                f"Search again with a different query, or write the report "
                f"with the evidence you already have."
            ),
            tool_call_id=call["id"],
            name="read_url",
            status="error",
        )

    def _reads_since_last_search(self, request: ToolCallRequest) -> int:
        calls = _run_tool_call_ids(request.state)
        call_id = request.tool_call["id"]
        ids = [identifier for _, identifier in calls]
        preceding = calls[: ids.index(call_id)] if call_id in ids else calls

        since_search = 0
        for name, _ in preceding:
            if name in SEARCH_TOOLS:
                since_search = 0
            elif name == "read_url":
                since_search += 1
        return since_search
