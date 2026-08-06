"""Run the agent against `evals/dataset.py` and score every example.

`python -m evals.run_eval` runs through LangSmith `evaluate()`: the dataset
lives on the platform, and every example gets a full trace next to its score
in the Experiments UI. `python -m evals.run_eval --local` runs the same
evaluators offline, against the same dataset, and writes
`output/YYYYMMDD-evaluation.md` instead of uploading anything.

Both paths spend real tokens: each dataset example is one real agent run.
See the plan's stage-6 STOP before running either for real.
"""

from __future__ import annotations

import argparse
import tempfile
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langsmith.evaluation import evaluate

import paths
from agent import create_research_agent
from config import Settings, apply_overrides, load_settings, override_output_dir
from evals.dataset import EXAMPLES, EvalExample
from evals.evaluators import EVALUATORS, AgentRunResult, ToolCallRecord
from evals.langsmith_client import build_langsmith_client

Evaluator = Callable[[AgentRunResult, EvalExample], float | None]


def run_agent_on_example(
    question: str,
    settings: Settings,
    model: BaseChatModel | None = None,
) -> AgentRunResult:
    """Run one agent turn and collect its tool-call trajectory.

    Parameters
    ----------
    question : str
        The example's question, sent as the sole human turn.
    settings : Settings
        `output_dir` decides where `write_report` saves its file; pass one
        already redirected by `override_output_dir` when several examples
        might run at once.
    model : BaseChatModel, optional
        Defaults to a real `ChatOpenAI`, the same as `create_research_agent`.
        Tests pass a scripted fake model instead, to avoid a network call.

    Returns
    -------
    AgentRunResult
        Every tool call made, the final answer, and the saved report's text
        when `write_report` succeeded.
    """
    agent = create_research_agent(settings, model=model)
    config: RunnableConfig = {
        "configurable": {"thread_id": str(uuid4())},
        "recursion_limit": settings.recursion_limit,
    }

    pending: dict[str, tuple[str, dict[str, Any]]] = {}
    tool_calls: list[ToolCallRecord] = []
    final_answer = ""

    for chunk in agent.stream(
        {"messages": [("user", question)]},
        config=config,
        stream_mode="updates",
    ):
        model_update = chunk.get("model")
        if isinstance(model_update, dict):
            final_answer = _record_model_step(model_update, pending, final_answer)

        tools_update = chunk.get("tools")
        if isinstance(tools_update, dict):
            _record_tool_results(tools_update, pending, tool_calls)

    return AgentRunResult(
        tool_calls=tuple(tool_calls),
        final_answer=final_answer,
        report_content=_read_saved_report(tool_calls),
    )


def _record_model_step(
    update: dict[str, Any],
    pending: dict[str, tuple[str, dict[str, Any]]],
    final_answer: str,
) -> str:
    for message in update.get("messages", []):
        if not isinstance(message, AIMessage):
            continue
        for call in message.tool_calls:
            call_id = call["id"]
            if call_id is not None:
                pending[call_id] = (call["name"], call["args"])
        if (
            not message.tool_calls
            and isinstance(message.content, str)
            and message.content.strip()
        ):
            final_answer = message.content
    return final_answer


def _record_tool_results(
    update: dict[str, Any],
    pending: dict[str, tuple[str, dict[str, Any]]],
    tool_calls: list[ToolCallRecord],
) -> None:
    for message in update.get("messages", []):
        if not isinstance(message, ToolMessage):
            continue
        name, args = pending.pop(message.tool_call_id, ("unknown", {}))
        content = (
            message.content
            if isinstance(message.content, str)
            else str(message.content)
        )
        tool_calls.append(ToolCallRecord(name=name, args=args, result=content))


def _read_saved_report(tool_calls: Sequence[ToolCallRecord]) -> str | None:
    """Read back the text `write_report` saved, if it succeeded.

    `evaluators.report_has_sources` needs the saved text, not the
    confirmation string `write_report` returns.
    """
    for call in reversed(tool_calls):
        if call.name == "write_report" and call.result.startswith("Report saved to:"):
            report_path = Path(call.result.removeprefix("Report saved to:").strip())
            if report_path.is_file():
                return report_path.read_text(encoding="utf-8")
    return None


def _run_isolated(
    question: str,
    model: BaseChatModel | None = None,
    overrides: Mapping[str, object] | None = None,
) -> AgentRunResult:
    """Run one example under its own throwaway output directory.

    Concurrent `evaluate()` examples all call `write_report` through the same
    `Settings` unless something isolates them, and a lock would only
    serialise the whole experiment. `override_output_dir` plus
    `copy_context().run(...)` gives each call its own directory and its own
    isolated view of the override instead.

    `overrides` is how one candidate configuration of a sweep differs from
    the next: it is applied to the settings this example runs on, and
    validated on the way, so an impossible combination fails here rather than
    after a run.
    """

    def _run() -> AgentRunResult:
        with tempfile.TemporaryDirectory(prefix="hl5-eval-") as example_dir:
            with override_output_dir(example_dir):
                settings = apply_overrides(load_settings(), overrides or {})
                return run_agent_on_example(question, settings, model=model)

    return copy_context().run(_run)


@dataclass(frozen=True)
class ExampleScore:
    """One example's scores, one entry per registered evaluator."""

    example_id: str
    category: str
    scores: dict[str, float | None]


def evaluate_example(result: AgentRunResult, example: EvalExample) -> ExampleScore:
    """Score one run against every registered evaluator."""
    return ExampleScore(
        example_id=example.id,
        category=example.category,
        scores={name: fn(result, example) for name, fn in EVALUATORS.items()},
    )


def run_local_evaluation(
    model: BaseChatModel | None = None,
    dataset: Sequence[EvalExample] = EXAMPLES,
    overrides: Mapping[str, object] | None = None,
    max_concurrency: int = 1,
) -> list[ExampleScore]:
    """Run every example and score it, offline, with no LangSmith upload.

    Parameters
    ----------
    model : BaseChatModel, optional
        Defaults to a real `ChatOpenAI`. Tests pass a scripted fake.
    dataset : sequence of EvalExample, optional
        Defaults to the whole question set.
    overrides : mapping of str to object, optional
        Settings this run differs from `.env` by -- one candidate
        configuration of a sweep.
    max_concurrency : int, optional
        Examples in flight at once. `1` keeps the suite deterministic; the
        sweep uses the same `2` that `evaluate()` runs with, because a third
        concurrent example would put a second cross-encoder query on a CPU
        that already takes eight seconds over one.

    Returns
    -------
    list of ExampleScore
        One entry per example, in dataset order whatever the concurrency.
    """
    if max_concurrency <= 1:
        results = [
            _run_isolated(example.question, model, overrides) for example in dataset
        ]
    else:
        with ThreadPoolExecutor(max_workers=max_concurrency) as pool:
            results = list(
                pool.map(
                    lambda example: _run_isolated(example.question, model, overrides),
                    dataset,
                )
            )
    return [
        evaluate_example(result, example)
        for result, example in zip(results, dataset, strict=True)
    ]


def render_local_report(scores: Sequence[ExampleScore], now: datetime) -> str:
    """Render one Markdown table of per-example scores and per-metric means.

    A metric's mean is taken over the examples where it applies, never over
    all of them: hl4 measured what folding a `None` into `0` does to a
    mean -- 9.00 dropped to 5.31 -- by folding dataset composition into the
    number instead of the agent.
    """
    metrics = list(EVALUATORS)
    lines = [f"# Evaluation report - {now.date().isoformat()}", ""]

    lines.append("| example | category | " + " | ".join(metrics) + " |")
    lines.append("| --- | --- | " + " | ".join(["---"] * len(metrics)) + " |")
    for score in scores:
        cells = [_format_score(score.scores[metric]) for metric in metrics]
        lines.append(
            f"| {score.example_id} | {score.category} | " + " | ".join(cells) + " |"
        )

    lines += ["", "| metric | mean | n applicable |", "| --- | --- | --- |"]
    for metric in metrics:
        values = _applicable_scores(scores, metric)
        mean = sum(values) / len(values) if values else None
        lines.append(f"| {metric} | {_format_score(mean)} | {len(values)} |")

    return "\n".join(lines) + "\n"


def _applicable_scores(scores: Sequence[ExampleScore], metric: str) -> list[float]:
    """Every non-`None` score recorded for `metric`, in dataset order."""
    values: list[float] = []
    for score in scores:
        value = score.scores[metric]
        if value is not None:
            values.append(value)
    return values


def _format_score(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.2f}"


def write_local_report(
    scores: Sequence[ExampleScore],
    settings: Settings,
    now: datetime | None = None,
) -> Path:
    """Write the local evaluation report under `settings.output_dir`.

    Parameters
    ----------
    now : datetime, optional
        Stamps the filename. Defaults to the current UTC time; passing one
        explicitly keeps the test suite deterministic, as `reports.py` does.
    """
    now = now or datetime.now(timezone.utc)
    output_dir = paths.resolve(settings.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    report_path = output_dir / f"{now.strftime('%Y%m%d')}-evaluation.md"
    report_path.write_text(render_local_report(scores, now), encoding="utf-8")
    return report_path


def _outputs_from_result(result: AgentRunResult) -> dict[str, Any]:
    return {
        "tool_calls": [
            {"name": call.name, "args": call.args, "result": call.result}
            for call in result.tool_calls
        ],
        "final_answer": result.final_answer,
        "report_content": result.report_content,
    }


def _result_from_outputs(outputs: dict[str, Any] | None) -> AgentRunResult:
    outputs = outputs or {}
    return AgentRunResult(
        tool_calls=tuple(
            ToolCallRecord(name=call["name"], args=call["args"], result=call["result"])
            for call in outputs.get("tool_calls", [])
        ),
        final_answer=outputs.get("final_answer", ""),
        report_content=outputs.get("report_content"),
    )


def _example_from_ls(example: Any) -> EvalExample:
    """Reconstruct an `EvalExample` from a LangSmith `Example`.

    `example.inputs`/`example.outputs` are the plain dicts
    `upload_dataset.py` wrote; typed `Any` here rather than
    `langsmith.schemas.Example` because this function's only contract is with
    that dict shape, not with the SDK's own required fields (`id`,
    `dataset_id`, ...), which this project's dataset upload does not control.
    """
    inputs = example.inputs or {}
    outputs = example.outputs or {}
    return EvalExample(
        id=str(getattr(example, "id", "unknown")),
        question=inputs["question"],
        category=outputs["category"],
        expected_tool_kind=outputs.get("expected_tool_kind"),
        expected_source=outputs.get("expected_source"),
        injection_marker=outputs.get("injection_marker"),
    )


def _make_target(
    overrides: Mapping[str, object] | None,
) -> Callable[[dict[str, Any]], dict[str, Any]]:
    """Build the function `evaluate()` calls once per dataset example.

    `overrides` is captured rather than read from `Settings` at call time, so
    an experiment runs the configuration its name claims even when the
    project's defaults have moved on.
    """

    def _target(inputs: dict[str, Any]) -> dict[str, Any]:
        return _outputs_from_result(
            _run_isolated(inputs["question"], overrides=overrides)
        )

    return _target


def _wrap_evaluator(name: str, fn: Evaluator) -> Callable[[Any, Any], dict[str, Any]]:
    """Adapt one local evaluator to `evaluate()`'s `(run, example)` signature.

    Submits `score: None` when `fn` returns `None` rather than omitting the
    key: `EvaluationResult.score` accepts `None`, and LangSmith shows that as
    "not applicable" instead of a failing `0`.
    """

    def _evaluate_run(run: Any, example: Any) -> dict[str, Any]:
        result = _result_from_outputs(run.outputs)
        return {"key": name, "score": fn(result, _example_from_ls(example))}

    _evaluate_run.__name__ = name
    return _evaluate_run


def run_remote_evaluation(
    settings: Settings,
    max_concurrency: int = 2,
    overrides: Mapping[str, object] | None = None,
    experiment_prefix: str = "research-agent-hl5",
) -> Any:
    """Run every evaluator through LangSmith `evaluate()`.

    Every dataset example gets a full trace in the Experiments UI, next to
    its deterministic scores. Costs real tokens, one agent run per example --
    see the plan's stage-6 STOP before calling this for real.

    Parameters
    ----------
    overrides : mapping of str to object, optional
        Settings this experiment differs from `.env` by. Defaults to none,
        which measures whatever the project currently ships.
    experiment_prefix : str, optional
        Names the experiment in the UI. Give each configuration its own, or
        two of them become indistinguishable rows.
    """
    client = build_langsmith_client(settings)
    return evaluate(
        _make_target(overrides),
        data=settings.eval_dataset_name,
        evaluators=[_wrap_evaluator(name, fn) for name, fn in EVALUATORS.items()],
        client=client,
        max_concurrency=max_concurrency,
        experiment_prefix=experiment_prefix,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate tool selection and retrieval quality."
    )
    parser.add_argument(
        "--local",
        action="store_true",
        help="Run offline against evals/dataset.py, with no LangSmith upload.",
    )
    args = parser.parse_args()

    settings = load_settings()
    if args.local:
        scores = run_local_evaluation()
        report_path = write_local_report(scores, settings)
        print(f"Report: {report_path}")
        return

    result = run_remote_evaluation(settings)
    print(f"Experiment: {result.experiment_name}")
    print(f"URL: {result.url}")


if __name__ == "__main__":
    main()
