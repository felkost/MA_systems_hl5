"""Create the LangSmith dataset `evals/dataset.py` describes, once.

`python -m evals.upload_dataset` is idempotent by dataset name: running it
again after the question set changes does nothing, since `has_dataset` only
checks that the dataset exists, not that its examples match. Deleting the
dataset on LangSmith and re-running this script is how a changed question set
reaches the platform.
"""

from __future__ import annotations

from typing import Any

from langsmith import Client

from config import Settings, load_settings
from evals.dataset import EXAMPLES, EvalExample
from evals.langsmith_client import build_langsmith_client

_DESCRIPTION = (
    "Tool selection and retrieval quality questions for the research agent, "
    "read by evals/run_eval.py. Uploaded by evals/upload_dataset.py."
)


def _example_payload(example: EvalExample) -> dict[str, Any]:
    return {
        "inputs": {"question": example.question},
        "outputs": {
            "category": example.category,
            "expected_tool_kind": example.expected_tool_kind,
            "expected_source": example.expected_source,
            "injection_marker": example.injection_marker,
        },
        "metadata": {"id": example.id},
    }


def upload_dataset(settings: Settings, client: Client | None = None) -> str:
    """Create `settings.eval_dataset_name` on LangSmith if it does not exist.

    Parameters
    ----------
    client : langsmith.Client, optional
        Defaults to `build_langsmith_client(settings)`. Passing one lets
        tests avoid a network call.

    Returns
    -------
    str
        The dataset name, unchanged -- a caller prints it to confirm.

    Notes
    -----
    LangSmith tags every example `dataset_split: ["base"]` on its own; that
    field is the platform's, not one this project sets.
    """
    client = client or build_langsmith_client(settings)
    name = settings.eval_dataset_name

    if client.has_dataset(dataset_name=name):
        return name

    client.create_dataset(name, description=_DESCRIPTION)
    client.create_examples(
        dataset_name=name,
        examples=[_example_payload(example) for example in EXAMPLES],
    )
    return name


def main() -> None:
    settings = load_settings()
    name = upload_dataset(settings)
    print(f"Dataset ready: {name}")


if __name__ == "__main__":
    main()
