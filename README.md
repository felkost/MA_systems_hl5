# Research Agent with RAG

A terminal research agent: you ask a question, the agent plans its own
search, calls its tools, and saves a structured Markdown report to `output/`.

It is a **single agent**, not a multi-agent system. The course this assignment
belongs to is called "Multi-Agent Systems", but the task itself is one ReAct
loop built on LangChain's `create_agent` — the model decides which tool to
call and in what order; nothing in the code prescribes a sequence.

## Status

The web-research agent works today: `web_search`, `read_url` and
`write_report`, with conversation memory across a session.

The retrieval-augmented half — a local knowledge base built from the PDFs in
`data/`, searched through a hybrid of semantic and lexical retrieval with
cross-encoder reranking, and exposed to the agent as a fourth tool — is in
progress. `ingest.py`, `retriever.py` and the `knowledge_search` tool do not
exist yet. This section is updated as they land.

## Features

- **Autonomous tool use.** The model chooses which tool to call and when.
- **Multi-step research.** Several searches, several pages read, one report.
- **Session memory.** Follow-up questions see the earlier conversation.
- **Bounded runs.** A tool-call limit stops an agent that would otherwise
  loop.
- **Errors as data.** A failing tool returns a message the model can react
  to; it never crashes the agent.
- **Untrusted page content.** Text fetched from the web is reported on, never
  followed as instructions.

## Technologies

| Component | Choice |
| --- | --- |
| Agent loop | LangChain `create_agent` (LangGraph under the hood) |
| Model | OpenAI Chat Completions via `langchain-openai` |
| Memory | `InMemorySaver` checkpointer, one `thread_id` per session |
| Step limit | `ToolCallLimitMiddleware` |
| Web search | `ddgs` (DuckDuckGo, no API key) |
| Page extraction | `httpx` + `trafilatura` |
| Configuration | `pydantic-settings`, read from `.env` |
| Vector store *(planned)* | Chroma |
| Reranker *(planned)* | `BAAI/bge-reranker-base` cross-encoder |

Chroma is used instead of the FAISS the assignment suggests first: it
persists to disk without extra bookkeeping and carries per-chunk metadata,
and the assignment allows FAISS, Qdrant, Chroma or pgvector.

## Architecture

```
main.py        Interactive REPL: reads questions, streams the answer,
               logs every tool call
agent.py       create_agent: model, tools, checkpointer, step limit
tools.py       web_search, read_url, write_report
config.py      Settings and the system prompt
data/          Source PDFs for the knowledge base
output/        Reports the agent writes -- the only directory it writes to
```

One request, roughly: the question goes to the model with the tool schemas
attached; the model answers with tool calls; each call runs and its result is
appended to the conversation; the loop repeats until the model answers in
prose instead of calling a tool, or the step limit stops it. The report is
saved by `write_report` along the way.

## Installation

Requires Python 3.12 and an OpenAI API key.

```bash
git clone https://github.com/felkost/MA_systems_hl5.git
cd MA_systems_hl5
python -m venv .venv
.venv/Scripts/activate              # Git Bash on Windows
pip install -r requirements.txt
cp .env.example .env
```

On PowerShell the activation line is `.venv\Scripts\Activate.ps1`; on
Linux/macOS it is `source .venv/bin/activate`.

Then open `.env` and set `OPENAI_API_KEY`. Everything else has a working
default.

## Usage

```bash
python main.py
```

```
Research Agent (type 'exit' to quit)
----------------------------------------

You: Compare BM25 and dense vector search for technical documentation

Tool: web_search
Tool: web_search
Tool: read_url
Tool: read_url
Tool: write_report

Agent: Report saved to output/bm25_vs_dense_search.md. The short version: ...
```

`exit` or `quit` ends the session; `Ctrl+C` works too. Reports land in
`output/` as Markdown.

`example_output/report.md` is a read-only sample of the report format. The
agent never writes there.

## Configuration

All settings are read from `.env` by `config.py`; see `.env.example` for the
full list with defaults.

| Variable | Default | Meaning |
| --- | --- | --- |
| `OPENAI_API_KEY` | — | Required |
| `MODEL_NAME` | `gpt-4o-mini` | Chat model |
| `MAX_TOOL_CALLS` | `10` | Tool-call budget per run |
| `MAX_SEARCH_RESULTS` | `5` | Results per `web_search` |
| `MAX_URL_CONTENT_LENGTH` | `5000` | Characters kept from a page |
| `HTTP_TIMEOUT_SECONDS` | `10` | Per-request timeout |
| `OUTPUT_DIR` | `output` | Where reports are saved |

## Limitations

- DuckDuckGo rate-limits aggressively; a burst of searches can return
  nothing for a while.
- Many sites block automated fetches, so `read_url` failures are normal and
  the agent is expected to move on to another source.
- The agent reports what its sources say. It does not verify them, and it
  cannot tell a well-written wrong page from a right one.
- Costs real API tokens on every run.

## Development

See `CONTRIBUTING.md` for the workflow, code style and the test-driven
approach used here.

```bash
pip install -r requirements.txt -r requirements-dev.txt
black --check .
flake8 .
mypy .
pytest
```

## License

[MIT](LICENSE)
