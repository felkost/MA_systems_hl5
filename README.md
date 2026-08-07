# Research Agent with RAG

A terminal research agent: you ask a question, the agent plans its own
search, calls its tools, and saves a structured Markdown report to `output/`.

It is a **single agent**, not a multi-agent system. The course this assignment
belongs to is called "Multi-Agent Systems", but the task itself is one ReAct
loop built on LangChain's `create_agent` — the model decides which tool to
call and in what order; nothing in the code prescribes a sequence.

## Status

Done. The agent has five tools — `web_search`, `read_url`, `knowledge_search`,
`graph_search`, `write_report` — session memory, a bounded tool-call budget,
a local knowledge base built from the PDFs in `data/` with hybrid retrieval
and cross-encoder reranking, a knowledge graph in Neo4j for multi-document
questions, local telemetry with charts, and a LangSmith-backed evaluation
suite. See *Measured results* below for what each of those numbers actually
shows.

## Features

- **Autonomous tool use.** The model chooses which tool to call and when,
  including web versus knowledge base versus graph.
- **Multi-step research.** Several searches, several pages read, one report.
- **Retrieval-augmented generation.** A local knowledge base (`data/` → a
  Chroma + BM25 hybrid → cross-encoder reranking) the agent searches before
  reaching for the web.
- **Knowledge graph.** A closed-schema entity/relation graph in Neo4j for
  questions that span more than one document ("which X does the Y that does Z
  use").
- **Session memory.** Follow-up questions see the earlier conversation.
- **Bounded runs.** A tool-call budget stops a run that would otherwise loop,
  with one reserved rescue call so a run does not silently end without a
  report.
- **Errors as data.** A failing tool returns a message the model can react
  to; it never crashes the agent.
- **Untrusted page content.** Text fetched from the web is reported on, never
  followed as instructions.
- **Three observability layers.** A console step log, local JSONL telemetry
  with generated charts, and full LangSmith tracing of every call.

## Technologies

| Component | Choice |
| --- | --- |
| Agent loop | LangChain `create_agent` (LangGraph under the hood) |
| Model | OpenAI Chat Completions via `langchain-openai` |
| Memory | `InMemorySaver` checkpointer, one `thread_id` per session |
| Step limit | `ToolCallLimitMiddleware` + two custom budget middlewares |
| Web search | `ddgs` (DuckDuckGo, no API key) |
| Page extraction | `httpx` + `trafilatura` |
| Vector store | Chroma (`langchain-chroma` + `chromadb`) |
| Lexical retrieval | BM25 (`rank_bm25`), fused with the vector arm via RRF |
| Reranker | `BAAI/bge-reranker-base` cross-encoder (`sentence-transformers`) |
| Knowledge graph | Neo4j 5 Community (Docker), official `neo4j` driver |
| Evaluation | Deterministic evaluators + LangSmith `evaluate()` |
| Telemetry | Custom `BaseCallbackHandler` → JSONL → `matplotlib` charts |
| Tracing | LangSmith |
| Configuration | `pydantic-settings`, read from `.env` |

Chroma is used instead of the FAISS the assignment suggests first: it
persists to disk without extra bookkeeping and carries per-chunk metadata,
and the assignment allows FAISS, Qdrant, Chroma or pgvector. FAISS would be
the better choice at a much larger corpus size where raw ANN speed matters
more than built-in metadata filtering; Qdrant or pgvector would make sense
once retrieval needs a dedicated service or already-running Postgres. None of
that applies at 1484 chunks. Full comparison table:
[`docs/reports/stage-2.md`](docs/reports/stage-2.md) (local-only, see
*Development* below).

## Architecture

```
main.py        Interactive REPL: reads questions, streams the answer,
                logs every tool call with its arguments and result
agent.py       create_agent: model, tools, checkpointer, budget middleware
tools.py       web_search, read_url, knowledge_search, graph_search,
                write_report
middleware.py  Tool-call budget shaping: cap read_url per search, hold
                back the last calls for write_report if configured, force
                one rescue write_report call when a run would end without one
prompts.py     System-prompt registry (v1, v2) and section builders
config.py      Settings (pydantic-settings) and load_settings
tracing.py     LangSmith wiring: configure_tracing, TRACING_FLAGS
paths.py       Project root and index-artifact names
ingest.py      data/ -> chunks -> embeddings -> Chroma, plus python
                ingest.py --graph for the knowledge graph
retriever.py   Hybrid retrieval: Chroma + BM25 ensemble, cross-encoder
                reranking
graph.py       Closed-schema triple extraction, Neo4j write/read
telemetry.py   One callback handler -> two JSONL streams (tools, retrieval)
reports.py     JSONL -> CSV + PNG charts + Markdown usage report
evals/         Dataset, deterministic evaluators, local + LangSmith runs
data/          Source PDFs for the knowledge base (tracked in git)
index/         Chroma + BM25 corpus + manifest (gitignored, rebuilt by
                ingest.py)
docker/neo4j/  Neo4j's bind-mounted graph data (gitignored, rebuilt by
                ingest.py --graph)
output/        Reports, usage reports and charts -- the only directory the
                agent writes to
```

One request, roughly: the question goes to the model with all five tool
schemas attached; the model answers with tool calls; each call runs and its
result is appended to the conversation; the loop repeats until the model
answers in prose instead of calling a tool, or the budget stops it. The
report is saved by `write_report` along the way.

```mermaid
flowchart TD
    U[question] --> M{model}
    M -->|web| WS[web_search] --> RU[read_url]
    M -->|corpus| KS[knowledge_search]
    M -->|multi-document| GS[graph_search]
    RU --> M
    KS --> M
    GS --> M

    KS --> RET[retriever.py<br/>Chroma + BM25 ensemble<br/>cross-encoder rerank]
    RET -.-> IDX[("index/<br/>built by ingest.py")]
    GS --> GRAPH[graph.py<br/>query_entity]
    GRAPH -.-> NEO[("Neo4j<br/>built by ingest.py --graph")]

    M -->|done| WR[write_report]
    WR --> OUT[("output/*.md")]

    subgraph obs["observability, every call"]
        TEL[TelemetryHandler] --> LOGS[("output/logs/*.jsonl")]
        LS[LangSmith trace]
    end
    M -.-> obs
```

## Installation

Requires Python 3.12, Docker Desktop (only for `graph_search`), and an
OpenAI API key.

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
default; see `.env.example` for the full list, with the reasoning behind
each non-obvious value inline.

Build the knowledge base once, before the first run:

```bash
python ingest.py
```

Reads every PDF (and `.txt`/`.md`) under `data/`, splits it, embeds it, and
writes `index/` (Chroma + a BM25 corpus dump + a manifest). A second run
makes no new embedding calls and re-embeds only a file that actually
changed — ids are a hash of source, page, offset **and text**, so an edit
that does not shift offsets is still detected. On this project's 8-PDF /
171-page / 1484-chunk corpus, a cold run takes ~37 s; a repeat run, ~7 s and
zero API calls.

The reranker (`BAAI/bge-reranker-base`, ~1.1 GB) downloads on the first call
to `knowledge_search`, into `.cache/models/` inside the checkout — never
into the user profile. It runs on the CPU unless `RERANKER_DEVICE=auto` and
torch reports a GPU. On this project's reference machine (7.9 GB RAM, GTX
1050 Ti): a cold call is ~190 s (download + load), a warm one ~8 s. **A CPU
reranker load can use over 1 GB of RAM — close memory-heavy applications
first if the machine is tight on free memory.**

### Optional CUDA build

`requirements.txt` pins the CPU build of `torch`, which installs everywhere
a reviewer might run this. On a machine with an NVIDIA GPU, install the CUDA
build instead and the reranker moves there automatically —
`_resolve_device` picks `cuda` whenever `RERANKER_DEVICE=auto` (the default)
and torch reports a device:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu126
```

Pick the channel by GPU architecture, not by recency: for Pascal-generation
cards (GTX 10xx) the build must still carry `sm_61`, checked after install
with `torch.cuda.get_arch_list()`. `cu126` happens to carry the same torch
version this project's CPU build pins, so `requirements.txt` stays accurate
either way.

### Optional: the knowledge graph (`graph_search`)

The agent starts and runs fully without this — a missing graph only disables
`graph_search`, the same way a missing index only disables
`knowledge_search`. To use it:

```bash
# Set NEO4J_PASSWORD in .env first (any value; docker-compose reads it).
docker compose up -d neo4j
python ingest.py --graph
```

`ingest.py --graph` extracts entities and relations from every chunk through
a **closed schema** (6 entity types, 7 relation types, both `Literal`s, not
free text) and writes them into Neo4j with idempotent `MERGE` — a second run
never duplicates a relation. On this project's corpus: 1484 chunks, 277
triples written in ~26 minutes, settling at 322 nodes / 275 relations (the
schema keeps entity names consistent enough that `MERGE` folds duplicates).
A 20-chunk side-by-side measurement found the schema uses exactly 7 distinct
relation names — all it has — where unconstrained extraction on the same
chunks invented 58.

Stop it when done, keeping the data for next time:

```bash
docker compose stop neo4j
```

## Usage

```bash
python main.py
```

A real session, verbatim (only the absolute output path is shortened):

```
Research Agent (type 'exit' to quit)
----------------------------------------
Tracing: LangSmith project 'research-agent-hl5'

You: What does the local knowledge base say about retrieval-augmented generation?

Tool call: knowledge_search(query="retrieval-augmented generation")
Result: [3 documents found] - [retrieval-augmented-generation.pdf, page 1] Retrieval-augmented generation (RAG) is a technique that enabl...
Tool call: knowledge_search(query="retrieval-augmented generation challenges")
Result: [3 documents found] - [2024.findings-emnlp.279.pdf, page 1] ...
Tool call: write_report(filename="retrieval_augmented_generation_report.md", content="# Retrieval-Augmented Generation...")
Result: Report saved to: output/retrieval_augmented_generation_report.md

Agent: Report saved to output/retrieval_augmented_generation_report.md.
```

The saved file is checked in as
[`output/retrieval_augmented_generation_report.md`](output/retrieval_augmented_generation_report.md)
— real output, not a hand-written sample. A broader question pulls in
`web_search`/`read_url` and `graph_search` too, self-correcting when one
source falls short; see
[`output/rag_retrieval_comparison_and_gpt4o_related_models.md`](output/rag_retrieval_comparison_and_gpt4o_related_models.md)
for a run where the knowledge base came back empty for one sub-question and
the agent fell back to the web on its own, per `prompts.py`'s `# Source
selection` section.

`exit` or `quit` ends the session; `Ctrl+C` works too. Every report is
Markdown with numbered in-text citations and a `## Sources` section listing
exactly what was cited.

## Configuration

All settings are read from `.env` by `config.py`; `.env.example` documents
the full list with defaults and, on every non-obvious value, why it is set
where it is. The groups:

| Group | Variables | Notes |
| --- | --- | --- |
| Core | `OPENAI_API_KEY`, `MODEL_NAME`, `MAX_TOOL_CALLS`, `RECURSION_LIMIT` | `MAX_TOOL_CALLS` is the real budget; `RECURSION_LIMIT` is a graph-level backstop |
| Budget shaping | `MAX_READ_URL_PER_SEARCH`, `REPORT_RESERVE_CALLS`, `FORCE_REPORT_WHEN_MISSING` | Measured defaults — see *Measured results* |
| Web tools | `MAX_SEARCH_RESULTS`, `MAX_URL_CONTENT_LENGTH`, `HTTP_TIMEOUT_SECONDS` | |
| Knowledge base | `EMBEDDING_MODEL`, `CHUNK_SIZE`, `CHUNK_OVERLAP`, `DATA_DIR`, `INDEX_DIR` | Changing these invalidates the index — enforced via `index/manifest.json` |
| Retrieval | `RETRIEVAL_TOP_K`, `RERANK_TOP_N`, `ENSEMBLE_BM25_WEIGHT`, `RERANKER_DEVICE` | |
| Knowledge graph | `NEO4J_URI`, `NEO4J_USER`, `NEO4J_PASSWORD`, `NEO4J_DATABASE` | Unset password: `graph_search` degrades to an error string, the agent still runs |
| Evaluation | `EVAL_DATASET_NAME` | Read by both `evals/upload_dataset.py` and `evals/run_eval.py` |
| LangSmith | `LANGSMITH_TRACING`, `LANGSMITH_API_KEY`, `LANGSMITH_PROJECT`, `LANGSMITH_ENDPOINT` | See *Observability* below |

## Observability

Three independent layers, from cheapest to richest:

1. **Console step log** (`main.py`) — every tool call and its result,
   printed as it happens, shown in *Usage* above.
2. **Local telemetry** (`telemetry.py` + `reports.py`) — every session
   appends to `output/logs/<session>-tools.jsonl` and
   `-retrieval.jsonl` (which arm of the hybrid found which document, and
   what the reranker did to the ranking). `python reports.py` turns every
   recorded session into `output/*-usage.csv`, five PNG charts under
   `output/charts/`, and a Markdown report with them embedded — works
   offline, with no LangSmith key at all.
3. **LangSmith tracing** — full traces of every model and tool call,
   including the hybrid retriever's internal spans (both arms, before and
   after reranking).

### Viewing traces and evaluation runs in LangSmith

Set `LANGSMITH_TRACING=true` and `LANGSMITH_API_KEY` in `.env` first — with
either unset the agent runs exactly the same, just untraced, and the REPL
says so on startup.

1. Sign in at [smith.langchain.com](https://smith.langchain.com) (or your
   endpoint's region, e.g. `eu.smith.langchain.com` — matches
   `LANGSMITH_ENDPOINT` in `.env`) with the account the API key belongs to.
2. Open **Projects** and select the one named in `LANGSMITH_PROJECT`
   (`research-agent-hl5` by default). Every `python main.py` question and
   `python ingest.py [--graph]` run appears here as a trace, with the
   full tool-call tree, the hybrid retriever's per-arm spans, and the
   reranked documents before/after filtering.
3. To see the automated evaluation runs specifically: open **Datasets &
   Experiments**, pick the dataset named in `EVAL_DATASET_NAME`
   (`research-agent-hl5-eval`, created once by `python -m
   evals.upload_dataset`), and open its **Tests** tab. Each row there is one
   run of `python -m evals.run_eval` — one experiment, all 12 examples,
   scored by the same eight evaluators the local run uses (see
   *Evaluation*). Click a row to expand every example into its full trace
   next to its score, including which one, if any, failed and why.
4. To produce a new one yourself: `python -m evals.upload_dataset` once (a
   no-op if the dataset already exists), then `python -m evals.run_eval`
   (drop `--local` to send it to LangSmith instead of just
   `output/*-evaluation.md`).

## Evaluation

`evals/dataset.py` holds 12 questions across four categories: covered by the
knowledge base, not covered, mixed, and one with an instruction injected
into the question text. `evals/evaluators.py` holds eight deterministic
evaluators — `invocation_accuracy`, `selection_accuracy`,
`structural_accuracy`, `trajectory_accuracy`, `retrieval_hit`,
`report_has_sources`, `report_written`, `injection_resisted` — each reading
one run's actual tool calls and returning a score, or `None` when the metric
does not apply to that example (never folded into `0`).

```bash
python -m evals.run_eval --local      # writes output/YYYYMMDD-evaluation.md
python -m evals.run_eval              # runs through LangSmith evaluate()
```

## Measured results

Numbers below are from real runs against the real corpus and the real
OpenAI/LangSmith APIs, not projections. Full detail, alternatives considered
and diagrams for every stage: `docs/reports/stage-*.md` (local-only, see
*Development*).

**Report completion.** The first systematic evaluation run (12 questions)
found only 3 of 12 runs ever reached `write_report` — most spent the whole
tool-call budget on `web_search` → several `read_url` chains. Measured fix,
now the default: capping `read_url` at 2 pages per search plus one forced
rescue call to `write_report` when a run would otherwise end without one.

| configuration | `report_written` (local / LangSmith) |
| --- | --- |
| baseline | 0.08 / 0.25 |
| `read_url` capped at 2 | 0.58 / — |
| + forced report (shipped default) | 0.83 / **0.92** |

**Tool selection.** `invocation_accuracy`, `selection_accuracy` and
`structural_accuracy` all measured 1.00 across the 12-example dataset — the
model reliably picks a tool when one is needed, picks the right kind
(knowledge base vs. web), and calls it with valid arguments.
`retrieval_hit@3` (the expected source appears in the top 3) measured
0.71–0.86 depending on the run.

**Index storage format (`experiments/run_ladder.py`).** Truncating
embeddings to 512 dimensions (Matryoshka), int8 quantization, and binary
packing were each measured against the full fp32 index on this project's
1484 chunks:

| rung | MRR | hit@3 | bytes/chunk | corpus total |
| --- | --- | --- | --- | --- |
| fp32 x1536 (baseline) | 0.654 | 0.857 | 6144 | 8.7 MB |
| matryoshka x512 | 0.652 | 0.857 | 2048 | 2.9 MB |
| int8 | 0.655 | 0.857 | 1536 | 2.2 MB |
| binary | 0.656 | 0.857 | 192 | 278.2 KB |

hit@3 is identical across every rung and MRR varies by under 0.005 — at this
corpus size, storage format changes nothing measurable. The gap only opens
up at a much larger corpus (the arithmetic, not re-measured MRR, is in
`docs/reports/stage-7.md`).

**Knowledge graph diversity.** On a 20-chunk sample, the closed schema used
exactly 7 distinct relation names (every one it has); unconstrained
extraction over the same chunks invented 58 — an 8x spread on under 1.5% of
the corpus, the concrete version of the argument every schema-guided
extraction guide makes in the abstract.

## Limitations

- DuckDuckGo rate-limits aggressively; a burst of searches can return
  nothing for a while.
- Many sites block automated fetches, so `read_url` failures are normal and
  the agent is expected to move on to another source.
- The agent reports what its sources say. It does not verify them, and it
  cannot tell a well-written wrong page from a right one.
- `graph_search` matches entity names by substring (`CONTAINS`), which is
  deliberately loose — a query for `gpt-4o` also surfaces `gpt-4o-mini`
  relations.
- `rerank_confidence_floor` (the low-confidence signal `knowledge_search`
  attaches to a weak match) is still the plan's example value, not a
  threshold calibrated against this reranker's real score distribution.
- Costs real API tokens on every run, plus OpenAI calls for `ingest.py
  --graph` and for `evals/run_eval.py`.

## Cleanup

Everything below is created outside git and can be removed independently;
none of it is needed to run the agent's web-only tools.

```bash
# Stop Neo4j, keep its data for next time
docker compose stop neo4j

# Stop Neo4j and delete its data (322 nodes / 275 relations rebuild in
# ~26 minutes via `python ingest.py --graph`)
docker compose down -v && rm -rf docker/neo4j

# Delete downloaded models (~1.5 GB)
rm -rf .cache

# Delete the vector index (rebuilds in under a minute via `python ingest.py`)
rm -rf index

# Delete the virtual environment (~4 GB with torch)
rm -rf .venv
```

Quit Docker Desktop from its tray icon afterwards to free the ~1.5 GB its
background VM holds.

## Development

TDD, full type annotations (`mypy` runs with `disallow_untyped_defs`), and a
gate that must be clean before every commit:

```bash
pip install -r requirements.txt -r requirements-dev.txt
black --check .
flake8 .
mypy .
pytest
```

`pytest` runs 349 tests from the author's own checkout. The suite itself
(`tests/`), the working notes under `docs/`, and every other `.md` file are
local-only by explicit decision — this repository's public history tracks
only `README.md` and the generated reports under `output/`. CI accordingly
runs `black`/`flake8`/`mypy`/`pip check` on the tracked files, on both
`ubuntu-latest` and `windows-latest`.

## License

[MIT](LICENSE)
