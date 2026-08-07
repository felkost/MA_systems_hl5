# Research Agent with RAG

Ask a research question in the terminal. The agent plans its own search,
picks its own tools, and saves a Markdown report with citations to `output/`.

**RAG** is short for *retrieval-augmented generation*. The model does not
answer from memory alone. It first searches a set of documents, then writes
the answer from what it found. Here those documents are the PDFs in `data/`,
and the agent can also search the web when the PDFs do not cover the
question.

It is a **single agent**, not a multi-agent system. The course is called
"Multi-Agent Systems", but this assignment is one loop, built on LangChain's
`create_agent`: the model reads the question, calls a tool, reads the result,
then decides what to do next. Nothing in the code says which tool must come
first.

The agent has five tools: `web_search`, `read_url`, `knowledge_search`,
`graph_search` and `write_report`.

## Full documentation

Everything else — architecture, how the hybrid search works, all measured
results, the evaluation set, configuration reference and known limitations —
is in one document:

📄 **[report/research-agent-rag.pdf](report/research-agent-rag.pdf)**

It has a table of contents, numbered sections and page numbers. Start there
if you want to understand the system rather than just run it.

## Installation

You need Python 3.12, an OpenAI API key, and Docker Desktop if you want
`graph_search`.

```bash
git clone https://github.com/felkost/MA_systems_hl5.git
cd MA_systems_hl5
python -m venv .venv
source .venv/Scripts/activate        # Git Bash on Windows
pip install -r requirements.txt
cp .env.example .env
```

On PowerShell activate with `.venv\Scripts\Activate.ps1`; on Linux and macOS
with `source .venv/bin/activate`.

Keep the environment activated for every command below — your prompt should
show `(.venv)`. Without it `python` is the system interpreter, which has none
of these dependencies and fails with `ModuleNotFoundError`. To skip
activation, call the interpreter directly instead:
`.venv/Scripts/python.exe main.py`.

Open `.env` and set `OPENAI_API_KEY`. Everything else already has a working
value; `.env.example` documents every setting.

### Build the knowledge base

```bash
python ingest.py
```

This reads the PDFs in `data/`, cuts them into short pieces, turns each piece
into an embedding, and stores everything under `index/`. On this project's
8 PDFs the first run takes about 37 seconds. A second run takes about 7
seconds and makes zero API calls, because it re-embeds only what changed.

The reranker model (about 1.1 GB) downloads on the first search, into
`.cache/models/` inside this folder — never into your user profile.

> **On a CPU that model needs over 1 GB of RAM.** If your machine is short on
> free memory, close the browser before the first search.

### Optional: CUDA build

`requirements.txt` pins the CPU build of torch, which installs anywhere. With
an NVIDIA GPU, install the CUDA build instead and the reranker moves there by
itself:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu126
```

Pick the version matching your GPU's generation, not the newest one. Older
Pascal cards (GTX 10xx) need a build that still supports them — run
`torch.cuda.get_arch_list()` after installing and look for `sm_61`.

### Optional: the knowledge graph

The agent runs fine without this. A missing graph only disables
`graph_search`, the same way a missing index only disables
`knowledge_search`.

```bash
# Put any password in NEO4J_PASSWORD in .env first -- docker-compose reads it
docker compose up -d neo4j
python ingest.py --graph
```

Neo4j's own browser is then at `http://localhost:7474` (user `neo4j`, the
password from your `.env`). Example queries are in the PDF.

## Usage

```bash
python main.py
```

A real session, copied from the terminal:

```
Research Agent (type 'exit' to quit)
----------------------------------------
Tracing: LangSmith project 'research-agent-hl5'

You: What does the local knowledge base say about retrieval-augmented generation?

🔧 Tool call: knowledge_search(query="retrieval-augmented generation")
📎 Result: [3 documents found] - [retrieval-augmented-generation.pdf, page 1] ...
🔧 Tool call: knowledge_search(query="retrieval-augmented generation challenges")
📎 Result: [3 documents found] - [2024.findings-emnlp.279.pdf, page 1] ...
🔧 Tool call: write_report(filename="retrieval_augmented_generation_report.md", ...)
📎 Result: Report saved to: output/retrieval_augmented_generation_report.md

Agent: Report saved to output/retrieval_augmented_generation_report.md.
```

Type `exit` or `quit` to finish; `Ctrl+C` works too. On a Windows console
that cannot print emoji, the markers fall back to plain `Tool call:` and
`Result:` instead of crashing.

Reports land in `output/`. Two real ones are kept in this repository:

- [`retrieval_augmented_generation_report.md`](output/retrieval_augmented_generation_report.md)
  — a question the PDFs cover, answered from the knowledge base alone.
- [`rag_retrieval_comparison_and_gpt4o_related_models.md`](output/rag_retrieval_comparison_and_gpt4o_related_models.md)
  — a broader question, where the agent went to the web on its own and also
  used `graph_search`.

## Cleaning up

Nothing below is needed to run the agent's web tools.

```bash
# Stop Neo4j, keep the graph
docker compose stop neo4j

# Stop Neo4j and delete the graph (rebuild with `python ingest.py --graph`)
docker compose down -v && rm -rf docker/neo4j

# Delete downloaded models (~1.5 GB)
rm -rf .cache

# Delete the index (rebuild in under a minute with `python ingest.py`)
rm -rf index

# Delete the virtual environment (~4 GB, mostly torch)
rm -rf .venv
```

Quit Docker Desktop from its tray icon when you are done with the graph.

## License

[MIT](LICENSE)
