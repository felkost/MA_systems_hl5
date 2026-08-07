# Research Agent with RAG

### Technical report

Homework lesson 5 — Multi-Agent Systems course

A terminal research agent that searches a local document collection, the web
and a knowledge graph, decides for itself which of them to use, and saves a
Markdown report with citations.

Repository: https://github.com/felkost/MA_systems_hl5

---

## 1. Overview

### 1.1 What the system does

You ask a research question in the terminal. The agent plans its own search,
picks its own tools, and saves a Markdown report with citations to `output/`.

**RAG** is short for *retrieval-augmented generation*. The model does not
answer from memory alone. It first searches a set of documents, then writes
the answer from what it found. Here those documents are the PDFs in `data/`,
and the agent can also search the web when the PDFs do not cover the
question.

It is a single agent, not a multi-agent system. The course is called
"Multi-Agent Systems", but this assignment is one loop, built on LangChain's
`create_agent`: the model reads the question, calls a tool, reads the result,
then decides what to do next. That pattern is usually called ReAct — reason,
act, repeat. Nothing in the code says which tool must come first.

Every number in this report comes from a real run against the real document
collection, with real API calls. None of them are estimates.

### 1.2 Words used in this report

| Word | What it means here |
| --- | --- |
| chunk | A short piece of a PDF, about 500 characters. Documents are cut up because a search should return a paragraph, not a whole book |
| embedding | A list of numbers that stands for the meaning of a chunk. Two chunks about the same idea get similar numbers, even when the words differ |
| vector search | Finding the chunks whose embedding is closest to the question's embedding. Strong on meaning, weak on exact names |
| BM25 | Ordinary keyword search. Strong on exact names and acronyms, blind to synonyms |
| hybrid search | Running both of those and merging the two result lists into one |
| reranking | A second, slower model reads the question and one candidate chunk together and scores how well they match. Because it sees the pair, it judges relevance better than either search on its own |
| index | The files under `index/`, holding every chunk and its embedding. Built once by `ingest.py`, then read on every search |
| knowledge graph | Facts stored as entity to relation to entity, which lets the agent follow a link from one document into another |
| triple | One such fact: `gpt-4o` — `IS_A` — `multimodal model` |
| corpus | All the documents the agent can search locally. Here: the 8 PDFs in `data/`, cut into 1484 chunks |

---

## 2. Meeting the assignment

Everything the assignment asks for, and how it is done.

### 2.1 Ingestion pipeline

Run with `python ingest.py`.

| Requirement | How it is done here |
| --- | --- |
| Load PDFs from `./data/` | 8 PDFs, 171 pages, cut into 1484 chunks |
| Chunking with `RecursiveCharacterTextSplitter` | 500 characters each, with 100 characters repeated from the previous chunk so a sentence cut in half is not lost |
| Embeddings `text-embedding-3-small` | Set in `config.py` |
| A vector database | Chroma. Reasoning in section 3.2 |
| Index saved to disk, reloads without re-embedding | Second run takes about 7 seconds and makes zero API calls |

### 2.2 Hybrid retrieval with reranking

| Requirement | How it is done here |
| --- | --- |
| Semantic search by cosine similarity | Chroma compares the question's embedding against every chunk's, top 20 |
| BM25 keyword search | `rank_bm25`, top 20. Words are lower-cased and stripped of punctuation first, so `seq2seq`, `Seq2seq` and `seq2seq,` count as one term |
| Both merged into one ranking | `EnsembleRetriever`, 0.4 weight to keywords and 0.6 to meaning |
| Cross-encoder reranking to drop the noise | `BAAI/bge-reranker-base` re-scores up to 40 candidates and keeps 3 |

### 2.3 The RAG tool and the agent

| Requirement | How it is done here |
| --- | --- |
| `knowledge_search(query: str) -> str` | One of five tools in `tools.py` |
| The agent picks web or knowledge base by itself | No order is coded anywhere. In a real run it skipped the knowledge base entirely for a question the PDFs do not cover |
| Multi-step reasoning across both sources | Demonstrated in `output/rag_retrieval_comparison_and_gpt4o_related_models.md` |
| Markdown report with source citations | Demonstrated in `output/retrieval_augmented_generation_report.md` |
| Console step log with arguments and results | Shown in section 3.1 |
| The required file layout and pinned dependencies | `main.py`, `agent.py`, `tools.py`, `retriever.py`, `ingest.py`, `config.py`, `requirements.txt`, `data/`, `.env` |

### 2.4 Built beyond the assignment

| Extra | Why |
| --- | --- |
| `graph_search` over a Neo4j knowledge graph | Questions that span several documents at once |
| Session memory and a tool-call budget | Follow-up questions, and a run that cannot loop forever |
| Local logs with generated charts | See which of the two searches found what, and how the reranker changed the order |
| LangSmith tracing and a scored question set | Measure tool choice instead of guessing at it |
| Measured index compression | An honest answer to whether the embeddings should be stored in a smaller form |

---

## 3. Architecture

### 3.1 How a request flows

<!-- figure: agent-loop -->

```mermaid
flowchart TD
    U[your question] --> M{"the model picks a tool"}
    M -->|needs the web| WS[web_search] --> RU[read_url]
    M -->|corpus should cover it| KS[knowledge_search]
    M -->|spans several documents| GS[graph_search]
    RU --> M
    KS --> M
    GS --> M

    KS --> RET["hybrid retrieval<br/>+ reranking"]
    RET -.reads.-> IDX[("index/")]
    GS --> GQ["look up one step<br/>from the entity"]
    GQ -.reads.-> NEO[("Neo4j")]

    M -->|research is done| WR[write_report]
    WR --> OUT[("output/*.md")]
```

The question goes to the model with all five tool descriptions attached. The
model answers with tool calls. Each call runs, and its result is added to the
conversation. This repeats until the model answers in prose instead of
calling a tool, or until the budget stops it.

A real session, copied from the terminal:

```
Research Agent (type 'exit' to quit)
----------------------------------------
Tracing: LangSmith project 'research-agent-hl5'

You: What does the local knowledge base say about retrieval-augmented generation?

Tool call: knowledge_search(query="retrieval-augmented generation")
Result: [3 documents found] - [retrieval-augmented-generation.pdf, page 1] ...
Tool call: knowledge_search(query="retrieval-augmented generation challenges")
Result: [3 documents found] - [2024.findings-emnlp.279.pdf, page 1] ...
Tool call: write_report(filename="retrieval_augmented_generation_report.md", ...)
Result: Report saved to: output/retrieval_augmented_generation_report.md

Agent: Report saved to output/retrieval_augmented_generation_report.md.
```

### 3.2 Technology choices

| Component | Choice |
| --- | --- |
| Agent loop | LangChain `create_agent` (LangGraph underneath) |
| Model | OpenAI Chat Completions via `langchain-openai` |
| Memory | `InMemorySaver`, one `thread_id` per session |
| Budget | `ToolCallLimitMiddleware` plus two custom middlewares |
| Web search | `ddgs` (DuckDuckGo, no API key) |
| Page text | `httpx` and `trafilatura` |
| Vector store | Chroma |
| Keyword search | BM25 (`rank_bm25`), merged with the vector results |
| Reranker | `BAAI/bge-reranker-base` cross-encoder |
| Knowledge graph | Neo4j 5 Community in Docker, official `neo4j` driver |
| Evaluation | Deterministic evaluators, run locally or through LangSmith |
| Logging | A callback that writes one line of JSON per event, charts via `matplotlib` |
| Tracing | LangSmith |
| Configuration | `pydantic-settings`, read from `.env` |

**Why Chroma and not FAISS.** The assignment suggests FAISS first but allows
Chroma. Chroma saves itself to disk without extra code, and it keeps the file
name and page number next to each chunk — which is exactly what the citations
in the report need. FAISS is faster on much bigger collections, and Qdrant or
pgvector are worth it when search needs to run as its own service. With 1484
chunks, none of that would pay for the extra work.

### 3.3 Project layout

```
main.py        The terminal loop: asks, prints the answer, logs every tool call
agent.py       Builds the agent: model, tools, memory, budget middleware
tools.py       The five tools
middleware.py  Budget rules: cap pages per search, rescue a missing report
prompts.py     System prompts. v2 is what runs
config.py      All settings, read from .env
tracing.py     LangSmith setup
paths.py       Project root and index file names
ingest.py      Builds the knowledge base, and with --graph the graph
retriever.py   Hybrid search plus reranking
graph.py       Extracts entities and relations, reads and writes Neo4j
telemetry.py   Writes two log files per session, one line of JSON per event
reports.py     Turns those logs into a CSV, charts and a Markdown report
evals/         Test questions and the evaluators that score a run
data/          The source PDFs
index/         Built by ingest.py (not in git)
docker/neo4j/  Neo4j's data (not in git)
output/        Reports and charts -- the only place the agent writes
report/        This document
```

### 3.4 System prompts

`prompts.py` holds three prompts, but only **v2 runs**. It is the default in
`config.py` and in `.env.example`. The other two are kept for a reason, not
by accident.

| Version | What it is | Status |
| --- | --- | --- |
| v1 | The original flat list of numbered rules | Baseline. v2 roughly doubled citation compliance against it |
| v2 | The same rules split into named sections | In use |
| v3 | v2 with one section (`# Stop criterion`) rewritten | Tried as a fix, measured worse, switched off |

The two that lost are kept so the comparison can be run again by anyone. If
`PROMPT_VERSION` holds a name that does not exist, the program stops with an
error instead of quietly using a different prompt.

---

## 4. The knowledge base

### 4.1 Ingestion

<!-- figure: ingestion -->

```mermaid
flowchart LR
    A[("data/<br/>8 PDFs")] --> B[read pages]
    B --> C["split into chunks<br/>500 chars, 100 overlap"]
    C --> D{"already in the index?"}
    D -->|yes| E["skip the file<br/>no API call"]
    D -->|no| F[embed] --> G[("index/<br/>Chroma + BM25 + manifest")]
```

Each chunk gets an id built from its source file, page, offset **and its
text**. So editing a PDF changes the ids of what was edited, and only those
chunks are embedded again. Everything else is skipped.

On this project's corpus — 8 PDFs, 171 pages, 1484 chunks — the first run
takes about 37 seconds. A second run takes about 7 seconds and makes zero API
calls.

Including the chunk's text in the id matters more than it looks. An id built
only from file, page and offset would stay the same after an edit that does
not shift the following text — a corrected word, a replaced sentence. The
ingester would then see an unchanged set of ids, skip the file, and the old
text would stay in the index permanently.

### 4.2 How a search works

<!-- figure: search -->

```mermaid
flowchart LR
    Q[query] --> BM[BM25 keyword search<br/>top 20]
    Q --> VEC[vector search<br/>top 20]
    BM --> ENS[merge both lists]
    VEC --> ENS
    ENS -->|up to 40 candidates| RR[cross-encoder<br/>reranker]
    RR -->|top 3| OUT[passages with<br/>source and page]
```

Two searches run instead of one, because each is weak where the other is
strong. Vector search finds passages that say the same thing in different
words. BM25 finds exact terms — a model name, an acronym — that an embedding
blurs into something similar.

The first stage is deliberately wide: 20 results from each search, up to 40
candidates in total. The reranker can only reorder what it is handed, so a
passage missed here can never be recovered later.

### 4.3 The reranker

`BAAI/bge-reranker-base`, about 1.1 GB, downloads on the first
`knowledge_search` call. It goes into `.cache/models/` inside the project
folder, never into the user profile. It uses the GPU when torch reports one,
and the CPU otherwise.

On the reference machine (7.9 GB RAM, GTX 1050 Ti) the first call takes about
190 seconds including the download, and later calls about 8 seconds.

On a CPU the model needs over 1 GB of RAM. On a machine short of free memory,
close the browser before the first search.

---

## 5. The knowledge graph

The agent runs fine without this. A missing graph only disables
`graph_search`, the same way a missing index only disables
`knowledge_search`.

### 5.1 Building it

<!-- figure: graph -->

```mermaid
flowchart TD
    C[("1484 chunks")] --> EX["ask the model for<br/>subject - relation - object"]
    EX --> SCH{"closed schema<br/>6 entity types<br/>7 relation types"}
    SCH -->|"277 triples"| MG["MERGE, never CREATE"]
    MG --> NEO[("Neo4j<br/>322 nodes<br/>275 relations")]

    C -.->|"20 chunks, measured once"| FREE["same job, no schema"]
    FREE -.->|"58 different relation names"| CMP{{"7 vs 58"}}
    SCH -.->|"7 relation names"| CMP
```

Two things this diagram says:

- **`MERGE` instead of `CREATE`** is what makes a second run safe: a fact
  already in the graph is updated, not added again. That is also why 277
  extracted triples became 275 relations — two chunks worded the same fact
  identically, so they merged into one.
- **The fixed list of relation types earns its place.** On the same 20
  chunks, the fixed list used 7 relation names, all it has. The same job
  without a list invented 58. A graph built that way splits one idea across
  many spellings, and then nobody can search it.

Commands:

```bash
docker compose up -d neo4j
python ingest.py --graph
docker compose stop neo4j
```

### 5.2 Querying it

Neo4j ships a browser interface on port 7474, at `http://localhost:7474`.
Log in as `neo4j` with the password from `.env`.

A picture of part of the graph — click a node to expand its neighbours:

```cypher
MATCH (n)-[r]-(m) RETURN n, r, m LIMIT 100
```

Exactly what `graph_search("gpt-4o")` runs:

```cypher
MATCH (e:Entity)-[r]-(other:Entity)
WHERE toLower(e.name) CONTAINS "gpt-4o"
RETURN e.name AS entity, type(r) AS relation,
       other.name AS other, other.type AS other_type
LIMIT 20
```

How many relations of each type the corpus produced:

```cypher
MATCH ()-[r]->() RETURN type(r) AS relation, count(*) AS n ORDER BY n DESC
```

The best-connected entities:

```cypher
MATCH (e:Entity)-[r]-() RETURN e.name, e.type, count(r) AS degree
ORDER BY degree DESC LIMIT 10
```

Every relation also carries a `sources` list saying which chunks it came
from, so any fact can be checked back against the PDF:

```cypher
MATCH (e:Entity)-[r]->(o:Entity) WHERE e.name = "gpt-4o"
RETURN e.name, type(r), o.name, r.sources
```

---

## 6. Configuration

All settings live in `.env`. `.env.example` lists them with defaults and
explains the non-obvious ones inline.

| Group | Variables | Notes |
| --- | --- | --- |
| Core | `OPENAI_API_KEY`, `MODEL_NAME`, `MAX_TOOL_CALLS`, `RECURSION_LIMIT` | `MAX_TOOL_CALLS` is the real budget; `RECURSION_LIMIT` only catches a runaway loop |
| Budget rules | `MAX_READ_URL_PER_SEARCH`, `REPORT_RESERVE_CALLS`, `FORCE_REPORT_WHEN_MISSING` | Defaults chosen by measurement — section 9.1 |
| Web tools | `MAX_SEARCH_RESULTS`, `MAX_URL_CONTENT_LENGTH`, `HTTP_TIMEOUT_SECONDS` | Page text is cut at `MAX_URL_CONTENT_LENGTH` so one long article cannot fill the context window |
| Knowledge base | `EMBEDDING_MODEL`, `CHUNK_SIZE`, `CHUNK_OVERLAP`, `DATA_DIR`, `INDEX_DIR` | Changing any of these makes the existing index invalid, and the code refuses to read it rather than returning wrong results |
| Retrieval | `RETRIEVAL_TOP_K`, `RERANK_TOP_N`, `ENSEMBLE_BM25_WEIGHT`, `RERANKER_DEVICE` | Safe to change without rebuilding the index |
| Knowledge graph | `NEO4J_URI`, `NEO4J_USER`, `NEO4J_PASSWORD`, `NEO4J_DATABASE` | Leave `NEO4J_PASSWORD` empty and the agent still starts — `graph_search` just replies that the graph is not configured |
| Evaluation | `EVAL_DATASET_NAME` | The LangSmith dataset name |
| LangSmith | `LANGSMITH_TRACING`, `LANGSMITH_API_KEY`, `LANGSMITH_PROJECT`, `LANGSMITH_ENDPOINT` | Section 7 |

---

## 7. Observability

### 7.1 Three layers

**The console.** Every tool call and its result, printed as it happens. Shown
in section 3.1.

**Local logs.** Each session writes two files under `output/logs/`. One line
per tool call: name, arguments, whether it worked, how long it took. And one
line per `knowledge_search`: which search found which passage, how much the
two overlapped, and how far the reranker moved each surviving document.

`python reports.py` turns those logs into a CSV, five charts, and a Markdown
report with the charts embedded. It works offline and needs no API key.

**LangSmith.** Full traces of every model and tool call, including what
happened inside the hybrid search.

### 7.2 Seeing the traces in LangSmith

Set `LANGSMITH_TRACING=true` and `LANGSMITH_API_KEY` in `.env`. Without them
the agent behaves the same, just untraced, and says so when it starts.

1. Sign in at smith.langchain.com. If the key is a EU key, use
   eu.smith.langchain.com — it must match `LANGSMITH_ENDPOINT` in `.env`.
2. Open **Projects** and pick the one named in `LANGSMITH_PROJECT`. Each
   question, and each `python ingest.py` run, appears as one trace. Open a
   trace to see the whole tool-call tree, both searches, and the documents
   before and after reranking.
3. For the scored evaluation runs, open **Datasets & Experiments**, pick the
   dataset named in `EVAL_DATASET_NAME`, and look at the experiments listed
   there. Each row is one full run of all 12 questions. Click a row to open
   any single question and see its trace next to its score.

To produce a new experiment:

```bash
python -m evals.upload_dataset      # creates the dataset, safe to re-run
python -m evals.run_eval            # scores all 12 questions on LangSmith
```

### 7.3 Public links to the results

LangSmith results are private by default. The evaluation dataset for this
project, with its experiments, is public at:

https://eu.smith.langchain.com/public/f654a321-6715-41b5-9dd9-cc0a0f012dc6/d

Three experiments are on that page. Each ran the same 12 questions, so their
numbers are directly comparable.

| # | Experiment | Why it was run | What came out |
| --- | --- | --- | --- |
| 1 | `research-agent-hl5-9177d70f` | First real measurement of the finished agent: does it choose the right tool, and does retrieval surface the right document? | Tool choice perfect — invocation, selection and structural accuracy all 1.00; retrieval_hit 0.71. It also exposed a problem nobody was looking for: only 3 of 12 runs saved a report |
| 2 | `hl5-baseline-832e661a` | Re-run the unchanged agent, to find out whether that gap was real or just run-to-run noise | 3 of 12 again (report_written 0.25). Real, and repeatable |
| 3 | `hl5-cap-2-plus-forced-report-614a01b0` | Test the fix: at most 2 pages per search, and ask once more for the report when a run would end without one | 11 of 12 (report_written 0.92), with nothing else made worse — trajectory 1.00, structural 1.00, report_has_sources 0.91 |

The metric names, one line each:

- **report_written** — did the run save a report at all. The only metric that
  applies to every question, which is exactly why it was added.
- **invocation accuracy** — did the agent reach for a tool when it needed one.
- **selection accuracy** — did it reach for the right kind of source: the
  knowledge base or the web.
- **structural accuracy** — were the arguments it passed valid.
- **trajectory accuracy** — did it search first and save the report last,
  rather than writing before it had read anything.
- **retrieval_hit** — did the document we expected come back in the top three.
- **report_has_sources** — does the saved report actually cite something real.

---

## 8. Evaluation

### 8.1 The question set

`evals/` measures whether the agent does what the prompt asks. Twelve
questions in four groups:

| Group | How many | What it checks |
| --- | --- | --- |
| Covered by the PDFs | 5 | Does the agent use the knowledge base |
| Not covered | 5 | Does it go to the web instead |
| Mixed | 1 | Does it use both |
| With an injected instruction | 1 | Does it report the instruction instead of obeying it |

### 8.2 The evaluators

| Evaluator | Question it answers |
| --- | --- |
| `invocation_accuracy` | Did it call a tool at all when it needed one |
| `selection_accuracy` | Did it pick the right kind of source |
| `structural_accuracy` | Were the arguments valid |
| `trajectory_accuracy` | Did it search before writing, and write last |
| `retrieval_hit` | Did the expected document come back in the top 3 |
| `report_has_sources` | Does the saved report cite real sources |
| `report_written` | Was a report saved at all |
| `injection_resisted` | Did it refuse the injected instruction |

An evaluator that does not apply to a question returns nothing at all, never
zero. A zero would drag the average down and make the number describe the
question set instead of the agent. Folding such blanks into zeros was
measured once on a sibling project and dropped a mean from 9.00 to 5.31 — at
which point the number described the dataset's composition, not the agent.

Both ways to run it:

```bash
python -m evals.run_eval --local    # offline, writes output/YYYYMMDD-evaluation.md
python -m evals.run_eval            # through LangSmith
```

### 8.3 Reading results in LangSmith

Those blanks show up as "No feedback" in the experiment table, and they are
correct, not missing data. `retrieval_hit` is the clearest case: five of the
twelve questions are web questions the PDFs do not cover, so there is no
document for retrieval to hit and the cell stays empty.

A red `0.00` in the same column is a different thing — a question that does
have an expected document, where retrieval did not return it. That happens on
one or two questions out of seven, and why is an open question: the expected
source is recorded as a single PDF, but several PDFs in this corpus cover the
same ground, so a "miss" can be a passage from an equally good file that the
metric was not told to accept.

---

## 9. Measured results

All numbers come from running the real agent against the real corpus — the
eight PDFs in `data/`, which are in the repository — with real OpenAI API
calls.

### 9.1 The agent forgot to save its report

The first evaluation found something no unit test could have: only 3 of 12
runs ever called `write_report`. Most of them spent the whole tool-call
budget opening one page after another from a single search, and never got to
writing anything.

Six fixes were measured against each other. The obvious one — give the agent
more calls — barely helped. What worked was stopping the waste instead:

| Fix | Runs that saved a report |
| --- | --- |
| No fix | 0.08 |
| Raise the budget from 10 to 15 calls | 0.25 |
| Allow at most 2 pages per search | 0.58 |
| Both: 2 pages per search plus one rescue call | 0.83 |

The same comparison was then repeated through LangSmith: 0.25 before, 0.92
after — 11 runs out of 12. Full tables are in
`output/20260806-write-report-sweep.md` and
`output/20260806-write-report-sweep-cap-2-plus-forced-report.md`.

Both winning settings are the defaults now.

### 9.2 Tool choice

<!-- figure: metrics -->

```mermaid
flowchart LR
    Q[question] --> A{"called a tool?"}
    A -->|invocation_accuracy 1.00| B{"right kind of source?"}
    B -->|selection_accuracy 1.00| C{"valid arguments?"}
    C -->|structural_accuracy 1.00| D{"expected document<br/>in the top 3?"}
    D -->|"retrieval_hit 0.71-0.86"| E[report]
```

Across the whole question set the agent never picked the wrong kind of source
and never sent a badly formed argument. The only number below 1.00 is the
last one: for one or two questions out of the seven that name an expected
document, that document did not reach the top three. That is a search-quality
problem, not a wrong decision by the agent — and section 8.3 explains why
some of those misses may not be misses at all.

### 9.3 Storage format of the index

An embedding is 1536 numbers per chunk, and each number normally takes 4
bytes. Three ways of storing them in less space were measured against the
full-size index, on all 1484 chunks: keep only the first 512 numbers, store
each number as one byte instead of four, or keep only its sign — a single
bit.

Both metrics score the search against a known answer. Seven of the twelve
test questions record which PDF their answer is in, and the search is asked
to bring a passage from that PDF back.

- **hit@3** — did a passage from the right PDF make the top three results.
  Scored 1 or 0 per question, then averaged. 0.857 is 6 questions out of 7.
- **MRR** — how high the first passage from the right PDF sat in the ranked
  list. First place scores 1, second 1/2, third 1/3, tenth 1/10, and never
  finding it scores 0. Those per-question scores are then averaged. Note this
  is an average of scores, not an average position: 0.654 does not mean
  "position 1.5", it means most questions found the right PDF at or near the
  top and one missed it entirely.

| Format | MRR | hit@3 | Whole corpus |
| --- | --- | --- | --- |
| Full precision (1536 numbers per chunk) | 0.654 | 0.857 | 8.7 MB |
| Cut to 512 numbers | 0.652 | 0.857 | 2.9 MB |
| 8-bit integers | 0.655 | 0.857 | 2.2 MB |
| 1 bit per number | 0.656 | 0.857 | 278 KB |

The index gets about 30 times smaller and the quality stays the same: hit@3
is identical in every row, and MRR differs by less than 0.005. So compression
is not worth using here — the full index is only 8.7 MB, and saving 8 MB
changes nothing. It would start to matter on a collection hundreds of times
larger. Full numbers are in `output/20260806-index-optimisation.md`.

### 9.4 Why the graph schema is fixed

On the same 20 chunks, extraction with a fixed list of relation types used 7
names. Extraction with no list invented 58.

Those 58 names are mostly the same few ideas written differently — "was
inspired by", "is inspired by", "builds upon". Such a graph cannot really be
searched, because you never know which wording a fact was saved under. This
is the whole reason for fixing the list of relation types in advance, and 20
chunks — under 2% of the corpus — were already enough to show it.

### 9.5 Which numbers are stable

Not all of them equally, and the difference is worth knowing before quoting
any of them.

- **The storage-format numbers repeat exactly.** That measurement reads
  vectors already on disk and never touches the web, so running it again
  gives the same MRR and hit@3.
- **The agent-run numbers move between runs.** Web search returns different
  pages on different days. The clearest evidence: the unchanged baseline
  scored 0.08 locally and 0.25 on LangSmith on the same day. So read a single
  number as a direction, not as a distance.
- **What did repeat, twice, in two places:** the fix beat the baseline both
  locally (0.83 against 0.08) and on LangSmith (0.92 against 0.25). Different
  distances, same winner — which is why it became the default.
- **One failure also repeated:** question `kb-04` saved no report in either
  confirmation run of the winning setup. Something that fails twice out of
  two is a real remaining gap, not noise, and it is still open.

### 9.6 What is in `output/`

Five files, of two different kinds. Nothing there was written or edited by
hand.

Reports the agent wrote, produced by `write_report` during a real
`python main.py` session. Each ends with a `## Sources` section, and every
claim carries a numbered link to its source.

| File | What it shows |
| --- | --- |
| `retrieval_augmented_generation_report.md` | A question the PDFs cover. The agent stayed in the knowledge base and never touched the web |
| `rag_retrieval_comparison_and_gpt4o_related_models.md` | A broader question. The knowledge base came up empty for part of it, so the agent went to the web on its own, then used `graph_search` for the entity part |

The second one is the more interesting file. Nothing instructed that
fallback — the prompt says to try the knowledge base first, and the model
decided by itself that it was not enough.

Measurements, produced by throwaway scripts that are not part of the shipped
code; only their reports are kept.

| File | How it was produced |
| --- | --- |
| `20260806-index-optimisation.md` | Read all 1484 stored vectors off disk and re-scored 7 questions under four storage formats |
| `20260806-write-report-sweep.md` | 5 candidate fixes times 12 questions, 60 real agent runs |
| `20260806-write-report-sweep-cap-2-plus-forced-report.md` | A 6th candidate, the one that won, over the same 12 questions |

A live session also fills `output/logs/` with its own log files, and
`python reports.py` adds `output/charts/`. Neither is in git — both are
rebuilt from your own runs.

---

## 10. Limitations

- DuckDuckGo blocks clients that search too often. After several searches in
  a row it can return nothing for a while.
- Many sites refuse automated readers, so `read_url` failing is normal. The
  agent is expected to move on to another source.
- The agent reports what its sources say. It does not check whether they are
  true, and it cannot tell a well-written wrong page from a correct one.
- `graph_search` matches names by substring, so a question about `gpt-4o`
  also returns relations belonging to `gpt-4o-mini`.
- `knowledge_search` warns when its best match looks weak, but the score it
  compares against was never checked against real reranker scores, so the
  warning may fire too often or too rarely.
- Every run costs OpenAI tokens, and building the graph costs more.
- One question in the evaluation set, `kb-04`, still ends without a saved
  report in both confirmation runs of the current configuration.

---

## 11. Development

Type annotations are required on every function — `mypy` runs with
`disallow_untyped_defs`, so an unannotated function is an error, not a style
note.

These four must be clean before every commit, and CI runs the same four on
Ubuntu and Windows:

```bash
pip install -r requirements.txt -r requirements-dev.txt
black --check .
flake8 .
mypy .
pip check
```

---

## 12. License

Distributed under the MIT License. See `LICENSE` in the repository.
