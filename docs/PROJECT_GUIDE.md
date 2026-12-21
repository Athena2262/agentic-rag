# Agentic RAG: The Complete Project Guide

A plain-English walkthrough of the whole project: what it does, every model it uses, what
each file does, why it was built that way, the problems I hit, and how well it works.
Read it top to bottom once. After that, each section stands on its own when you need to
explain one part.

---

## Contents

1. [The project in one minute](#1-the-project-in-one-minute)
2. [Key ideas you need first](#2-key-ideas-you-need-first)
3. [Every model used, and why](#3-every-model-used-and-why)
4. [The journey of one question](#4-the-journey-of-one-question)
5. [Folder map](#5-folder-map)
6. [Phase 1: Scaffold and configuration](#6-phase-1-scaffold-and-configuration)
7. [Phase 2: Ingestion (getting the knowledge in)](#7-phase-2-ingestion-getting-the-knowledge-in)
8. [Phase 3: Retrieval (finding the right text)](#8-phase-3-retrieval-finding-the-right-text)
9. [Phase 4: The agent (deciding and answering)](#9-phase-4-the-agent-deciding-and-answering)
10. [Phase 5: Evaluation and the UI](#10-phase-5-evaluation-and-the-ui)
11. [Phase 6: Databricks port](#11-phase-6-databricks-port)
12. [Tests](#12-tests)
13. [Problems I hit and how I solved them](#13-problems-i-hit-and-how-i-solved-them)
14. [Results](#14-results)
15. [Likely questions and good answers](#15-likely-questions-and-good-answers)
16. [Commands cheat sheet](#16-commands-cheat-sheet)

---

## 1. The project in one minute

**What it is:** an AI assistant that answers employees' questions about their company, the way
a helpful colleague from HR or IT would, and always shows where the answer came from.

**The knowledge it uses:**
- **Company documents:** GitLab's public employee handbook (policies on leave, expenses,
  security, values and more). GitLab publishes it openly, which makes it a realistic stand-in
  for a company's internal wiki.
- **Company data:** a small *fictional* HR database (employees, departments, time off), for
  questions like "How many people work in Engineering?"

**What makes it "agentic":** a basic chatbot does the same thing every time. This assistant
**decides** what to do with each question:
- **Search the documents** for policy questions ("What should I do if I lose my laptop?")
- **Query the database with SQL** for data questions ("Who is Aisha Chen's manager?")
- **Ask a clarifying question** when the request is too vague ("What's the policy?")

It also **checks its own work**. If the search results aren't good enough, it searches again
with better words. After answering, it checks for invented details and fixes them.

**How good is it:** on a 30-question test set it scored **0.967 correctness** (28 fully
correct, 2 partly correct) and picked the right action (search, SQL or ask) **100%** of the time.

**Tech in one line:** Python · LangGraph (agent) · Chroma + BM25 (search) · Qwen3.8 27B (LLM) ·
MLflow (evaluation) · Streamlit (UI) · Databricks (cloud version).

---

## 2. Key ideas you need first

### RAG (Retrieval-Augmented Generation)
An LLM only knows what it was trained on, and it doesn't know your company's policies. RAG
fixes this in two steps:
1. **Retrieval:** find the few passages of company text that relate to the question.
2. **Generation:** give those passages to the LLM and say "answer using only these."

Think of it as an **open-book exam**: the LLM is the student, retrieval hands it the right
pages, and it must answer from them and cite them.

### Chunks
A handbook page can be thousands of words, which is too much to send for every question and
too broad to match a specific question. So each page is cut into **chunks** (here, up to
about 1,500 characters, roughly one section of a page). Search works at chunk level.

### Embeddings (vector search)
An **embedding model** turns text into a list of numbers (a *vector*) that captures its
*meaning*. Texts with similar meaning get similar vectors, even with different words:
"parental leave" and "time off when my baby is born" land close together. A **vector
database** (Chroma here) stores the vectors of all chunks and quickly finds the ones closest
to the question's vector.

### BM25 (keyword search)
Classic search-engine scoring. A chunk scores high if it contains the question's words,
especially **rare** words (like "1Password" or "SEON"), and it adjusts for chunk length.
Embeddings are good at meaning but weak on exact names, codes and acronyms. BM25 is the
opposite. Using **both** is called **hybrid search**.

### RRF (Reciprocal Rank Fusion)
How the two result lists are merged. Each chunk gets `1 / (60 + its rank)` from each list,
and the scores are added up. A chunk ranked high in *both* lists wins. It uses only rank
positions, so the two searches' very different score scales don't matter.

### Reranker (cross-encoder)
A second, more careful scoring pass. The embedding model looks at the question and each chunk
*separately*. A **cross-encoder** reads the question and a chunk *together* and judges how
well that chunk answers it. That's more accurate but slower, so it's only run on the top ~40
candidates.

### Agent and LangGraph
An **agent** is an LLM program that chooses its own next step instead of following one fixed
path. **LangGraph** is a library for building agents as a **graph**: boxes (*nodes*, each one
step) joined by arrows (*edges*, what happens next). Some arrows depend on a decision
("enough information? → answer; not enough? → search again"), and that's what makes loops
and branches possible.

### Structured output
Instead of free text, the LLM is made to reply in a fixed format (a small JSON object with
named fields). Example: `{"route": "sql"}`. The code can then act on the decision reliably.

### Hallucination and grounding
**Hallucination:** the LLM states something that isn't in the sources (an invented acronym,
number or email). **Grounded:** every claim is backed by the cited sources. This project
checks grounding automatically.

### LLM-as-a-judge
For grading answers automatically, a **different, strong LLM** compares each answer with the
correct reference answer and the sources, then gives a grade. It's like having a teacher
mark the exam.

### Golden set
A fixed list of test questions with known correct answers. It's used to measure quality and
to compare versions fairly, like a unit test for answer quality.

---

## 3. Every model used, and why

| # | Model | Type | Where it runs | What it does here | Why this one |
|---|---|---|---|---|---|
| 1 | **all-MiniLM-L6-v2** | Embedding model (384-number vectors) | Locally on CPU (ONNX, bundled with Chroma) | Turns every chunk and every question into a vector for meaning search | Free, fast, no API key, good quality for English. 3,493 chunks embed in minutes on a laptop |
| 2 | **ms-marco-MiniLM-L-6-v2** (`Xenova/` ONNX build) | Cross-encoder reranker | Locally on CPU (via `fastembed`) | Re-scores the top ~40 search candidates against the question; keeps the best 10 | Trained on Microsoft's MS MARCO search dataset for exactly this job; small enough for CPU |
| 3 | **Qwen3.8 27B** | Large language model (the agent's "brain") | DeepInfra API (`Qwen/Qwen3.8-27B`) or Groq API (`qwen/qwen3.8-27b`) | Routing, query rewriting, grading search results, writing answers, writing SQL, revising | Strong reasoning and instruction-following. It gave the right answer on the trickiest test question, where other models gave an outdated one |
| 4 | **gpt-oss-120b** (OpenAI open-weight model) | Large language model | Groq / DeepInfra API | **The judge** in evaluation: grades correctness and grounding | A *different* and larger model than the agent, so the agent isn't grading its own homework |
| 5 | **databricks-gte-large-en** | Embedding model | Databricks (managed) | Embeds chunks for Databricks Vector Search (Phase 6) | Databricks-hosted, so embedding happens inside the platform |
| 6 | Databricks Foundation Model endpoint (chosen at setup) | LLM | Databricks Model Serving | Replaces Qwen when the whole system runs on Databricks | Which models a workspace offers varies, so the name is a setting |

**Models tried and dropped (good to mention, because it shows judgment):**
- **Llama 3.3 70B (Groq):** the first choice, but Groq removed it.
- **gpt-oss-120b as the agent:** it worked, but on the "company values" question it described
  GitLab's *old, retired* values (CREDIT) instead of the current Operating Principles. Qwen
  handled that conflict correctly, so Qwen became the agent and gpt-oss became the judge.

**Settings on the agent model:**
- `temperature=0`: the most predictable output, which matters for repeatable tests.
- `reasoning_effort=low` (DeepInfra): Qwen "thinks" before answering. With no limit it once
  thought for over 2 minutes without ever answering (see [Problems](#13-problems-i-hit-and-how-i-solved-them)).
- `max_tokens=8000`, `timeout=180s`, `max_retries=6`: safety limits so a run can never hang.

---

## 4. The journey of one question

Example: **"What should I do if I lose my laptop?"**

```
 You ──▶ [1 route] ──docs──▶ [2 search_docs] ──▶ [3 grade] ──enough──▶ [4 answer_docs] ──▶ [5 verify] ──▶ answer + sources
              │                     ▲                │
              │                     └── not enough ──┘  (search again with a better query, max 2 searches)
              ├──sql────▶ [sql_query] ──▶ [answer_sql] ──▶ answer + "HR database" source
              └──clarify▶ [clarify] ──▶ a question back to you
```

1. **route (LLM call 1).** Qwen reads the question and returns a structured decision:
   `route = "docs"`, plus up to 3 rewrites for searching, e.g. *"lost or stolen company
   equipment procedure"*, *"report missing hardware to IT security"*. Employees and handbooks
   use different words, and rewrites bridge that gap.
2. **search_docs (no LLM).** For the question **and** each rewrite: vector search (top 20) +
   BM25 search (top 20). All lists are merged with RRF, the cross-encoder scores every
   candidate against every phrasing (keeping each chunk's best score), and the **top 10**
   survive. The first chunk from each page also gets a 600-character **page intro** attached.
3. **grade (LLM call 2).** Qwen checks whether these 10 excerpts actually answer the question,
   also watching for conflicting or outdated pages and for "see page X" pointers. If not
   enough, it proposes a better query and the agent searches again (at most 2 searches).
4. **answer_docs (LLM call 3).** Qwen writes the answer from the numbered excerpts only, citing
   them like `[1]`, `[5]`.
5. **verify (no LLM, sometimes LLM call 4).** Plain code scans the answer for acronyms, quoted
   names, emails, links and numbers, and checks each one appears in the excerpts. If something
   is missing, Qwen gets **one** chance to revise.

**Result:** *"Email `panic@gitlab.com` right away [1][5]..."*, followed by clickable sources
like *GitLab Internal Acceptable Use Policy › Lost or Stolen Procedures*.

---

## 5. Folder map

```
Agentic RAG/
├── src/
│   ├── config/        settings read from .env (which LLM, keys, paths, Databricks names)
│   ├── ingest/        download → clean → chunk → embed → store          (Phase 2)
│   ├── retrieval/     BM25, RRF, reranker, page context, hybrid search   (Phase 3)
│   ├── agent/         LangGraph graph, prompts, tools, LLM providers     (Phase 4)
│   ├── eval/          golden set, metrics, LLM judge, eval runner        (Phase 5)
│   ├── dbx/           Databricks versions of data, search, SQL           (Phase 6)
│   └── cli.py         the `agentic-rag` command (ingest, ask, eval, ...)
├── app/streamlit_app.py   chat web UI                                    (Phase 5)
├── tests/             one test file per module (87 tests, no internet needed)
├── scripts/sample_questions.py   prints top search results for 10 sample questions
├── docs/              this guide
├── pyproject.toml / uv.lock      dependencies (exact versions locked)
├── .env.example       template of settings, NO real keys (the real .env is never committed)
└── data/ chroma/ models/ mlflow.db   generated locally, never committed
```

---

## 6. Phase 1: Scaffold and configuration

**Goal:** a clean, professional project skeleton before any AI code.

| File | What it does |
|---|---|
| `pyproject.toml` | Project definition: name, Python 3.11, all libraries, the `agentic-rag` command, and the pytest and ruff settings |
| `uv.lock` | Exact version of every library (and their dependencies), so anyone gets an identical setup. **uv** is a very fast Python package manager |
| `.env.example` | A template listing every setting with **empty** secrets. You copy it to `.env` and fill in keys. `.env` is in `.gitignore`, so keys never reach GitHub |
| `.gitignore` | Keeps secrets (`.env`), downloaded data (`data/`), the vector database (`chroma/`), model files (`models/`) and `mlflow.db` out of git |
| `src/config/__init__.py` | A `Settings` class (pydantic-settings) that reads `.env` into typed fields: `llm_provider`, `llm_model`, `judge_model`, API keys, paths, `retrieval_provider`, `sql_provider`, Databricks names. Every other module asks this one place for settings |
| `src/cli.py` | The command-line tool built with **Typer**: `info`, `ingest`, `search`, `seed-hr`, `ask`, `eval`, `dbx-setup`, `dbx-check` |

**Design rule used everywhere:** each external service (LLM, vector store, SQL) sits behind a
small **interface**, so it can be swapped by changing a setting rather than rewriting code.
This is what made switching Groq → DeepInfra → Databricks easy.

---

## 7. Phase 2: Ingestion (getting the knowledge in)

**Goal:** turn the online handbook into searchable chunks.
**Pipeline:** `download → clean → chunk → embed → store`. **Result: 175 pages → 3,493 chunks.**

### `src/ingest/download.py`: fetch the pages
- Uses the **GitLab API** to read the handbook's source repository
  (`gitlab-com/content-sites/handbook`), where every page is a markdown file.
- `DEFAULT_SECTIONS` caps how many pages to take from each area (people-group 40,
  total-rewards 30, company 25, and so on), focused on what employees ask about. Engineering
  was left out: it's huge and mostly irrelevant to HR-style questions.
- `MUST_INCLUDE` forces in key pages that the caps could miss: Operating Principles (GitLab's
  current values), Ownership Mindset and Password Guidelines.
- Skips stub pages under 800 bytes, retries failed downloads, and reuses files already on disk
  so re-runs are fast.

### `src/ingest/clean.py`: remove the noise
Handbook files are written for the Hugo website builder, so they contain things that aren't
content:
- **Front matter** (a YAML header with `title`, `description`): read for the title, then removed.
- **Hugo shortcodes** like `{{< alert >}}`: the tags are dropped and the inner text kept.
- **HTML tags and comments**: removed. Extra blank lines are collapsed.

### `src/ingest/chunk.py`: cut pages into chunks
- **Heading-based chunking:** split at markdown headings (`##`, `###`), because a section is a
  natural unit of meaning ("Parental Leave › Eligibility").
- **Long sections** (over 1,500 characters) are split at paragraph boundaries with a
  **200-character overlap**, so a sentence cut at the edge still appears whole in one chunk.
- **Tiny sections** (under 200 characters) are merged into the next one, so no chunk is too
  small to mean anything.
- **Each chunk starts with its location**, e.g. `Paid Time Off > Parental Leave`. This header
  is embedded with the text, so search "knows" what the chunk is about.
- **Metadata** saved with every chunk: `doc_id` (file path), `title`, `section`, `url` (with
  the `#section` anchor, so citations link to the exact spot), `chunk_index`. The `id` is a
  short hash of the page and position, so re-running gives the same ids.

### `src/ingest/embed.py`: vectors and storage
- `LocalEmbedder`: all-MiniLM-L6-v2 through Chroma's built-in ONNX runtime (CPU, free).
- `ChromaStore`: saves chunks + vectors + metadata in **Chroma** (a local vector database in
  `chroma/`), using **cosine similarity** (compares the direction of the vectors, i.e. meaning).
- Both sit behind interfaces (`Embedder`, `VectorStore`), ready for the Databricks swap.

### `src/ingest/pipeline.py`: runs it all
Runs the steps in order, saves `data/chunks.jsonl` (all chunks as text, handy for inspection
and later used for the Databricks load) and rebuilds the Chroma collection.

**Why no "enrichment"** (LLM-written summaries or keywords per chunk)? The handbook is already
well structured with clear headings, and the heading path in each chunk gives similar
benefit for free. Page intros (Phase 3) covered the remaining gap.

---

## 8. Phase 3: Retrieval (finding the right text)

**Goal:** given a question, return the 10 most useful chunks.

```
question + rewrites ─┬─▶ vector search (top 20 each) ─┐
                     └─▶ BM25 search   (top 20 each) ─┴─▶ RRF merge ─▶ cross-encoder rerank ─▶ top 10 ─▶ + page intros
```

| File | What it does |
|---|---|
| `retrieval/bm25.py` | Keyword index over all chunks (library `rank-bm25`). Custom **tokenizer**: lowercases and also splits mixed tokens, so `1Password` matches both "1password" and "password" |
| `retrieval/fusion.py` | `rrf()`: Reciprocal Rank Fusion with `k=60` (the standard value from the original research paper) |
| `retrieval/rerank.py` | `CrossEncoderReranker` (ms-marco-MiniLM-L-6-v2 via fastembed, saved in `models/`) and a `NoopReranker` for comparisons and tests |
| `retrieval/page_context.py` | `PageSummaries`: remembers the first 600 characters of every page (its intro) and attaches it to the first chunk from that page in the results |
| `retrieval/hybrid.py` | `HybridRetriever` puts it together. `retrieve_multi()` searches with several phrasings, reranks each candidate against **every** phrasing and keeps its **best** score |

**Why rerank against every phrasing?** If a chunk was found through the rewrite "operating
principles", reranking it only against the original "company values" question would score it
low, since it never says "values". Keeping the best score lets each chunk win on the phrasing
that fits it.

**Why page intros?** A chunk is cut out of its page and can miss the page's main point. On the
values question, the key chunk said the old values "live in the principles above", but the
principles were in the page intro. Attaching the intro gives the LLM that context without
sending whole pages. This is a light version of "small-to-big" (parent-child) retrieval.

**Measured improvement (10 sample questions, right page in top 5):**
vector only **5/10** → hybrid + reranker **7/10** → + must-include pages **8/10**.

---

## 9. Phase 4: The agent (deciding and answering)

### `src/agent/graph.py`: the LangGraph agent
- **State:** one shared object passed from step to step: `question`, `route`, `queries`,
  `chunks`, `answer`, `sources`, `steps` (a log of what happened), `sql`, `sql_result`,
  `unsupported`. Because every step writes to `steps`, the UI can show "How I answered".
- **Structured outputs:**
  - `RouteDecision`: `route` (docs / sql / clarify), `search_queries` (up to 3 rewrites),
    `clarifying_question`.
  - `Grade`: `sufficient` (yes/no) and `better_query`.
- **Nodes:** `route`, `search_docs`, `grade`, `answer_docs`, `verify`, `sql_query`,
  `answer_sql`, `clarify` (as described in [section 4](#4-the-journey-of-one-question)).
- **Loop limit:** `MAX_SEARCHES = 2`, so it can't loop forever or burn API calls.
- `cited_sources()`: reads the `[n]` citations in the answer and returns only the sources
  actually cited.
- `extract_sql()`: pulls the query out of the LLM's ```sql code block.
- `build_agent()`: connects the real LLM, retriever and database from settings, local or
  Databricks.

### `src/agent/prompts.py`: the instructions to the LLM
| Prompt | Purpose | Notable rules |
|---|---|---|
| `ROUTER` | Pick docs / sql / clarify and write search rewrites | Includes the HR table descriptions so it knows what SQL can answer |
| `GRADER` | Are the excerpts enough? | Watch for conflicting or outdated pages; follow "see page X" pointers by searching that name |
| `ANSWER_DOCS` | Write the cited answer | Use only the excerpts; copy names exactly; never invent acronyms; give the company-wide policy before country-specific ones |
| `REVISE` | Fix flagged details | Lists exactly which details weren't found in the sources |
| `SQL_WRITER` | Write one SELECT query | Tells it which SQL dialect to write (SQLite or Databricks SQL) and how to match names case-insensitively |
| `ANSWER_SQL` | Turn rows into a sentence | Only state what the result shows |

### `src/agent/tools.py`: the three tools
- `search_docs`: calls the retriever (`TOP_K = 10`).
- `sql_query`: **safety first.** `validate_sql()` allows exactly **one** statement starting
  with `SELECT` or `WITH`, and blocks words like `DELETE`, `DROP`, `UPDATE`, `INSERT`,
  `ATTACH`, `PRAGMA`. The database is also opened **read-only**, so there are two layers of
  protection. Results are capped at 50 rows. If a query fails, the error is fed back to the
  LLM for **one** retry.
- `ask_clarification`: returns the clarifying question to the user.

### `src/agent/hr_db.py`: the fictional HR database
SQLite database with 3 tables: `departments(id, name)`, `employees(id, name, email, title,
department_id, manager_id, country, start_date)`, `pto(employee_id, year, days_taken,
days_planned)`. 60 made-up employees in 8 departments across 10 countries, generated with a
fixed random **seed (42)**, so the data and the test answers are the same every time. None of
it describes real people. `schema_description()` gives the LLM a plain-English table
description in the right SQL dialect.

### `src/agent/verify.py`: the hallucination check
`find_unsupported(answer, sources)` uses plain text matching (**no LLM**, so it can't
hallucinate itself) to find details in the answer that aren't in the sources:
**acronyms**, **quoted phrases**, **emails**, **URLs** and **numbers with 2+ digits**. Common
acronyms (like HR, US, USD or IT) are on an allowed list. It catches *invented details*, not wrong
reasoning, which is why the LLM judge also exists.

**Real example:** the agent once wrote *"contact SEON"*, an acronym that appears nowhere in
the handbook. The check flagged it, and the revision replaced it with the real wording:
*"Engaging the Security Engineer On-Call"*.

### `src/agent/llm.py`: LLM providers behind one interface
- `LLM` interface with just two methods: `complete(system, user) → text` and
  `structured(system, user, schema) → object`.
- `LangChainLLM` wraps any LangChain chat model. `structured()` first tries **tool calling**;
  if the model replies badly, it retries once in **JSON mode** with the schema in the prompt.
  This fixed crashes where Qwen invented a tool that doesn't exist.
- `get_llm()` builds the right client from settings:
  - `groq` → `ChatGroq`
  - `deepinfra` → `ChatOpenAI` pointed at DeepInfra's OpenAI-compatible URL
  - `databricks` → `ChatOpenAI` pointed at the workspace's `/serving-endpoints`

  One client covers two providers because both speak the OpenAI API format.

---

## 10. Phase 5: Evaluation and the UI

### The golden set (`src/eval/golden_set.jsonl`)
30 questions, each with a reference answer, `must_include` keywords, and `expected_docs` (the
handbook pages that should be found):

| Category | Count | Example | Tests that the agent... |
|---|---|---|---|
| docs | 21 | "How do I get reimbursed for business expenses?" | finds and explains policy correctly |
| unanswerable | 1 | "Can I bring my pet to the office?" | says it doesn't know instead of making something up |
| sql | 5 | "How many employees work in Engineering?" (answer: 8) | writes correct SQL |
| clarify | 3 | a vague question | asks instead of guessing |

### `src/eval/metrics.py`: deterministic metrics (plain code, no LLM)
- **route_correct:** did it choose docs / sql / clarify as expected?
- **keyword_hit:** does the answer contain the must-include facts?
- **retrieval hit:** was at least one expected page in the 10 chunks?
- **retrieval recall:** what share of the expected pages was found?
- **MRR (Mean Reciprocal Rank):** `1 / position` of the first correct chunk: 1.0 if it's first,
  0.5 if second. It rewards finding the right page *early*.

### `src/eval/judge.py`: the LLM judge
gpt-oss-120b receives the question, the reference answer, the agent's answer and the excerpts,
and returns:
- **correctness:** `correct` (1), `partial` (0.5) or `incorrect` (0)
- **grounded:** are all claims supported by the excerpts?
- the unsupported claims (if any) and a short reasoning

### `src/eval/run.py`: the runner
- Runs the agent on every question, scores it, and logs everything to **MLflow** (parameters,
  metrics, and a per-question results table).
- **Caching:** each answer and each verdict is saved to `data/eval/...` as soon as it's done.
  If the run stops (rate limit, crash), the next run **resumes** where it stopped and doesn't
  pay for finished questions again. This was essential on Groq's free tier.
- `--retrieval-only` mode scores search alone, with no LLM calls (about a minute, and free).

### MLflow
An open-source tool for tracking experiments. Every eval run is stored (here in `mlflow.db`)
with its settings and scores, so runs can be compared side by side in the MLflow web UI.
Databricks has MLflow built in, which makes Phase 6 natural.

### `app/streamlit_app.py`: the chat UI
Built with **Streamlit** (web apps in pure Python). Features:
- Chat input, plus **example questions** in the sidebar.
- Each answer shows **numbered, clickable sources**.
- A **warning** if the self-check found unsupported details.
- An expandable **"How I answered"** panel: route, searches, grading, the SQL that ran.
- A friendly message when the API rate limit is hit. The agent is loaded once and cached.

---

## 11. Phase 6: Databricks port

**Goal:** show the same system running on an enterprise data platform. Each part can be
switched separately in `.env`, so the move can be made, and checked, one step at a time.

| Part | Local version | Databricks version | Setting |
|---|---|---|---|
| Data | `chunks.jsonl`, SQLite | **Delta tables** in **Unity Catalog** | `agentic-rag dbx-setup` |
| Search | Chroma + BM25 + RRF | **Vector Search** hybrid query (managed GTE embeddings) | `RETRIEVAL_PROVIDER` |
| Reranking, page intros | local | same code, on top of Vector Search | — |
| HR SQL | SQLite | **SQL warehouse** (same read-only check) | `SQL_PROVIDER` |
| LLM | DeepInfra / Groq | **Model Serving** endpoint | `LLM_PROVIDER` |

Databricks terms in brief:
- **Delta table:** Databricks' table format, which keeps a version history of changes.
- **Unity Catalog:** where tables are organized and permissioned.
- **Vector Search:** Databricks' managed vector database. A *Delta Sync index* keeps itself
  in step with a table.
- **SQL warehouse:** compute that runs SQL.
- **Model Serving:** hosts models behind an API.

| File (`src/dbx/`) | What it does |
|---|---|
| `client.py` | Connects with `DATABRICKS_HOST` + `DATABRICKS_TOKEN`; finds a SQL warehouse |
| `sql.py` | `DatabricksSQL`: runs SQL through the Statement Execution API, waits for a sleeping warehouse to start, converts results; as the agent's tool it applies the same SELECT-only check and 50-row cap |
| `load.py` | Uploads chunks + HR tables as files to a Unity Catalog volume, then creates Delta tables with SQL. Turns on **Change Data Feed** for the chunks table (required for Vector Search syncing) |
| `vector_index.py` | Creates the Vector Search endpoint and index, checks its status, and queries it with `query_type="HYBRID"`. Plugs into the existing `HybridRetriever`, so reranking and page intros still apply |

The package is called `dbx`, not `databricks`, because a local folder named `databricks`
would hide the official `databricks` SDK from Python.

**Validation plan** (cheapest first, so problems show up before spending credits):
1. `dbx-check`: row counts match local (3,493 chunks, 60 employees), the index is ready, and a sample search works.
2. Retrieval-only eval on Vector Search vs local (no LLM cost).
3. Full 30-question eval on Databricks vs local.
4. Eval of the deployed endpoint (next step: package the agent with MLflow and deploy it).

Databricks eval answers are cached separately from local ones, and MLflow records which
setup each run used, so the comparison is fair.

---

## 12. Tests

**87 tests**, all running offline in seconds. External services are replaced by **fakes**:
small stand-ins that return scripted answers. So tests need no API key, cost nothing and give
the same result every time.

| Test file | Checks |
|---|---|
| `test_config.py` | settings load correctly |
| `test_download.py`, `test_clean.py`, `test_chunk.py`, `test_pipeline.py` | ingestion: API paging, cleaning rules, chunk sizes, overlap, metadata |
| `test_retrieval.py`, `test_page_context.py` | BM25 tokenizer, RRF math, multi-query reranking, page intros |
| `test_agent.py` | every agent path with a scripted fake LLM: docs, retry loop, SQL, SQL error retry, clarify, unsafe SQL blocked |
| `test_verify.py` | the hallucination check (including the SEON case) |
| `test_llm.py` | JSON-mode fallback, DeepInfra limits, judge settings |
| `test_eval.py` | metrics math, judge scoring, caching and resume |
| `test_app.py` | the Streamlit UI shows sources, warnings and example buttons |
| `test_dbx.py` | Databricks load, SQL runner, Vector Search parsing, all against fake SDK responses |

`ruff` (a fast linter) keeps the code style consistent: `uv run ruff check .`

---

## 13. Problems I hit and how I solved them

These make good interview stories: **problem → cause → fix → result**.

| # | Problem | Cause | Fix | Result |
|---|---|---|---|---|
| 1 | "What are GitLab's values?" answered with old, retired values | Search found the outdated CREDIT page; the current Operating Principles were in another page's intro | Must-include pages, multi-query reranking, page intros, a grader that checks for outdated or conflicting pages, and choosing Qwen | Answered correctly |
| 2 | Answer contained "SEON", an invented acronym | LLM hallucination | Rule-based `verify` step + one revision; a prompt rule against inventing acronyms | Revised to "Engaging the Security Engineer On-Call" |
| 3 | Agent crashed: Qwen called a tool named "Search" that doesn't exist | Unreliable tool calling | JSON-mode fallback in `structured()` | No more crashes |
| 4 | SQL step failed with `tool_use_failed` | Same tool-calling issue | Ask for plain text in a ```sql block, then extract it | Reliable SQL |
| 5 | Model disappeared | Groq removed Llama 3.3 70B | Provider interface: changing the model is one setting | Switched in minutes |
| 6 | Eval kept stopping | Groq free tier: 100 requests and 200,000 tokens per day | Cache every answer and resume; then added DeepInfra as a provider | Full 30-question run completed |
| 7 | Eval hung for 3 hours | No request timeout on the new client | 180-second timeout + retries | Stalls now fail fast |
| 8 | One question timed out on every retry | Qwen reasoned in circles for 150+ seconds (27,000 characters of thinking, no answer) | `reasoning_effort=low` + `max_tokens` cap | 13 seconds, correct answer |
| 9 | The real API key ended up in `.env.example` | Human error | Blanked it; keys live only in `.env` (git-ignored) | No secrets in the repo |

---

## 14. Results

**Retrieval alone** (21 handbook questions, right page in the top 10):

| Hit rate | Recall | MRR |
|---|---|---|
| 0.952 | 0.913 | 0.845 |

**Full agent** (all 30 questions, judged by gpt-oss-120b):

| Correctness | Groundedness | Route accuracy | Keyword hit | Retrieval hit / recall / MRR |
|---|---|---|---|---|
| **0.967** | 0.955 | **1.00** | 0.962 | 1.00 / 0.96 / 0.897 |

- 28 of 30 fully correct, 2 partial. All SQL, clarifying and unanswerable questions handled correctly.
- Retrieval **inside the agent** (hit 1.00) beats retrieval **alone** (0.952): query rewriting
  and the search-again loop recover the page that plain search misses. That's direct evidence
  that the "agentic" part adds value.
- Average latency was about 45 seconds per question, because each question makes 4–6
  sequential LLM calls.

---

## 15. Likely questions and good answers

**Why hybrid search instead of only vector search?**
Embeddings capture meaning but miss exact terms like product names, acronyms and codes. BM25
catches those. On the sample questions, hybrid + reranking found the right page 7/10 times
against 5/10 for vectors alone.

**Why a reranker if you already have hybrid search?**
Hybrid search is fast but rough. The cross-encoder reads the question and chunk together,
which is more accurate. It's too slow to run on all 3,493 chunks, so it only re-scores the
top ~40.

**Why LangGraph instead of a simple chain?**
The flow has branches (docs / sql / clarify) and a loop (search again). LangGraph makes those
explicit and limited (max 2 searches), and the shared state gives a full trace of each step.

**How do you prevent hallucinations?**
Three layers: (1) prompts that require answering only from the excerpts, with citations;
(2) a rule-based check that flags unsupported acronyms, numbers, emails, links and quotes,
followed by one revision; (3) an LLM judge that measures groundedness on the test set.

**How do you stop the SQL tool from damaging data?**
Only a single SELECT/WITH statement is allowed, dangerous keywords are blocked, the database
connection is read-only, and results are capped at 50 rows.

**Why use a different model as the judge?**
A model grading its own answers tends to be lenient. A different, larger model gives a more
independent grade.

**What does "agentic" add, in numbers?**
Retrieval inside the agent reached hit rate 1.00 vs 0.952 for retrieval alone, and route
accuracy was 100%.

**How would this scale in a company?**
That's Phase 6: data in Delta tables with Unity Catalog permissions, managed Vector Search,
models on Model Serving, MLflow for tracking. The code was designed around swappable
interfaces, so that move changes settings, not the agent.

**What would you improve next?**
Run independent steps in parallel to cut latency; use per-user permissions for the HR data;
add conversation memory for follow-up questions; grow the golden set; collect user feedback
in the Databricks Review App.

---

## 16. Commands cheat sheet

```bash
uv sync                                   # install everything
uv run pytest                             # 87 tests
uv run ruff check .                       # lint
uv run agentic-rag info                   # show current settings (no secrets)
uv run agentic-rag ingest                 # download, chunk, embed the handbook
uv run agentic-rag seed-hr                # create the fictional HR database
uv run agentic-rag ask "What should I do if I lose my laptop?"
uv run agentic-rag eval --retrieval-only  # search quality, no LLM cost
uv run agentic-rag eval                   # full agent + judge, resumable
uv run streamlit run app/streamlit_app.py # chat UI in the browser
uv run mlflow ui --backend-store-uri sqlite:///mlflow.db   # browse eval runs
uv run agentic-rag dbx-setup              # Databricks: load tables + build index
uv run agentic-rag dbx-check              # Databricks: validate the setup
```
