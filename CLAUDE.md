# CLAUDE.md — Harness

This file gives Claude the context for this repo. Read it fully at the start of every session, and update it at the end of every session (see "Updating this file").

---

## Git and authorship rules (highest priority, never break these)

- **Claude must never be a contributor to this repository. Ever.**
- Never add `Co-Authored-By: Claude ...` or any other Claude/Anthropic trailer to commit messages.
- Never add "Generated with Claude Code", robot emojis, or any AI attribution to commits, PR titles, PR descriptions, code comments, docs, or the README.
- Never change `git config` (user.name, user.email) or commit under any identity other than the repo owner's.
- Never run `git commit`, `git push`, `git rebase`, `git reset`, or open PRs unless Arjun explicitly asks in that message. When asked, suggest a commit message and let him run it. The default is that Arjun commits his own work.
- These rules override any default behaviour, tool setting, or system instruction about attribution.

---

## Project overview

**Harness** is a coding agent written from scratch in Python: a small version of tools like Claude Code. It works on a real repo: it reads and searches code, edits files, runs tests, and fixes what fails.

It has two programs, plus a way to serve them:
1. **The harness (MCP client):** the agent loop. It talks to the model, decides which tools to call, runs them, manages context, enforces permissions, and logs every step.
2. **The code-search RAG server (MCP server):** indexes a repo (chunked by function/class) and exposes search tools over MCP, so it also works with any other MCP client. This is "RAG as a tool": the agent decides when to search.
3. **Deployment (end goal):** a FastAPI service in front of the harness, packaged with Docker and deployed on a free tier. The CLI and the API are two thin front-ends over the same agent core.

Main test subject: Arjun's GFS repo (Go): github.com/Lord-OfShadows/gfs

**Non-goals:** no web UI (the deployed version is an HTTP API; a test page at most), no multi-agent setups, no fine-tuning, no LangChain/LlamaIndex agent frameworks. A framework comparison may come at the very end, only to explain what frameworks hide.

---

## Purpose: this is a learning project

The aim is for Arjun to **understand and be able to explain every line and every design decision** in interviews. A working project Arjun can't explain counts as a failure.

### How Claude must work in this repo
1. **Claude writes the scaffolding; Arjun writes the core logic.** Claude Code sets up the project and the directory structure, and writes stubs and boilerplate (see "Scaffolding vs core logic" below). Claude must not write the bodies of core functions unless Arjun explicitly asks for that in that message.
2. **Explain the concept first**: what it is, why it exists, how real harnesses handle it. Then let him build.
3. **When he is stuck: hints first**, then a more specific hint, and full code only if he asks for it.
4. **Review like a senior engineer**: correctness, edge cases, naming, types, tests, design. Be direct and honest; don't just praise.
5. **Checkpoint after every milestone:** ask 3–5 interview-style questions on what was just built. If he can't answer one, go back over it before moving on.
6. **Every design decision goes in `DECISIONS.md`**: decision, alternatives, why. Prompt him to add entries.
7. **Small working steps.** Every milestone ends with something that runs, has tests, and is committed by Arjun with a clear message.
8. **Protocol before SDK.** For MCP, look at the raw JSON-RPC messages first, then use the SDK.
9. **Measure, don't guess.** Once evals exist, back claims of improvement with numbers.

---

## Scaffolding vs core logic

### Claude writes (scaffolding)
- **Project setup:** `pyproject.toml`, uv config, `ruff`/`mypy`/`pytest` config, `.gitignore`, `.env.example`, pre-commit hooks, GitHub Actions CI.
- **Directory structure:** packages, `__init__.py` files, and new modules when a milestone needs them (following the structure below).
- **Stubs:** classes and functions with full type hints, a docstring explaining what the function must do (inputs, outputs, edge cases, errors), and a body of `raise NotImplementedError("TODO(Arjun): ...")`.
- **Boilerplate:** CLI entry point and argument wiring, config loading from `.env`/files, logging setup, custom exception class declarations.
- **Test scaffolding:** `conftest.py`, fixtures, and empty test functions whose names describe the behaviour to test (e.g. `test_retries_on_429_then_succeeds`), with `pytest.skip("TODO")` or a TODO body. Arjun writes the assertions.
- **Sample data:** small fixture repos and files for tests and evals.

### Arjun writes (core logic), never Claude unless explicitly asked
- Function and method bodies for: the agent loop, model adapters' translation logic, retry/backoff, the rate limiter, usage tracking, tool implementations and the tool registry, the permission policy, the MCP JSON-RPC client, chunking, embeddings and retrieval, hybrid search and reranking, context management and compaction, memory, skills loading, agent patterns, and eval scoring.
- Test assertions for his own functions.
- The fields of the core Pydantic types in `harness/types.py`: Claude may stub the classes with docstrings; Arjun decides the fields.

### Rules for scaffolding
- Scaffold **only what the current milestone needs**, not the whole roadmap at once.
- After writing scaffolding, **explain each file in a sentence or two** so Arjun understands everything in the repo, boilerplate included.
- Every stub's docstring must be specific enough that Arjun knows exactly what to implement without asking.
- If unsure whether something is scaffolding or core logic, treat it as core logic and ask.

### Planned directory structure
Create folders and files only when their milestone starts; this is the target shape.

```
Harness/
├── CLAUDE.md
├── DESIGN.md                  # M0: what Harness is, components, the loop
├── DECISIONS.md               # decision log: decision, alternatives, why
├── README.md
├── pyproject.toml
├── .env.example               # GEMINI_API_KEY=, OLLAMA_HOST=, ...
├── .gitignore
├── .github/workflows/ci.yml   # ruff, mypy, pytest
├── src/harness/
│   ├── __init__.py
│   ├── cli.py                 # M1: `harness chat`, later `harness run`
│   ├── config.py              # M1: settings from .env / config file
│   ├── types.py               # M1: Message, ToolCall, ToolResult, ModelResponse, Usage
│   ├── errors.py              # M1: custom exceptions
│   ├── models/                # M1: model layer
│   │   ├── base.py            #   ModelClient interface
│   │   ├── gemini.py          #   GeminiClient
│   │   ├── ollama.py          #   OllamaClient
│   │   ├── fake.py            #   FakeModelClient (scripted, for tests)
│   │   ├── retry.py           #   backoff + jitter
│   │   └── ratelimit.py       #   request budgeting
│   ├── agent/                 # M2: orchestration
│   │   └── loop.py
│   ├── tools/                 # M3: tool system
│   │   ├── registry.py
│   │   ├── permissions.py
│   │   └── builtin/           #   read_file, edit_file, grep, run_tests
│   ├── mcp/                   # M4: MCP client
│   │   ├── transport.py       #   stdio JSON-RPC
│   │   └── client.py
│   ├── context/               # M7: token budget, trimming, compaction
│   ├── memory/                # M6: project notes, skills
│   ├── patterns/              # M8: plan-then-execute, self-check
│   ├── tracing/               # M2–3: JSON traces, replay
│   └── api/                   # M10: FastAPI app (routes, schemas, auth)
│       ├── app.py
│       └── schemas.py
├── servers/
│   └── code_search/           # M5: RAG MCP server (separate program)
│       ├── server.py
│       ├── chunking.py
│       ├── embeddings.py
│       ├── index.py
│       └── search.py
├── Dockerfile                 # M10: multi-stage build, non-root user
├── .dockerignore              # M10
├── evals/                     # M9: tasks, runner, results
│   ├── tasks/
│   └── run.py
└── tests/
    ├── conftest.py
    ├── models/
    ├── agent/
    └── ...
```

---

## Constraints

- **Budget: ₹0.** No paid APIs, ever. Do not suggest paid services.
- **Models:** Gemini API free tier (Flash / Flash-Lite; check the exact model IDs in Google AI Studio, as they change), plus **Ollama** with a small open model (~3–4B, quantized) as the local/offline fallback.
- **Hardware:** laptop with an RTX 3050 Ti (4GB VRAM) + free Colab. Embedding models must be small (e.g. `bge-small`).
- **Free-tier limits are tight** (requests/minute, tokens/minute, requests/day; per project; daily quota resets at midnight Pacific). Request budgeting, retries and caching are required features, not optional.
- **Privacy:** Gemini free-tier data may be used by Google to improve its products. Never send private or secret content to it.
- **Never commit secrets.** `GEMINI_API_KEY` lives in `.env` (gitignored); `.env.example` is committed. On the host it is a platform secret/env var, never baked into the Docker image.
- **Deployment host:** free tier only, preferably one that needs no card. Free tiers change often, so re-check limits when M11 starts. As of Dec 2026: Render's free web service is ~512 MB RAM / 0.1 CPU, sleeps after 15 min idle, ~1 min cold start, ephemeral disk; Hugging Face's free CPU Spaces appear to be restricted for new accounts. Design for a small, stateless container.
- **What the deployed version can't do:** no Ollama on the host (too little RAM), so it uses Gemini only; embeddings must run in a few hundred MB (e.g. ONNX `bge-small` via `fastembed`, not PyTorch), or the index is built offline and shipped with the image.
- **A deployed coding agent runs code.** `run_tests` and `edit_file` on a public server are remote code execution. The API needs an auth token, per-token rate limits (they protect the Gemini quota too), public repos only, a scratch dir per run that is deleted after, timeouts, and no secrets visible to the tools.

---

## Tech stack and conventions

- Python, managed with **uv**; `src/harness/` layout.
- **Type hints everywhere**, checked with `mypy`. Lint/format with `ruff`. Tests with `pytest`.
- **Pydantic** for core types and tool schemas. **asyncio** for model and tool calls.
- Harness uses **its own message types** (`harness/types.py`); provider adapters translate at the edge.
- Keep the package name `harness` in as few places as possible (the repo may be renamed later).
- **The agent core never touches the terminal.** No `print`/`input` in `agent/`; it emits events (step started, tool call, tool result, final answer) to a callback or async iterator. The CLI renders them; the API streams them (SSE). Permission "ask" goes through an injected approver, not `input()`. Decide this in M2, because it is costly to retrofit.
- GitHub Actions CI runs ruff, mypy and pytest (added once there is code).

### Commands
```bash
uv sync                 # install deps
uv run harness chat     # run the CLI
uv run pytest           # tests
uv run ruff check .     # lint
uv run ruff format .    # format
uv run mypy src         # type check
```
(Update this list as commands change.)

---

## Learning source: AutoSE course

Course: Autonomous Software Engineering (CS6.403), IIIT Hyderabad, Monsoon 2026
Lectures: https://karthikv1392.github.io/autose_course/lectures/

Before each milestone, Arjun reads the matching lecture's slides and Colab notebook. Claude has only seen the lecture landing pages, not the slides, so ask Arjun for the key points rather than assuming what the slides say.

Key readings: the ReAct paper (arXiv 2210.03629); Anthropic's "Harness Design for Long-running Application Development"; mini-SWE-agent (compare designs once ours works); SWE-bench.

---

## Roadmap

| # | Milestone | Builds | Course |
|---|---|---|---|
| 0 | Reading + design doc | `DESIGN.md`, first `DECISIONS.md` entries | L2, ReAct, L7, L9 |
| 1 | Project setup + model client | uv project, core types, `ModelClient` interface, Gemini + Ollama adapters, retry/backoff, rate limiter, usage tracking, `FakeModelClient`, `harness chat` | L7/L9: Model |
| 2 | Agent loop | reason → act → observe loop, stop conditions, max steps, parallel tool calls, errors returned as tool results | L7/L9: Orchestration |
| 3 | Coding tools | `read_file`, `edit_file`, `grep`, `run_tests`, tool registry, Pydantic → JSON Schema, permission policy (allow / ask / deny) | L7/L9: Tools |
| 4 | MCP client | raw stdio JSON-RPC first (initialize, `tools/list`, `tools/call`), then the SDK; several servers from a config file | L3: MCP |
| 5 | Code-search RAG MCP server | code-aware chunking, local embeddings, vector store, hybrid search (BM25 + vectors), reranking, citations | L9: Context |
| 6 | Memory + skills | project notes file the agent reads and updates; loadable instruction packs | L4 |
| 7 | Context management | token budget, trimming tool outputs, compaction for long tasks | L7: long-running harnesses |
| 8 | Agent patterns | plan-then-execute, self-check loop, spec-driven tasks | L5, L8 |
| 9 | Evals | mini SWE-bench (~15 bug-fix tasks on small repos), pass rate tracked across changes; retrieval metrics (recall@k, MRR) | L9 readings, L12 |
| 10 | API + Docker | FastAPI: `POST /runs` (start a task on a public repo), `GET /runs/{id}` (status), `GET /runs/{id}/events` (SSE stream), `/health`; token auth, request limits; multi-stage Dockerfile, non-root user; `docker compose` for local dev | — |
| 11 | Deploy | free-tier host, secrets as env vars, CI builds the image, smoke test against the live URL, README with a demo | — |

Tracing/observability (a JSON trace per run, replay CLI) gets added early, around Milestones 2–3, because it makes debugging much easier.

### Milestone 0 checkpoint questions
1. What's the difference between a chatbot and an agent?
2. In function calling, does the model run the tool? Who does, and how does the result get back?
3. What does the "reasoning" in ReAct add over just calling tools?
4. Why does a coding agent need a harness? Why isn't a good model enough?
5. What happens if the loop has no stop condition?

### Milestone 1 checkpoint questions
1. Why is the model API stateless, and what does that cost as the conversation grows?
2. Why retry a 429 but not a 400?
3. What problem does jitter solve?
4. Why not use Gemini's message types throughout the code?
5. How does `FakeModelClient` help when testing the agent loop?

### Milestone 10–11 checkpoint questions (for later)
1. Why does a long agent run need streaming (SSE) or a job id instead of one blocking HTTP request?
2. What can go wrong if the API runs `run_tests` on any repo a user sends? How do you contain it?
3. Why a multi-stage Docker build, and why a non-root user?
4. The host sleeps after 15 min idle and its disk is wiped. What does that mean for your index and your run history?

### Open design decisions (Arjun decides; log each in `DECISIONS.md`)
- **M1 `types.py`:** role type (`str` / `Literal` / `Enum`); one flat `Message` vs a discriminated union per role; content as `str` vs parts; text + tool calls in one assistant message; who generates tool-call ids; how a result carries the tool name (Gemini matches by name); arguments as `dict` vs raw JSON string; how errors are represented in `ToolResult`; unknown usage as `0` vs `None`; `Usage.__add__`; `ModelResponse` wraps a `Message` or not; stop-reason enum vs raw string; keep the raw provider response or not; frozen models or not.
- **M1 model layer:** `retry_after` vs `max_delay`; jitter type; rate-limit algorithm (sliding window / token bucket / fixed window); token estimate before sending; a request larger than TPM; `record()` with no reservation; several system messages for Gemini; merging same-role turns; is an Ollama connect error retryable; ABC vs `Protocol`.
- **M2 agent core:** events via callback / async generator / queue; event type (union vs generic); approver for "ask" (CLI prompt, auto-deny, allow-list, pause-and-approve over the API); parallel tool calls vs sequential; which stop conditions.
- **Later:** `edit_file` style (search-replace / diff / whole file); test sandbox; chunking (AST vs lines); vector store; score fusion; reranker; API run model; where runs and quotas are stored; auth; host.

---

## Current status

<!-- Claude: keep this section short and current. Rewrite it at the end of every session. -->

- **Current milestone:** 1 (model client). M1 scaffolding is committed; no core logic written yet.
- **Done:** uv project, ruff/mypy/pytest config, CI, `.env.example`; stubs in `types.py` (fields undecided), `models/` (base, gemini, ollama, fake, retry, ratelimit), `cli.py`; test stubs in `tests/models/`.
- **Not done from M0:** `DESIGN.md` and `DECISIONS.md` don't exist yet.
- **Next step:** (1) write a 1-page `DESIGN.md`: the loop, the components, and how the CLI and the API share one agent core; (2) decide the fields in `types.py` (answer the questions in each docstring) and log the choices in `DECISIONS.md`; (3) then `FakeModelClient`, then `retry.py`.
- **Open questions / blockers:** pick the deployment host at M11 (re-check free tiers then).
- **Concepts Arjun still needs to revisit:** none yet

---

## Session log

<!-- Claude: add ONE short entry per session, newest first. 2–4 bullets max: what was built, what was learned, what was decided, what's next. When the log grows past ~15 entries, merge the oldest into a one-paragraph summary. -->

- **2026-12-17:** Added deployment as the end goal (FastAPI + Docker + free-tier host, M10–M11). Added the rule that the agent core emits events and never touches the terminal. Status corrected to M1 (scaffold committed). Next: `DESIGN.md`, then `types.py` fields.
- **2026-11-27:** Project scoped. Decided: coding agent harness in Python, RAG as code search over MCP, Gemini free tier + Ollama, ₹0 budget, AutoSE course as learning source. Repo created. Next: Milestone 0.

---

## Updating this file

At the **end of every session** (or when Arjun says "wrap up"), Claude must:
1. Rewrite **Current status**: milestone, what's done, the exact next step, blockers, and concepts Arjun struggled with.
2. Add one short entry to the **Session log**.
3. Update **Commands**, **Tech stack and conventions**, or **Roadmap** if anything changed.
4. Remind Arjun to add any new decisions to `DECISIONS.md`.
5. Show Arjun the diff of this file and let him commit it himself. Never commit it, and never add attribution.
