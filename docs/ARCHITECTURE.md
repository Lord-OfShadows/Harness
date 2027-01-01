# Harness architecture

## 1. What Harness is

Harness is a coding agent written from scratch in Python: a small version of tools like Claude Code. Given a task on a real repository, it reads and searches the code, edits files, runs the tests, and keeps going until the tests pass or it gives up.

It is made of three parts:

- **The harness:** the agent loop. It talks to a model, decides which tools to call, runs them under a permission policy, manages the context window, and records every step. It is also an MCP client.
- **The code-search server:** a separate program that indexes a repository by function and class and exposes search over MCP. The agent calls search like any other tool ("RAG as a tool"), so the agent decides when to search. Because it speaks MCP, other MCP clients can use it too.
- **Deployment (end goal):** an HTTP API (FastAPI) in front of the same agent core, packaged with Docker and run on a free-tier host.

Every design choice works within a ₹0 budget: the Gemini free tier (tight per-minute and per-day limits), Ollama with a small local model as the offline fallback, and a laptop with 4 GB of VRAM.

**Non-goals**

- No web UI. The deployed version is an HTTP API, with at most a test page.
- No multi-agent setups.
- No fine-tuning.
- No agent frameworks (LangChain, LlamaIndex). A comparison may come at the end, only to show what frameworks hide.
- No paid APIs or services.

## 2. The loop

Harness runs a reason → act → observe loop. The model never executes
anything: it only returns text or a request to call a tool. The agent
core is the program that runs tools and decides when to stop.

    user input
        │
        ▼
    ┌─► call model (messages + tool schemas)
    │       │
    │       ├── no tool calls ──► final answer, stop
    │       │
    │       ▼
    │   for each tool call:
    │       permission check (allow / ask / deny)
    │       run tool, or record the denial
    │       append the result to messages
    │       │
    └───────┘

**Reason.** Each turn, the core sends the model the full message history
plus the schemas of the available tools. The model is stateless; the
message list *is* the conversation, and the core resends it every time.
The model replies with text, one or more tool calls, or both.

**Act.** For each tool call, the core asks the permission policy. `allow`
runs the tool; `deny` refuses it; `ask` hands the decision to the
front-end through an injected `Approver`, so the core never talks to the
user directly. Tools never raise: a failure becomes an error result.

**Observe.** Every tool call gets a result message linked to it by call
id, including failures and denials, so the model can see what happened
and change course. All results from one reply are appended before the
model is called again.

**Stopping.** The loop ends when:
- the model replies with no tool calls (`Done`, finished)
- it reaches `max_steps` model calls (default 20; `Done`)
- `max_errors_in_a_row` tool results in a row are errors (default 3; `Done`)
- the model call itself fails after retries (emits `Error`)

The core reports everything as events (`StepStarted`, `ModelText`,
`ToolCallRequested`, `PermissionRequired`, `ToolFinished`, `Done`,
`Error`) and never prints or reads input. Every run ends with exactly one
`Done` or `Error` (D-23, D-24).

## 3. Components

Each component owns one job and depends only on the components below it. The rule throughout: provider-specific, terminal-specific and transport-specific details stay at the edges.

### Model layer (`harness/models/`)

- **`ModelClient`** (`base.py`) is the one interface the rest of Harness uses to talk to a model. Its main method is `generate(messages, tools) -> ModelResponse`. Model APIs are stateless, so the caller sends the full history on every call.
- **Adapters** (`gemini.py`, `ollama.py`) translate between Harness's own types (`harness/types.py`: `Message`, `ToolCall`, `ToolResult`, `ToolSpec`, `Usage`, `ModelResponse`) and each provider's format. They also convert every SDK or HTTP exception into a Harness error (`harness/errors.py`), marking each as retryable or not. No provider type leaves an adapter. Provider-only data the provider needs back (Gemini's thought signatures) rides in an opaque `provider_data` field on `Message` and `ToolCall`, which only adapters touch (D-1).
- **`FakeModelClient`** (`fake.py`) returns scripted responses, so the agent loop can be tested without a network or quota.
- **Retry** (`retry.py`) retries only transient errors (`RetryableModelError`: 429, 5xx, timeouts, connection errors), with exponential backoff and jitter, honouring `Retry-After` (D-3). Errors such as 400, 401 or bad model IDs fail at once.
- **Rate limiting and usage** (`ratelimit.py`): `RateLimiter` budgets requests per minute, tokens per minute and requests per day *before* sending, rather than reacting to 429s. It also adds up token usage. `RateLimitedClient` wraps any `ModelClient` with the limiter and retries, so the adapters stay simple.

### Agent core (`harness/agent/`, M2)

- Runs the loop (section 2) over a `ModelClient` and a tool registry, with the stop conditions listed there.
- A tool failure is returned to the model as a tool result, not raised, so the model can react to it. A model call that still fails after retries ends the run with an `Error` event; any other exception is a bug and propagates (D-24).
- It **never touches the terminal or HTTP.** `AgentCore` is built once with a client, registry, policy, approver and limits; `AgentCore.run_loop(task)` is an async generator that yields the events listed in section 2. Each event has a `type` field, so its JSON is self-describing (D-5). It asks the injected approver whenever the permission policy says "ask" (D-24).
- Tracing (`harness/tracing/`) is a front-end-side subscriber: the CLI writes each event to a JSONL trace in `~/.harness/traces/`, and `harness replay` prints a saved run the way it looked live (D-43). The core doesn't know traces exist.

### Tools and permissions (`harness/tools/`, M3)

- **Registry:** maps a tool name to its implementation and its `ToolSpec`. The spec's input schema is generated from a Pydantic model, so the JSON Schema sent to the model and the validation of the model's arguments come from one source.
- **Built-in tools:** `read_file`, `list_dir` and `grep` (read-only), `edit_file` (search-and-replace, D-39) and `run_tests` (a command the harness picks, never the model, D-41). All are limited to the target repository: each resolves paths through one helper that refuses anything outside the repo root, and none reads or writes secret files (D-22).
- **Permission policy:** before running a call, the policy returns a decision: a verdict (*allow*, *ask* or *deny*) and a short reason (D-6). "Ask" goes to the approver the front-end injected. A denied call is returned to the model as a tool result that includes the reason, so it can change approach.
- **Failures never escape the registry:** unknown tools, invalid arguments, `ToolError` and unexpected exceptions all become error results. Bugs are logged with their traceback, and the model gets a short message (D-8).
- Tools served over MCP go through the same registry and policy as built-in ones. [ASSUMPTION]

### MCP client and the code-search server (`harness/mcp/`, M4; `servers/code_search/`, M5)

- **MCP client:** starts each configured server as a subprocess and speaks JSON-RPC over stdio (`initialize`, `tools/list`, `tools/call`; the raw messages are in [MCP.md](MCP.md)). Three layers: `transport.py` moves JSON lines, `client.py` does the JSON-RPC session, and `tool.py` wraps each server tool as a Harness `Tool` named `<server>__<tool>`, so the registry, the policy (default `ASK`, unless the server's `allowTools` lists it, D-62) and the loop treat it like a built-in one. Servers are listed in `~/.harness/mcp.json` (D-46). It is written by hand first, then compared with the official SDK (D-47).
- **Code-search server:** a separate program with no dependency on the harness. Indexing chunks code by function and class, embeds the chunks with a small local model (e.g. `bge-small`) and stores them in a vector index. Search is hybrid (BM25 + vectors), with reranking, and results cite a file and line range. It exposes one tool, `search_code(query, k)`. Chunks come from tree-sitter (one per function, method or type); search fuses BM25 and bge-small vectors with reciprocal rank fusion. The index lives in `~/.harness/index/`, skips secrets and generated code, and is refreshed incrementally on a background thread when the server starts. `harness-code-search eval` measures recall@k and MRR on `evals/retrieval/` (D-50 to D-59).

### Context and memory (`harness/context/`, M7; `harness/memory/`, M6)

- **Context management:** keeps each request within a token budget by shortening large tool outputs and compacting older parts of long runs into summaries. `AgentCore` takes an optional `ContextManager` (`context/manager.py`): tool outputs are clipped to 20,000 characters as they enter the history (the trace keeps them whole, D-66); before each model call, if the estimated history is over `HARNESS_CONTEXT_TOKENS`, old tool outputs become one-line notes (D-67), and if that is not enough the older turns are summarised by the model into the task message, with a `ContextCompacted` event (D-68).
- **Memory:** a project-notes file the agent reads at the start of a run and updates as it learns. Skills are instruction packs loaded on demand. Notes live in `~/.harness/memory/<repo>-<hash>/notes.md`, outside the repo; the agent adds to them with `remember`, and they go into the system prompt with the repo's `AGENTS.md` (D-64). Skills are `SKILL.md` folders in the repo's `.harness/skills/` or `~/.harness/skills/`; the prompt lists their names and descriptions and `load_skill` fetches one (D-65). The prompt is assembled in `memory/prompt.py`; the loop only receives the finished string.
- **Agent patterns (`patterns/`):** opt-in wrappers the loop knows about. `--plan` asks the model for a numbered plan before step 1 and appends it to the task (`PlanCreated`, D-69). `--check` runs a `Checker` after each final answer: the tests by default; a failure goes back to the model as a user message, up to 3 checks, then the run ends `check_failed` (`CheckFinished`, D-70). `--spec FILE` takes the task from a spec, plans, and checks with the tests plus a model review of the transcript against the acceptance criteria (D-71).
- **Evals (`evals/`, `harness/evals/`):** 15 bug-fix tasks over three small Python repos. Each task plants a bug with exact edits and gives the agent a user-style issue; an unattended agent works in a fresh copy, and the harness grades it by running the tests itself and checking that `tests/` is unchanged. `harness eval` saves one JSON results file per run in `evals/results/`, and `harness eval-report` compares runs (D-73 to D-76).
- Both sit between the agent core and the model layer, shaping the message list before each `generate` call. [ASSUMPTION]

### Front-ends (`harness/cli.py`, M1+; `harness/api/`, M10)

- **CLI:** `harness chat` (M1) is a plain chat REPL over a `ModelClient`. `harness run` (M2+) runs the agent on a task, prints its events as they arrive, and asks for approval on stdin.
- **API:** `harness serve` runs a FastAPI app (`harness/api/`): `POST /runs`, `GET /runs/{id}`, `GET /runs/{id}/events` (server-sent events) and `/health`, with bearer tokens and per-token limits. It works on public repositories only, in a scratch clone per run that is deleted afterwards; the agent's changes come back as a `git diff` in the run's status (D-81 to D-83).

## 4. One core, two front-ends

The CLI and the API are thin layers over the same agent core. The core is a function of its inputs: a task, a `ModelClient`, a tool registry, a permission policy and an approver. Its only output is the stream of events it yields. It has no `print`, no `input()` and no HTTP code.

| Concern | CLI | API |
|---|---|---|
| Starting a run | `harness run "<task>"` in the current repo | `POST /runs` with a public repo URL and a task, which returns a run id |
| Events | printed to the terminal as they arrive | kept in memory and streamed over SSE from `GET /runs/{id}/events` (any number of readers, resumable with `Last-Event-ID`); `GET /runs/{id}` gives status, final answer and diff |
| "Ask" permission | prompts the user on stdin | never asks: reading and editing the clone are allowed, `run_tests` exists only if the server turns tests on, everything else is denied (D-82) |
| Workspace | the user's working tree | a fresh scratch clone, deleted after the run |
| Model | Gemini or Ollama | Gemini only (no room for Ollama in about 512 MB of RAM) |
| Safety limits | the user is present and trusts their own repo | auth token, per-token rate limits, timeouts, no secrets visible to the tools |

This separation is decided now because it is expensive to add later. A loop that calls `print` and `input()` directly would have to be rewritten before it could be served over HTTP. With events and an injected approver, adding the API in M10 only means writing a new front-end; the core stays as it is.

**Why it matters for testing:** the same seams let tests run the core with `FakeModelClient`, an in-memory event list and a scripted approver, with no terminal, network or quota.
