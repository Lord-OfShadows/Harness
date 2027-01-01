# Harness

A coding agent written from scratch in Python, with no agent framework.

Give it a task on a real repository. It searches and reads the code, edits files, runs the tests, and keeps going until it has an answer or hits a limit. It runs on the Gemini free tier or on a local model through Ollama.

```bash
harness run "Why does the sweep mark healthy nodes as dead? Fix it." --repo ../gfs --plan --check
```

## Features

- **Agent loop:** reason, act, observe, with limits on steps and on tool errors in a row.
- **Tools:** `read_file`, `list_dir`, `grep`, `edit_file` and `run_tests`, all kept inside the target repository.
- **Permissions:** reading is automatic. Editing files and running tests ask first.
- **MCP client:** hand-written JSON-RPC over stdio, so tools from other MCP servers work too.
- **Code search:** a separate MCP server that finds code by meaning as well as by keyword.
- **Memory and skills:** notes kept per repository between runs, and instruction packs loaded only when needed.
- **Context management:** long tool outputs are clipped, old ones trimmed, and older steps summarised to stay within a token budget.
- **Plan, check and spec modes:** plan before starting, run the tests after the final answer, or work from a spec with acceptance criteria.
- **Traces:** every run is saved and can be replayed.

## How it works

```mermaid
flowchart LR
    CLI[CLI] -->|task| Core[Agent loop]
    Core -->|events| CLI
    Core <-->|messages, tool calls| Model[Gemini or Ollama]
    Core --> Policy{Permission policy}
    Policy --> Tools[Built-in tools]
    Policy --> MCP[MCP client]
    MCP <-->|JSON-RPC over stdio| Search[Code-search server]
```

The model never runs anything. It replies with text or with a request to call a tool. Harness checks the permission, runs the tool, adds the result to the conversation, and asks the model again.

The loop never prints or reads input. It only yields events, which the CLI displays and saves, so another front-end can be added without changing the loop.

More detail: [architecture](docs/ARCHITECTURE.md), [design decisions](DECISIONS.md), [MCP on the wire](docs/MCP.md).

## Getting started

You need Python 3.12+, [uv](https://docs.astral.sh/uv/) and git. You also need either a free Gemini API key from [Google AI Studio](https://aistudio.google.com/apikey) or a model running in [Ollama](https://ollama.com).

```bash
git clone https://github.com/Lord-OfShadows/Harness
cd Harness
uv sync
cp .env.example .env
```

Fill in `.env`:

```ini
MODEL_PROVIDER=gemini
GEMINI_API_KEY=your-key
GEMINI_MODEL=gemini-3.5-flash
```

Model IDs and free-tier limits change. Check yours in AI Studio, and set `GEMINI_RPM`, `GEMINI_TPM` and `GEMINI_RPD` if they are lower than the defaults (10 requests a minute, 250,000 tokens a minute, 250 requests a day).

For a local model, set `MODEL_PROVIDER=ollama` and `OLLAMA_MODEL` instead.

Then try it on this repository:

```bash
uv run harness run "Where is the step limit enforced?"
```

To install it as a command instead of cloning:

```bash
uv tool install "harness[code-search] @ git+https://github.com/Lord-OfShadows/Harness"
```

`harness` reads `.env` from the current directory or its parents, or takes the same names from your environment.

> [!IMPORTANT]
> With Gemini, the code the agent reads is sent to Google, which may use free-tier data to improve its products. Use Ollama for private code. Harness refuses to read `.env`, `*.pem` and `*.key` files, but it can't spot a secret inside an ordinary source file.

## Usage

| Command | What it does |
|---|---|
| `harness run "<task>"` | Run the agent on a task |
| `harness chat` | Chat with the model, without tools |
| `harness replay [--full]` | Show a saved run again (the newest by default) |
| `harness mcp` | List the tools of the configured MCP servers |
| `harness notes` | Show the notes saved for a repository |
| `harness skills` | List the available skills |
| `harness eval` | Run the bug-fix evals and grade the results |
| `harness serve` | Run the HTTP API (see below) |

In a clone, put `uv run` in front of each command.

Useful options for `harness run`:

| Option | Effect |
|---|---|
| `--repo PATH` | Repository to work in (default: current directory) |
| `--plan` | Write a plan before the first step |
| `--check` | Run the tests after the final answer and send failures back, up to 3 checks |
| `--spec FILE` | Take the task from a spec; also plans, runs the tests if it can, and reviews the result against the criteria |
| `--skill NAME` | Put a skill's instructions in the prompt |
| `--test-command CMD` | Set the test command (default: detected for Go, Python and Node) |
| `--provider NAME` | Use `gemini` or `ollama` for this run |

There is a sample skill and a sample spec in [`examples/`](examples/).

## Code search over MCP

`grep` needs a pattern that matches. The code-search server also answers questions such as "how does the coordinator decide a chunkserver is dead". It splits Go and Python code into functions and types with tree-sitter, then combines BM25 keyword search with `bge-small` embeddings that run locally on the CPU.

To use it with Harness, add it to `~/.harness/mcp.json`. This assumes the installed command:

```json
{
  "mcpServers": {
    "code": {
      "command": "harness-code-search",
      "args": ["serve", "--repo", "/path/to/your/repo"],
      "allowTools": ["search_code"]
    }
  }
}
```

`allowTools` lists the tools that may run without asking. The first start downloads the embedding model (about 70 MB) and builds the index, which can take a few minutes. The server doesn't depend on Harness, so other MCP clients can use it too (`allowTools` is a Harness-only key).

### Retrieval results

Measured on 24 questions about [gfs](https://github.com/Lord-OfShadows/gfs), a distributed file system in Go:

| Search | Recall@5 | MRR |
|---|---|---|
| BM25 only | 0.50 | 0.40 |
| Vectors only | 0.75 | 0.56 |
| **Hybrid** | **0.79** | **0.56** |

This is a small set, written by someone who had read the code, so expect somewhat lower numbers in real use. To reproduce it, check out commit `19c9510` of gfs and run:

```bash
uv run harness-code-search eval --repo ../gfs evals/retrieval/gfs.json
```

## HTTP API

`harness serve` runs the agent behind an HTTP API (install it with `uv sync --extra api`). It only works on public repositories, which it clones into a temporary folder for each run and deletes afterwards. The agent's changes come back as a diff.

```bash
HARNESS_API_TOKENS=<a long random token> uv run harness serve --port 8000
curl -X POST localhost:8000/runs -H "Authorization: Bearer $TOKEN" \
     -H "Content-Type: application/json" \
     -d '{"repo": "https://github.com/owner/name", "task": "Explain how errors are handled"}'
curl -N localhost:8000/runs/<id>/events -H "Authorization: Bearer $TOKEN"   # live events (SSE)
curl localhost:8000/runs/<id> -H "Authorization: Bearer $TOKEN"             # status, answer, diff
```

Each token may have one run going and 10 runs an hour, and the server runs at most 2 at a time. The agent can't run tests unless `HARNESS_API_RUN_TESTS=1`: that would run the repository's code on the server. Other settings are in `harness/api/config.py`.

## Safety

- File tools refuse paths outside the repository, including through symlinks.
- The model can't choose the test command. It can only name a target inside the repository.
- Environment variables whose names look like secrets are removed before tests start. MCP servers get only basic variables such as `PATH` and the home folder, plus what their config sets.
- Stopping a test run or an MCP server stops every process it started.
- **There is no sandbox.** `run_tests` runs the repository's own code on your machine, and `--check` and `--spec` run it without asking each time. Only use Harness on code you trust.

## Known limitations

- A reply that is cut off by the output limit or blocked by the provider is still reported as done.
- Pressing Ctrl-C at an approval prompt takes effect only after you press Enter.
- Reaching the step limit or the tool-error limit still exits with code 0.
- Only MCP servers that use stdio are supported, not HTTP ones.

## Development

```bash
uv run pytest
uv run ruff check .
uv run ruff format --check .
uv run mypy
```

The tests use a scripted model, so they need no API key and use no quota. CI runs all four checks on every push to `main` and on pull requests.

## Roadmap

- [x] Model clients, agent loop, tools and permissions
- [x] MCP client and code-search server
- [x] Memory, skills and context management
- [x] Planning, self-checks and spec-driven tasks
- [x] Evals: how often the agent fixes real bugs
- [x] HTTP API
- [ ] Docker image
- [ ] Hosted demo
