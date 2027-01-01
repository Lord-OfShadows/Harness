# Decisions

A log of design decisions: what was chosen, what else was considered, and why. Newest at the bottom of each section. When a decision changes in detail, edit the entry and note the change in a **Revised** line. When it is reversed, don't delete it: mark it **Superseded by D-n** and add the new one.

## Entry format

```
### D-n: <short title>
- **Status:** proposed | accepted | superseded by D-m
- **Date:** YYYY-MM-DD
- **Decision:** what we do.
- **Alternatives:** what else was considered.
- **Why:** the reason this one wins, and what it costs.
- **Revised:** (optional) what changed, and when.
```

---

## Already in the code (confirm or change)

The scaffold could not be written without these. Arjun accepted them on 2026-12-20.

### D-1: Own message types, translated at the edge
- **Status:** accepted 2026-12-20 (revised 2026-12-18)
- **Date:** 2026-12-18
- **Decision:** All of Harness uses the types in `harness/types.py`. Only the adapters (`models/gemini.py`, `models/ollama.py`) know provider types. `ToolCall` and `Message` each carry an opaque `provider_data: dict[str, Any]` field (default empty). Adapters store provider-only data there when translating inward and restore it unchanged when translating outward. Nothing outside the adapters reads or writes it.
- **Alternatives:** use Gemini's SDK types everywhere; use an OpenAI-style dict format as the common format; drop provider-only fields during translation.
- **Why:** the loop, tools and tests never depend on a vendor SDK, and adding a provider means writing one adapter. The cost is translation code in every adapter, and some provider features may not fit the common types. `provider_data` covers that gap without leaking vendor types into the core. The concrete case is Gemini's thought signatures: Gemini 3+ attaches one to each function call and rejects the next request with a 4xx error if they are not sent back, so an adapter that drops them breaks every multi-step run.
- **Revised:** added `provider_data` so Gemini thought signatures survive the round trip.

### D-2: `ModelClient` is an ABC, not a `Protocol`
- **Status:** accepted 2026-12-20
- **Date:** 2026-12-18
- **Decision:** `ModelClient` (`models/base.py`) is an abstract base class.
- **Alternatives:** `typing.Protocol` (structural typing, no inheritance needed).
- **Why:** a subclass that forgets `generate` fails when it is created, not at its first call. Every client is written in this repo, so requiring inheritance costs nothing.

### D-3: Retry and rate limiting wrap the client instead of living in adapters
- **Status:** accepted 2026-12-20 (revised 2026-12-18)
- **Date:** 2026-12-18
- **Decision:** `RateLimitedClient` wraps any `ModelClient` and adds the rate limiter and retries. Adapters make one request and map provider errors into two kinds: `RetryableModelError` (429 rate limit, 5xx, timeouts, connection errors) and `ModelError` (everything else, e.g. 400 bad request, auth failure). The wrapper retries only `RetryableModelError`, with exponential backoff, honouring a `Retry-After` hint when the provider gives one. After the last attempt it re-raises the last `RetryableModelError`, which is a `ModelError`, so callers catch `ModelError` and can still tell rate limits from server errors.
- **Alternatives:** retry inside each adapter; retry in the agent loop; retry every error.
- **Why:** the policy is written and tested once and applies to every provider. Adapters stay small and easy to test. Retrying a 400 can never succeed and only spends free-tier quota, so the adapters must say which errors are worth retrying.
- **Revised:** retry only transient errors; adapters classify errors.

### D-4: The agent core emits events and never touches the terminal
- **Status:** accepted (in CLAUDE.md, 2026-12-17)
- **Date:** 2026-12-17
- **Decision:** no `print` or `input()` in `agent/`. The loop emits events; "ask" permissions go to an injected `Approver`.
- **Alternatives:** print directly from the loop and refactor later.
- **Why:** the CLI and the API (M10) can share one core, and tests can run the loop with a list of events and a scripted approver. Retrofitting this later would mean rewriting the loop.

### D-5: Events are yielded from an async generator, typed as a discriminated union
- **Status:** accepted 2026-12-20 (revised 2026-12-18, replaces the callback placeholder)
- **Date:** 2026-12-18
- **Decision:** `run_loop(...) -> AsyncIterator[Event]`, an async generator. The core stays async, like the rest of the codebase (model client, retry, rate limiter, tools, approver). Each event is a Pydantic model with a `type: Literal[...]` field (e.g. `type: Literal["tool_result"]`), and `Event` is the union of them, discriminated on `type`.
- **Alternatives:** a callback (`on_event: Callable[[Event], None]`); a sync generator with a sync core; an `asyncio.Queue`; a plain union with no `type` field.
- **Why:** a generator is already an iterator: the CLI loops over it with `async for`, tests collect it with `[e async for e in run_loop(...)]`, and the API can pass it straight to FastAPI's `StreamingResponse` for SSE. A callback would need a queue to become a stream. A sync generator was considered, but every layer it calls is already async (`await client.generate`, `await registry.execute`, `await approver.approve`), and a sync generator cannot await. It would have to start its own event loop, which fails inside FastAPI's running loop. Going sync would mean converting the whole M1 scaffold. The `type` field makes every event self-describing JSON for traces and the API. Deciding this now is free, because the loop has not been written yet. Changing it later means rewriting the loop and its tests.
- **Revised:** callback replaced by an async generator (a sync generator was the first draft, dropped because the scaffold is async); `type` field added now instead of in M2. 2026-12-20: `run_loop` is now a method of `AgentCore` (D-24), and the events were renamed (D-23).

### D-6: The policy decides; the approver asks
- **Status:** accepted 2026-12-20 (revised 2026-12-18)
- **Date:** 2026-12-18
- **Decision:** `PermissionPolicy.decide(call)` returns a `Decision(verdict, reason)`, where `verdict` is `ALLOW`, `ASK` or `DENY` and `reason` is a short human-readable string. Only for `ASK` does the loop call `Approver.approve(call)`, supplied by the front-end. When a call is denied (by the policy or the user), the tool result sent to the model includes the reason.
- **Alternatives:** one object that both decides and prompts; the policy returning a bool; returning the verdict without a reason.
- **Why:** the rules are front-end-independent and testable without a terminal. The CLI prompts on stdin; the API can auto-deny or use an allow-list. Giving the model the reason ("writes outside the workspace") lets it change approach instead of retrying the same refused call.
- **Revised:** `decide()` returns a reason with the verdict.

### D-7: `Approver` is a `Protocol`; `Tool` is a generic ABC; Python 3.12+
- **Status:** accepted 2026-12-20 (revised 2026-12-18)
- **Date:** 2026-12-18
- **Decision:** `Approver` is a `typing.Protocol`. `Tool[A: BaseModel]` is an ABC that is generic over its argument model, so `run(args: A)` gets the exact type. The project requires Python 3.12 or newer (`requires-python = ">=3.12"` in `pyproject.toml`).
- **Alternatives:** both ABCs; `Tool.run(args: BaseModel)` with `# type: ignore[override]` in each tool; `TypeVar`-based generics to support Python 3.11.
- **Why:** an approver has one method and test doubles shouldn't need to inherit. Tools share real behaviour (`spec()`), so a base class makes sense. Making it generic keeps mypy strict without ignores. The `Tool[A: BaseModel]` syntax (PEP 695) only exists in Python 3.12+, so the requirement is stated explicitly rather than failing with a syntax error on 3.11.
- **Revised:** Python 3.12+ requirement made explicit.

### D-8: Tools raise `ToolError`; the registry turns every failure into a result
- **Status:** accepted 2026-12-20 (revised 2026-12-18)
- **Date:** 2026-12-18
- **Decision:** tools raise `ToolError` for expected failures. `ToolRegistry.execute` always returns a `ToolResult` and never raises. Unknown tools, invalid arguments and `ToolError` become error results with their message. Any other exception (a bug in a tool) also becomes an error result with a short message ("internal error in <tool>"), and its full traceback is logged.
- **Alternatives:** tools return error results themselves; exceptions propagate to the loop; catch only `ToolError` and let bugs crash the run.
- **Why:** tool code stays plain Python that raises on failure. A single place guarantees the model always gets an answer it can react to. Catching unexpected exceptions too means one buggy tool cannot crash a whole run, and the log still shows the bug. The model gets a short message, not a traceback, to keep context small.
- **Revised:** unexpected exceptions are caught and logged as well.

## Core types (`harness/types.py`)

### D-9: One flat `Message` with a `Literal` role, checked by a validator
- **Status:** accepted
- **Date:** 2026-12-18
- **Decision:** a single `Message` class for every role. `role` is `Literal["system", "user", "assistant", "tool"]`. Fields only some roles use are optional, and a model validator enforces which role may use which: only assistants have `tool_calls`; only tool messages have `tool_call_id`, `name` and `is_error` (and must have the first two); system and user messages need `content`.
- **Alternatives:** a discriminated union of one class per role; `role` as a plain `str` or a `StrEnum`.
- **Why:** one class keeps the history a simple `list[Message]` and the adapters short, while the validator still rejects invalid combinations when a message is built. A `Literal` gives mypy checking and catches typos like `"asistant"` with no enum boilerplate. The cost is that mypy can't see per-role fields: `msg.tool_call_id` is `str | None` even on a tool message.

### D-10: Message content and assistant replies
- **Status:** accepted
- **Date:** 2026-12-18
- **Decision:** `content` is plain text (`str | None`). An assistant message may carry text *and* tool calls, or neither: an empty reply is allowed, and `ModelResponse.stop_reason` says why it is empty.
- **Alternatives:** content as a list of parts (text, images); forbidding empty assistant messages.
- **Why:** Harness only needs text now, and parts can be added later without changing how text messages look. Models often explain and call tools in the same reply. A blocked or cut-off reply can be empty, and the loop must still be able to record it.

### D-11: Tool calls and results are matched by id *and* name
- **Status:** accepted
- **Date:** 2026-12-18
- **Decision:** every `ToolCall` has an `id`, unique within a run. When the provider gives none (Gemini and Ollama may not), the adapter generates one with `uuid4().hex`. `ToolResult` carries `call_id` and repeats the tool's `name`. One tool message answers one call (`Message.from_tool_result`).
- **Alternatives:** match by name only; match by position; one tool message holding all results of a reply.
- **Why:** Gemini and Ollama match results by name, and other providers by id. An id is still needed to tell apart two calls to the same tool in one reply. One message per result keeps `Message` simple; the Gemini adapter groups consecutive tool messages into one turn.

### D-12: Tool arguments are a parsed mapping; bad JSON becomes a validation error
- **Status:** accepted
- **Date:** 2026-12-18
- **Decision:** `ToolCall.arguments` is a `Mapping[str, Any]`, already parsed. If the model sends arguments that are not valid JSON, the adapter does not fail the request: it stores the raw text under `RAW_ARGUMENTS_KEY` (`"_raw_arguments"`). Every tool's argument model sets `extra="forbid"`, so validation rejects it and the model gets an error result it can fix (D-8).
- **Alternatives:** keep arguments as a raw JSON string; fail the whole request on bad JSON.
- **Why:** both providers already send arguments as objects, so a string would only add parsing. One malformed call shouldn't end a run when the model can correct it. `extra="forbid"` is required: with Pydantic's default (`ignore`), the unknown key is dropped, and a model whose fields all have defaults (`list_dir`) would accept the broken call as if it were valid.
- **Cost:** `extra="forbid"` adds `"additionalProperties": false` to each tool schema, which Gemini may reject. If it does, strip it when building the `ToolSpec`.

### D-13: Tool failures are results with `is_error`; output is always text
- **Status:** accepted
- **Date:** 2026-12-18
- **Decision:** a failed tool call is a normal `ToolResult` with `is_error=True` and the message in `output`. `output` is always a `str`. `ToolSpec.name` must match `^[a-z][a-z0-9_]{0,63}$`, and `parameters` is a JSON Schema object.
- **Alternatives:** a separate `error` field; structured output (dicts).
- **Why:** errors are returned to the model, never raised (D-8), so they need the same shape as results. Plain text is what the model sees anyway, is predictable, and is easy to truncate later (M7). The name pattern is a subset both Gemini and Ollama accept.

### D-14: `Usage` uses `None` for "not reported" and supports `+`
- **Status:** accepted
- **Date:** 2026-12-18
- **Decision:** `input_tokens`, `output_tokens` and `thinking_tokens`, each `int | None`. `None` means the provider did not report the count, which is different from `0`. `a + b` adds field by field: a known count plus an unknown one stays the known count, and the result is `None` only if both are unknown. `total_tokens` sums the known counts.
- **Alternatives:** `0` for unknown; only input/output; a separate accumulator class.
- **Why:** treating "unknown" as `0` would make the rate limiter under-count. With `None` it knows to use its estimate instead. Thinking tokens count against limits (Gemini reports them separately), so they are kept. `+` makes run totals a one-liner.

### D-15: `ModelResponse` wraps an assistant `Message`, with a required `StopReason`
- **Status:** accepted (revised 2026-12-18)
- **Date:** 2026-12-18
- **Decision:** `ModelResponse` has `message` (validated to be an assistant `Message`), a required `stop_reason: StopReason` (`END_TURN`, `TOOL_CALLS`, `MAX_TOKENS`, `BLOCKED`, `OTHER`), `usage`, and `raw`, the provider's original response, which is left out of `repr` and serialisation. `text` and `tool_calls` are shortcuts to the message.
- **Alternatives:** separate `text` / `tool_calls` fields; the provider's raw stop-reason string; not keeping the raw response; a default stop reason.
- **Why:** the loop appends `message` straight to the history, with its tool calls and `provider_data` intact. A fixed enum lets the M2 loop branch the same way for every provider, and `OTHER` plus `raw` covers values an adapter doesn't recognise. Keeping `raw` helps debugging without bloating traces. No default, so an adapter can't forget to set it and report a tool-call reply as `END_TURN`.
- **Revised:** `stop_reason` made required (it defaulted to `END_TURN`).

### D-16: All core types are frozen and reject unknown fields
- **Status:** accepted (revised 2026-12-18)
- **Date:** 2026-12-18
- **Decision:** every type in `types.py` inherits `frozen=True, extra="forbid"`. Collections inside them are immutable types too: `tool_calls` is a `tuple`, and `arguments` and `provider_data` are `Mapping`s.
- **Alternatives:** mutable models; frozen with `list` / `dict` fields; runtime read-only wrappers (`MappingProxyType`).
- **Why:** the history is append-only, so nothing should edit a message after it's built, and unknown fields are more likely typos than data. `frozen=True` alone only stops reassignment: `msg.tool_calls.append(...)` would still work.
- **Cost:** `Mapping` is only enforced by mypy. At runtime the value is still a `dict`. Read-only wrappers don't serialise cleanly with Pydantic, so this is accepted.
- **Revised:** `list` / `dict` fields replaced with `tuple` / `Mapping`.

## Model layer (`harness/models/`)

Implemented by Claude Code under the new split of work; proposed for Arjun to confirm.

### D-17: Full-jitter backoff; honour `Retry-After` up to a limit
- **Status:** accepted 2026-12-20
- **Date:** 2026-12-18
- **Decision:** the wait before retry *n* is `random() * min(max_delay, base_delay * 2**(n-1))` ("full jitter"). When a 429 carries a server delay (`RateLimitedError.retry_after`), wait exactly that long instead, even beyond `max_delay`, up to `RetryPolicy.max_retry_after` (120 s). A longer requested wait re-raises the error at once.
- **Alternatives:** equal or decorrelated jitter; capping `retry_after` at `max_delay`; ignoring `retry_after`.
- **Why:** full jitter spreads out clients that failed together the most, for the least code. Waiting less than the server asked for just earns another 429 and wastes an attempt. But a server asking for minutes means retrying now is pointless, so the run should hear about it instead of hanging.

### D-18: Sliding-window rate limiter with reservations, acquired per attempt
- **Status:** accepted 2026-12-20
- **Date:** 2026-12-18
- **Decision:** RPM and TPM use sliding 60-second windows; RPD is a counter for this process. `acquire(estimate)` waits until a request fits, then returns a `Reservation`; `record(reservation, usage)` swaps the estimate for the real token count (or keeps the estimate when usage is unknown, D-14), and recording twice is an error. The estimate is about 4 characters per token over message text, tool-call arguments and tool specs. A request bigger than the whole TPM budget is sent alone once the window is empty. `RateLimitedClient` acquires once per *attempt*, so every retry is counted.
- **Alternatives:** token bucket; fixed windows; `record(usage)` updating "the most recent reservation"; acquiring once per call; rejecting oversized requests.
- **Why:** a sliding window matches how providers count "per minute" and never allows a burst at a window boundary. Returning a reservation ties each `record` to its own request; "most recent" breaks as soon as two requests overlap. Each retry is a real request the provider counts, so budgeting it avoids surprise 429s. An oversized request could never fit, so blocking it forever would hang the run.
- **Cost:** the daily counter only covers this process. Two runs on the same day each think they have the full budget; the provider's daily-quota 429 (mapped to `QuotaExhaustedError`, D-19) is the backstop.

### D-19: Gemini adapter translation rules
- **Status:** accepted 2026-12-20
- **Date:** 2026-12-18
- **Decision:**
  - Several system messages are joined with blank lines into `system_instruction`.
  - Consecutive tool messages are grouped into one `user` turn of `function_response` parts. Results go under `{"output": ...}`, or `{"error": ...}` when `is_error`.
  - An empty assistant message is not sent.
  - Tool specs use `parameters_json_schema`, which takes full JSON Schema (including `additionalProperties`, D-12).
  - A missing call id is generated (`uuid4().hex`) and flagged in `provider_data`, so it is never sent back to Gemini.
  - Thought signatures are stored base64-encoded in `provider_data`, on each `ToolCall` and (for text parts) on the `Message`, and restored on the way out.
  - A blocked prompt or safety stop is not an exception: it returns an empty or partial reply with `StopReason.BLOCKED`.
  - An unusable tool call (`MALFORMED_FUNCTION_CALL`, `UNEXPECTED_TOOL_CALL`, `TOO_MANY_TOOL_CALLS`) raises `MalformedToolCallError`, a `RetryableModelError` carrying Gemini's `finish_message`, so `RateLimitedClient` resends the request. `MISSING_THOUGHT_SIGNATURE` means the adapter failed to send a signature back, a bug on our side, so it raises a non-retryable `InvalidRequestError`.
  - Requests time out after 120 s (`HttpOptions(timeout=120_000)`).
  - Errors: 429 → `RateLimitedError` with the `RetryInfo` delay, or `QuotaExhaustedError` when a `QuotaFailure` names a per-day quota; 408 → `ModelTimeoutError`; 401/403 → `AuthenticationError`; other 4xx → `InvalidRequestError`; 5xx → `ServerError`; network failures and timeouts → `ModelTimeoutError`; anything else → `ModelError`.
- **Alternatives:** reject multiple system messages; one turn per tool result; raise on blocked replies; Gemini's restricted `Schema` type.
- **Why:** Gemini expects all results of one reply in a single turn and rejects turns with no parts. Sending back an id Gemini never issued could confuse its matching. Base64 keeps signatures safe through JSON traces. A blocked reply is something the loop should decide about (D-10), not a crash. Detecting daily quota stops pointless retries until midnight Pacific. A malformed tool call is a bad sample, not a bad request: sampling again usually fixes it, and retrying keeps provider quirks out of the loop and `StopReason` unchanged. Alternatives considered: a new `StopReason` that the loop reacts to, or turning the output into an invalid `ToolCall` (risky, because Gemini may reject a call to a function it never declared).
- **Revised:** 2026-12-18: 120 s timeout, 408 as a timeout, unusable tool calls retried, missing signature as a bug.

### D-20: Ollama adapter, and retries without a rate limiter for local models
- **Status:** accepted 2026-12-20
- **Date:** 2026-12-18
- **Decision:** plain httpx to `/api/chat` with `stream: false`. Tool results carry `tool_name` (Ollama has no call ids), and call ids are generated locally. Arguments arrive as an object; a JSON string is parsed too, and anything unparseable goes under `RAW_ARGUMENTS_KEY` (D-12). `done_reason` `length` → `MAX_TOKENS`. Errors: timeouts, connection refused and other transport failures → `ModelTimeoutError` (retryable, D-3); 404 → `InvalidRequestError` with an "is the model pulled?" hint; other 4xx → `InvalidRequestError`; 5xx → `ServerError`. `RateLimitedClient` accepts `limiter=None`, and `harness chat` gives Ollama retries only. `ModelClient` gained a default no-op `aclose()` so the CLI can always close its client.
- **Alternatives:** the `ollama` Python SDK; a rate limiter with huge limits for Ollama; no retries for Ollama.
- **Why:** raw HTTP shows the exact JSON on the wire (the reason for this adapter's design). A local server has no quota to protect, but a model loading on first use can still drop or time out a request.
- **Cost:** with Ollama not running, a turn takes about 15 s of retries before the error appears. Ollama matches a result to its call only by `tool_name` and order, so parallel calls to the *same* tool in one reply (say, two `read_file` calls) can't be told apart by the model except by the order of the results. Harness keeps results in call order, but a model may still mix them up.

### D-21: `harness chat` settings and behaviour
- **Status:** accepted 2026-12-20
- **Date:** 2026-12-18
- **Decision:** Gemini limits come from `GEMINI_RPM` / `GEMINI_TPM` / `GEMINI_RPD`, defaulting to 10 / 250,000 / 250. `.env` is searched from the current directory upwards. Input is read with a plain blocking `input()`. A failed turn is printed and dropped from the history; blocked and cut-off replies are labelled; token totals are printed on exit.
- **Alternatives:** hard-coded limits; `asyncio.to_thread(input)`.
- **Why:** free-tier limits differ per model and change often, so they belong in config, with low defaults that fail safe. Nothing else runs while waiting for the user, so blocking is harmless, and it lets Ctrl-C work: a thread blocked in `input()` keeps the process alive after Ctrl-C until Enter is pressed.

### D-22: `read_file` and `list_dir` behaviour
- **Status:** accepted 2026-12-20
- **Date:** 2026-12-18
- **Decision:** both resolve paths through one helper that refuses absolute paths and anything that resolves outside the repo root (`..`, symlinks). `read_file` returns the whole file, refusing files over 200 KB, files that aren't UTF-8, and files that may hold secrets: `.env` and `.env.*` (but not `.env.example`), `*.pem` and `*.key`. The secret check runs on the resolved name, so a symlink to `.env` is refused too, and runs before the existence check, so it doesn't reveal whether the file exists. `list_dir` is non-recursive, sorted, marks directories with `/`, hides cache and dependency directories (`.git`, `.venv`, `__pycache__`, `node_modules`, tool caches) but shows other dotfiles, says "(empty directory)" when empty, and lists at most 500 entries. File work runs in `asyncio.to_thread`.
- **Alternatives:** line ranges for `read_file`; truncating big files; recursive listing; honouring `.gitignore`.
- **Why:** containment is the security boundary, so it lives in one tested place, and `resolve()` follows symlinks before the check. Anything `read_file` returns is sent to Gemini, whose free tier may use it for training, so secrets must never be readable. 200 KB is about 50,000 tokens, already a large share of a context window. An empty result can confuse a model, so the empty case is spelled out. Line ranges and output truncation are better decided with context management (M7), once real runs show what big files cost.

---

## Agent events (`harness/agent/events.py`)

### D-25: Every event carries `run_id` and `at`
- **Status:** accepted 2026-12-20
- **Date:** 2026-12-20
- **Decision:** a shared `_EventBase` gives every event `run_id: str` and `at: datetime` (UTC, set when the event is created).
- **Alternatives:** no shared fields; `run_id` only.
- **Why:** the API will run tasks in parallel and must tell their events apart, and traces need order and timing for evals (M9). Adding the fields later would mean retrofitting in M10, and older traces would have no ids.
- **Cost:** two extra fields to fill in every test and every place the core builds an event.

### D-26: Events are frozen and reject unknown fields
- **Status:** accepted 2026-12-20
- **Date:** 2026-12-20
- **Decision:** `ConfigDict(frozen=True, extra="forbid")` on `_EventBase`.
- **Alternatives:** frozen but ignore unknown fields; mutable.
- **Why:** a trace must be exactly what the core emitted, and a front-end must not be able to change it. Ignoring unknown fields lets typos pass silently. Matches D-16 for the core types.
- **Cost:** removing or renaming a field later breaks parsing of old traces unless they are migrated.

### D-27: `step` counts model calls, starting at 1
- **Status:** accepted 2026-12-20
- **Date:** 2026-12-20
- **Decision:** `step: int = Field(ge=1)` is the number of the model call; `max_steps` is checked against it.
- **Alternatives:** start at 0; count tool calls.
- **Why:** `max_steps` doubles as a guard on API requests (and so on the free-tier quota), and "step 3/20" can be shown directly. Starting at 0 invites off-by-one errors, and counting tool calls would stop the cap from limiting requests.

### D-28: Every call closes with one `ToolFinished` carrying an `outcome`
- **Status:** accepted 2026-12-20
- **Date:** 2026-12-20
- **Decision:** `ToolFinished.outcome` is `Literal["ran", "failed", "denied", "refused"]`; denied and refused calls also get a `ToolFinished`.
- **Alternatives:** a separate `ToolCallDenied` event; only `ToolResult.is_error`.
- **Why:** keeps D-23 (N requested = N finished), gives front-ends one shape to render, and lets the D-24 error counter check `outcome != "ran"`. A separate event means two shapes and a risk of not sending the model a result; `is_error` alone can't tell a crash from a denial.

### D-29: `Done.reason` is a `RunStopReason`; a model failure is `Error`
- **Status:** accepted 2026-12-20
- **Date:** 2026-12-20
- **Decision:** `RunStopReason(StrEnum)` with `finished`, `max_steps`, `too_many_errors`. `Done` also carries `steps`, `usage` and `final_text`; `Error` carries `message`, `error_type`, `steps` and `usage`.
- **Alternatives:** `model_error` as a `Done` reason; raise instead of emitting `Error`.
- **Why:** "finished" and "broke" are different things with different fields, and each run still ends with exactly one terminal event (D-23). Raising would drop an SSE stream with no reason given.

### D-30: `ToolCallRequested` omits `provider_data`; `ToolFinished` carries the full result
- **Status:** accepted 2026-12-20
- **Date:** 2026-12-20
- **Decision:** `ToolCallRequested` has `call_id`, `name` and `arguments`; `ToolFinished` has the whole `ToolResult`, untruncated.
- **Alternatives:** include `provider_data`; truncate output in the event now.
- **Why:** `provider_data` is adapter-only (D-1), so front-ends stay provider-neutral. Truncation belongs to context management (M7), and full traces help debugging.
- **Cost:** large tool outputs make large events until M7.

---

## Open: to decide (Arjun)

Answer each in its own entry above when you decide. The docstrings in the code list the details.

### M2: agent core
- The API's approver for "ask" (auto-deny, allow-list, pause-and-approve): decide in M10.

### M3: tools and permissions
- Do rules look at arguments (e.g. allow `edit_file` only under `src/`)? For now each tool refuses secrets and paths outside the repo itself (D-22, D-39 to D-41).
- `run_tests` kills only the direct child on timeout; a test runner's own child processes may outlive it. Revisit with process groups / job objects if it bites (needed anyway for the M10 sandbox).

---

## Quick log

Short entries, per the Working rules in CLAUDE.md: date — decision — one-line reason. Promote one to a full entry if it needs alternatives spelled out.

- **D-23:** 2026-12-20 — Events are `StepStarted`, `ModelText`, `ToolCallRequested`, `PermissionRequired`, `ToolFinished`, `Done`, `Error`; every run ends with exactly one `Done` or `Error`, as the last event; the rule's "ToolResult" event is named `ToolFinished` — matches Arjun's Working rules and ARCHITECTURE.md section 2, and `ToolResult` is already the core type the event carries.
- **D-24:** 2026-12-20 — `AgentCore` holds client, registry, policy, approver, `max_steps` (20) and `max_errors_in_a_row` (3, counting denials and refusals, reset by a success); `run_loop(task)` is its async-generator method; `ModelError` from the model yields `Error`, other exceptions propagate — the CLI and API build the core once and run tasks on it, limits are checked at construction, and hiding bugs as `Error` events would make them hard to find.
- **D-31:** 2026-12-28 — `Tool.spec()` sends the Pydantic schema minus `title` keys and the args model's top-level `description`, keeping `additionalProperties: false`; nested `$defs`/`$ref` are left as they are — titles and the docstring repeat what the model already has and cost tokens on every request, and no tool has nested arguments yet.
- **D-32:** 2026-12-28 — `ToolRegistry.execute` checks in order: unknown tool (lists the available ones), unparseable JSON arguments (`RAW_ARGUMENTS_KEY`, says so with the raw text), Pydantic validation (`field: message` pairs, no URLs or input echo), then `ToolError` (its message) and any other `Exception` (`internal error in <tool>`, traceback logged); output is not truncated — each message tells the model exactly what to fix, and truncation belongs to M7 (D-30).
- **D-33:** 2026-12-28 — `PermissionPolicy` maps tool name to `Verdict` (copied at construction), default `ASK`; reasons read `rule for read_file: allow` / `no rule for run_tests; default is ask`; the CLI allows `read_file` and `list_dir` and asks for everything else — `ASK` fails safe for MCP tools that arrive with no rule, and per-rule reason text can come later if a rule needs explaining.
- **D-34:** 2026-12-28 — The CLI prints one line per event (tool output as a size or a 120-char preview, arguments shortened to 60 chars each and 200 per call); `StdinApprover` allows only `y`/`yes`, and anything else, an empty line or EOF refuses — the terminal stays readable on large files, and refusing is the safe default.
- **D-35:** 2026-12-28 — Tool calls from one reply run one at a time, in order — an `ASK` prompt can't be interleaved with other calls, results stay in call order for free, and today's tools are fast file reads; revisit with `asyncio.gather` for allowed calls if `run_tests`-style tools make it slow.
- **D-36:** 2026-12-28 — The system prompt is `SYSTEM_PROMPT` in `agent/loop.py`, overridable through `AgentCore(system_prompt=...)`; it tells the model to look before answering, use repo-relative paths, react to errors, and finish with a reply that has no tool calls — one place to read and change it, and tests and evals can swap it.
- **D-37:** 2026-12-28 — A call to an unknown tool skips the policy and goes straight to the registry, which returns an error listing the real tools (`outcome="failed"`) — asking the user to approve a tool that doesn't exist is pointless, and the default `ASK` would otherwise prompt for every typo.
- **D-38:** 2026-12-28 — The error counter is checked after all calls of a reply have settled (so every `ToolCallRequested` still gets its `ToolFinished`); `Error.steps` counts the step whose model call failed; `run_task` returns `False` after `Error`, and `harness run` then exits with code 1 — keeps the event contract intact, and scripts can tell a failed run from a finished one.
- **D-39:** 2026-12-29 — `edit_file` is search-and-replace: `old_text` must occur exactly once (0 or 2+ is an error telling the model how to fix it); an empty `old_text` creates a new file and refuses to overwrite one; it keeps a file's `\r\n` line endings, and refuses secret files, binary files and files over 200 KB, like `read_file` — exact text is what models reproduce most reliably (line numbers drift, diffs are easy to malform), the uniqueness rule stops edits landing in the wrong place, and it's the style Claude Code uses.
- **D-40:** 2026-12-29 — `grep` is pure Python `re` over `os.walk`, skipping `NOISE_DIRS`, symlinks out of the repo, secret, binary and oversized files; output is `path:line: text`, up to 100 matches of 200 chars each, then a count of the rest — no dependency on ripgrep being installed, the same secret rules as `read_file`, and the caps keep one broad search from flooding the context.
- **D-41:** 2026-12-29 — `run_tests` runs a command the harness chooses (detected from `go.mod` / `pyproject.toml` / `package.json`, or `--test-command`), never one from the model; the model may only add a target, which can't start with `-` and must resolve inside the repo; no shell, stdin closed, env vars that look like secrets removed, 300 s timeout, output is the exit code plus the last 8,000 chars; a failing test is a normal result, not a tool error — letting the model pick the command would be arbitrary code execution, failures are printed at the end of test output, and failing tests are information the model needs, not a broken tool (they don't count towards `max_errors_in_a_row`).
- **D-42:** 2026-12-29 — Optional tool arguments are plain strings with `""` meaning "not given", never `str | None` — `None` makes Pydantic emit `anyOf` with a `null` type, which Gemini's schema subset and small Ollama models handle poorly; flat schemas are the safe common ground. The CLI allows `grep` without asking and asks for `edit_file` and `run_tests`.
- **D-43:** 2026-12-29 — Traces are JSONL: a `TraceHeader` line (`kind`, `version` 1, task, model, repo, start time), then one event per line in `event_adapter` JSON, flushed per line; one file per run named `<UTC time>-<run id>.jsonl` in `~/.harness/traces/` (`--trace-dir`, `--no-trace`); `harness replay [FILE]` re-renders a run (newest by default) and says if it ended early; readers reject newer versions — JSONL can be appended as the run goes and still read after a crash, the events already have a JSON form, the header carries what events don't (task, model), the version lets the format change later, and keeping traces out of the target repo stops them being committed or grepped. **Format accepted by Arjun on 2026-12-29.**
- **D-44:** 2026-12-29 — The CLI shows a `run_tests` result as `<- tests passed|failed (exit code N): <last output line>`, read back by `parse_test_status` in `run_tests.py` (falling back to the size line for any other text); `harness replay --full` prints every tool's whole output under its result, indented with `   | ` — whether the tests passed is the one thing to see at a glance, the format lives next to the code that writes it, and full outputs belong in replay (the trace has them) rather than cluttering live runs.
- **D-45:** 2026-12-29 — The default Gemini model is `gemini-3.5-flash`, set in `.env` (`GEMINI_MODEL`) — probed with the free-tier key: `gemini-2.5-flash` is no longer available to new users, `gemini-3.8-flash` was overloaded (503), and `3.5-flash` and `3.5-flash-lite` both answered; Flash over Flash-Lite for better tool use, with Lite as the fallback if the daily quota runs short. Model IDs change: re-check when runs start failing with 404.
- **D-46:** 2026-12-29 — MCP servers are listed in a JSON file in the `mcpServers` format of Claude Desktop / Claude Code (`command`, `args`, `env`, optional `"type": "stdio"`), default `~/.harness/mcp.json`; a missing default file means no servers; HTTP entries (`url`) are refused with a clear message; server names are `[a-z][a-z0-9_]{0,31}` because they become tool-name prefixes; each server gets a scrubbed copy of our environment plus its `env` — reusing a format people already have means server setups can be copied as-is, the file lives with the user (not in the repo being edited), and third-party servers shouldn't see our Gemini key unless the config passes it on purpose.
- **D-47:** 2026-12-29 — The `mcp` SDK (2.4.1) is a **dev** dependency, used only for the test server in `tests/fixtures/`; the client is hand-written JSON-RPC (protocol before SDK). The client asks for protocol `2025-11-25` (what the SDK's server answered when offered `2026-07-28`) and accepts `2025-11-25`, `2025-06-18` and `2025-03-26` — the course goal is to understand the wire protocol, a real SDK server keeps our client honest, and the SDK can still be compared against later.
- **D-48:** 2026-12-29 — An MCP server's tools are registered as `McpTool`s named `<server>__<tool>` (lowercased, unsafe characters → `_`, cut to 64 chars with a hash suffix); the spec passes the server's `inputSchema` through minus `$schema` and `title` keys (adding `"type": "object"` if missing), and the registry doesn't validate arguments (the server does); `isError` results and MCP errors become `ToolError`s, so the model sees them as error results; a server that fails to start or answer is skipped with a warning and the run goes on without it; servers are closed after the run through an `AsyncExitStack`; MCP tools have no permission rule, so they default to `ASK` (D-33) — the prefix keeps two servers' `search` tools apart and shows where a tool comes from, re-validating a schema we didn't write would only add ways to disagree with the server, and one broken server shouldn't stop a run that may not need it.
- **D-49:** 2026-12-29 — `initialize` waits up to `STARTUP_TIMEOUT` (120 s); every later request waits `DEFAULT_TIMEOUT` (30 s) — `uvx`/`npx` download the server on first use: a live run against `mcp-server-time` timed out at 30 s while uvx was downloading, and killing it mid-download meant the cache never filled, so it failed every time. Once started, a server that's slow to answer is broken.
- **D-50:** 2026-12-29 — The code-search server lives in `servers/code_search/`, is installed as the `code_search` package by the same project, and runs as `harness-code-search serve|index|query`; its dependencies (`fastembed`, `numpy`, `mcp`, `pydantic`) are the `code-search` extra, which the dev group pulls in; it never imports `harness` — one `uv sync` gives both programs, the harness alone doesn't need ONNX or numpy, and staying independent keeps it usable from any MCP client.
- **D-51:** 2026-12-29 — Embeddings are `BAAI/bge-small-en-v1.5` (384 dims) through `fastembed` on the CPU, cached in `~/.harness/models`; vectors are normalised to unit length; `HashEmbedder` (bag of hashed words) stands in for tests — bge-small is the size CLAUDE.md budgets for (≈70 MB, ONNX, fits the 512 MB host), it embedded 100 snippets in 1.6 s on this laptop, fastembed's default cache is a temp folder that gets wiped, and tests shouldn't download a model (the one real-model test runs with `HARNESS_SLOW_TESTS=1`).
- **D-52:** 2026-12-29 — The index is brute-force numpy (a `(chunks, dim)` float32 matrix; search is one matrix-vector product), saved per checkout in `~/.harness/index/<repo>-<path hash>/` as `meta.json` (index version, chunker version, embedder, file sha256s), `chunks.jsonl` and `vectors.npy`, written to a temp folder and swapped in; on every start only files whose hash changed are chunked and embedded again, and a version or embedder mismatch rebuilds everything; secret files (`.env`, `*.pem`, `*.key`, ...), noise folders, binaries and files over 200 KB are never indexed — a repo like GFS has a few thousand chunks at most, where brute force takes milliseconds and a vector database would be one more thing to run; the index is a rebuildable cache, so its format can change by bumping a version; and search results go to a cloud model, so secrets must never be in it.
- **D-53:** 2026-12-29 — The server is written with the SDK's `MCPServer` (the client side was written by hand in M4) and exposes one tool, `search_code(query, k=8)`, returning numbered hits as `path:start-end (kind name)` plus at most 40 lines of code each; the index is refreshed before the server starts answering (within Harness's 120 s `initialize` window, D-49) — the protocol was already learned on the client side, one well-described tool is easiest for the model to use, and citations let the agent `read_file` the rest.
- **D-54:** 2026-12-29 — The embedded text of a chunk is `path\nkind name\ntext` (`embedding_text` in `index.py`) — a query about "the master's lease" can then match `master/lease.go` even if the code never says "master". Check with retrieval numbers once search exists.
- **D-55:** 2026-12-29 — Chunking uses tree-sitter (`tree-sitter` 0.27 with the Go and Python grammars): every top-level function, method, type, `const` and `var` is a chunk with the comments directly above it; methods are named `Receiver.Method`; a Python class over 120 lines splits into its methods; anything longer becomes 120-line windows overlapping by 20 that keep the declaration's kind and name; code between declarations becomes `block` chunks; other files and files with syntax errors fall back to line windows — one parser API for every language (adding one is a grammar package and a `_describe` case), it tolerates real code, and doc comments are where a function says what it does in English, which is what queries look like. (Written by Claude Code at Arjun's request, "complete M5".)
- **D-56:** 2026-12-29 — Search: `tokenize` splits identifiers at `_` and case changes and also keeps the whole identifier (`chunkServerID` → `chunk`, `server`, `id`, `chunkserverid`), no stemming or stop words; BM25 with `k1` = 1.2, `b` = 0.75 over the path, name and whole chunk, counting each distinct query term once; vectors by dot product; hybrid takes the top 50 of each and fuses with reciprocal rank fusion (`k` = 60) — on the GFS eval (`evals/retrieval/gfs.json`, 24 queries) hybrid had the best recall: R@5 0.79 vs 0.75 vector and 0.50 BM25, MRR 0.56 vs 0.56 and 0.40; RRF needs no weight to tune, and BM25 still catches exact identifiers that vectors miss.
- **D-57:** 2026-12-29 — Generated files (a `Code generated ... DO NOT EDIT` / `Generated by ... DO NOT EDIT` comment in the first 8 KB) are not indexed — in GFS they were 374 of 703 chunks (`*.pb.go`), more than half the indexing time, showed up in results ahead of the real code, and the agent must never edit them anyway.
- **D-58:** 2026-12-29 — Only the first 1,000 characters of a chunk's text (path, name, signature, doc comment, first lines) are embedded; BM25 still sees all of it; `serve` builds the index on a background thread and `search_code` answers "still being built ... use grep meanwhile" until it is ready — bge-small runs at roughly 800 tokens/s on this laptop's CPU (ONNX defaults were the fastest of the settings tried), so GFS's 329 chunks take about 2–3 minutes the first time (0.3 s when nothing changed); on GFS the 1,000-character cap cut indexing time by 16% with the same hybrid recall (R@5 0.79), while 600 characters lost vector quality (MRR 0.55 → 0.49); building in the background keeps the server inside Harness's 120 s startup window (D-49).
- **D-59:** 2026-12-29 — Retrieval is measured with `harness-code-search eval --repo <gfs clone> evals/retrieval/gfs.json`: recall@1/5/10 and MRR per mode; relevant answers are `path#name`, pinned to GFS commit 19c9510, and the runner fails on keys no chunk has — "measure, don't guess" for every retrieval change from here; the queries were written after reading the code's doc comments, paraphrased on purpose, so real-world numbers will be somewhat lower.
- **D-60:** 2026-12-29 — No reranker for now — a cross-encoder reads the query with each candidate: re-scoring the top 20 is about 6,000 tokens per search, about 7 s at the ~800 tokens/s bge-small measured on this CPU, too slow for a tool the agent calls interactively, while hybrid already finds 79% of eval answers in the top 5. (The quality check itself didn't run: downloading `Xenova/ms-marco-MiniLM-L-6-v2` from Hugging Face stalled twice at 722 KB.) Revisit with `harness-code-search eval` if a faster host or a smaller reranker appears.
- **D-61:** 2026-12-29 — `search_code` returns 5 hits by default (was 8) and its arguments carry descriptions (plain words or identifiers, not a regex or path; use `grep` for patterns) — in the first live run on GFS (Flash-Lite, 8 steps, correct cited answer), Gemini sent `grep`-style `pattern`/`path` arguments three times, and one search returned 13.5K characters; on the eval, recall@5 equals recall@10, so fewer hits save context without losing answers.
- **D-62:** 2026-12-29 — An `mcpServers` entry may list `"allowTools": [...]`, the server's own tool names that run without asking (e.g. `["search_code"]` for code search); every other MCP tool still defaults to `ASK` (D-48). The CLI turns them into `ALLOW` rules (`allowed_mcp_tools`, `build_policy(allowed)`) — the user writes the list, so nothing depends on trusting a server: MCP's `readOnlyHint` annotation was the alternative, but the spec says clients must treat annotations as untrusted, and a buggy or hostile server could mark a write tool read-only. It is a Harness-only key, so this file is no longer exactly Claude Desktop's format; servers without it are unchanged.
- **D-63:** 2026-12-29 — The approval prompt is just `Allow <tool>? [y/N]`, and a displayed call lists `path` first, the other arguments in the model's order — the `->` line just above already shows the whole call, and Gemini sends arguments sorted alphabetically, which put `path` last in `edit_file(new_text=..., old_text=..., path=...)`.
- **D-64:** 2026-12-31 — Memory is a per-repository notes file outside the repo, `~/.harness/memory/<repo>-<path hash>/notes.md`, one dated `- ` line per note; the agent adds notes with a `remember` tool (allowed without asking: it only writes there); notes are single-line, at most 300 characters, and past 4,000 characters in total the oldest are dropped; every run starts with them in the system prompt, after the repo's `AGENTS.md` (read-only, cut at 8,000 characters) — outside the repo the notes can't be committed, grepped or edited by `edit_file`, and a scratch clone keeps them (same path hash as the index, D-52); a small cap matters because the system prompt is resent on every step; `AGENTS.md` is the cross-tool convention for project instructions, and `CLAUDE.md` is deliberately not read. Alternatives: notes inside the repo (`.harness/notes.md`: shared through git, but the agent could commit or edit them), a vector store of memories (overkill for a few dozen lines).
- **D-65:** 2026-12-31 — Skills are folders holding a `SKILL.md` with `name` and `description` front matter (the Agent Skills layout), looked up in the repo's `.harness/skills/` first, then `~/.harness/skills/`; the system prompt lists only each skill's name and description, and the `load_skill` tool (allowed without asking) returns the instructions; `harness run --skill NAME` puts a skill's instructions straight into the system prompt; invalid skills are skipped with a warning; the front matter is parsed by hand (`key: value` lines) — loading on demand ("progressive disclosure") keeps unused skills to one line of prompt each, the format matches what other agents use so skills can be shared, and a YAML dependency isn't worth two string fields.
- **D-66:** 2026-12-31 — Tool outputs are clipped to 20,000 characters (≈5K tokens) when they enter the history, keeping the first two thirds and the last third around a `[... N characters cut to save context ...]` note; the `ToolFinished` event and so the trace keep the whole output; token counts are estimated as characters / 4 plus 4 per message — one `read_file` of a 200 KB file or a long test log would otherwise be resent on every later step; the end of an output is where test failures and summaries are, so it is kept; an estimate needs no tokenizer or API call and only has to be good enough to decide when to shorten. Closes the "truncate here, or leave it to M7" question in `ToolRegistry.execute` (D-32): the registry still returns everything, and the loop's `ContextManager` decides what the model sees.
- **D-67:** 2026-12-31 — Before each model call, if the estimated history is over `HARNESS_CONTEXT_TOKENS` (default 50,000; at least 1,000), the outputs of old tool calls are replaced, oldest first, by `[output of <tool> removed to save context (N characters); call the tool again if you need it]` until it fits; the system prompt, the task and the last 3 model turns are never touched, and every tool message stays — old file contents and test logs are the bulk of a long run and the cheapest thing to drop (the model can read the file again), while removing whole messages would break the call/result pairing the model APIs require; trimming costs nothing, needs no model call and is deterministic, so it goes before any summarising; 50K tokens keeps a free-tier step well inside the 250K tokens-per-minute budget while still holding several whole files. The budget is per request, not per run: the run's total tokens still grow with every step.
- **D-68:** 2026-12-31 — If the history is still over budget after trimming, everything between the task and the last 3 model turns is summarised by one model call (no tools; a fixed prompt asking for findings with exact names, changes, test results, failed attempts and what is left, at most 300 words; tool outputs clipped to 2,000 characters in the transcript) and the summary is appended to the task message under `# Progress so far ...`; a later compaction passes the earlier summary in and replaces it; the run emits a new `ContextCompacted` event (removed messages, estimated tokens before and after, the call's usage, which is added to the run's total); a failed summarising call ends the run with `Error`, like any model error after retries (D-24) — summarising keeps what was learned, where dropping old turns would lose it; putting the summary in the task message keeps the user/assistant alternation and the call/result pairs intact; cutting at an assistant turn means no tool result is left without its call. The event is additive: old traces still read, and the trace format version stays 1.
- **D-69:** 2026-12-31 — Plan-then-execute is opt-in (`harness run --plan`): before step 1, one model call with the run's system prompt, the tool names and no tools to call asks for 3–7 numbered steps; the plan is shown as a new `PlanCreated` event and appended to the task message under `# Your plan ...` (an empty plan is skipped; a failed call ends the run with `Error` at step 0) — writing the plan first makes the model think about where to look and how to verify before it starts reading files, and the plan stays in the prompt for every later step, so it survives compaction (which keeps the task message); passing no tools stops the planning call from starting the work; it costs one request, which on a 20-requests-a-day free tier is why it isn't the default. Alternatives: a plan tool the model updates as it goes (Claude Code's todo list) — more flexible but more calls; a separate planner model — no second model on the free tier.
- **D-70:** 2026-12-31 — Self-check is opt-in (`harness run --check`): when the model gives a final answer, the harness runs a `Checker`; `TestsCheck` runs the registry's `run_tests` (the harness-chosen command, D-41) without asking, since the user asked for checks; the result is a new `CheckFinished` event; a failure goes back to the model as a user message with the report (clipped to 4,000 characters) and the loop continues, up to 3 checks (`max_checks`), after which the run ends with `Done(reason=check_failed)` and `harness run` exits with code 1; `--check` without a known test command is a config error; checkers can be combined with `AllChecks` (stops at the first failure) — models often declare victory without running the tests, and a check the harness runs itself can't be skipped; returning the failure as feedback rather than ending the run is the cheap self-correction loop; the cap stops a model that can't fix it from burning the daily quota; exit code 1 lets scripts and the M9 evals tell "claimed done but failing" from success. Checks run inside the same `max_steps` budget.
- **D-71:** 2026-12-31 — Spec-driven tasks: `harness run --spec FILE` (instead of a task) wraps the spec (UTF-8, at most 20,000 characters) in a fixed instruction to meet every acceptance criterion, run the tests and say how each criterion is met; it turns on planning (D-69) and a check made of the tests (when a test command is known) followed by `ReviewCheck`: one model call with the spec and a transcript of the run (tool outputs clipped, at most 60,000 characters) that judges each criterion on evidence in the transcript, not on the agent's claims, and must end with `VERDICT: PASS` or `VERDICT: FAIL` (no verdict counts as a failure); review failures go back to the agent like test failures (D-70) — a spec makes "done" explicit, tests can only check what they cover, and a second reading of the transcript against the criteria catches requirements the agent forgot; the reviewer is the same model, so it is a self-check, not an independent judge: it can be fooled, which is why tests run first. Cost: a plan call plus one review per final answer.
- **D-72:** 2026-12-31 — `remember`'s description now asks for facts that stay true, not a log of the run's changes; `examples/` holds a sample skill (`go-tests`) and a sample GFS spec — in the first live run with memory (Flash-Lite, `--plan --check`, a planted bug in GFS's `Registry.Sweep`: fixed in 13 steps, 92K input tokens, check passed first time) the agent saved a description of its own fix, which future runs don't need once the fix is committed.
- **D-73:** 2026-12-31 — The bug-fix evals run on three small Python repositories kept in `evals/repos/` (`textkit`: text utilities, `ledger`: money in integer cents, `algos`: search, intervals, graphs, an LRU cache), 54 passing pytest tests in all, each repo its own project excluded from Harness's ruff config — repos written for the purpose are small enough to fit a free-tier run (a task costs ~10 requests), run offline with the Python and pytest Harness already has, and can't have their fixes memorised by the model the way public SWE-bench repos might; Python keeps the test command the same on every machine (GFS needs Go, and its tests take seconds). Alternatives: SWE-bench Lite (Docker images, large repos, far beyond the quota), GFS only (one repo, Go toolchain).
- **D-74:** 2026-12-31 — A task is a JSON entry (`evals/tasks/bugfix.json`, 15 tasks, 5 per repo): the repo, exact-text edits that plant one bug (each `old` must occur once, like `edit_file`), an issue written as a user would report it (the symptom, not the location), a test command (default `{python} -m pytest -q -p no:cacheprovider`, `{python}` being Harness's interpreter) and protected paths (default `tests`); the clean repos and the planted bugs are checked by the normal test suite (each clean repo passes, each bug makes its tests fail), so a task can't silently go stale — planting bugs as edits keeps one copy of each repo instead of 15, the repo's own tests double as the grader (SWE-bench's FAIL_TO_PASS idea without hidden tests), and protecting `tests/` stops a "fix" that edits the test; the dataset check runs offline in CI (≈50 s on this laptop: one pytest run per repo and per task).
- **D-75:** 2026-12-31 — The runner (`harness/evals/runner.py`) gives each task a fresh copy of its repo in a temporary folder, plants the bug and runs an unattended `AgentCore` on the issue text plus "fix the code, not the tests": every call is approved, memory and skills are off, the context manager is on, `--plan`/`--check` are options, 20 steps and 600 s per task; the grade is the harness's own test run afterwards plus an unchanged-`tests/` check, never the agent's claim; each task records pass, stop reason, steps, tokens, time and its trace; results are rewritten to a JSON file after every task, and a `QuotaExhaustedError` stops the run (marked incomplete) since every later task would fail the same way — isolation (no memory, fresh copy) keeps tasks independent and runs comparable, grading by the harness is what makes the pass rate mean something, and partial results survive an interrupted free-tier run.
- **D-76:** 2026-12-31 — `harness eval [TASKS] [--task ID] [--plan] [--check] [--label]` prints one line per task (pass/fail, steps, input tokens, time, stop reason, changed protected files) and a summary, and saves `evals/results/<UTC time>-<model>-<label>.json` (label defaults to `baseline`, `plan`, `check` or `plan-check`); it exits 1 if the run stopped early; `harness eval-report FILE...` prints runs side by side with pass rate, mean steps, tokens and time — results are committed, so the pass rate is tracked across changes in git history next to the code that produced it, and a side-by-side table is what answers "did `--plan` help?".
- **D-77:** 2026-12-31 — First eval runs (Flash-Lite, `evals/tasks/bugfix.json`): baseline 15/15, 8.2 steps on average, 224K input tokens, 714 s; `--plan --check` 15/15, 7.2 steps, 209K input tokens, 718 s (plus one planning request per task; every self-check passed first time, so the model never claimed a fix that wasn't one) — the set is saturated: it can't show whether `--plan` or `--check` raise the pass rate, only that they don't cost more on easy bugs, so a harder set follows (D-78). Results files now store a trace's file name, not its full local path, and `eval-report` columns are named `<task set>/<label>` with the model shown once.
- **D-79:** 2027-01-01 — MCP servers now get an allowlist of our environment (`harness/safe_env.py`: `PATH`, home, temp, locale and the Windows system folders; the MCP SDK's idea, plus `TMP`, `LANG`, `LC_ALL`, `TMPDIR`), matched case-insensitively on Windows, plus the config's `env`; `run_tests` keeps its denylist (D-41) — a denylist only removes the secret names we thought of (`GH_PAT` passed), while an MCP server is third-party code that needs nothing of ours beyond the basics; test runners are the repo's own toolchain and need its variables (`GOPATH`, `GOCACHE`, `JAVA_HOME`, virtualenvs), so an allowlist there would break runs. Checked live: the code-search server still starts through `uv run` with the allowlist.
- **D-80:** 2027-01-01 — MCP servers and test runs start in their own process group on POSIX (`start_new_session`), and stopping them kills the whole tree (`harness/process.py`: `os.killpg` on POSIX, `taskkill /F /T` on Windows); an MCP server's tree is swept even after a clean exit, and a test run's on timeout or cancellation — wrappers (`npx`, `uvx`, `go test`, `cmd /c`) start processes of their own, and killing only the direct child left those running (seen when an eval was stopped). Tested with system programs (`cmd` + `ping`, `sh` + `sleep`): a venv's `python.exe` on Windows is a launcher whose job object kills its children anyway, which made a Python-only test pass with the old code. Alternative: Windows job objects (what the MCP SDK uses) — more robust against processes that detach, but needs Win32 calls through ctypes; `taskkill /T` is enough for trees that stay attached.
- **D-78:** 2027-01-01 — A second task set, `evals/tasks/hard.json` (5 tasks: two bugs in two files twice, symptom-only issues, a BFS queue turned into a stack, NFKD instead of NFC), checked by the same dataset test, with task ids unique across sets; first runs (Flash-Lite): baseline 5/5, 10.0 steps on average, 89K input tokens, 296 s; `--plan --check` 5/5, 11.2 steps, 131K input tokens (+47%), 366 s — harder tasks took more steps (10 vs 8.2) but still didn't fail, so this set is saturated too and `--plan --check` showed only its cost; with 5 tasks one failure is 20 points, so the next lever for telling options apart is a weaker model (Ollama) or tasks that need several files and a misleading issue, not more tasks like these.
