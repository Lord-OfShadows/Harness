import asyncio
import json
from collections.abc import AsyncGenerator, AsyncIterator

import httpx
import pytest

from harness.agent.events import Done, Event, RunStopReason, StepStarted
from harness.api.app import RateLimits, create_app
from harness.api.config import ApiConfig
from harness.api.runs import Executor, Run, RunManager
from harness.types import Usage

ALICE = "a" * 20
BOB = "b" * 20
REPO = "https://github.com/owner/name"
GATE: asyncio.Event


async def quick(run: Run) -> AsyncGenerator[Event]:
    yield StepStarted(run_id="r", step=1)
    yield Done(run_id="r", reason=RunStopReason.FINISHED, steps=1, usage=Usage(), final_text="ok")


async def gated(run: Run) -> AsyncGenerator[Event]:
    await GATE.wait()
    yield Done(run_id="r", reason=RunStopReason.FINISHED, steps=0, usage=Usage())


def make_client(execute: Executor = quick, **config: int) -> httpx.AsyncClient:
    settings = ApiConfig(tokens=frozenset({ALICE, BOB}), **config)  # type: ignore[arg-type]
    app = create_app(settings, execute)
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test")


def auth(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


async def start(client: httpx.AsyncClient, token: str = ALICE, **body: object) -> httpx.Response:
    return await client.post(
        "/runs", json={"repo": REPO, "task": "fix", **body}, headers=auth(token)
    )


async def wait_done(client: httpx.AsyncClient, run_id: str) -> None:
    manager: RunManager = client._transport.app.state.manager  # type: ignore[attr-defined]
    run = manager.get(run_id)
    assert run is not None and run.task is not None
    await run.task


@pytest.fixture
async def client() -> AsyncIterator[httpx.AsyncClient]:
    async with make_client() as c:
        yield c


async def test_health_needs_no_token(client: httpx.AsyncClient) -> None:
    response = await client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


@pytest.mark.parametrize(
    "headers", [{}, auth("wrong-token-wrong-token"), {"Authorization": "Basic x"}]
)
async def test_runs_need_a_valid_bearer_token(
    client: httpx.AsyncClient, headers: dict[str, str]
) -> None:
    response = await client.post("/runs", json={"repo": REPO, "task": "x"}, headers=headers)
    assert response.status_code == 401
    assert response.headers["WWW-Authenticate"] == "Bearer"


async def test_start_returns_202_with_location_and_status(client: httpx.AsyncClient) -> None:
    response = await start(client)
    assert response.status_code == 202
    info = response.json()
    assert response.headers["Location"] == f"/runs/{info['id']}"
    assert info["status"] in {"queued", "running"}
    assert info["repo"] == REPO
    await wait_done(client, info["id"])
    status = (await client.get(f"/runs/{info['id']}", headers=auth(ALICE))).json()
    assert status["status"] == "finished"
    assert status["final_text"] == "ok"


async def test_bad_repo_url_is_422(client: httpx.AsyncClient) -> None:
    response = await client.post(
        "/runs", json={"repo": "https://evil.example/o/r", "task": "x"}, headers=auth(ALICE)
    )
    assert response.status_code == 422
    assert "github.com" in response.json()["detail"]


async def test_unknown_fields_and_empty_tasks_are_422(client: httpx.AsyncClient) -> None:
    assert (await start(client, task="")).status_code == 422
    assert (await start(client, command="rm -rf /")).status_code == 422


async def test_another_tokens_run_is_404(client: httpx.AsyncClient) -> None:
    run_id = (await start(client)).json()["id"]
    await wait_done(client, run_id)
    assert (await client.get(f"/runs/{run_id}", headers=auth(BOB))).status_code == 404
    assert (await client.get(f"/runs/{run_id}/events", headers=auth(BOB))).status_code == 404
    assert (await client.get("/runs/nope", headers=auth(ALICE))).status_code == 404


def parse_sse(text: str) -> list[dict[str, str]]:
    messages = []
    for block in text.strip().split("\n\n"):
        fields = dict(
            line.split(": ", 1) for line in block.splitlines() if not line.startswith(":")
        )
        messages.append(fields)
    return messages


async def test_events_stream_every_event_then_end(client: httpx.AsyncClient) -> None:
    run_id = (await start(client)).json()["id"]
    await wait_done(client, run_id)
    response = await client.get(f"/runs/{run_id}/events", headers=auth(ALICE))
    assert response.headers["content-type"].startswith("text/event-stream")
    messages = parse_sse(response.text)
    assert [m["event"] for m in messages] == ["step_started", "done", "end"]
    assert [m.get("id") for m in messages] == ["0", "1", None]
    assert json.loads(messages[1]["data"])["final_text"] == "ok"
    assert json.loads(messages[2]["data"])["status"] == "finished"


async def test_last_event_id_resumes_after_that_event(client: httpx.AsyncClient) -> None:
    run_id = (await start(client)).json()["id"]
    await wait_done(client, run_id)
    response = await client.get(
        f"/runs/{run_id}/events", headers={**auth(ALICE), "Last-Event-ID": "0"}
    )
    assert [m["event"] for m in parse_sse(response.text)] == ["done", "end"]


async def test_one_active_run_per_token_and_busy_server() -> None:
    global GATE
    GATE = asyncio.Event()
    async with make_client(gated, max_active_runs=1) as client:
        first = await start(client)
        assert first.status_code == 202
        assert (await start(client)).status_code == 409
        busy = await start(client, BOB)
        assert busy.status_code == 503
        assert busy.headers["Retry-After"] == "60"
        GATE.set()
        await wait_done(client, first.json()["id"])


async def test_runs_per_hour_limit_is_429_with_retry_after() -> None:
    async with make_client(runs_per_hour=1) as client:
        run_id = (await start(client)).json()["id"]
        await wait_done(client, run_id)
        limited = await start(client)
        assert limited.status_code == 429
        assert 3500 < int(limited.headers["Retry-After"]) <= 3600
        assert (await start(client, BOB)).status_code == 202  # per token


def test_rate_limits_slide_with_time() -> None:
    limits = RateLimits(2)
    limits.record("a", now=0)
    limits.record("a", now=100)
    assert limits.retry_after("a", now=200) == 3400
    assert limits.retry_after("a", now=3600) == 0
    assert limits.retry_after("b", now=200) == 0


def test_serve_without_tokens_exits_with_config_error(monkeypatch: pytest.MonkeyPatch) -> None:
    from harness.cli import EXIT_CONFIG, main

    monkeypatch.delenv("HARNESS_API_TOKENS", raising=False)
    assert main(["serve"]) == EXIT_CONFIG
