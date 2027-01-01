"""The HTTP API: start runs on public repos and stream their events (D-83)."""

from __future__ import annotations

import hashlib
import hmac
import math
import time
from collections import defaultdict, deque
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import Depends, FastAPI, Header, HTTPException, Request, Response, status
from fastapi.responses import StreamingResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from harness.api.config import ApiConfig
from harness.api.repo import check_repo_url
from harness.api.runs import Executor, Run, RunInfo, RunManager, RunRequest, ServerBusy

HEARTBEAT_SECONDS = 15.0
"""An SSE comment is sent this often while a run is quiet, so proxies keep the stream open."""

_bearer = HTTPBearer(auto_error=False)


class RateLimits:
    """Per-token limits: ``runs_per_hour`` starts in a sliding hour."""

    def __init__(self, runs_per_hour: int) -> None:
        self.runs_per_hour = runs_per_hour
        self._starts: defaultdict[str, deque[float]] = defaultdict(deque)

    def retry_after(self, owner: str, now: float | None = None) -> int:
        """Seconds until ``owner`` may start a run (0: now)."""
        now = time.monotonic() if now is None else now
        starts = self._starts[owner]
        while starts and starts[0] <= now - 3600:
            starts.popleft()
        if len(starts) < self.runs_per_hour:
            return 0
        return max(1, math.ceil(starts[0] + 3600 - now))

    def record(self, owner: str, now: float | None = None) -> None:
        self._starts[owner].append(time.monotonic() if now is None else now)


def _owner(token: str) -> str:
    """Runs remember a hash of their token, never the token."""
    return hashlib.sha256(token.encode()).hexdigest()[:16]


def caller(
    request: Request,
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(_bearer)],
) -> str:
    """The caller's owner id, from a bearer token the server knows (401 otherwise)."""
    given = credentials.credentials.encode() if credentials is not None else b""
    matched = False
    for token in request.app.state.tokens:  # compare with every token, in constant time
        matched |= hmac.compare_digest(given, token)
    if not matched:
        raise HTTPException(
            status.HTTP_401_UNAUTHORIZED,
            "a valid bearer token is required",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return _owner(given.decode())


Caller = Annotated[str, Depends(caller)]


def sse(index: int | None, event: str, data: str) -> str:
    head = f"id: {index}\n" if index is not None else ""
    return f"{head}event: {event}\ndata: {data}\n\n"


def create_app(
    config: ApiConfig,
    execute: Executor,
    *,
    on_shutdown: Callable[[], Awaitable[None]] | None = None,
) -> FastAPI:
    """The app. ``execute`` does the runs' work; ``on_shutdown`` runs after every active
    run has been cancelled (e.g. closing the model client)."""
    manager = RunManager(
        execute,
        max_active=config.max_active_runs,
        max_kept=config.max_runs_kept,
        timeout=config.run_timeout,
    )
    limits = RateLimits(config.runs_per_hour)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        yield
        await manager.shutdown()
        if on_shutdown is not None:
            await on_shutdown()

    app = FastAPI(title="Harness", version="0.1.0", lifespan=lifespan)
    app.state.manager = manager
    app.state.tokens = [t.encode() for t in config.tokens]

    def own_run(run_id: str, owner: str) -> Run:
        run = manager.get(run_id)
        if run is None or run.owner != owner:  # someone else's run looks like no run
            raise HTTPException(status.HTTP_404_NOT_FOUND, "no such run")
        return run

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/runs", status_code=status.HTTP_202_ACCEPTED)
    async def start_run(request: RunRequest, owner: Caller, response: Response) -> RunInfo:
        try:
            repo = check_repo_url(request.repo, config.repo_hosts)
        except ValueError as exc:
            raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, str(exc)) from None
        if manager.active_runs(owner):
            raise HTTPException(status.HTTP_409_CONFLICT, "this token already has a run going")
        wait = limits.retry_after(owner)
        if wait:
            raise HTTPException(
                status.HTTP_429_TOO_MANY_REQUESTS,
                f"at most {config.runs_per_hour} runs an hour per token",
                headers={"Retry-After": str(wait)},
            )
        try:
            run = manager.start(request.model_copy(update={"repo": repo}), owner)
        except ServerBusy:
            raise HTTPException(
                status.HTTP_503_SERVICE_UNAVAILABLE,
                "the server is busy with other runs",
                headers={"Retry-After": "60"},
            ) from None
        limits.record(owner)
        response.headers["Location"] = f"/runs/{run.id}"
        return run.info

    @app.get("/runs/{run_id}")
    async def get_run(run_id: str, owner: Caller) -> RunInfo:
        return own_run(run_id, owner).info

    @app.get("/runs/{run_id}/events")
    async def stream_events(
        run_id: str,
        owner: Caller,
        last_event_id: Annotated[str | None, Header()] = None,
    ) -> StreamingResponse:
        """Server-sent events: one per agent event (``id`` is its index, ``event`` its
        type, ``data`` its JSON), then ``event: end`` with the run's final info. A client
        that reconnects with ``Last-Event-ID`` gets only the events after that one."""
        run = own_run(run_id, owner)
        start = int(last_event_id) + 1 if last_event_id and last_event_id.isdigit() else 0

        async def body() -> AsyncIterator[str]:
            index = start
            while True:
                await run.wait_past(index, HEARTBEAT_SECONDS)
                ended = not run.active
                new = run.events[index:]
                if not new and not ended:
                    yield ": keep-alive\n\n"
                    continue
                for event in new:
                    yield sse(index, event.type, event.model_dump_json())
                    index += 1
                if ended and index >= len(run.events):
                    yield sse(None, "end", run.info.model_dump_json())
                    return

        return StreamingResponse(
            body(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    return app


def app_from_env() -> FastAPI:
    """The app as ``harness serve`` runs it: settings and tokens from the environment."""
    from harness.api.config import load_api_config
    from harness.api.executor import make_executor
    from harness.cli import build_client
    from harness.config import load_settings

    config = load_api_config()
    client = build_client(load_settings())
    return create_app(config, make_executor(client, config), on_shutdown=client.aclose)
