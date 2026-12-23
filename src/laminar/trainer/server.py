# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Single-process FIFO for a single Trainer session. No tensor payloads or model imports."""

from __future__ import annotations

import argparse
import asyncio
import os
import secrets
from typing import Literal
from uuid import uuid4

from fastapi import Depends, FastAPI, Header, HTTPException
from pydantic import BaseModel, ConfigDict, Field


class Request(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    session_id: str
    op: Literal["forward", "forward_backward", "train_step", "optim_step", "get_session_state", "save_checkpoint"]
    batch: dict | None = None
    loss_fn: str | None = None
    kwargs: dict[str, float] = Field(default_factory=dict)
    optim_params: dict[str, float] | None = None
    global_step: int | None = Field(default=None, ge=0)


class Result(BaseModel):
    request_id: str
    output: dict | None = None
    error: str | None = None


def create_app(session_id: str = "default", poll_seconds: float = 10.0, worker_timeout: float = 1800) -> FastAPI:
    if not 0 < poll_seconds < 60 or worker_timeout <= 0:
        raise ValueError("poll_seconds must be in (0, 60) and worker_timeout must be positive")
    token = os.getenv("LAMINAR_TRAINER_TOKEN")

    async def authorize(authorization: str = Header(default="")):
        if token and not secrets.compare_digest(authorization, f"Bearer {token}"):
            raise HTTPException(401, "Invalid trainer token")

    app = FastAPI(dependencies=[Depends(authorize)])
    queue = asyncio.Queue()
    pending: dict[str, asyncio.Future] = {}
    polling = asyncio.Lock()
    active: str | None = None
    failed: str | None = None
    watchdog: asyncio.TimerHandle | None = None

    def abort(reason: str):
        nonlocal active, failed
        failed = reason
        active = None
        # A lost worker may have applied an update already. Do not reissue its command.
        for future in pending.values():
            if not future.done():
                future.set_result({"error": f"Aborted: {reason}"})
        while not queue.empty():
            queue.get_nowait()

    def watch_head():
        nonlocal watchdog
        watchdog = asyncio.get_running_loop().call_later(worker_timeout, abort, "Worker result timed out")

    @app.post("/requests", status_code=202)
    async def submit(request: Request):
        if request.session_id != session_id:
            raise HTTPException(404, "Unknown session")
        if failed:
            raise HTTPException(409, f"Session aborted: {failed}")
        request_id = uuid4().hex
        pending[request_id] = asyncio.get_running_loop().create_future()
        queue.put_nowait({"request_id": request_id, **request.model_dump()})
        if watchdog is None:
            watch_head()
        return {"request_id": request_id}

    @app.get("/results/{request_id}")
    async def collect(request_id: str):
        future = pending.get(request_id)
        if future is None:
            raise HTTPException(404, "Unknown request")
        result = await asyncio.shield(future)
        pending.pop(request_id, None)
        return result

    @app.post("/internal/next")
    async def next_command():
        nonlocal active
        if failed or active is not None or polling.locked():
            raise HTTPException(409, "Session aborted or another command in flight")
        async with polling:
            try:
                command = await asyncio.wait_for(queue.get(), timeout=poll_seconds)
            except TimeoutError:
                return None  # Idle tick: keep all ranks participating in Gloo broadcasts.
            if failed:
                raise HTTPException(409, "Session aborted")
            active = command["request_id"]
            return command

    @app.post("/internal/result")
    async def finish(result: Result):
        nonlocal active, watchdog
        if result.request_id != active:
            raise HTTPException(409, "Unexpected result ID")
        if bool(result.error) == (result.output is not None):
            raise HTTPException(422, "Supply exactly one of output or error")
        pending[active].set_result(result.model_dump())
        watchdog.cancel()
        watchdog = None
        active = None
        if result.error:
            abort(f"{result.request_id}: {result.error}")
        elif not queue.empty():
            watch_head()
        return {"ok": True}

    return app


def main():
    import uvicorn

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--session-id", default="default")
    parser.add_argument("--poll-seconds", type=float, default=10)
    parser.add_argument("--worker-timeout", type=float, default=1800)
    args = parser.parse_args()
    app = create_app(args.session_id, args.poll_seconds, args.worker_timeout)
    uvicorn.run(app, host=args.host, port=args.port, access_log=False, timeout_graceful_shutdown=5)


if __name__ == "__main__":
    main()
