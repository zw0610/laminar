# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Ordered HTTP submission, independent of the thread(s) consuming the results."""

from __future__ import annotations

import asyncio
import os
import threading
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from typing import Literal

import httpx

from .api import (
    ForwardBackwardOutput,
    OptimStepResponse,
    SaveWeightsResponse,
    SessionState,
    TrainerFuture,
    TrainStepOutput,
)
from .storage import FileStorage, NeoTensorDict


class TrainerError(RuntimeError):
    """A request failed or was aborted after an earlier failure."""


class _Future[T](Future[T]):
    def __await__(self):
        # Losing a waiter must not cancel an already submitted optimizer update.
        return asyncio.shield(asyncio.wrap_future(self)).__await__()


@dataclass
class _ForwardResult:
    loss_fn_output_type: str
    loss_fn_outputs: NeoTensorDict
    metrics: dict[str, float]


@dataclass
class _OptimResult:
    metrics: dict[str, float] | None


@dataclass
class _TrainResult:
    metrics: dict[str, float]
    skipped_iter: bool


@dataclass
class _Checkpoint:
    path: str
    type: Literal["save_weights"] | None = "save_weights"


@dataclass
class _State:
    accumulated_batch_size: int


def _decode(op: str, data: dict, storage: FileStorage):
    if op in ("forward", "forward_backward"):
        data["loss_fn_outputs"] = NeoTensorDict.from_meta(data["loss_fn_outputs"], storage)
        return _ForwardResult(**data)
    return {
        "optim_step": _OptimResult,
        "train_step": _TrainResult,
        "save_checkpoint": _Checkpoint,
        "get_session_state": _State,
    }[op](**data)


def http_client(url: str, *, timeout: float) -> httpx.Client:
    token = os.getenv("LAMINAR_TRAINER_TOKEN")
    return httpx.Client(
        base_url=url.rstrip("/"),
        timeout=timeout,
        trust_env=False,
        headers={"Authorization": f"Bearer {token}"} if token else {},
    )


class TrainerClient:
    """One submitting client per session. Use as a context manager to drain pending requests."""

    def __init__(self, url: str, storage: FileStorage, *, session_id: str = "default", timeout: float = 3600):
        self.session_id = session_id
        self.storage = storage
        self._http = http_client(url, timeout=timeout)
        self._submitter = ThreadPoolExecutor(1, thread_name_prefix="trainer-submit")
        self._receiver = ThreadPoolExecutor(1, thread_name_prefix="trainer-result")
        self._failed = threading.Event()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def close(self) -> None:
        self._submitter.shutdown(wait=True)
        self._receiver.shutdown(wait=True)
        self._http.close()

    def _submit(self, op: str, **params) -> _Future:
        batch = params.get("batch")
        if batch is not None:
            # Snapshot references now, even if the caller mutates batch before the HTTP send.
            params["batch"] = batch.to_meta()
        if params.get("optim_params") is not None:
            params["optim_params"] = dict(params["optim_params"])
        request = {"session_id": self.session_id, "op": op, **params}
        future = _Future()
        future.set_running_or_notify_cancel()
        self._submitter.submit(self._enqueue, request, future)
        return future

    def _enqueue(self, request: dict, future: _Future) -> None:
        try:
            if self._failed.is_set():
                raise TrainerError("Session aborted after a previous failure")
            response = self._http.post("/requests", json=request)
            if response.is_error:
                raise TrainerError(f"Request rejected ({response.status_code}): {response.text}")
            request_id = response.json()["request_id"]
            self._receiver.submit(self._receive, request_id, request["op"], future)
        except Exception as error:
            # Never retry a potentially committed optimizer step.
            self._failed.set()
            future.set_exception(error)

    def _receive(self, request_id: str, op: str, future: _Future) -> None:
        try:
            result = self._http.get(f"/results/{request_id}").raise_for_status().json()
            if result.get("error"):
                raise TrainerError(result["error"])
            future.set_result(_decode(op, result["output"], self.storage))
        except Exception as error:
            self._failed.set()
            future.set_exception(error)

    def forward(self, batch: NeoTensorDict, loss_fn: str, **kwargs) -> TrainerFuture[ForwardBackwardOutput]:
        return self._submit("forward", batch=batch, loss_fn=loss_fn, kwargs=kwargs)

    def forward_backward(self, batch: NeoTensorDict, loss_fn: str, **kwargs) -> TrainerFuture[ForwardBackwardOutput]:
        return self._submit("forward_backward", batch=batch, loss_fn=loss_fn, kwargs=kwargs)

    def optim_step(self, optim_params: dict[str, float] | None = None) -> TrainerFuture[OptimStepResponse]:
        return self._submit("optim_step", optim_params=optim_params)

    def train_step(
        self, batch: NeoTensorDict, loss_fn: str, optim_params: dict[str, float] | None = None, **kwargs
    ) -> TrainerFuture[TrainStepOutput]:
        return self._submit("train_step", batch=batch, loss_fn=loss_fn, kwargs=kwargs, optim_params=optim_params)

    def save_checkpoint(self, global_step: int) -> TrainerFuture[SaveWeightsResponse]:
        return self._submit("save_checkpoint", global_step=global_step)

    def get_session_state(self, session_id: str) -> TrainerFuture[SessionState]:
        return self._submit("get_session_state", session_id=session_id)
