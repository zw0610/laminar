# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Exercise the Trainer transport with a live HTTP server and a simulated Global Rank 0."""

import asyncio
import socket
import time
from contextlib import contextmanager
from threading import Thread

import pytest
import torch
import uvicorn
from tensordict import TensorDict

from laminar.trainer import FileStorage, NeoTensorDict, TrainerClient, TrainerError
from laminar.trainer.client import http_client
from laminar.trainer.server import create_app


@contextmanager
def serve_trainer(poll_seconds=0.2, **kwargs):
    """Run a Trainer HTTP server on an OS-assigned loopback port."""
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        config = uvicorn.Config(
            create_app(poll_seconds=poll_seconds, **kwargs),
            log_config=None,
            access_log=False,
            lifespan="off",
            ws="none",
            timeout_graceful_shutdown=1,
        )
        server = uvicorn.Server(config)
        thread = Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
        thread.start()
        try:
            deadline = time.monotonic() + 5
            while not server.started:
                if not thread.is_alive() or time.monotonic() > deadline:
                    raise RuntimeError("Trainer HTTP server failed to start")
                time.sleep(0.01)
            yield f"http://127.0.0.1:{sock.getsockname()[1]}"
        finally:
            server.should_exit = True
            thread.join(timeout=5)
            assert not thread.is_alive()


@pytest.mark.asyncio
async def test_ordered_submission_and_reference_roundtrip(tmp_path, monkeypatch):
    store = FileStorage(tmp_path)
    batch = NeoTensorDict.from_tensordict(TensorDict({"input_ids": torch.arange(2)}, [2]), store)
    outputs = NeoTensorDict.from_tensordict(TensorDict({"logprobs": torch.zeros(2)}, [2]), store)
    monkeypatch.setattr(FileStorage, "get", lambda *_: pytest.fail("HTTP transport materialized a tensor"))
    with (
        serve_trainer(poll_seconds=2) as url,
        http_client(url, timeout=5) as worker,
        TrainerClient(url, store, timeout=5) as client,
    ):
        before = batch.to_meta()
        forward = client.forward(batch, "cross_entropy")
        with pytest.raises(TimeoutError):
            forward.result(timeout=0)
        batch["old_log_probs"] = outputs["logprobs"]
        backward = client.forward_backward(batch, "ppo", clip_ratio=0.2)
        params = {"lr": 0.01}
        update = client.optim_step(params)
        params["lr"] = 0.001
        train = client.train_step(batch, "gspo", optim_params=params)
        checkpoint = client.save_checkpoint(3)

        output = {"loss_fn_output_type": "tokens", "loss_fn_outputs": outputs.to_meta(), "metrics": {"loss": 1.0}}
        replies = [
            ("forward", {"batch": before, "loss_fn": "cross_entropy"}, output),
            ("forward_backward", {"batch": batch.to_meta(), "loss_fn": "ppo", "kwargs": {"clip_ratio": 0.2}}, output),
            ("optim_step", {"optim_params": {"lr": 0.01}}, {"metrics": {"grad_norm": 2.0}}),
            ("train_step", {"optim_params": {"lr": 0.001}}, {"metrics": {}, "skipped_iter": False}),
            ("save_checkpoint", {"global_step": 3}, {"path": "step-3"}),
        ]
        for op, args, result in replies:
            cmd = worker.post("/internal/next").raise_for_status().json()
            assert cmd["op"] == op
            assert {key: cmd[key] for key in args} == args
            worker.post("/internal/result", json={"request_id": cmd["request_id"], "output": result}).raise_for_status()

        # Consume in reverse order. Results must still reach the original request's Future.
        assert (await asyncio.wait_for(checkpoint, 5)).path == "step-3"
        assert not (await train).skipped_iter
        assert update.result(timeout=5).metrics["grad_norm"] == 2
        assert (await backward).metrics["loss"] == 1.0
        assert (await forward).loss_fn_outputs["logprobs"] == batch["old_log_probs"]


def test_idle_then_single_active_command_and_fail_stop(tmp_path):
    with serve_trainer() as url, http_client(url, timeout=5) as worker:
        assert worker.post("/internal/next").raise_for_status().json() is None
        with TrainerClient(url, FileStorage(tmp_path), timeout=5) as client:
            current = client.optim_step()
            cmd = worker.post("/internal/next").raise_for_status().json()
            assert cmd["op"] == "optim_step"
            queued = client.save_checkpoint(5)
            # Synchronous acceptance guarantees at least one queued request before we inject failure.
            request = {"op": "optim_step"}
            pending = worker.post("/requests", json=request).raise_for_status().json()["request_id"]
            assert worker.post("/internal/next").status_code == 409
            assert worker.post("/internal/result", json={"request_id": pending, "output": {}}).status_code == 409

            error = {"request_id": cmd["request_id"], "error": "optimizer failed"}
            worker.post("/internal/result", json=error).raise_for_status()
            with pytest.raises(TrainerError, match="optimizer failed"):
                current.result(timeout=5)
            with pytest.raises(TrainerError, match="(?i)aborted"):
                queued.result(timeout=5)
            with pytest.raises(TrainerError, match="(?i)aborted"):
                client.optim_step().result(timeout=5)
            assert "Aborted" in worker.get(f"/results/{pending}").raise_for_status().json()["error"]
            assert worker.post("/internal/next").status_code == 409
            assert worker.post("/requests", json=request).status_code == 409


def test_client_supplied_request_id_rejected_before_enqueue():
    with serve_trainer() as url, http_client(url, timeout=5) as http:
        response = http.post("/requests", json={"op": "optim_step", "request_id": "client-id"})
        assert response.status_code == 422
        assert http.post("/internal/next").raise_for_status().json() is None


def test_checkpoint_requires_nonnegative_integer_before_enqueue():
    with serve_trainer() as url, http_client(url, timeout=5) as http:
        for step in (None, -1, True, 1.0, "3"):
            response = http.post("/requests", json={"op": "save_checkpoint", "global_step": step})
            assert response.status_code == 422
        assert http.post("/requests", json={"op": "save_checkpoint"}).status_code == 422
        assert http.post("/requests", json={"op": "save_checkpoint", "global_step": 0}).status_code == 202
        assert http.post("/internal/next").raise_for_status().json()["global_step"] == 0


def test_result_wait_can_outlast_client_http_timeout(tmp_path):
    with (
        serve_trainer(poll_seconds=2, worker_timeout=5) as url,
        http_client(url, timeout=5) as worker,
        TrainerClient(url, FileStorage(tmp_path), timeout=0.5) as client,
    ):
        future = client.optim_step()
        cmd = worker.post("/internal/next").raise_for_status().json()
        # The caller can stop waiting while the background GET stays open.
        with pytest.raises(TimeoutError):
            future.result(timeout=0.8)
        result = {"request_id": cmd["request_id"], "output": {"metrics": {"lr": 0.01}}}
        worker.post("/internal/result", json=result).raise_for_status()
        assert future.result(timeout=2).metrics["lr"] == 0.01
        assert worker.get(f"/results/{cmd['request_id']}").status_code == 404


def test_missing_worker_expires_entire_queue_without_replay(tmp_path):
    with (
        serve_trainer(worker_timeout=0.5) as url,
        http_client(url, timeout=5) as worker,
        TrainerClient(url, FileStorage(tmp_path), timeout=5) as client,
    ):
        current = client.optim_step()
        queued = client.save_checkpoint(3)
        cmd = worker.post("/internal/next").raise_for_status().json()
        for future in (current, queued):
            with pytest.raises(TrainerError, match="Worker result timed out"):
                future.result(timeout=3)
        assert worker.post("/internal/next").status_code == 409
        late = {"request_id": cmd["request_id"], "output": {}}
        assert worker.post("/internal/result", json=late).status_code == 409
