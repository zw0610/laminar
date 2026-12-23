# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Run two real Gloo training processes behind the HTTP service, with a tiny torch policy."""

import sys
import time
from collections import Counter
from datetime import timedelta
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from tensordict import TensorDict

from laminar.trainer import FileStorage, NeoTensorDict, TrainerClient, TrainerError
from laminar.trainer.backends.megatron.engine import _cp_logprobs, _cp_slice
from laminar.trainer.losses import compute_loss
from laminar.trainer.worker import WorkerSession, run_worker
from test_trainer_http_on_cpu import serve_trainer


class _CPUTrainingEngine:
    """Use deterministic scalar logits to check the trainer's grouping of updates."""

    def __init__(self, path):
        self.dp_size = dist.get_world_size()
        self.dp_rank = self.dp_size - dist.get_rank() - 1  # Force merge to restore sample order.
        self.root = path
        self.theta = torch.tensor(0.5, requires_grad=True)
        self.zero_grad()

    def zero_grad(self):
        self.theta.grad = None
        self.tokens = torch.zeros(())

    def run(self, batches, count, loss_fn, *, forward_only, **kwargs):
        results, sums = [], Counter()
        with torch.set_grad_enabled(not forward_only):
            for _ in range(count):
                batch = next(batches)
                if not torch.isfinite(batch["x"]).all():
                    raise ValueError("Invalid local input")
                lp = torch.nn.functional.logsigmoid(self.theta * batch["x"])
                loss, n, metrics = compute_loss(lp, batch, loss_fn, **kwargs)
                if not forward_only:
                    loss.backward()
                    self.tokens += n
                results.append(lp.detach())
                sums.update({k: v.item() for k, v in metrics.items()})
                sums["tokens"] += n.item()
        return torch.cat(results), dict(sums)

    def step(self, optim_params):
        lr = (optim_params or {}).get("lr", 0.1)
        dist.all_reduce(self.tokens)
        dist.all_reduce(self.theta.grad)
        with torch.no_grad():
            self.theta.sub_(lr * self.theta.grad / self.tokens)
        self.zero_grad()
        return {"lr": lr, "skipped_iter": 0.0}

    def save_checkpoint(self, global_step):
        file = self.root / f"step-{global_step}-{dist.get_rank()}.pt"
        torch.save(self.theta.detach(), file)
        return str(file)


def _worker(rank, url, root):
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo", init_method=(root / "init").as_uri(), world_size=2, rank=rank, timeout=timedelta(seconds=15)
    )
    try:
        group = dist.new_group(backend="gloo", timeout=timedelta(seconds=15))
        # Check the same mirrored sequence layout used by Megatron CP.
        full = torch.arange(16, dtype=torch.float32).view(2, 8)
        local = _cp_slice(full, rank, 2).requires_grad_()
        joined = _cp_logprobs(local, group)
        torch.testing.assert_close(joined, full)
        joined.square().sum().backward()
        torch.testing.assert_close(local.grad, 2 * local)
        session = WorkerSession(_CPUTrainingEngine(root), FileStorage(root), micro_batch_size=2)
        with pytest.raises(ValueError, match="No accumulated gradients"):
            session.execute({"op": "optim_step", "optim_params": None}, group)
        (root / f"ready-{rank}").touch()
        with pytest.raises(RuntimeError, match="Rank 1: ValueError: Invalid local input"):
            run_worker(url, session, group)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="Gloo unavailable")
def test_distributed_training_service(tmp_path, monkeypatch):
    if sys.platform == "darwin":
        monkeypatch.setenv("GLOO_SOCKET_IFNAME", "lo0")
    store = FileStorage(tmp_path)
    x = (torch.arange(36, dtype=torch.float32).reshape(12, 3) - 9) / 9
    # Each rank handles six rows across two requests. Token counts vary by rank and request.
    mask = torch.ones_like(x)
    mask[:5, 1:] = 0
    data = TensorDict({"x": x, "response_mask": mask, "advantages": x - 0.1}, batch_size=[12])
    batch = NeoTensorDict.from_tensordict(data, store)
    with serve_trainer(poll_seconds=0.05) as url:
        context = mp.spawn(_worker, args=(url, tmp_path), nprocs=2, join=False)
        try:
            deadline = time.monotonic() + 45
            while not all((tmp_path / f"ready-{i}").exists() for i in range(2)):
                if time.monotonic() >= deadline or context.join(timeout=0.05):
                    pytest.fail("Workers failed to start")
            time.sleep(0.2)  # Several empty polls before the first command.
            with TrainerClient(url, store, timeout=15) as client:
                result = client.forward(batch, "cross_entropy").result(timeout=15)
                expected = torch.nn.functional.logsigmoid(0.5 * x)
                torch.testing.assert_close(result.loss_fn_outputs.to_local()["logprobs"], expected)
                assert result.metrics["tokens"] == mask.sum().item()
                assert result.metrics["loss"] == pytest.approx(-(expected * mask).sum().item() / mask.sum().item())

                batch["old_log_probs"] = result.loss_fn_outputs["logprobs"]
                a = client.forward_backward(batch[:6], "ppo")
                check = client.forward(batch[6:], "cross_entropy")
                mid = client.get_session_state("default")
                b = client.forward_backward(batch[6:], "ppo")
                update = client.optim_step({"lr": 0.2})
                saved = client.save_checkpoint(3)
                assert mid.result().accumulated_batch_size == 6
                assert update.result().metrics["lr"] == 0.2
                assert client.get_session_state("default").result().accumulated_batch_size == 0
                assert Path(saved.result().path).is_file()

                # Compare to a single full-batch update, normalized over all action tokens.
                theta = torch.tensor(0.5, requires_grad=True)
                ratio = (torch.nn.functional.logsigmoid(theta * x) - expected).exp()
                (-(ratio * mask * data["advantages"]).sum() / mask.sum()).backward()
                wanted = theta.detach() - 0.2 * theta.grad
                for rank in range(2):
                    torch.testing.assert_close(torch.load(tmp_path / f"step-3-{rank}.pt", weights_only=True), wanted)

                # train_step discards any prior accumulation, and lr override is not sticky.
                discard = client.forward_backward(batch[:6], "cross_entropy")
                trained = client.train_step(batch, "gspo").result()
                assert trained.metrics["lr"] == 0.1 and not trained.skipped_iter
                assert client.get_session_state("default").result().accumulated_batch_size == 0
                after = client.forward(batch, "cross_entropy").result()
                data["old_log_probs"] = expected
                wanted.requires_grad_()
                loss, count, _ = compute_loss(torch.nn.functional.logsigmoid(wanted * x), data, "gspo")
                (loss / count).backward()
                expected_after = torch.nn.functional.logsigmoid((wanted.detach() - 0.1 * wanted.grad) * x)
                torch.testing.assert_close(after.loss_fn_outputs.to_local()["logprobs"], expected_after)

                for future in [a, b, check, discard]:
                    future.result().loss_fn_outputs.release()
                batch.release()
                after.loss_fn_outputs.release()
                # Only rank 1 sees the invalid first sample. Rank 0 must abort before SGD's reductions.
                x[0, 0] = torch.nan
                broken = NeoTensorDict.from_tensordict(data, store)
                with pytest.raises(TrainerError, match="Rank 1: ValueError: Invalid local input"):
                    client.train_step(broken, "cross_entropy").result(timeout=10)
                broken.release()
            deadline = time.monotonic() + 15
            while not context.join(timeout=1):
                assert time.monotonic() < deadline
        finally:
            for process in context.processes:
                if process.is_alive():
                    process.terminate()
                process.join(5)
