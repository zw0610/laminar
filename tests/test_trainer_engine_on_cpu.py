# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Exercise MegatronEngine with a single-rank schedule and a trainable bigram policy."""

import sys
from types import SimpleNamespace

import torch
import torch.nn.functional as F
from tensordict import TensorDict

from laminar.trainer.backends.megatron.engine import MegatronEngine
from laminar.trainer.backends.megatron.setup import MegatronConfig, MegatronState


class _Bigram(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.table = torch.nn.Parameter(torch.arange(16).reshape(4, 4).float().sin())

    def zero_grad_buffer(self):
        self.zero_grad()

    def forward(self, tokens, positions, attention_mask, runtime_gather_output):
        assert torch.is_grad_enabled() == self.training
        return self.table[tokens]


class _Optimizer(torch.optim.SGD):
    def step(self):
        super().step()
        return True, None, 0


def test_forward_only_and_accumulation_across_megatron_schedules(monkeypatch):
    model = _Bigram()
    state = MegatronState(MegatronConfig("hf", "ckpt", lr=0.01), [model], _Optimizer(model.parameters(), lr=0.01))
    cfg = SimpleNamespace()
    group = SimpleNamespace(rank=lambda: 0, size=lambda: 1)
    ps = SimpleNamespace(
        get_data_parallel_rank=group.rank,
        get_data_parallel_world_size=group.size,
        get_context_parallel_group=lambda: group,
        get_tensor_model_parallel_group=lambda: group,
        is_pipeline_last_stage=lambda: True,
    )

    def schedule(forward_step_func, data_iterator, model, num_microbatches, forward_only, **kwargs):
        count = 0
        for _ in range(num_microbatches):
            logits, loss_fn = forward_step_func(data_iterator, model[0])
            loss, n, _ = loss_fn(logits)
            if not forward_only:
                loss.backward()
                count += n
        if not forward_only:
            cfg.finalize_model_grads_func(model, count)

    def ce(logits, labels, tp_group):
        return F.cross_entropy(logits.transpose(1, 2), labels, reduction="none")

    def finalize(chunks, tokens):
        chunks[0].table.grad.div_(tokens)

    modules = {
        "megatron.core": SimpleNamespace(parallel_state=ps),
        "megatron.core.pipeline_parallel.schedules": SimpleNamespace(get_forward_backward_func=lambda: schedule),
        "megatron.core.utils": SimpleNamespace(get_model_config=lambda model: cfg),
        "megatron.core.tensor_parallel": SimpleNamespace(vocab_parallel_cross_entropy=ce),
        "megatron.core.distributed": SimpleNamespace(finalize_model_grads=finalize),
    }
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)

    engine = MegatronEngine(state)
    ids = torch.tensor([[0, 1, 2, 3], [2, 3, 1, 0]])
    mask = torch.tensor([[1, 0, 0], [1, 1, 1]], dtype=torch.bool)
    batch = TensorDict({"input_ids": ids, "response_mask": mask}, batch_size=[2])
    first, second = batch.split(1)
    before = model.table.detach().clone().requires_grad_()
    expected = before.log_softmax(-1)[ids[:, :-1], ids[:, 1:]]
    (grad,) = torch.autograd.grad(-expected[mask].mean(), before)

    engine.run(iter([first]), 1, "cross_entropy", forward_only=False)
    partial = model.table.grad.clone()
    output, metrics = engine.run(iter([first, second]), 2, "cross_entropy", forward_only=True)
    torch.testing.assert_close(output, expected)
    torch.testing.assert_close(model.table.grad, partial)
    assert metrics["tokens"] == 4
    engine.run(iter([second]), 1, "cross_entropy", forward_only=False)
    assert engine.step({"lr": 0.25})["lr"] == 0.25
    torch.testing.assert_close(model.table, before - 0.25 * grad)
    assert model.table.grad is None

    reference = model.table.detach().clone().requires_grad_()
    (next_grad,) = torch.autograd.grad(-reference.log_softmax(-1)[0, 1], reference)
    engine.run(iter([first]), 1, "cross_entropy", forward_only=False)
    assert engine.step()["lr"] == 0.01
    torch.testing.assert_close(model.table, reference - 0.01 * next_grad)
    assert state.optimizer_steps == 2
