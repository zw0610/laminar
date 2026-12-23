# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Megatron-Core schedules driven by external batches, independent of megatron.training."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Iterator
from itertools import chain

import torch
import torch.distributed as dist
from tensordict import TensorDict

from .losses import compute_loss
from .megatron_setup import MegatronState
from .tokens import prepare_tokens


def _cp_slice(tensor: torch.Tensor, rank: int, size: int) -> torch.Tensor:
    """Pair the first and last chunks to balance causal attention work across CP."""
    if size == 1:
        return tensor
    chunks = tensor.chunk(2 * size, dim=1)
    return torch.cat((chunks[rank], chunks[-rank - 1]), dim=1)


def _cp_logprobs(local: torch.Tensor, group) -> torch.Tensor:
    """GSPO needs the whole sequence, but each CP rank differentiates its own tokens only."""
    if group.size() == 1:
        return local
    parts = [torch.empty_like(local) for _ in range(group.size())]
    dist.all_gather(parts, local.detach().contiguous(), group=group)
    parts[group.rank()] = local
    left, right = zip(*(part.chunk(2, dim=1) for part in parts), strict=True)
    return torch.cat((*left, *reversed(right)), dim=1)


class MegatronEngine:
    def __init__(self, state: MegatronState):
        from megatron.core import parallel_state as ps
        from megatron.core.pipeline_parallel.schedules import get_forward_backward_func
        from megatron.core.utils import get_model_config

        self.state = state
        self.device = next(state.model[0].parameters()).device
        self.dp_rank = ps.get_data_parallel_rank()
        self.dp_size = ps.get_data_parallel_world_size()
        self.cp_group = ps.get_context_parallel_group()
        self.tp_group = ps.get_tensor_model_parallel_group()
        self.output_rank = ps.is_pipeline_last_stage() and self.tp_group.rank() == self.cp_group.rank() == 0
        self.schedule = get_forward_backward_func()
        cfg = get_model_config(state.model[0])
        # Keep a callback installed so pipeline schedules still finish embedding wgrad.
        # DDP overlap is disabled at construction. Each call contributes raw sums.
        cfg.finalize_model_grads_func = self._record_tokens
        cfg.grad_sync_func = None
        self.zero_grad()

    def zero_grad(self):
        for chunk in self.state.model:
            chunk.zero_grad_buffer()
        self.state.optimizer.zero_grad()
        self._tokens = torch.zeros((), dtype=torch.long, device=self.device)

    def _record_tokens(self, model, num_tokens, **kwargs):
        self._tokens.add_(num_tokens)

    def compute(self, batch: TensorDict, loss_fn: str, *, forward_only: bool, **kwargs):
        """Single micro-batch convenience entry point."""
        return self.run(iter([batch]), 1, loss_fn, forward_only=forward_only, **kwargs)

    def run(
        self,
        batches: Iterator[TensorDict],
        count: int,
        loss_fn: str,
        *,
        forward_only: bool,
        temperature: float = 1.0,
        **kwargs,
    ) -> tuple[torch.Tensor | None, dict[str, float]]:
        from megatron.core.tensor_parallel import vocab_parallel_cross_entropy

        if not math.isfinite(temperature) or temperature <= 0:
            raise ValueError("temperature must be positive and finite")
        cp = self.cp_group
        multiple = self.tp_group.size() * (2 * cp.size() if cp.size() > 1 else 1)
        first = next(batches)
        length = first["input_ids"].size(1)
        seq_length = (length + multiple - 1) // multiple * multiple
        outputs = []
        totals = Counter()

        def forward_step(iterator, model, *unused):
            batch = next(iterator)
            tokens, positions, labels, indices, valid = prepare_tokens(batch, multiple)
            tokens, positions, labels = (
                _cp_slice(tensor, cp.rank(), cp.size()).to(self.device, non_blocking=True)
                for tensor in (tokens, positions, labels)
            )
            logits = model(tokens, positions, attention_mask=None, runtime_gather_output=False)

            def loss_step(shard):
                # Only the last PP stage evaluates the loss. Never gather the vocabulary.
                if temperature != 1.0:
                    shard = shard / temperature
                local = -vocab_parallel_cross_entropy(shard.contiguous(), labels, tp_group=self.tp_group)
                full = _cp_logprobs(local, cp)
                logprobs = full.gather(1, indices.to(self.device)).masked_fill(~valid.to(self.device), 0)
                fields = batch.select(
                    "response_mask", "old_log_probs", "advantages", "rollout_is_weights", "weights", strict=False
                )
                loss, n, metrics = compute_loss(logprobs, fields.to(self.device), loss_fn, **kwargs)
                if self.output_rank:
                    outputs.append(logprobs.detach())
                    totals.update(metrics)
                    totals.update(tokens=n)
                # finalize_model_grads sums the denominator across DP and CP.
                return loss, n if cp.rank() == 0 else n.new_zeros(()), {}

            return logits, loss_step

        for chunk in self.state.model:
            chunk.train(not forward_only)
        with torch.set_grad_enabled(not forward_only):
            self.schedule(
                forward_step_func=forward_step,
                data_iterator=chain([first], batches),
                model=self.state.model,
                num_microbatches=count,
                seq_length=seq_length,
                micro_batch_size=len(first),
                forward_only=forward_only,
            )
        if not self.output_rank:
            return None, {}
        return torch.cat(outputs).float().cpu(), {name: float(value) for name, value in totals.items()}

    def step(self, optim_params: dict[str, float] | None = None) -> dict[str, float]:
        from megatron.core.distributed import finalize_model_grads

        params = optim_params or {}
        if params.keys() - {"lr"}:
            raise ValueError("Only lr can be overridden per optimizer update")
        lr = params.get("lr", self.state.config.lr)
        if not math.isfinite(lr) or lr < 0:
            raise ValueError("lr must be finite and nonnegative")
        optimizer = self.state.optimizer
        for group in optimizer.param_groups:
            group["lr"] = lr * group.get("lr_mult", 1.0)
        # Broadcast the last PP stage's count and reduce across the DP+CP group once.
        finalize_model_grads(self.state.model, self._tokens)
        if not self._tokens.item():
            raise ValueError("No valid tokens for optimizer step")
        success, norm, _ = optimizer.step()
        self.state.optimizer_steps += int(success)
        self.zero_grad()
        return {"lr": lr, "grad_norm": float(norm or 0), "skipped_iter": float(not success)}

    def save_checkpoint(self, global_step: int) -> str:
        return self.state.save_checkpoint(global_step)
