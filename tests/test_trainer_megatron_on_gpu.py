# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0
"""Run on one GPU or two local DP ranks, no remote model required."""

import os
from dataclasses import replace

import pytest
import torch
import torch.distributed as dist
from tensordict import TensorDict


@pytest.mark.skipif(
    not torch.cuda.is_available()
    or "LOCAL_RANK" not in os.environ
    or os.getenv("WORLD_SIZE") not in ("1", "2")
    or os.getenv("WORLD_SIZE") != os.getenv("LOCAL_WORLD_SIZE"),
    reason="torchrun --standalone --nproc-per-node=1 -m pytest tests/test_trainer_megatron_on_gpu.py",
)
def test_hf_logprobs_gradient_accumulation_and_resume(tmp_path):
    from megatron.core import parallel_state
    from transformers import LlamaConfig, LlamaForCausalLM

    from laminar.trainer.backends.megatron.engine import MegatronEngine
    from laminar.trainer.backends.megatron.setup import MegatronConfig, build_megatron

    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl")
    rank = dist.get_rank()
    torch.manual_seed(12)
    hf_config = LlamaConfig(
        vocab_size=512,
        hidden_size=256,
        intermediate_size=512,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=128,
    )
    hf = LlamaForCausalLM(hf_config).to(device="cuda", dtype=torch.bfloat16).eval()
    if rank == 0:
        hf.save_pretrained(tmp_path / "hf")
    # pytest allocates a different temporary directory in each process.
    shared = [tmp_path]
    dist.broadcast_object_list(shared, src=0)
    tmp_path = shared[0]
    tokens = torch.randint(1, 512, (2, 64), generator=torch.Generator().manual_seed(123))
    # The first example is identical on both ranks. The other contributes different gradients.
    if rank:
        tokens[1] = tokens[1].flip(0)
    mask = torch.ones(2, 32, dtype=torch.bool)
    mask[0, 8 + rank :] = False
    batch = TensorDict({"input_ids": tokens, "response_mask": mask}, batch_size=[2])
    with torch.no_grad():
        logits = hf(tokens.cuda()).logits[:, -33:-1].float()
        expected = logits.log_softmax(-1).gather(-1, tokens[:, -32:].cuda().unsqueeze(-1)).squeeze(-1).cpu()

    config = MegatronConfig(str(tmp_path / "hf"), str(tmp_path / "checkpoints"), lr=1e-4)

    def forward(engine):
        return engine.compute(batch, "cross_entropy", forward_only=True)[0]

    def update(engine, *, split):
        for part in batch.split(1) if split else [batch]:
            engine.compute(part, "cross_entropy", forward_only=False)
        metrics = engine.step()
        assert not metrics["skipped_iter"] and metrics["grad_norm"] > 0

    try:
        engine = MegatronEngine(build_megatron(config))
        initial = forward(engine)
        torch.testing.assert_close(initial, expected, atol=0.05, rtol=0.005)
        update(engine, split=False)
        updated = forward(engine)
        assert not torch.equal(initial, updated)
        common_row = updated[0].cuda()
        dist.broadcast(common_row, src=0)
        torch.testing.assert_close(updated[0], common_row.cpu())
        path = engine.save_checkpoint(7)
        # Compare uninterrupted training with a restart that splits the second update
        # across requests with unequal numbers of valid tokens.
        update(engine, split=False)
        uninterrupted = forward(engine)
        del engine
        parallel_state.destroy_model_parallel()
        resumed = MegatronEngine(build_megatron(replace(config, resume_from=path)))
        assert resumed.state.global_step == 7 and resumed.state.optimizer_steps == 1
        update(resumed, split=True)
        torch.testing.assert_close(forward(resumed), uninterrupted, atol=0.05, rtol=0.005)
    finally:
        parallel_state.destroy_model_parallel()
        if dist.is_initialized():
            dist.destroy_process_group()
