# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0
"""Check the trainer's setup decisions without importing NVIDIA extensions."""

import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from laminar.trainer import megatron_setup as setup


@pytest.mark.parametrize("options", [{"tp": 0}, {"cp": -1}, {"lr": float("nan")}, {"weight_decay": -0.1}])
def test_invalid_setup_fails_before_starting_process_groups(options):
    with pytest.raises(ValueError):
        setup.MegatronConfig("model", "checkpoints", **options)


@pytest.mark.parametrize("resume", [None, "snapshots/global_step_7"])
def test_model_setup_uses_hf_weights_only_for_initialization(monkeypatch, resume):
    auto_bridge = Mock()
    bridge = Mock()
    auto_bridge.from_hf_pretrained.return_value = auto_bridge.from_hf_config.return_value = bridge
    provider = bridge.to_megatron_provider.return_value
    provider.num_moe_experts = 16
    monkeypatch.setitem(sys.modules, "megatron.bridge", SimpleNamespace(AutoBridge=auto_bridge))
    monkeypatch.setitem(
        sys.modules, "megatron.core.distributed", SimpleNamespace(DistributedDataParallelConfig=SimpleNamespace)
    )
    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(AutoConfig=Mock()))
    config = setup.MegatronConfig("hf", "snapshots", resume_from=resume, tp=2, pp=2, ep=4, cp=2)
    model = setup._load_model(config)
    assert model is provider.provide_distributed_model.return_value
    if resume:
        auto_bridge.from_hf_pretrained.assert_not_called()
        auto_bridge.from_hf_config.assert_called_once()
    else:
        auto_bridge.from_hf_pretrained.assert_called_once_with("hf")
    bridge.to_megatron_provider.assert_called_once_with(load_weights=resume is None)
    kwargs = provider.apply_overrides_and_finalize.call_args.kwargs
    assert kwargs["dtype"] == torch.bfloat16
    overrides = kwargs["overrides"]
    assert config.parallel_sizes.items() <= overrides.items()
    assert overrides["expert_tensor_parallel_size"] == 1
    assert overrides["sequence_parallel"] and overrides["calculate_per_token_loss"]
    assert overrides["moe_aux_loss_coeff"] == 0
    ddp = provider.provide_distributed_model.call_args.kwargs["ddp_config"]
    assert ddp.use_distributed_optimizer and not ddp.overlap_grad_reduce


@pytest.mark.parametrize("updates", [0, 4])
def test_checkpoint_keeps_recipe_progress_separate_from_optimizer_steps(monkeypatch, tmp_path, updates):
    checkpoint = Mock()
    checkpoint.ShardedObject.side_effect = lambda key, value, shape, offset: value
    core = SimpleNamespace(dist_checkpointing=checkpoint, parallel_state=Mock())
    monkeypatch.setitem(sys.modules, "megatron.core", core)
    monkeypatch.setitem(sys.modules, "megatron.core.utils", SimpleNamespace(unwrap_model=lambda model: model))
    monkeypatch.setattr(setup.dist, "get_rank", lambda: 2)
    monkeypatch.setattr(setup.dist, "get_world_size", lambda: 4)
    monkeypatch.setattr(setup, "_rng_state", lambda: {"rank": 2})
    restore_rng = Mock()
    monkeypatch.setattr(setup, "_restore_rng_state", restore_rng)
    cfg = setup.MegatronConfig("hf", str(tmp_path))
    state = setup.MegatronState(cfg, [Mock()], Mock(), optimizer_steps=updates)
    path = state.save_checkpoint(7)
    assert path == str(tmp_path / "global_step_7")
    checkpoint.ShardedObject.assert_called_once_with("rng", {"rank": 2}, (4,), (2,))
    saved = checkpoint.save.call_args.args[0]
    assert saved["global_step"] == 7 and saved["optimizer_steps"] == updates
    checkpoint.load_common_state_dict.return_value = checkpoint.load.return_value = saved
    restored = setup.MegatronState(cfg, [Mock()], Mock())
    restored.restore(path)
    assert restored.global_step == 7 and restored.optimizer_steps == updates
    restored.model[0].load_state_dict.assert_called_once_with(saved["model"], strict=True)
    restore_rng.assert_called_once_with({"rank": 2})
    if updates:
        restored.optimizer.load_state_dict.assert_called_once_with(saved["optimizer"])
        assert restored.optimizer.sharded_state_dict.call_args.kwargs["is_loading"]
    else:
        assert "optimizer" not in saved
        restored.optimizer.reload_model_params.assert_called_once()

    wrong_layout = setup.MegatronConfig("hf", str(tmp_path), tp=2)
    with pytest.raises(ValueError, match="original parallel layout"):
        setup.MegatronState(wrong_layout, [Mock()], Mock()).restore(path)
