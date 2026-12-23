# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch
from tensordict import TensorDict

from laminar.trainer.tokens import prepare_tokens


def test_response_logprobs_match_laminar_padding_example():
    # Same two trajectories as test_compute_old_log_probs_uses_actor_worker_no_padding.
    batch = TensorDict(
        {
            "input_ids": torch.tensor([[11, 12, 21, 22, 0], [0, 13, 23, 0, 0]]),
            "attention_mask": torch.tensor([[1, 1, 1, 1, 0], [0, 1, 1, 0, 0]]),
            "position_ids": torch.tensor([[0, 1, 2, 3, 0], [0, 0, 1, 0, 0]]),
            "response_mask": torch.tensor([[1, 1, 0], [1, 0, 0]]),
        },
        batch_size=[2],
    )
    tokens, positions, labels, indices, valid = prepare_tokens(batch, multiple=4)
    assert tokens.shape == positions.shape == labels.shape == (2, 8)
    assert tokens.tolist() == [[11, 12, 21, 22, 0, 0, 0, 0], [13, 23, 0, 0, 0, 0, 0, 0]]
    assert positions.tolist() == [[0, 1, 2, 3, 0, 0, 0, 0], [0, 1, 0, 0, 0, 0, 0, 0]]
    assert labels.tolist() == [[12, 21, 22, 0, 0, 0, 0, 0], [23, 0, 0, 0, 0, 0, 0, 0]]
    logprobs = torch.zeros_like(tokens, dtype=torch.float32)
    logprobs[0, :4] = torch.arange(4)
    logprobs[1, :2] = torch.arange(4, 6)
    aligned = logprobs.gather(1, indices).masked_fill(~valid, 0)
    assert aligned.tolist() == [[1, 2, 0], [4, 0, 0]]


def test_tool_observation_remains_scoreable_without_attention_mask():
    batch = TensorDict(
        {
            "input_ids": torch.tensor([[5, 6, 0, 7]], dtype=torch.int32),
            "response_mask": torch.tensor([[1, 0, 1]]),
        },
        batch_size=[1],
    )
    tokens, positions, labels, indices, valid = prepare_tokens(batch, multiple=2)
    assert tokens.dtype == positions.dtype == labels.dtype == indices.dtype == torch.long
    assert tokens.tolist() == [[5, 6, 0, 7]]
    assert positions.tolist() == [[0, 1, 2, 3]]
    assert valid.tolist() == [[True, True, True]]
    assert labels.gather(1, indices).tolist() == [[6, 0, 7]]


def test_compaction_preserves_explicit_positions_and_ignores_unscoreable_first_token():
    batch = TensorDict(
        {
            "input_ids": torch.tensor([[99, 1, 99, 2, 3]]),
            "attention_mask": torch.tensor([[0, 1, 0, 1, 1]]),
            "position_ids": torch.tensor([[0, 8, 0, 9, 10]]),
            "response_mask": torch.tensor([[0, 0, 1, 1]]),
        },
        batch_size=[1],
    )
    tokens, positions, labels, indices, valid = prepare_tokens(batch, multiple=1)
    assert tokens.tolist() == [[1, 2, 3, 0, 0]]
    assert positions.tolist() == [[8, 9, 10, 0, 0]]
    assert valid.tolist() == [[False, False, True, True]]
    assert labels.gather(1, indices).masked_fill(~valid, 0).tolist() == [[0, 0, 2, 3]]


@pytest.mark.parametrize(
    ("key", "data", "message"),
    [
        ("response_mask", [[1, 1, 1, 1]], "response_mask"),
        ("position_ids", [[0, 1]], "position_ids"),
        ("position_ids", [[0, 1, 0]], "consecutive position_ids"),
        ("attention_mask", [[0, 1]], "attention_mask"),
        ("attention_mask", [[0, 1, 1]], "causal context"),
        ("attention_mask", [[1, 1, 0]], "padding"),
    ],
)
def test_reject_invalid_layout(key, data, message):
    batch = TensorDict({"input_ids": torch.tensor([[10, 11, 12]]), "response_mask": torch.ones(1, 2)}, batch_size=[1])
    batch[key] = torch.tensor(data)
    with pytest.raises(ValueError, match=message):
        prepare_tokens(batch, multiple=1)
