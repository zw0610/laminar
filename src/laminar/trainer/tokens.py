# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Align Laminar's padded response window with causal GPT predictions."""

from __future__ import annotations

import torch
from tensordict import TensorDict
from torch import Tensor


def prepare_tokens(batch: TensorDict, multiple: int) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Return compact tokens, positions, next-token labels, response indices and validity.

    The last R columns of input_ids are the response window. attention_mask
    marks real tokens, whereas response_mask selects actions for the loss.
    Tool observations remain in the context and receive log probabilities.
    """
    ids, actions = batch["input_ids"], batch["response_mask"]
    if multiple < 1:
        raise ValueError("multiple must be positive")
    if ids.ndim != 2 or ids.dtype not in (torch.int32, torch.int64):
        raise ValueError("input_ids must be a [batch, sequence] integer tensor")
    rows, width = ids.shape
    if actions.ndim != 2 or actions.size(0) != rows or not 0 < actions.size(1) <= width:
        raise ValueError("response_mask must be [batch, response_length] with 0 < response_length <= sequence length")
    present = batch.get("attention_mask", None)
    if present is None:
        present = torch.ones_like(ids, dtype=torch.bool)
    elif present.shape != ids.shape:
        raise ValueError("attention_mask must match input_ids")
    else:
        present = present.bool()

    # Stable partition. The kth real token goes to k-1, and padding is moved
    # behind the real tokens. Every scatter destination is unique.
    ordinal = present.cumsum(dim=1)
    padding_offset = torch.arange(width, device=ids.device) - ordinal
    destination = torch.where(present, ordinal - 1, ordinal[:, -1:] + padding_offset)
    padded_width = (width + multiple - 1) // multiple * multiple

    def compact(values: Tensor) -> Tensor:
        output = ids.new_zeros((rows, padded_width), dtype=torch.long)
        return output.scatter_(1, destination, values.long().masked_fill(~present, 0))

    position_ids = batch.get("position_ids", None)
    if position_ids is not None and position_ids.shape != ids.shape:
        raise ValueError("position_ids must match input_ids")
    tokens = compact(ids)
    positions = compact(ordinal - 1 if position_ids is None else position_ids)
    if position_ids is not None:
        # Dense causal attention does not reset RoPE at packed example boundaries.
        real = torch.arange(padded_width, device=ids.device) < ordinal[:, -1:]
        if (real[:, 1:] & (positions.diff(dim=1) != 1)).any():
            raise ValueError("Dense training requires consecutive position_ids on real tokens")
    labels = torch.zeros_like(tokens)
    labels[:, :-1] = tokens[:, 1:]

    # The logit *before* a token scores that token, including the first reply.
    start = width - actions.size(1)
    indices = ordinal[:, start:] - 2
    valid = present[:, start:] & (indices >= 0)
    if (actions.bool() & ~valid).any():
        raise ValueError("response_mask selects padding or a token without causal context")
    return tokens, positions, labels, indices.masked_fill(~valid, 0), valid
