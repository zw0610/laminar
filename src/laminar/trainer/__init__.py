# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Backend-independent Trainer client and reference-backed batches."""

from .api import (
    ForwardBackwardOutput,
    OptimStepResponse,
    SaveWeightsResponse,
    SessionState,
    Trainer,
    TrainerFuture,
    TrainStepOutput,
)
from .client import TrainerClient, TrainerError
from .storage import FileStorage, NeoProto, NeoTensorDict

__all__ = [
    "FileStorage",
    "ForwardBackwardOutput",
    "NeoProto",
    "NeoTensorDict",
    "OptimStepResponse",
    "SaveWeightsResponse",
    "SessionState",
    "Trainer",
    "TrainerClient",
    "TrainerError",
    "TrainerFuture",
    "TrainStepOutput",
]
