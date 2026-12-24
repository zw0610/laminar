# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Megatron worker arguments and initialization."""

import argparse

from .engine import MegatronEngine
from .setup import MegatronConfig, build_megatron


def add_arguments(parser: argparse.ArgumentParser) -> None:
    group = parser.add_argument_group("Megatron")
    group.add_argument("--model-path", required=True)
    group.add_argument("--checkpoint-dir", required=True)
    group.add_argument("--resume-from")
    for name in ("tp", "pp", "cp", "ep"):
        group.add_argument(f"--{name}", type=int, default=getattr(MegatronConfig, name))
    for name in ("lr", "weight_decay", "clip_grad", "adam_beta1", "adam_beta2", "adam_eps"):
        group.add_argument(f"--{name.replace('_', '-')}", type=float, default=getattr(MegatronConfig, name))
    group.add_argument("--seed", type=int, default=MegatronConfig.seed)
    group.add_argument(
        "--distributed-timeout", type=float, default=MegatronConfig.distributed_timeout, metavar="SECONDS"
    )
    group.add_argument("--recompute-granularity", choices=["full", "selective"])
    group.add_argument("--recompute-method", choices=["uniform", "block"])
    group.add_argument("--recompute-num-layers", type=int)


def build_engine(**kwargs) -> MegatronEngine:
    return MegatronEngine(build_megatron(MegatronConfig(**kwargs)))
