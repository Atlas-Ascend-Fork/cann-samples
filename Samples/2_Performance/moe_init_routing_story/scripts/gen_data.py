#!/usr/bin/python3
# coding=utf-8

# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------

import argparse
import os

import numpy

EXPERT_COUNT = 8


def _find_project_root():
    path = os.path.dirname(os.path.abspath(__file__))
    while path != os.path.dirname(path):
        if os.path.isdir(os.path.join(path, "cmake")):
            return path
        path = os.path.dirname(path)
    return os.path.dirname(os.path.abspath(__file__))


_PROJECT_ROOT = _find_project_root()
_DEFAULT_OUTPUT_DIR = os.path.join(
    _PROJECT_ROOT, "build", "Samples", "2_Performance", "moe_init_routing_story"
)


def _validate_dimensions(n, k, h):
    if n <= 0 or h <= 0:
        raise ValueError(f"ndim and coldim must be positive, got n={n}, c={h}.")
    if k <= 0 or k > EXPERT_COUNT:
        raise ValueError(f"kdim must be in [1, {EXPERT_COUNT}], got k={k}.")


def moe_init_routing_numpy(x, expert_idx, k):
    if k <= 0 or k > EXPERT_COUNT:
        raise ValueError(f"kdim must be in [1, {EXPERT_COUNT}], got k={k}.")
    flat_experts = numpy.asarray(expert_idx, dtype=numpy.int32).reshape(-1)
    valid_mask = (flat_experts >= 0) & (flat_experts < EXPERT_COUNT)
    valid_count = int(numpy.count_nonzero(valid_mask))

    masked_experts = numpy.where(
        flat_experts < 0, numpy.int32(numpy.iinfo(numpy.int32).max), flat_experts
    )
    order = numpy.argsort(masked_experts, axis=-1, kind="stable")
    ordered_experts = masked_experts[order]

    active_order = order[:valid_count]
    gathered_x = x[active_order // k, :]
    token_counts = numpy.bincount(
        ordered_experts[:valid_count], minlength=EXPERT_COUNT
    ).astype(numpy.int64)

    return gathered_x, order, token_counts


def gen_input_data(n, k, h):
    _validate_dimensions(n, k, h)
    output_dir = _DEFAULT_OUTPUT_DIR
    os.makedirs(output_dir, exist_ok=True)

    x_shape = (n, h)

    x = numpy.random.uniform(low=-10, high=10, size=x_shape).astype(numpy.float32)
    x.tofile(os.path.join(output_dir, "x.bin"))

    rng = numpy.random.default_rng()
    expert_idx_array = []
    for _ in range(n):
        nums = numpy.arange(0, EXPERT_COUNT)
        rng.shuffle(nums)
        row = nums[:k]
        expert_idx_array.append(row)
    expert_idx = numpy.array(expert_idx_array, dtype=numpy.int32)
    expert_idx.tofile(os.path.join(output_dir, "expert_idx.bin"))

    expaned_x, expanded_row_idx, expert_token_count = moe_init_routing_numpy(
        x, expert_idx, k
    )

    expaned_x = expaned_x.astype(numpy.float32)
    expanded_row_idx = expanded_row_idx.astype(numpy.int32)
    expert_token_count = expert_token_count.astype(numpy.int64)

    expaned_x.tofile(os.path.join(output_dir, "expaned_x.bin"))
    expanded_row_idx.tofile(os.path.join(output_dir, "expanded_row_idx.bin"))
    expert_token_count.tofile(os.path.join(output_dir, "expert_token_count.bin"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="生成 MoeInitRouting 测试数据")
    parser.add_argument("-n", "--ndim", type=int, required=True)
    parser.add_argument("-k", "--kdim", type=int, required=True)
    parser.add_argument("-c", "--coldim", type=int, required=True)
    args = parser.parse_args()
    gen_input_data(args.ndim, args.kdim, args.coldim)
