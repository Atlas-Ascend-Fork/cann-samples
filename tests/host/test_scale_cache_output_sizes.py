# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Check the raw BF16 file sizes before tensor comparison."""

import runpy
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "Samples/1_Features/memory_optimization/scale_cache/scripts/verify_result.py"


@pytest.mark.parametrize("npu_size, cpu_size", [(3, 2), (2, 3), (3, 3), (1, 2), (4, 4), (2, 2)])
def test_scale_cache_output_sizes(tmp_path, monkeypatch, npu_size, cpu_size):
    monkeypatch.setenv("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")
    pytest.importorskip("torch")
    monkeypatch.chdir(tmp_path)
    output = tmp_path / "output"
    output.mkdir()
    (output / "npu_out.bin").write_bytes(bytes(npu_size))
    (output / "cpu_output.bin").write_bytes(bytes(cpu_size))

    verify_result = runpy.run_path(str(SCRIPT))["verify_result"]
    if npu_size == cpu_size == 2:
        assert verify_result(1, 1)
    else:
        with pytest.raises(ValueError, match="expected 2 bytes"):
            verify_result(1, 1)
