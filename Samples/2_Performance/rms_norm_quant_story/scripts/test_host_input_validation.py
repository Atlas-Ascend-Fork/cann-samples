# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

from pathlib import Path
import unittest


SOURCE_DIR = Path(__file__).resolve().parents[1] / "src"
VARIANTS = (
    "0_naive.asc",
    "1_preload_gamma.asc",
    "2_multi_core.asc",
    "3_vf.asc",
    "4_double_buffer.asc",
    "5_ub_utilization.asc",
    "6_binary_sum.asc",
)


class HostInputValidationTest(unittest.TestCase):
    def test_all_stages_validate_shape_order_input_sizes_and_allocations(self):
        for filename in VARIANTS:
            with self.subTest(filename=filename):
                source = " ".join(
                    (SOURCE_DIR / filename).read_text(encoding="utf-8").split()
                )
                self.assertIn(
                    "scaleEleNum = segmentProduct(scaleShape, 0, scaleShape.size())",
                    source,
                )
                self.assertIn(
                    "offsetEleNum = segmentProduct(offsetShape, 0, offsetShape.size())",
                    source,
                )
                check = (
                    "if (xData.size() < xEleNum || gammaData.size() < gammaEleNum || "
                    "scaleData.size() < scaleEleNum || offsetData.size() < offsetEleNum)"
                )
                self.assertIn(check, source)
                self.assertLess(source.index(check), source.index("ret = aclrtMalloc("))
                for name in ("x", "gamma", "scale", "offset", "y"):
                    self.assertIn(f'LOG_PRINT("aclrtMalloc {name} failed.', source)
                    self.assertNotIn(f'LOG_PRINT("aclrtMemcpy {name} failed.', source)


if __name__ == "__main__":
    unittest.main()
