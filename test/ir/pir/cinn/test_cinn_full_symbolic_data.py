# Copyright (c) 2026 PaddlePaddle Authors. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import unittest

import numpy as np

import paddle


class TestFullSymbolicData(unittest.TestCase):
    def test_preserve_floating_point_data(self):
        def constants(x):
            neg = paddle.full([1], -0.25, dtype=x.dtype)
            small = paddle.full([1], 1e-7, dtype=x.dtype)
            one = paddle.full([1], 1.0, dtype=x.dtype)
            two = paddle.full([1], 2.0, dtype=x.dtype)
            return (
                x + (neg + two),
                x + (small + one),
                x + (one / two),
                paddle.cast(x, "int64") + paddle.cast(neg + two, "int64"),
            )

        compiled = paddle.jit.to_static(
            constants, full_graph=True, backend="CINN"
        )
        for dtype in ("float32", "float64"):
            with self.subTest(dtype=dtype):
                x = paddle.to_tensor([0, 1, -1], dtype=dtype)
                for actual, expected in zip(compiled(x), constants(x)):
                    np.testing.assert_array_equal(
                        actual.numpy(), expected.numpy()
                    )


if __name__ == "__main__":
    unittest.main()
