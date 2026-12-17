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


class TestZeroProduct(unittest.TestCase):
    def test_nonfinite_operand(self):
        def right(x):
            return x * paddle.full([1], 0.0, "float32")

        def left(x):
            return paddle.full([1], 0.0, "float32") * x

        def scale(x):
            return paddle.scale(x, scale=0.0)

        x = paddle.to_tensor(
            [1.0, -1.0, np.inf, -np.inf, np.nan], dtype="float32"
        )
        for fn in (left, right, scale):
            with self.subTest(fn=fn.__name__):
                compiled = paddle.jit.to_static(
                    fn, full_graph=True, backend="CINN"
                )
                expected = fn(x).numpy()
                actual = compiled(x).numpy()
                np.testing.assert_array_equal(actual, expected)
                if fn is not scale:
                    np.testing.assert_array_equal(
                        np.signbit(actual[:2]), np.signbit(expected[:2])
                    )

    def test_integer_operand(self):
        def multiply(x):
            return x * paddle.full([1], 0, "int32")

        x = paddle.to_tensor([-3, 0, 7], dtype="int32")
        compiled = paddle.jit.to_static(
            multiply, full_graph=True, backend="CINN"
        )
        np.testing.assert_array_equal(compiled(x).numpy(), multiply(x).numpy())


if __name__ == "__main__":
    unittest.main()
