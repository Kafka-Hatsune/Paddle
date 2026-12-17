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


class TestFoldInt64Constants(unittest.TestCase):
    def test_beyond_double_precision(self):
        def constants(x):
            high = paddle.full([2], 2**53, dtype="int64")
            low = paddle.full([2], -(2**53), dtype="int64")
            one = paddle.full([2], 1, dtype="int64")
            return x + (high + one), x + (low - one), x + (high - one)

        x = paddle.to_tensor([0, 1], dtype="int64")
        compiled = paddle.jit.to_static(
            constants, full_graph=True, backend="CINN"
        )
        for actual, expected in zip(compiled(x), constants(x)):
            np.testing.assert_array_equal(actual.numpy(), expected.numpy())


if __name__ == "__main__":
    unittest.main()
