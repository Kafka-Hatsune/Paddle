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


class TestCastChain(unittest.TestCase):
    def test_round_trip(self):
        def round_trip(x):
            return (
                x.astype("int64").astype("float64"),
                x.astype("float32").astype("float64"),
            )

        x = paddle.to_tensor([1.75, -1.75, 16777217.0], dtype="float64")
        compiled = paddle.jit.to_static(
            round_trip, full_graph=True, backend="CINN"
        )
        for actual, expected in zip(compiled(x), round_trip(x)):
            np.testing.assert_array_equal(actual.numpy(), expected.numpy())

    def test_shared_intermediate(self):
        def shared(x):
            half = x.astype("float16")
            return half.astype("float32"), half + half

        x = paddle.to_tensor([1.0001, -1.0001], dtype="float32")
        compiled = paddle.jit.to_static(shared, full_graph=True, backend="CINN")
        for actual, expected in zip(compiled(x), shared(x)):
            np.testing.assert_array_equal(actual.numpy(), expected.numpy())


if __name__ == "__main__":
    unittest.main()
