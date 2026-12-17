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


class TestTinyFullValue(unittest.TestCase):
    def test_tiny_nonzero_multiplier(self):
        def multiply(x):
            return x * paddle.full([1], 1e-50, dtype="float64")

        compiled = paddle.jit.to_static(
            multiply, full_graph=True, backend="CINN"
        )
        results = []
        for fn in (multiply, compiled):
            x = paddle.to_tensor(
                [1e50, -1e50, 1.0], dtype="float64", stop_gradient=False
            )
            y = fn(x)
            y.sum().backward()
            results.append((y.numpy(), x.grad.numpy()))

        for eager, cinn in zip(*results):
            np.testing.assert_allclose(cinn, eager, rtol=1e-14, atol=0)


if __name__ == "__main__":
    unittest.main()
