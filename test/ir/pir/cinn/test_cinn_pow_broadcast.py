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


class ConstantPowers(paddle.nn.Layer):
    def forward(self, x):
        return tuple(
            paddle.pow(x, paddle.full([2, 3], y, dtype=x.dtype))
            for y in (2.0, 0.5, -0.5)
        )


class TestPowBroadcast(unittest.TestCase):
    def test_exponent_expands_base(self):
        for shape in ([3], [1, 3]):
            with self.subTest(shape=shape):
                layer = ConstantPowers()
                x = paddle.to_tensor([1.0, 4.0, 9.0]).reshape(shape)
                compiled = paddle.jit.to_static(
                    layer, full_graph=True, backend='CINN'
                )
                for actual, expected in zip(compiled(x), layer(x)):
                    self.assertEqual(list(actual.shape), [2, 3])
                    np.testing.assert_allclose(
                        actual.numpy(), expected.numpy(), rtol=1e-6
                    )


if __name__ == '__main__':
    unittest.main()
