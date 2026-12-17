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


def fractional_power(x):
    return paddle.pow(x, 0.75)


class TestPowScalarRank(unittest.TestCase):
    def test_rank_zero(self):
        compiled = paddle.jit.to_static(
            fractional_power, full_graph=True, backend='CINN'
        )
        for shape in ([], [1], [2, 1]):
            with self.subTest(shape=shape):
                x = paddle.full(shape, 2.0, dtype='float32')
                actual = compiled(x)
                self.assertEqual(list(actual.shape), shape)
                np.testing.assert_allclose(
                    actual.numpy(), fractional_power(x).numpy(), rtol=1e-6
                )


if __name__ == '__main__':
    unittest.main()
