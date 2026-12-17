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


def tensor_exponent(x):
    half = paddle.full([1], 0.5, dtype=x.dtype)
    negative_half = paddle.full([1], -0.5, dtype=x.dtype)
    return paddle.pow(x, half), paddle.pow(x, negative_half)


def scalar_exponent(x):
    return paddle.pow(x, 0.5), paddle.pow(x, -0.5)


class TestPowSignedZero(unittest.TestCase):
    def test_exponent_kind(self):
        x = paddle.to_tensor([-np.inf, -0.0, 0.0, 4.0, np.inf], dtype='float32')
        for fn in (tensor_exponent, scalar_exponent):
            with self.subTest(fn=fn.__name__):
                compiled = paddle.jit.to_static(
                    fn, full_graph=True, backend='CINN'
                )
                for actual, expected in zip(compiled(x), fn(x)):
                    a, b = actual.numpy(), expected.numpy()
                    np.testing.assert_allclose(a, b, rtol=1e-6, equal_nan=True)
                    np.testing.assert_array_equal(
                        np.signbit(a[b == 0]), np.signbit(b[b == 0])
                    )


if __name__ == '__main__':
    unittest.main()
