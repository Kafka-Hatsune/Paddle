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


def power(x, y):
    return paddle.pow(x, y)


class TestPowZeroGradients(unittest.TestCase):
    def test_broadcast_before_reduction(self):
        for dtype in ('float32', 'float64'):
            spec = [
                paddle.static.InputSpec([-1, -1], dtype, stop_gradient=False),
                paddle.static.InputSpec([-1], dtype, stop_gradient=False),
            ]
            for input_spec in (None, spec):
                with self.subTest(dtype=dtype, static_shape=input_spec is None):
                    compiled = paddle.jit.to_static(
                        power,
                        full_graph=True,
                        backend='CINN',
                        input_spec=input_spec,
                    )
                    x = paddle.to_tensor(
                        [[0, 1, 2], [4, 0, 3]], dtype=dtype, stop_gradient=False
                    )
                    y = paddle.to_tensor(
                        [0, 1, 2], dtype=dtype, stop_gradient=False
                    )
                    compiled(x, y).sum().backward()
                    np.testing.assert_allclose(
                        x.grad.numpy(),
                        [[0, 1, 4], [0, 1, 6]],
                        rtol=2 * np.finfo(dtype).eps,
                        atol=0,
                    )
                    np.testing.assert_allclose(
                        y.grad.numpy(),
                        [np.log(4), 0, 4 * np.log(2) + 9 * np.log(3)],
                        rtol=8 * np.finfo(dtype).eps,
                        atol=0,
                    )

    def test_zero_and_nonzero_exponents(self):
        compiled = paddle.jit.to_static(power, full_graph=True, backend='CINN')
        x = paddle.to_tensor([0.0, 0.0, 0.0, 0.0], stop_gradient=False)
        y = paddle.to_tensor([0.0, 1.0, 2.0, -1.0], stop_gradient=False)
        compiled(x, y).sum().backward()
        np.testing.assert_array_equal(x.grad.numpy(), [0, 1, 0, -np.inf])
        np.testing.assert_array_equal(y.grad.numpy(), [0, 0, 0, -np.inf])

    def test_zero_exponent_only_x_requires_grad(self):
        compiled = paddle.jit.to_static(power, full_graph=True, backend='CINN')
        x = paddle.to_tensor([-2.0, -0.0, 0.0, 4.0], stop_gradient=False)
        y = paddle.to_tensor(0.0)
        compiled(x, y).sum().backward()
        np.testing.assert_array_equal(x.grad.numpy(), np.zeros(4))
        self.assertFalse(np.signbit(x.grad.numpy()).any())


if __name__ == '__main__':
    unittest.main()
