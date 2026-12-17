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


class Addmm(paddle.nn.Layer):
    def __init__(self, alpha, beta):
        super().__init__()
        self.alpha = alpha
        self.beta = beta

    def forward(self, z, x, y):
        if len(x.shape) == 3:
            return paddle.baddbmm(z, x, y, alpha=self.alpha, beta=self.beta)
        return paddle.addmm(z, x, y, alpha=self.alpha, beta=self.beta)


class TestAddmmZeroCoefficients(unittest.TestCase):
    def run_case(self, alpha, beta, data):
        def run(model):
            args = [paddle.to_tensor(a, stop_gradient=False) for a in data]
            out = model(*args)
            out.sum().backward()
            return [out.numpy()] + [a.grad.numpy() for a in args]

        expected = run(Addmm(alpha, beta))
        self.assertTrue(np.isfinite(expected[0]).all())
        spec = [
            paddle.static.InputSpec(
                [-1] * a.ndim, 'float32', stop_gradient=False
            )
            for a in data
        ]
        for input_spec in (None, spec):
            with self.subTest(
                alpha=alpha, beta=beta, static_shape=input_spec is None
            ):
                model = paddle.jit.to_static(
                    Addmm(alpha, beta),
                    full_graph=True,
                    backend='CINN',
                    input_spec=input_spec,
                )
                actual = run(model)
                for a, b in zip(actual, expected):
                    np.testing.assert_array_equal(a, b)

    def test_zero_alpha_does_not_evaluate_overflowing_product(self):
        z = np.array([[1, -2]], dtype='float32')
        large = np.full((2, 2), 1e25, dtype='float32')
        for batch in (False, True):
            data = [z, large, large]
            if batch:
                data = [np.stack([a, a]) for a in data]
            self.run_case(0.0, 1.0, data)

    def test_zero_beta_ignores_addend(self):
        z = np.full((2, 2), np.nan, dtype='float32')
        x = np.array([[1, -2], [3, 4]], dtype='float32')
        data = [z, x, x.T.copy()]
        self.run_case(1.0, 0.0, data)
        self.run_case(1.0, 0.0, [np.stack([a, a]) for a in data])


if __name__ == '__main__':
    unittest.main()
