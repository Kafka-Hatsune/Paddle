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


def scaled_baddbmm(z, x, y):
    return paddle.baddbmm(z, x, y, alpha=0.5, beta=2.0)


class TestDynamicBatch(unittest.TestCase):
    def test_output_and_gradients(self):
        spec = [
            paddle.static.InputSpec([-1, m, n], 'float32', stop_gradient=False)
            for m, n in ((2, 2), (2, 3), (3, 2))
        ]
        compiled = paddle.jit.to_static(
            scaled_baddbmm, full_graph=True, backend='CINN', input_spec=spec
        )
        for b in (2, 5, 1):
            with self.subTest(batch=b):
                z = np.ones((b, 2, 2), dtype='float32')
                x = np.arange(b * 6, dtype='float32').reshape(b, 2, 3)
                y = np.arange(b * 6, dtype='float32').reshape(b, 3, 2)
                args = [
                    paddle.to_tensor(a, stop_gradient=False) for a in (z, x, y)
                ]
                out = compiled(*args)
                out.sum().backward()
                np.testing.assert_array_equal(
                    out.numpy(), 0.5 * (x @ y) + 2.0 * z
                )
                expected = (
                    2.0 * z,
                    0.5 * (z @ y.transpose(0, 2, 1)),
                    0.5 * (x.transpose(0, 2, 1) @ z),
                )
                for arg, grad in zip(args, expected):
                    np.testing.assert_array_equal(arg.grad.numpy(), grad)


if __name__ == '__main__':
    unittest.main()
