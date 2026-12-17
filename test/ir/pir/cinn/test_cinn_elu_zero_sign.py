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


def zero_alpha(x):
    return paddle.nn.functional.elu(x, alpha=0.0)


class TestEluZeroSign(unittest.TestCase):
    def test_negative_inputs(self):
        for dtype in ('float32', 'float64'):
            x = paddle.to_tensor([-np.inf, -2.0, -1.0, 2.0], dtype=dtype)
            expected = zero_alpha(x).numpy()
            for dynamic in (False, True):
                with self.subTest(dtype=dtype, dynamic=dynamic):
                    spec = (
                        [paddle.static.InputSpec([-1], dtype)]
                        if dynamic
                        else None
                    )
                    fn = paddle.jit.to_static(
                        zero_alpha,
                        full_graph=True,
                        backend='CINN',
                        input_spec=spec,
                    )
                    actual = fn(x).numpy()
                    np.testing.assert_array_equal(actual, expected)
                    np.testing.assert_array_equal(
                        np.signbit(actual), np.signbit(expected)
                    )


if __name__ == '__main__':
    unittest.main()
