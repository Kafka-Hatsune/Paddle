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


def round_to_even(x):
    return paddle.round(x)


class TestRoundTies(unittest.TestCase):
    def test_midpoints_and_zero(self):
        values = [
            -np.inf,
            -2.5,
            -1.5,
            -0.5,
            -0.25,
            -0.0,
            0.0,
            0.5,
            1.5,
            2.5,
            np.inf,
            np.nan,
        ]
        for dtype in ('float32', 'float64'):
            with self.subTest(dtype=dtype):
                data = np.array(values, dtype=dtype)
                compiled = paddle.jit.to_static(
                    round_to_even, full_graph=True, backend='CINN'
                )
                actual = compiled(paddle.to_tensor(data)).numpy()
                expected = np.rint(data)
                np.testing.assert_array_equal(actual, expected)
                zero = expected == 0
                np.testing.assert_array_equal(
                    np.signbit(actual[zero]), np.signbit(expected[zero])
                )


if __name__ == '__main__':
    unittest.main()
