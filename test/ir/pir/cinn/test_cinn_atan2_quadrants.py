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


def angle(y, x):
    return paddle.atan2(y, x)


class TestAtan2Quadrants(unittest.TestCase):
    def test_special_values(self):
        values = [-np.inf, -2.0, -1.0, -0.0, 0.0, 1.0, 2.0, np.inf, np.nan]
        for dtype, tol in [('float32', 1e-6), ('float64', 1e-13)]:
            a = np.array(values, dtype=dtype)
            y, x = np.repeat(a, a.size), np.tile(a, a.size)
            expected = np.arctan2(y, x)
            for dynamic in (False, True):
                with self.subTest(dtype=dtype, dynamic=dynamic):
                    spec = (
                        [paddle.static.InputSpec([-1], dtype)] * 2
                        if dynamic
                        else None
                    )
                    fn = paddle.jit.to_static(
                        angle, full_graph=True, backend='CINN', input_spec=spec
                    )
                    actual = fn(
                        paddle.to_tensor(y), paddle.to_tensor(x)
                    ).numpy()
                    np.testing.assert_allclose(
                        actual, expected, rtol=tol, atol=tol, equal_nan=True
                    )
                    zero = expected == 0
                    np.testing.assert_array_equal(
                        np.signbit(actual[zero]), np.signbit(expected[zero])
                    )


if __name__ == '__main__':
    unittest.main()
