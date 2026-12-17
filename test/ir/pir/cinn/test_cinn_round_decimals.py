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


def decimal_places(x):
    return paddle.round(x, decimals=1), paddle.round(x, decimals=-1)


class TestRoundDecimals(unittest.TestCase):
    def test_both_directions(self):
        for dtype in ('float32', 'float64'):
            x = paddle.to_tensor(
                [-np.inf, -26.31, -12.82, 12.34, 26.38, np.inf, np.nan],
                dtype=dtype,
            )
            for dynamic in (False, True):
                with self.subTest(dtype=dtype, dynamic=dynamic):
                    spec = (
                        [paddle.static.InputSpec([-1], dtype)]
                        if dynamic
                        else None
                    )
                    compiled = paddle.jit.to_static(
                        decimal_places,
                        full_graph=True,
                        backend='CINN',
                        input_spec=spec,
                    )
                    for actual, expected in zip(compiled(x), decimal_places(x)):
                        np.testing.assert_allclose(
                            actual.numpy(),
                            expected.numpy(),
                            rtol=1e-6,
                            equal_nan=True,
                        )


if __name__ == '__main__':
    unittest.main()
