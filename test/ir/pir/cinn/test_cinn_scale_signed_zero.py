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


class TestScaleSignedZero(unittest.TestCase):
    def test_scale_reciprocal(self):
        def reciprocal(x):
            return (
                paddle.reciprocal(paddle.scale(x, scale=0.0)),
                paddle.reciprocal(paddle.scale(x, scale=-2.0)),
                paddle.reciprocal(
                    paddle.scale(x, scale=-2.0, bias_after_scale=False)
                ),
            )

        x = paddle.to_tensor([-1.0, -0.0, 0.0, 1.0], dtype="float32")
        spec = [paddle.static.InputSpec([None], "float32")]
        compiled = paddle.jit.to_static(
            reciprocal, input_spec=spec, full_graph=True, backend="CINN"
        )
        for actual, expected in zip(compiled(x), reciprocal(x)):
            np.testing.assert_array_equal(actual.numpy(), expected.numpy())


if __name__ == "__main__":
    unittest.main()
