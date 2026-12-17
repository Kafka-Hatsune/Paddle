#   Copyright (c) 2020 PaddlePaddle Authors. All Rights Reserved.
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

import numpy
from dygraph_to_static_utils import Dy2StTestBase, test_ast_only

import paddle


def static_func(x, no_grad_x):
    tx = 2 * no_grad_x
    tx.stop_gradient = True
    return 2 * x


def main_func(x, index):
    tmp = paddle.gather(x, index)
    out = paddle.jit.to_static(static_func)(x, tmp)
    return out


class TestNoGradientCase(Dy2StTestBase):
    @test_ast_only
    def test_input_without_grad_skips_weight_decay(self):
        def forward(x, gate, scale):
            return paddle.where(gate > 0, x, -x) + scale * 0.0

        def parameter():
            return paddle.create_parameter(
                [2],
                'float32',
                default_initializer=paddle.nn.initializer.Constant(1),
            )

        x = paddle.ones([2])
        x.stop_gradient = False
        gate, scale = parameter(), parameter()
        opt = paddle.optimizer.SGD(
            learning_rate=0.125, parameters=[gate, scale], weight_decay=0.5
        )
        out = paddle.jit.to_static(forward, full_graph=True)(x, gate, scale)
        out.sum().backward()
        numpy.testing.assert_array_equal(x.grad.numpy(), [1.0, 1.0])
        self.assertIsNone(gate.grad)
        numpy.testing.assert_array_equal(scale.grad.numpy(), [0.0, 0.0])
        opt.step()
        numpy.testing.assert_array_equal(gate.numpy(), [1.0, 1.0])
        numpy.testing.assert_array_equal(scale.numpy(), [0.9375, 0.9375])

    def test_no_gradient(self):
        paddle.disable_static()
        x = paddle.randn([10, 3])
        index = paddle.arange(0, 10, 1, dtype='int32')
        x.stop_gradient = False
        index.stop_gradient = True

        func = main_func
        output = func(x, index).mean()
        output.backward()

        self.assertTrue(x.grad is not None)
        self.assertTrue(
            numpy.all(x.grad.numpy() == paddle.full([10, 3], 2.0 / 30).numpy())
        )
        self.assertTrue(index.grad is None)


if __name__ == '__main__':
    unittest.main()
