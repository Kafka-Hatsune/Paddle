# Copyright (c) 2022 PaddlePaddle Authors. All Rights Reserved.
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
from dygraph_to_static_utils import (
    Dy2StTestBase,
    test_ast_only,
)

import paddle

SEED = 2020
np.random.seed(SEED)


class SimpleNet(paddle.nn.Layer):
    def __init__(self):
        super().__init__()
        self.linear1 = paddle.nn.Linear(10, 3)
        self.linear2 = paddle.nn.Linear(3, 1)

    def forward(self, x):
        out1 = self.linear1(x)
        out2 = self.linear2(out1)
        return [out1, out2]  # 梯度为0
        # return [out1]        # 梯度正常
        # return [out2, out1] # 梯度正常


class TestGradientAggregationInDy2Static(Dy2StTestBase):
    @test_ast_only
    def test_unused_auxiliary_outputs(self):
        def forward(x, cache):
            return x * x, (cache[:1], cache[1:])

        fn = paddle.jit.to_static(forward, full_graph=True)
        x = paddle.to_tensor([2.0, 3.0], stop_gradient=False)
        for branch in ("unused", "zero", "other", "used"):
            y = paddle.ones([2])
            y.stop_gradient = False
            seen = []
            y.register_hook(lambda g: seen.append(g))
            main, (a, b) = fn(x, y * 2)
            loss = main.sum()
            if branch == "zero":
                loss = loss + a.sum() * 0.0
            elif branch == "other":
                loss = loss + y.sum()
            elif branch == "used":
                loss = loss + b.sum()
            loss.backward()
            if branch == "unused":
                self.assertIsNone(y.grad)
                self.assertEqual(len(seen), 0)
            else:
                expected = {"zero": [0, 0], "other": [1, 1], "used": [0, 2]}
                np.testing.assert_array_equal(y.grad.numpy(), expected[branch])
                self.assertEqual(len(seen), 1)
        np.testing.assert_array_equal(x.grad.numpy(), [16, 24])

    @test_ast_only
    def test_unused_singular_output(self):
        def forward(x, y):
            return x * x, paddle.sqrt(y)

        fn = paddle.jit.to_static(forward, full_graph=True)
        x = paddle.to_tensor([2.0, 3.0], stop_gradient=False)
        y = paddle.to_tensor([0.0, 0.0], stop_gradient=False)
        first, _ = fn(x, y)
        first.sum().backward()
        np.testing.assert_array_equal(x.grad.numpy(), [4, 6])
        self.assertIsNone(y.grad)

    def test_to_static(self):
        def simplenet_grad(inp, to_static=False):
            net = SimpleNet()
            if to_static:
                net = paddle.jit.to_static(net)
            loss = net(inp)
            loss[0].backward()
            return net.linear1.weight.grad

        inp = paddle.to_tensor(
            np.random.randn(
                10,
            )
        ).astype("float32")
        np.testing.assert_allclose(
            simplenet_grad(inp, True).numpy(),
            simplenet_grad(inp, False).numpy(),
            rtol=1e-05,
        )


if __name__ == '__main__':
    unittest.main()
