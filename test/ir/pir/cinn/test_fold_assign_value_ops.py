# Copyright (c) 2025 PaddlePaddle Authors. All Rights Reserved.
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

import paddle


class TestAssignOutReads(unittest.TestCase):
    def test_read_after_write(self):
        def func(x):
            dst = paddle.zeros_like(x)
            before = dst * 3
            paddle.assign(x, output=dst)
            return before + dst * 2

        x = paddle.to_tensor([[1.0, 2.0], [3.0, 4.0]], stop_gradient=False)
        net = paddle.jit.to_static(func, full_graph=True, backend="CINN")
        y = net(x)
        y.sum().backward()
        numpy.testing.assert_array_equal(y.numpy(), 2 * x.numpy())
        numpy.testing.assert_array_equal(
            x.grad.numpy(), numpy.full([2, 2], 2.0)
        )
        with paddle.no_grad():
            numpy.testing.assert_array_equal(net(x).numpy(), 2 * x.numpy())


class TestFoldOutputDataDerivableOpss(unittest.TestCase):
    def setUp(self):
        pass

    def tearDown(self):
        pass

    def compare_result(self, dy_compute):
        dy_out = dy_compute()
        st_out = paddle.jit.to_static(full_graph=True, backend="CINN")(
            dy_compute
        )()
        numpy.testing.assert_allclose(dy_out, st_out, atol=1e-6, rtol=1e-6)

    def test_case1(self):
        def func():
            x = paddle.full(shape=[2, 2], fill_value=0, dtype="int64")
            values = numpy.array([1, 2, 3, 4], dtype=numpy.int64)
            o = paddle.assign(values, x)
            o = paddle.cast(o, dtype="int32")
            return o

        self.compare_result(func)

    def test_case2(self):
        def func():
            x = paddle.randint(0, 10, shape=[4], dtype="int32")
            x = x + 1
            o = paddle.assign([1, 2, 3, 4], x)
            o = paddle.cast(o, dtype="int32")
            return o

        self.compare_result(func)

    def test_case3(self):
        # fold to a assign_value op
        def func():
            x = paddle.full(shape=[6], fill_value=0, dtype="int64")
            o = paddle.assign([1, 1, 2, 2, 3, 4], x)
            o = paddle.unique_consecutive(o)
            return o

        self.compare_result(func)

    def test_case4(self):
        # fold to a full op
        def func():
            x = paddle.full(shape=[5], fill_value=0, dtype="int64")
            x = paddle.assign([1, 1, 1, 1, 1], x)
            x = paddle.unique_consecutive(x)
            return x

        self.compare_result(func)


class TestAssignOutGroupOutput(unittest.TestCase):
    def test_local_destination_is_also_returned(self):
        def func(x):
            y = paddle.assign(x, output=paddle.zeros_like(x))
            return y, y * y

        net = paddle.jit.to_static(func, full_graph=True, backend="CINN")
        with paddle.no_grad():
            # Reuse the compiled kernel with different inputs to detect stale data.
            for offset in (0, 10, 20):
                x = (
                    paddle.arange(1, 7, dtype="float32").reshape([2, 3])
                    + offset
                )
                y, square = net(x)
                numpy.testing.assert_array_equal(y.numpy(), x.numpy())
                numpy.testing.assert_array_equal(square.numpy(), x.numpy() ** 2)


if __name__ == "__main__":
    unittest.main()
