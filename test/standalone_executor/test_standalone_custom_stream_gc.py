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


class MixedPlaceStacks(paddle.nn.Layer):
    def forward(self, x, a, b):
        # The independent matmul keeps the compute stream busy. The copies
        # for later stacks can then overlap earlier stacks on that stream.
        product = paddle.matmul(a, b)
        rows = []
        for i in range(8):
            left = paddle.tensor.fill_constant(
                [], 'int64', 2 * i + 10, force_cpu=True
            )
            right = paddle.tensor.fill_constant(
                [], 'int64', 2 * i + 11, force_cpu=True
            )
            rows.append(paddle.stack([x, left, right]))
        return rows, product


class MixedShapeReshape(paddle.nn.Layer):
    def forward(self, x, meta, h, w):
        x = x.reshape([meta[0], h, w, meta[1], 2, 2])
        x = x.transpose([0, 3, 1, 4, 2, 5])
        return x.reshape([0, 3, 2 * h, 2 * w])


class TestCustomStreamGC(unittest.TestCase):
    def setUp(self):
        was_static = not paddle.in_dynamic_mode()
        if was_static:
            paddle.disable_static()
            self.addCleanup(paddle.enable_static)
        previous = paddle.get_device()
        self.addCleanup(paddle.set_device, previous)
        # Use an installed custom backend when available. CPU runs the
        # same program as a reference without asynchronous copies.
        devices = paddle.device.get_available_custom_device() or []
        self.device = devices[0] if devices else 'cpu'
        paddle.set_device(self.device)

    def test_stack_keeps_host_copies_alive(self):
        net = paddle.jit.to_static(
            MixedPlaceStacks(), backend=None, full_graph=True
        )
        net.eval()
        n = 2048 if self.device != 'cpu' else 32
        a = paddle.ones([n, n], dtype='float32')
        b = paddle.ones_like(a)
        x = paddle.to_tensor(5, dtype='int64')
        expected = np.array(
            [[5, 2 * i + 10, 2 * i + 11] for i in range(8)], dtype='int64'
        )
        for step in range(64):
            rows, product = net(x, a, b)
            actual = np.stack([row.numpy() for row in rows])
            np.testing.assert_array_equal(actual, expected, err_msg=f'{step=}')
        np.testing.assert_array_equal(product.numpy(), np.full((n, n), n))

    def test_reshape_with_host_and_device_dims(self):
        self._check_reshape(None, [(2, 2), (1, 4), (4, 1), (2, 2)])

    def test_cinn_reshape_with_non_square_tiles(self):
        if not (
            self.device.startswith('metax_gpu')
            and paddle.is_compiled_with_cinn()
        ):
            self.skipTest("Requires a CINN-enabled MetaX device")
        with paddle.decomposition.decomp.prim_guard():
            self._check_reshape('CINN', [(4, 16), (16, 4), (8, 8), (4, 16)])

    def _check_reshape(self, backend, shapes):
        net = paddle.jit.to_static(
            MixedShapeReshape(), backend=backend, full_graph=True
        )
        net.eval()
        tiles = shapes[0][0] * shapes[0][1]
        data = np.arange(tiles * 12, dtype='float32').reshape(tiles, 3, 2, 2)
        x = paddle.to_tensor(data)
        meta = paddle.to_tensor([1, 3], dtype='int32')
        for h, w in shapes * 4:
            expected = (
                data.reshape(1, h, w, 3, 2, 2)
                .transpose(0, 3, 1, 4, 2, 5)
                .reshape(1, 3, 2 * h, 2 * w)
            )
            out = net(
                x,
                meta,
                paddle.to_tensor(h, dtype='int32'),
                paddle.to_tensor(w, dtype='int32'),
            )
            np.testing.assert_array_equal(out.numpy(), expected)


if __name__ == '__main__':
    unittest.main()
