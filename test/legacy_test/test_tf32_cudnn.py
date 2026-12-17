# Copyright (c) 2020 PaddlePaddle Authors. All Rights Reserved.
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

import paddle
from paddle.base import core


@unittest.skipUnless(hasattr(core, 'get_cudnn_switch'), 'requires cuDNN switch')
class TestTF32Switch(unittest.TestCase):
    def test_on_off(self):
        flag = 'FLAGS_cudnn_allow_tf32'
        self.addCleanup(paddle.set_flags, paddle.get_flags([flag]))
        for enabled in (False, True):
            paddle.set_flags({flag: enabled})
            self.assertEqual(core.get_cudnn_switch(), enabled)
        for enabled in (False, True):
            core.set_cudnn_switch(enabled)
            self.assertEqual(paddle.get_flags([flag])[flag], enabled)
            self.assertEqual(core.get_cudnn_switch(), enabled)


if __name__ == '__main__':
    unittest.main()
