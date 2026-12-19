// Copyright (c) 2026 PaddlePaddle Authors. All Rights Reserved.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include <atomic>
#include <memory>
#include <thread>  // NOLINT
#include <vector>

#include "gtest/gtest.h"
#include "paddle/phi/backends/device_manager.h"
#include "paddle/phi/backends/stream.h"

namespace phi {
namespace {

constexpr char kCallbackDevice[] = "callback_test";

// Deliver the runtime notification immediately. The real CallbackManager
// still schedules and waits for all user callbacks on its own worker.
class CallbackDevice final : public DeviceInterface {
 public:
  CallbackDevice() : DeviceInterface(kCallbackDevice, 0, true) {}
  size_t GetDeviceCount() override { return 1; }
  std::vector<size_t> GetDeviceList() override { return {0}; }
  void InitDevice(size_t) override {}
  void DeInitDevice(size_t) override {}
  void SetDevice(size_t) override {}
  int GetDevice() override { return 0; }
  void SynchronizeStream(size_t, stream::stream_t) override {}
  void AddCallback(size_t,
                   stream::Stream*,
                   stream::Stream::Callback* callback) override {
    std::unique_ptr<stream::Stream::Callback> owned(callback);
    (*owned)();
  }
};

class StreamCallbackTest : public ::testing::Test {
 protected:
  void SetUp() override {
    static const bool registered =
        DeviceManager::Register(std::make_unique<CallbackDevice>());
    ASSERT_TRUE(registered);
  }
};

TEST_F(StreamCallbackTest, WaitBeforeFirstCallbackAndPreserveOrder) {
  stream::Stream stream(CustomPlace(kCallbackDevice, 0), nullptr);
  stream.WaitCallback();
  std::vector<int> values;
  const auto caller = std::this_thread::get_id();
  std::thread::id worker;
  for (int step = 0; step < 2; ++step) {
    for (int i = 0; i < 32; ++i) {
      stream.AddCallback([&, i, step] {
        if (i == 0 && step == 0) worker = std::this_thread::get_id();
        EXPECT_NE(caller, std::this_thread::get_id());
        EXPECT_EQ(worker, std::this_thread::get_id());
        values.push_back(step * 32 + i);
      });
    }
    stream.WaitCallback();
    ASSERT_EQ(values.size(), (step + 1) * 32u);
    for (size_t i = 0; i < values.size(); ++i) {
      EXPECT_EQ(values[i], static_cast<int>(i));
    }
  }
}

TEST_F(StreamCallbackTest, ConcurrentFirstCallbacks) {
  stream::Stream stream(CustomPlace(kCallbackDevice, 0), nullptr);
  std::atomic<int> count{0};
  std::vector<std::thread> submitters;
  for (int i = 0; i < 8; ++i) {
    submitters.emplace_back([&] {
      for (int j = 0; j < 32; ++j) {
        stream.AddCallback([&] { ++count; });
      }
    });
  }
  for (auto& t : submitters) t.join();
  stream.WaitCallback();
  EXPECT_EQ(count.load(), 256);
  stream.WaitCallback();
  EXPECT_EQ(count.load(), 256);
}

}  // namespace
}  // namespace phi
