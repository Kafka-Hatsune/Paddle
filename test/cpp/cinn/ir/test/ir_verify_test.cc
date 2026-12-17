// Copyright (c) 2021 CINN Authors. All Rights Reserved.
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

#include "paddle/cinn/ir/utils/ir_verify.h"

#include <gtest/gtest.h>

#include "paddle/cinn/common/ir_util.h"
#include "paddle/cinn/ir/op/ir_operators.h"
#include "paddle/cinn/lang/placeholder.h"

namespace cinn {
namespace ir {
namespace ir_utils {
TEST(IrVerify, PromoteNestedSelect) {
  Expr inner = Select::Make(Expr(true), Expr(int64_t{2}), Expr(int64_t{1}));
  Expr outer = Select::Make(Expr(false), inner, Expr(int64_t{0}));
  // Simulate index narrowing in one branch of the inner Select.
  inner.As<Select>()->true_value = Expr(2);
  common::OpDataTypePromote(&outer);
  EXPECT_EQ(inner.As<Select>()->true_value.type(), Int(64));
  EXPECT_EQ(inner.As<Select>()->false_value.type(), Int(64));
  EXPECT_EQ(outer.type(), Int(64));
  IrVerify(outer);
}

TEST(IrVerify, basic) {
  Expr a(1);
  Expr b(1);
  IrVerify(a + b);
}

TEST(IrVerify, SelectPromotesInt32Load) {
  lang::Placeholder<int32_t> indices("indices", std::vector<int>{4});
  Expr index = indices(Expr(0));
  Expr bound(int64_t{4});
  for (bool load_first : {false, true}) {
    auto result = Select::Make(
        Expr(true), load_first ? index : bound, load_first ? bound : index);
    auto* select = result.As<Select>();
    ASSERT_NE(select, nullptr);
    EXPECT_EQ(select->true_value.type(), Int(64));
    EXPECT_EQ(select->false_value.type(), Int(64));
    EXPECT_EQ(result.type(), Int(64));
    EXPECT_EQ(index.type(), Int(32));
    IrVerify(result);
  }
}
}  // namespace ir_utils
}  // namespace ir
}  // namespace cinn
