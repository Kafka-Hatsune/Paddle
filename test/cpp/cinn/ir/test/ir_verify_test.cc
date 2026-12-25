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

namespace {
Expr MakeIndexSelect(int64_t otherwise = 1) {
  return Select::Make(Expr(true), Expr(int64_t{2}), Expr(otherwise));
}

void CheckIndexPromotion(Expr root, Expr inner) {
  // Narrow a branch after the parent has been built, as in index lowering.
  inner.As<Select>()->true_value = Expr(2);
  common::OpDataTypePromote(&root);
  EXPECT_EQ(inner.As<Select>()->true_value.type(), Int(64));
  EXPECT_EQ(inner.As<Select>()->false_value.type(), Int(64));
  EXPECT_EQ(inner.type(), Int(64));
  IrVerify(root);
}
}  // namespace

TEST(IrVerify, PromoteSelectInBinary) {
  for (bool left : {true, false}) {
    constexpr int64_t kLarge = int64_t{1} << 35;
    auto index = MakeIndexSelect(kLarge);
    Expr offset(int64_t{10});
    CheckIndexPromotion(left ? Add::Make(index, offset)
                             : Add::Make(offset, index),
                        index);
    EXPECT_EQ(index.As<Select>()->false_value.as_int64(), kLarge);
  }
}

TEST(IrVerify, PromoteSelectInComparison) {
  auto index = MakeIndexSelect();
  CheckIndexPromotion(LT::Make(index, Expr(int64_t{4})), index);
}

TEST(IrVerify, PromoteSelectInLoad) {
  lang::Placeholder<int32_t> values("values", std::vector<int>{10});
  auto index = MakeIndexSelect();
  CheckIndexPromotion(values(index), index);
}

TEST(IrVerify, PromoteSelectInStore) {
  lang::Placeholder<int32_t> result("result", std::vector<int>{10});
  auto index = MakeIndexSelect();
  auto load = result(index);
  auto tensor = load.As<Load>()->tensor;
  CheckIndexPromotion(Store::Make(tensor, Expr(2), {index}), index);
}

TEST(IrVerify, PromoteSelectInLet) {
  auto index = MakeIndexSelect();
  Var value("value", Int(64));
  CheckIndexPromotion(Let::Make(Expr(value), index), index);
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
