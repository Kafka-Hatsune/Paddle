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

#include <gtest/gtest.h>

#include "paddle/cinn/hlir/dialect/operator/transforms/replace_zero_scale_to_full_pass.h"
#include "paddle/fluid/pir/dialect/operator/ir/op_dialect.h"
#include "paddle/fluid/pir/dialect/operator/ir/pd_op.h"
#include "paddle/pir/include/core/builder.h"
#include "paddle/pir/include/core/builtin_op.h"
#include "paddle/pir/include/pass/pass_manager.h"

TEST(ReplaceZeroScaleToFullPass, EraseFoldedOp) {
  auto *ctx = pir::IrContext::Instance();
  ctx->GetOrRegisterDialect<paddle::dialect::OperatorDialect>();
  pir::Program program(ctx);
  pir::Builder builder(ctx, program.block());
  auto zero = builder.Build<paddle::dialect::FullOp>(
      std::vector<int64_t>{2}, 0.0, phi::DataType::FLOAT32);
  auto sum =
      builder.Build<paddle::dialect::AddOp>(zero.result(0), zero.result(0));
  auto use = builder.Build<pir::CombineOp>(
      std::vector<pir::Value>{zero.result(0), sum.result(0)});
  pir::PassManager pm(ctx);
  pm.AddPass(cinn::dialect::ir::CreateReplaceZeroScaleToFullPass());
  ASSERT_TRUE(pm.Run(&program));
  EXPECT_TRUE(
      use.operand_source(1).defining_op()->isa<paddle::dialect::FullOp>());
  // The original full, the folded full and their consumer. The add must be
  // removed, otherwise every greedy scan creates another full.
  EXPECT_EQ(program.block()->size(), 3u);
  ASSERT_TRUE(pm.Run(&program));
  EXPECT_EQ(program.block()->size(), 3u);
}
