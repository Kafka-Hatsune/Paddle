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

#include "paddle/cinn/hlir/dialect/operator/transforms/reduce_as_to_sum_pass.h"
#include "paddle/fluid/pir/dialect/operator/ir/op_dialect.h"
#include "paddle/fluid/pir/dialect/operator/ir/pd_op.h"
#include "paddle/pir/include/core/builder.h"
#include "paddle/pir/include/dialect/shape/transforms/shape_optimization_pass.h"
#include "paddle/pir/include/pass/pass_manager.h"
#include "paddle/pir/include/pattern_rewrite/pattern_rewrite_driver.h"

TEST(ReduceAsToSumPass, ReportOnlyActualRewrites) {
  auto *ctx = pir::IrContext::Instance();
  ctx->GetOrRegisterDialect<paddle::dialect::OperatorDialect>();
  pir::Program program(ctx);
  pir::Builder builder(ctx, program.block());
  auto data = [&](const std::string &name, const std::vector<int64_t> &shape) {
    return builder
        .Build<paddle::dialect::DataOp>(
            name, shape, phi::DataType::FLOAT32, phi::CPUPlace())
        .result(0);
  };
  auto x = data("x", {-1, 4});
  auto y = data("y", {-1, 4});
  auto same = builder.Build<paddle::dialect::ReduceAsOp>(x, x);
  auto unknown = builder.Build<paddle::dialect::ReduceAsOp>(x, y);
  auto use =
      builder.Build<paddle::dialect::AddOp>(same.result(0), unknown.result(0));
  pir::PassManager pm(ctx);
  pm.AddPass(pir::CreateShapeOptimizationPass());
  ASSERT_TRUE(pm.Run(&program));

  cinn::dialect::ir::ReduceAsToSumPass pass;
  pir::FrozenRewritePatternSet patterns(pass.InitializePatterns(ctx));
  const auto [converged, count] =
      pir::ApplyPatternsGreedily(program.module_op(), patterns);
  EXPECT_TRUE(converged);
  EXPECT_EQ(count, 1);
  EXPECT_EQ(use.operand_source(0), x);
  EXPECT_EQ(use.operand_source(1), unknown.result(0));
}
