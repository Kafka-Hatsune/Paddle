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

#include "paddle/cinn/hlir/dialect/operator/transforms/pd_to_cinn_pass.h"
#include "paddle/fluid/pir/dialect/operator/ir/op_dialect.h"
#include "paddle/fluid/pir/dialect/operator/ir/pd_op.h"
#include "paddle/fluid/pir/utils/general_functions.h"
#include "paddle/pir/include/core/builder.h"
#include "paddle/pir/include/pattern_rewrite/pattern_rewrite_driver.h"

TEST(ElementwisePowRewrite, OnlyReportActualReplacements) {
  auto *ctx = pir::IrContext::Instance();
  ctx->GetOrRegisterDialect<paddle::dialect::OperatorDialect>();
  pir::Program program(ctx);
  pir::Builder builder(ctx, program.block());
  auto x = builder.Build<paddle::dialect::DataOp>(
      "x", std::vector<int64_t>{2}, phi::DataType::FLOAT32, phi::CPUPlace());
  for (float exponent : {0.75f, 2.0f}) {
    auto y = builder.Build<paddle::dialect::FullOp>(std::vector<int64_t>{1},
                                                    exponent,
                                                    phi::DataType::FLOAT32,
                                                    phi::CPUPlace());
    builder.Build<paddle::dialect::ElementwisePowOp>(x.result(0), y.result(0));
  }
  cinn::dialect::ir::PdOpToCinnOpPass pass;
  pir::FrozenRewritePatternSet patterns(pass.InitializePatterns(ctx));
  const auto [converged, count] =
      pir::ApplyPatternsGreedily(program.module_op(), patterns);
  EXPECT_TRUE(converged);
  EXPECT_EQ(count, 1);
  const auto [again, changes] =
      pir::ApplyPatternsGreedily(program.module_op(), patterns);
  EXPECT_TRUE(again);
  EXPECT_EQ(changes, 0);
}
