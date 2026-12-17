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

TEST(Atan2Rewrite, OnlyPromoteIntegerOperandsOnce) {
  auto *ctx = pir::IrContext::Instance();
  ctx->GetOrRegisterDialect<paddle::dialect::OperatorDialect>();
  pir::Program program(ctx);
  pir::Builder builder(ctx, program.block());
  auto data = [&](const std::string &name, phi::DataType dtype) {
    return builder
        .Build<paddle::dialect::DataOp>(
            name, std::vector<int64_t>{2}, dtype, phi::CPUPlace())
        .result(0);
  };
  auto x = data("x", phi::DataType::FLOAT32);
  auto y = data("y", phi::DataType::INT64);
  auto fp = builder.Build<paddle::dialect::Atan2Op>(x, x);
  auto integer = builder.Build<paddle::dialect::Atan2Op>(y, y);
  cinn::dialect::ir::PdOpToCinnOpPass pass;
  pir::FrozenRewritePatternSet patterns(pass.InitializePatterns(ctx));
  const auto [converged, count] =
      pir::ApplyPatternsGreedily(program.module_op(), patterns);
  EXPECT_TRUE(converged);
  EXPECT_EQ(count, 1);
  for (int i = 0; i < 2; ++i) {
    EXPECT_EQ(fp.operand_source(i), x);
    EXPECT_EQ(pir::GetValueDtype(integer.operand_source(i)),
              phi::DataType::FLOAT64);
  }
  const auto [again, changes] =
      pir::ApplyPatternsGreedily(program.module_op(), patterns);
  EXPECT_TRUE(again);
  EXPECT_EQ(changes, 0);
}
