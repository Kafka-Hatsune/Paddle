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

#include "paddle/cinn/hlir/dialect/operator/transforms/refresh_combine_pattern.h"
#include "paddle/fluid/pir/dialect/operator/ir/op_dialect.h"
#include "paddle/fluid/pir/dialect/operator/ir/pd_op.h"
#include "paddle/pir/include/core/builder.h"
#include "paddle/pir/include/core/program.h"
#include "paddle/pir/include/pattern_rewrite/frozen_rewrite_pattern_set.h"
#include "paddle/pir/include/pattern_rewrite/pattern_rewrite_driver.h"

TEST(RefreshCombineOpPattern, RefreshOnlyStaleMetadata) {
  auto *ctx = pir::IrContext::Instance();
  ctx->GetOrRegisterDialect<paddle::dialect::OperatorDialect>();
  pir::Program program(ctx);
  pir::Builder builder(ctx, program.block());
  auto x = builder.Build<paddle::dialect::DataOp>(
      "x", std::vector<int64_t>{2}, phi::DataType::FLOAT32, phi::CPUPlace());
  auto input = x.result(0);
  input.set_attribute(pir::kStopGradientAttrName,
                      pir::BoolAttribute::get(ctx, true));
  auto combine = builder.Build<pir::CombineOp>(std::vector<pir::Value>{input});
  auto use = builder.Build<pir::SliceOp>(combine.result(0), 0);
  pir::RewritePatternSet set(ctx);
  set.Add<RefreshCombineOpPattern>(ctx);
  pir::FrozenRewritePatternSet patterns(std::move(set));
  auto check = [&](int expected) {
    const auto [converged, count] =
        pir::ApplyPatternsGreedily(program.module_op(), patterns);
    EXPECT_TRUE(converged);
    EXPECT_EQ(count, expected);
  };

  check(0);
  input.set_attribute(pir::kStopGradientAttrName,
                      pir::BoolAttribute::get(ctx, false));
  check(1);
  EXPECT_FALSE(use.input()
                   .attribute<pir::BoolAttribute>(pir::kStopGradientAttrName)
                   .data());
  check(0);
  use.input().set_type(builder.vec_type({}));
  check(1);
  EXPECT_EQ(use.input().type(), builder.vec_type({input.type()}));
  check(0);
}
