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

#include "paddle/cinn/hlir/dialect/operator/transforms/fuse_shape_ops_into_generate_shape_op_pass.h"
#include "paddle/fluid/pir/dialect/operator/ir/op_dialect.h"
#include "paddle/fluid/pir/dialect/operator/ir/pd_op.h"
#include "paddle/fluid/pir/utils/general_functions.h"
#include "paddle/pir/include/core/builder.h"
#include "paddle/pir/include/dialect/shape/utils/shape_analysis.h"
#include "paddle/pir/include/pass/pass_manager.h"

TEST(GenerateShapeRewrite, UnboundSymbolIsNotARewrite) {
  auto* ctx = pir::IrContext::Instance();
  ctx->GetOrRegisterDialect<paddle::dialect::OperatorDialect>();
  pir::Program program(ctx);
  pir::Builder builder(ctx, program.block());
  auto x = builder.Build<paddle::dialect::DataOp>(
      "x", std::vector<int64_t>{1}, phi::DataType::INT32, phi::CPUPlace());
  auto shape =
      builder.Build<paddle::dialect::CastOp>(x.result(0), phi::DataType::INT64);
  auto user = builder.Build<paddle::dialect::CastOp>(shape.result(0),
                                                     phi::DataType::FLOAT32);

  // No dimension or data of x provides a binding for this symbol.
  auto& analysis = pir::ShapeAnalysisManager::Instance().Get(&program);
  analysis.InitInferContext();
  const symbol::TensorShapeOrDataDimExprs plain({1});
  analysis.SetShapeOrDataForValue(x.result(0), plain);
  analysis.SetShapeOrDataForValue(
      shape.result(0),
      symbol::TensorShapeOrDataDimExprs({1}, {symbol::DimExpr("S0")}));
  analysis.SetShapeOrDataForValue(user.result(0), plain);

  pir::PassManager pm(ctx);
  auto pass = cinn::dialect::ir::CreateFuseShapeOpsIntoGenerateShapeOpPass();
  auto* raw = pass.get();
  pm.AddPass(std::move(pass));
  ASSERT_TRUE(pm.Run(&program));
  EXPECT_EQ(raw->Get<int64_t>("__match_count__"), 0);
  EXPECT_EQ(user->operand_source(0), shape.result(0));
}
