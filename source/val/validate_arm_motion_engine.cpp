// Copyright (c) 2026 Arm Ltd.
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

#include <array>
#include <limits>

#include "source/opcode.h"
#include "source/val/validation_state.h"
#include "spirv/unified1/ArmMotionEngine.100.h"

namespace spvtools {
namespace val {
namespace {

// Order of the six tensor parameters in every motion-engine instruction.
enum ParameterIndex {
  kKernelSizes,
  kSearchWindowSizes,
  kInputStrides,
  kWindowStrides,
  kWindowOffsets,
  kPadding,
  kParameterCount,
};

enum ComponentIndex { kY, kX, kComponentCount };

bool IsTensor(const ValidationState_t& _, uint32_t id, uint32_t width,
              uint32_t rank) {
  const auto* type = _.FindDef(id);
  uint64_t actual_rank = 0;
  return type && type->opcode() == spv::Op::OpTypeTensorARM &&
         type->words().size() >= 4 &&
         _.IsUnsignedIntScalarType(type->word(2)) &&
         _.GetBitWidth(type->word(2)) == width &&
         _.EvalConstantValUint64(type->word(3), &actual_rank) &&
         actual_rank == rank;
}

// Evaluates one integer element of a constant tensor or shape array. Returns
// false when the selected scalar constituent is unknown. A specialization
// composite may contain ordinary constants that can be evaluated; scalar
// specialization-constant defaults must not be treated as fixed values.
bool EvalConstantElementUint64(const ValidationState_t& _, uint32_t id,
                               uint32_t index, uint64_t* value) {
  const auto* def = _.FindDef(id);
  if (def->opcode() == spv::Op::OpConstantNull) {
    *value = 0;
    return true;
  }
  if ((def->opcode() == spv::Op::OpConstantComposite ||
       def->opcode() == spv::Op::OpSpecConstantComposite) &&
      index + 3 < def->words().size()) {
    return _.EvalConstantValUint64(def->word(index + 3), value);
  }
  if (def->opcode() == spv::Op::OpConstantCompositeReplicateEXT ||
      def->opcode() == spv::Op::OpSpecConstantCompositeReplicateEXT) {
    return _.EvalConstantValUint64(def->word(3), value);
  }
  // Shapes may also be encoded as packed arrays of 32-bit integers.
  if (def->opcode() == spv::Op::OpConstantDataKHR &&
      index + 3 < def->words().size()) {
    const auto* type = _.FindDef(def->type_id());
    if (_.IsUnsignedIntScalarType(type->word(2)) &&
        _.GetBitWidth(type->word(2)) == 32) {
      *value = def->word(index + 3);
      return true;
    }
  }
  return false;
}

// Evaluates a dimension of an OpTypeTensorARM shape. Returns false if the
// tensor has no declared shape or the dimension cannot be evaluated.
bool EvalTensorDimensionUint64(const ValidationState_t& _, uint32_t type_id,
                               uint32_t index, uint64_t* value) {
  const auto* type = _.FindDef(type_id);
  return type->words().size() == 5 &&
         EvalConstantElementUint64(_, type->word(4), index, value);
}

}  // namespace

spv_result_t ValidateArmMotionEngineInstruction(ValidationState_t& _,
                                                const Instruction* inst) {
  auto fail = [&](const std::string& message) -> spv_result_t {
    return _.diag(SPV_ERROR_INVALID_DATA, inst)
           << "Arm.MotionEngine.100: " << message;
  };
  // Layout validation already restricts semantic extended instructions to
  // function blocks or graph bodies.
  if (inst->function()) return fail("instructions must appear in a graph body");

  const auto opcode = inst->GetOperandAs<uint32_t>(3);
  const bool raw = opcode == ArmMotionEngineRAW_SAD;
  const bool cost = opcode == ArmMotionEngineMIN_SAD_COST;
  const auto count = inst->operands().size();
  auto operand = [&](uint32_t index) {
    return _.FindDef(inst->GetOperandAs<uint32_t>(index));
  };

  constexpr std::array<const char*, kParameterCount> names = {
      "kernel_sizes",   "search_window_sizes", "input_strides",
      "window_strides", "window_offsets",      "padding"};
  std::array<std::array<uint64_t, kComponentCount>, kParameterCount> values{};
  std::array<std::array<bool, kComponentCount>, kParameterCount> known{};
  for (uint32_t i = 0; i < kParameterCount; ++i) {
    const auto* def = operand(4 + i);
    uint64_t length = 0;
    if (!IsTensor(_, def->type_id(), 32, 1) ||
        !EvalTensorDimensionUint64(_, def->type_id(), 0, &length) ||
        length != kComponentCount || !spvOpcodeIsConstant(def->opcode())) {
      return fail(
          std::string(names[i]) +
          " must be a constant rank-1 tensor of two unsigned 32-bit integers");
    }
    for (uint32_t j = 0; j < kComponentCount; ++j)
      known[i][j] = EvalConstantElementUint64(_, def->id(), j, &values[i][j]);
  }
  uint64_t pattern = 0;
  bool pattern_known = false;
  if (!raw) {
    for (uint32_t index : {10u, 13u}) {
      if (index >= count) continue;
      const auto* def = operand(index);
      if (!_.IsUnsignedIntScalarType(def->type_id()) ||
          _.GetBitWidth(def->type_id()) != 32 ||
          !spvOpcodeIsConstant(def->opcode()))
        return fail(
            std::string(index == 10 ? "search_pattern" : "radial_penalty") +
            " must be a constant unsigned 32-bit integer");
    }
    pattern_known = _.EvalConstantValUint64(operand(10)->id(), &pattern);
    if (pattern_known && pattern > 1)
      return fail("search_pattern must be RASTER (0) or SPIRAL (1)");
  }
  const uint32_t input0 = operand(raw ? 10 : 11)->type_id();
  const uint32_t input1 = operand(raw ? 11 : 12)->type_id();
  if (!IsTensor(_, input0, 8, 4) || !IsTensor(_, input1, 8, 4))
    return fail(
        "input0 and input1 must be rank-4 tensors of unsigned 8-bit integers");

  uint32_t result = inst->type_id();
  uint32_t cost_result = 0;
  if (cost) {
    const auto* type = _.FindDef(result);
    if (type->opcode() != spv::Op::OpTypeStruct || type->words().size() != 4)
      return fail(
          "MIN_SAD_COST result must be a structure of two tensor members");
    result = type->word(2);
    cost_result = type->word(3);
    if (!IsTensor(_, cost_result, 16, 4))
      return fail(
          "cost result must be a rank-4 tensor of unsigned 16-bit integers");
  }
  if (!IsTensor(_, result, raw ? 16 : 8, 4))
    return fail(raw ? "RAW_SAD result must be a rank-4 tensor of unsigned "
                      "16-bit integers"
                    : "motion-vector result must be a rank-4 tensor of "
                      "unsigned 8-bit integers");

  for (uint32_t j = 0; j < kComponentCount; ++j) {
    if (known[kSearchWindowSizes][j] && values[kSearchWindowSizes][j] == 0)
      return fail("search_window_sizes must be greater than zero");
    if (known[kInputStrides][j] && values[kInputStrides][j] == 0)
      return fail("input_strides must be greater than zero");
    if (known[kSearchWindowSizes][j] && known[kWindowOffsets][j]) {
      const int64_t max_displacement = int64_t(values[kSearchWindowSizes][j]) -
                                       1 - int64_t(values[kWindowOffsets][j]);
      if (max_displacement > 127)
        return fail("search-window displacement must be at most 127");
    }
    if (pattern_known && pattern == 1 && known[kSearchWindowSizes][j] &&
        known[kWindowOffsets][j] &&
        values[kSearchWindowSizes][j] != 2 * values[kWindowOffsets][j] + 1)
      return fail("SPIRAL requires SH == SW == 2 * OY + 1 and OY == OX");
  }
  if (pattern_known && pattern == 1 &&
      ((known[kSearchWindowSizes][kY] && known[kSearchWindowSizes][kX] &&
        values[kSearchWindowSizes][kY] != values[kSearchWindowSizes][kX]) ||
       (known[kWindowOffsets][kY] && known[kWindowOffsets][kX] &&
        values[kWindowOffsets][kY] != values[kWindowOffsets][kX])))
    return fail("SPIRAL requires SH == SW == 2 * OY + 1 and OY == OX");
  if (raw && known[kSearchWindowSizes][kY] && known[kSearchWindowSizes][kX] &&
      values[kSearchWindowSizes][kY] * values[kSearchWindowSizes][kX] >= 65536)
    return fail("RAW_SAD requires SH * SW < 65536");

  for (uint32_t dim = 0; dim < 4; ++dim) {
    uint64_t a = 0, b = 0;
    if (cost_result && EvalTensorDimensionUint64(_, result, dim, &a) &&
        EvalTensorDimensionUint64(_, cost_result, dim, &b)) {
      const uint64_t scale = dim == 3 ? 2 : 1;
      if (b > std::numeric_limits<uint64_t>::max() / scale || a != b * scale)
        return fail(
            "cost result shape must match the motion-vector result "
            "shape, with half its width");
    }
    bool has_a = EvalTensorDimensionUint64(_, input0, dim, &a);
    bool has_b = EvalTensorDimensionUint64(_, input1, dim, &b);
    if (has_a && has_b && a != b)
      return fail("input0 and input1 must have the same shape");
    if (!has_a && !has_b) continue;
    uint64_t expected = has_a ? a : b;
    if (dim >= 2) {
      const auto j = dim - 2;
      if (known[kKernelSizes][j] && values[kKernelSizes][j] > expected)
        return fail(
            "kernel_sizes must not exceed the input spatial dimensions");
      if (!known[kInputStrides][j]) continue;
      expected /= values[kInputStrides][j];
    }
    if (cost_result && EvalTensorDimensionUint64(_, cost_result, dim, &b) &&
        expected != b)
      return fail("cost result shape must be [N, C, OH, OW]");
    uint64_t scale = !raw && dim == 3 ? 2 : 1;
    if (raw && dim == 1) {
      if (!known[kSearchWindowSizes][kY] || !known[kSearchWindowSizes][kX])
        continue;
      // The search-window product is bounded above by 65535.
      scale = values[kSearchWindowSizes][kY] * values[kSearchWindowSizes][kX];
    }
    if (EvalTensorDimensionUint64(_, result, dim, &b) &&
        (expected > std::numeric_limits<uint64_t>::max() / scale ||
         expected * scale != b))
      return fail(
          raw ? "RAW_SAD result shape must be [N, C * SH * SW, OH, OW]"
              : "motion-vector result shape must be [N, C, OH, 2 * OW]");
  }
  return SPV_SUCCESS;
}

}  // namespace val
}  // namespace spvtools
