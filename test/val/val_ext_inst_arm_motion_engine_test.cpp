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

#include <map>
#include <sstream>
#include <utility>
#include <vector>

#include "gmock/gmock.h"
#include "test/unit_spirv.h"
#include "test/val/val_fixtures.h"

namespace spvtools {
namespace val {
namespace {
using testing::HasSubstr;
using ValidateArmMotionEngine = spvtest::ValidateBase<std::string>;

// Declaration overrides are complete instruction right-hand sides, keyed by
// result ID. Operand overrides are IDs keyed by the specification's operand
// name.
struct ModuleOptions {
  std::string instruction = "MIN_SAD";
  bool shaped = true;
  bool in_graph = true;
  std::map<std::string, std::string> declarations;
  std::map<std::string, std::string> operands;
  std::string extra_declarations;
  std::string input1_type = "%input";
  std::string input1_variable = "%invar";
};

std::string GenerateModule(const ModuleOptions& options = {}) {
  auto declaration_overrides = options.declarations;
  auto operands = options.operands;
  std::ostringstream text;
  text << R"(
OpCapability Shader
OpCapability VulkanMemoryModel
OpCapability Int8
OpCapability Int16
OpCapability Int64
OpCapability GraphARM
OpCapability TensorsARM
OpCapability ReplicatedCompositesEXT
OpExtension "SPV_ARM_graph"
OpExtension "SPV_ARM_tensors"
OpExtension "SPV_EXT_replicated_composites"
%me = OpExtInstImport "Arm.MotionEngine.100"
OpMemoryModel Logical Vulkan
OpDecorate %invar DescriptorSet 0
OpDecorate %invar Binding 0
OpDecorate %outvar DescriptorSet 0
OpDecorate %outvar Binding 1
)";
  auto operand = [&](const std::string& name, const std::string& default_id) {
    const auto it = operands.find(name);
    if (it == operands.end()) return default_id;
    const auto id = it->second;
    operands.erase(it);
    return id;
  };
  std::vector<std::pair<std::string, std::string>> declarations = {
      {"%u32", "OpTypeInt 32 0"},
      {"%u8", "OpTypeInt 8 0"},
      {"%u16", "OpTypeInt 16 0"},
      {"%u64", "OpTypeInt 64 0"},
      {"%i32", "OpTypeInt 32 1"},
      {"%zero", "OpConstant %u32 0"},
      {"%one", "OpConstant %u32 1"},
      {"%two", "OpConstant %u32 2"},
      {"%three", "OpConstant %u32 3"},
      {"%four", "OpConstant %u32 4"},
      {"%five", "OpConstant %u32 5"},
      {"%six", "OpConstant %u32 6"},
      {"%nine", "OpConstant %u32 9"},
      {"%large", "OpConstant %u32 256"},
      {"%v255", "OpConstant %u32 255"},
      {"%v257", "OpConstant %u32 257"},
      {"%signed", "OpConstant %i32 1"},
      {"%u64_1", "OpConstant %u64 1"},
      {"%u64_2", "OpConstant %u64 2"},
      {"%u64_5", "OpConstant %u64 5"},
      {"%u64_6", "OpConstant %u64 6"},
      {"%huge_width", "OpConstant %u64 9223372036854775809"},
      {"%huge_channels", "OpConstant %u64 2049638230412172402"},
      {"%a1", "OpTypeArray %u32 %one"},
      {"%a4", "OpTypeArray %u32 %four"},
      {"%a4_64", "OpTypeArray %u64 %four"},
      {"%pair_shape", "OpConstantComposite %a1 %two"},
      {"%input_shape", "OpConstantComposite %a4 %one %one %five %six"},
      {"%mv_shape", "OpConstantComposite %a4 %one %one %two %six"},
      {"%cost_shape", "OpConstantComposite %a4 %one %one %two %three"},
      {"%raw_shape", "OpConstantComposite %a4 %one %nine %two %three"},
      {"%pair", "OpTypeTensorARM %u32 %one %pair_shape"},
      {"%kernel", "OpConstantComposite %pair %three %three"},
      {"%window", "OpConstantComposite %pair %three %three"},
      {"%stride", "OpConstantComposite %pair %two %two"},
      {"%wstride", "OpConstantComposite %pair %one %one"},
      {"%offset", "OpConstantComposite %pair %one %one"},
      {"%padding", "OpConstantNull %pair"},
      {"%input", "OpTypeTensorARM %u8 %four" +
                     std::string(options.shaped ? " %input_shape" : "")},
      {"%cost", "OpTypeTensorARM %u16 %four" +
                    std::string(options.shaped ? " %cost_shape" : "")},
  };
  // Reuse identical tensor types when shapes are omitted.
  const std::string mv_type = options.shaped ? "%mv" : "%input";
  const std::string raw_type = options.shaped ? "%raw" : "%cost";
  if (options.shaped) {
    declarations.emplace_back("%mv", "OpTypeTensorARM %u8 %four %mv_shape");
    declarations.emplace_back("%raw", "OpTypeTensorARM %u16 %four %raw_shape");
  }
  declarations.emplace_back("%struct", "OpTypeStruct " + mv_type + " %cost");
  for (const auto& declaration : declarations) {
    const auto it = declaration_overrides.find(declaration.first);
    text << declaration.first << " = "
         << (it == declaration_overrides.end() ? declaration.second
                                               : it->second)
         << '\n';
    if (it != declaration_overrides.end()) declaration_overrides.erase(it);
  }
  text << options.extra_declarations << '\n';

  const bool raw = options.instruction == "RAW_SAD";
  const bool cost = options.instruction == "MIN_SAD_COST";
  const std::string output_type = raw ? raw_type : mv_type;
  const std::string result_type = cost ? "%struct" : output_type;
  text << "%inptr = OpTypePointer UniformConstant %input\n"
       << "%outptr = OpTypePointer UniformConstant " << output_type << '\n'
       << "%invar = OpVariable %inptr UniformConstant\n"
       << "%outvar = OpVariable %outptr UniformConstant\n";
  if (options.in_graph) {
    text << "%gt = OpTypeGraphARM 2 %input " << options.input1_type << ' '
         << output_type << '\n'
         << "OpGraphEntryPointARM %graph \"main\" %invar "
         << options.input1_variable << " %outvar\n"
         << "%graph = OpGraphARM %gt\n"
         << "%in0 = OpGraphInputARM %input %zero\n"
         << "%in1 = OpGraphInputARM " << options.input1_type << " %one\n";
  } else {
    text << "%void = OpTypeVoid\n%fn = OpTypeFunction %void\n"
         << "%in0 = OpUndef %input\n%in1 = OpUndef " << options.input1_type
         << '\n'
         << "%function = OpFunction %void None %fn\n%label = OpLabel\n";
  }
  text << "%result = OpExtInst " << result_type << " %me "
       << options.instruction << ' ' << operand("kernel_sizes", "%kernel")
       << ' ' << operand("search_window_sizes", "%window") << ' '
       << operand("input_strides", "%stride") << ' '
       << operand("window_strides", "%wstride") << ' '
       << operand("window_offsets", "%offset") << ' '
       << operand("padding", "%padding") << ' ';
  if (!raw) text << operand("search_pattern", "%one") << ' ';
  text << operand("input0", "%in0") << ' ' << operand("input1", "%in1");
  if (!raw) text << ' ' << operand("radial_penalty", "");
  text << '\n';
  if (options.in_graph) {
    if (cost) {
      text << "%vectors = OpCompositeExtract " << mv_type << " %result 0\n"
           << "%costs = OpCompositeExtract %cost %result 1\n"
           << "OpGraphSetOutputARM %vectors %zero\n";
    } else {
      text << "OpGraphSetOutputARM %result %zero\n";
    }
    text << "OpGraphEndARM\n";
  } else {
    text << "OpReturn\nOpFunctionEnd\n";
  }
  EXPECT_THAT(declaration_overrides, testing::IsEmpty())
      << "Unused declaration overrides";
  EXPECT_THAT(operands, testing::IsEmpty()) << "Unused operand overrides";
  return text.str();
}

TEST_F(ValidateArmMotionEngine, ValidInstructions) {
  for (const auto* op : {"MIN_SAD", "MIN_SAD_COST", "RAW_SAD"}) {
    for (bool shaped : {false, true}) {
      for (bool penalty : {false, true}) {
        if (penalty && std::string(op) == "RAW_SAD") continue;
        SCOPED_TRACE(std::string(op) + (shaped ? " shaped" : " unshaped"));
        ModuleOptions options;
        options.instruction = op;
        options.shaped = shaped;
        if (penalty) options.operands["radial_penalty"] = "%large";
        CompileSuccessfully(GenerateModule(options), SPV_ENV_UNIVERSAL_1_6);
        EXPECT_EQ(SPV_SUCCESS, ValidateInstructions(SPV_ENV_UNIVERSAL_1_6))
            << getDiagnosticString();
      }
    }
  }
}

struct InvalidCase {
  const char* name;
  const char* value;
  const char* diagnostic;
};

TEST_F(ValidateArmMotionEngine, InvalidOperandTypes) {
  const InvalidCase cases[] = {
      {"kernel_sizes", "%one", "kernel_sizes must be a constant"},
      {"search_window_sizes", "%one", "search_window_sizes must be a constant"},
      {"input_strides", "%one", "input_strides must be a constant"},
      {"window_strides", "%one", "window_strides must be a constant"},
      {"window_offsets", "%one", "window_offsets must be a constant"},
      {"padding", "%one", "padding must be a constant"},
  };
  for (const auto& c : cases) {
    SCOPED_TRACE(c.name);
    ModuleOptions options;
    options.operands[c.name] = c.value;
    CompileSuccessfully(GenerateModule(options), SPV_ENV_UNIVERSAL_1_6);
    EXPECT_EQ(SPV_ERROR_INVALID_DATA,
              ValidateInstructions(SPV_ENV_UNIVERSAL_1_6));
    EXPECT_THAT(getDiagnosticString(), HasSubstr(c.diagnostic));
  }
}

TEST_F(ValidateArmMotionEngine, InvalidOperandsNonConstant) {
  for (const auto* operand :
       {"kernel_sizes", "search_window_sizes", "input_strides",
        "window_strides", "window_offsets", "padding"}) {
    SCOPED_TRACE(operand);
    ModuleOptions options;
    options.extra_declarations = "%nonconstant = OpUndef %pair";
    options.operands[operand] = "%nonconstant";
    CompileSuccessfully(GenerateModule(options), SPV_ENV_UNIVERSAL_1_6);
    EXPECT_EQ(SPV_ERROR_INVALID_DATA,
              ValidateInstructions(SPV_ENV_UNIVERSAL_1_6));
    EXPECT_THAT(
        getDiagnosticString(),
        HasSubstr(std::string(operand) + " must be a constant rank-1 tensor of "
                                         "two unsigned 32-bit integers"));
  }
}

TEST_F(ValidateArmMotionEngine, InvalidSearchPattern) {
  const InvalidCase cases[] = {
      {"search_pattern", "%two",
       "search_pattern must be RASTER (0) or SPIRAL (1)"},
      {"search_pattern", "%signed",
       "search_pattern must be a constant unsigned"},
  };
  for (const auto& c : cases) {
    SCOPED_TRACE(c.name);
    ModuleOptions options;
    options.operands[c.name] = c.value;
    CompileSuccessfully(GenerateModule(options), SPV_ENV_UNIVERSAL_1_6);
    EXPECT_EQ(SPV_ERROR_INVALID_DATA,
              ValidateInstructions(SPV_ENV_UNIVERSAL_1_6));
    EXPECT_THAT(getDiagnosticString(), HasSubstr(c.diagnostic));
  }
}

TEST_F(ValidateArmMotionEngine, InvalidOperandsAndShapes) {
  const InvalidCase cases[] = {
      {"%kernel", "OpUndef %pair", "kernel_sizes must be a constant"},
      {"%window", "OpConstantNull %pair",
       "search_window_sizes must be greater than zero"},
      {"%stride", "OpConstantNull %pair",
       "input_strides must be greater than zero"},
      {"%window", "OpConstantComposite %pair %large %three",
       "displacement must be at most 127"},
      {"%offset", "OpConstantNull %pair", "SPIRAL requires"},
      {"%window", "OpConstantComposite %pair %three %five", "SPIRAL requires"},
      {"%kernel", "OpConstantComposite %pair %large %three",
       "kernel_sizes must not exceed"},
      {"%mv_shape", "OpConstantComposite %a4 %one %one %two %five",
       "motion-vector result shape"},
      {"%input", "OpTypeTensorARM %u16 %four %input_shape",
       "input0 and input1 must be rank-4"},
      {"%mv", "OpTypeTensorARM %u16 %four %mv_shape",
       "motion-vector result must be"},
  };
  for (const auto& c : cases) {
    SCOPED_TRACE(c.name);
    ModuleOptions options;
    options.declarations[c.name] = c.value;
    CompileSuccessfully(GenerateModule(options), SPV_ENV_UNIVERSAL_1_6);
    EXPECT_EQ(SPV_ERROR_INVALID_DATA,
              ValidateInstructions(SPV_ENV_UNIVERSAL_1_6));
    EXPECT_THAT(getDiagnosticString(), HasSubstr(c.diagnostic));
  }
}

TEST_F(ValidateArmMotionEngine, InvalidCostResult) {
  const InvalidCase cases[] = {
      {"%struct", "OpTypeStruct %mv", "structure of two tensor members"},
      {"%struct", "OpTypeStruct %cost %mv", "cost result must be"},
      {"%cost_shape", "OpConstantComposite %a4 %one %one %two %six",
       "cost result shape must match the motion-vector result shape"},
  };
  for (const auto& c : cases) {
    SCOPED_TRACE(c.name);
    ModuleOptions options;
    options.instruction = "MIN_SAD_COST";
    options.operands["radial_penalty"] = "%large";
    options.declarations[c.name] = c.value;
    CompileSuccessfully(GenerateModule(options), SPV_ENV_UNIVERSAL_1_6);
    EXPECT_EQ(SPV_ERROR_INVALID_DATA,
              ValidateInstructions(SPV_ENV_UNIVERSAL_1_6));
    EXPECT_THAT(getDiagnosticString(), HasSubstr(c.diagnostic));
  }
}

TEST_F(ValidateArmMotionEngine, InvalidRawResultAndSearchArea) {
  for (const auto& c :
       {InvalidCase{"%raw", "OpTypeTensorARM %u8 %four %raw_shape",
                    "RAW_SAD result must be"},
        InvalidCase{"%raw_shape",
                    "OpConstantComposite %a4 %one %one %two %three",
                    "RAW_SAD result shape"},
        InvalidCase{"%window", "OpConstantComposite %pair %large %large",
                    "SH * SW < 65536"}}) {
    ModuleOptions options;
    options.instruction = "RAW_SAD";
    options.declarations["%offset"] = "OpConstantComposite %pair %large %large";
    options.declarations[c.name] = c.value;
    CompileSuccessfully(GenerateModule(options), SPV_ENV_UNIVERSAL_1_6);
    EXPECT_EQ(SPV_ERROR_INVALID_DATA,
              ValidateInstructions(SPV_ENV_UNIVERSAL_1_6));
    EXPECT_THAT(getDiagnosticString(), HasSubstr(c.diagnostic));
  }
}

TEST_F(ValidateArmMotionEngine, ValidRasterAllowsNegativeDisplacementBounds) {
  ModuleOptions options;
  options.operands["search_pattern"] = "%zero";
  options.declarations["%offset"] = "OpConstantComposite %pair %large %large";
  CompileSuccessfully(GenerateModule(options), SPV_ENV_UNIVERSAL_1_6);
  EXPECT_EQ(SPV_SUCCESS, ValidateInstructions(SPV_ENV_UNIVERSAL_1_6))
      << getDiagnosticString();
}

TEST_F(ValidateArmMotionEngine, ValidSpecializationValuesAreNotFixed) {
  ModuleOptions options;
  options.declarations["%three"] = "OpSpecConstant %u32 0";
  options.declarations["%kernel"] =
      "OpSpecConstantComposite %pair %three %three";
  options.declarations["%window"] =
      "OpSpecConstantComposite %pair %three %three";
  options.declarations["%cost_shape"] =
      "OpSpecConstantComposite %a4 %one %one %two %three";
  options.declarations["%raw_shape"] =
      "OpSpecConstantComposite %a4 %one %nine %two %three";
  CompileSuccessfully(GenerateModule(options), SPV_ENV_UNIVERSAL_1_6);
  EXPECT_EQ(SPV_SUCCESS, ValidateInstructions(SPV_ENV_UNIVERSAL_1_6))
      << getDiagnosticString();
}

TEST_F(ValidateArmMotionEngine, ValidSpecializationCompositeConstantShape) {
  for (const auto* op : {"MIN_SAD", "MIN_SAD_COST", "RAW_SAD"}) {
    SCOPED_TRACE(op);
    ModuleOptions options;
    options.instruction = op;
    options.declarations["%pair_shape"] = "OpSpecConstantComposite %a1 %two";
    CompileSuccessfully(GenerateModule(options), SPV_ENV_UNIVERSAL_1_6);
    EXPECT_EQ(SPV_SUCCESS, ValidateInstructions(SPV_ENV_UNIVERSAL_1_6))
        << getDiagnosticString();
  }
}

TEST_F(ValidateArmMotionEngine, ValidReplicatedConstants) {
  for (const auto* opcode : {"OpConstantCompositeReplicateEXT",
                             "OpSpecConstantCompositeReplicateEXT"}) {
    for (const auto* op : {"MIN_SAD", "MIN_SAD_COST", "RAW_SAD"}) {
      SCOPED_TRACE(std::string(opcode) + " " + op);
      ModuleOptions options;
      options.instruction = op;
      options.declarations["%pair_shape"] = std::string(opcode) + " %a1 %two";
      options.declarations["%kernel"] = std::string(opcode) + " %pair %three";
      options.declarations["%window"] = std::string(opcode) + " %pair %three";
      CompileSuccessfully(GenerateModule(options), SPV_ENV_UNIVERSAL_1_6);
      EXPECT_EQ(SPV_SUCCESS, ValidateInstructions(SPV_ENV_UNIVERSAL_1_6))
          << getDiagnosticString();
    }
  }
}

TEST_F(ValidateArmMotionEngine, InvalidCompositeConstantZeroParameters) {
  for (const auto* opcode :
       {"OpSpecConstantComposite", "OpConstantCompositeReplicateEXT",
        "OpSpecConstantCompositeReplicateEXT"}) {
    for (const auto* op : {"MIN_SAD", "MIN_SAD_COST", "RAW_SAD"}) {
      for (const auto* id : {"%window", "%stride"}) {
        SCOPED_TRACE(std::string(opcode) + " " + op + " " + id);
        ModuleOptions options;
        options.instruction = op;
        const bool composite = std::string(opcode) == "OpSpecConstantComposite";
        options.declarations[id] =
            std::string(opcode) + " %pair %zero" + (composite ? " %zero" : "");
        CompileSuccessfully(GenerateModule(options), SPV_ENV_UNIVERSAL_1_6);
        EXPECT_EQ(SPV_ERROR_INVALID_DATA,
                  ValidateInstructions(SPV_ENV_UNIVERSAL_1_6));
        EXPECT_THAT(getDiagnosticString(),
                    HasSubstr(std::string(std::string(id) == "%window"
                                              ? "search_window_sizes"
                                              : "input_strides") +
                              " must be greater than zero"));
      }
    }
  }
}

TEST_F(ValidateArmMotionEngine, InvalidKnownElementOfSpecializationComposite) {
  for (const auto* id : {"%window", "%stride"}) {
    for (const auto* elements : {"%zero %large", "%large %zero"}) {
      SCOPED_TRACE(std::string(id) + " " + elements);
      ModuleOptions options;
      options.declarations["%large"] = "OpSpecConstant %u32 3";
      options.declarations[id] =
          std::string("OpSpecConstantComposite %pair ") + elements;
      CompileSuccessfully(GenerateModule(options), SPV_ENV_UNIVERSAL_1_6);
      EXPECT_EQ(SPV_ERROR_INVALID_DATA,
                ValidateInstructions(SPV_ENV_UNIVERSAL_1_6));
      EXPECT_THAT(getDiagnosticString(),
                  HasSubstr(std::string(std::string(id) == "%window"
                                            ? "search_window_sizes"
                                            : "input_strides") +
                            " must be greater than zero"));
    }
  }
}

TEST_F(ValidateArmMotionEngine, ValidUnknownElementOfSpecializationComposite) {
  for (const auto* opcode :
       {"OpSpecConstantComposite", "OpSpecConstantCompositeReplicateEXT"}) {
    for (const auto* id : {"%window", "%stride"}) {
      SCOPED_TRACE(std::string(opcode) + " " + id);
      ModuleOptions options;
      options.declarations["%large"] = "OpSpecConstant %u32 0";
      options.declarations[id] =
          std::string(opcode) + " %pair %large" +
          (std::string(opcode) == "OpSpecConstantComposite" ? " %large" : "");
      CompileSuccessfully(GenerateModule(options), SPV_ENV_UNIVERSAL_1_6);
      EXPECT_EQ(SPV_SUCCESS, ValidateInstructions(SPV_ENV_UNIVERSAL_1_6))
          << getDiagnosticString();
    }
  }
}

TEST_F(ValidateArmMotionEngine, InvalidSpecializationCompositeOutputShape) {
  ModuleOptions options;
  // The known width is wrong even though the composite uses a specialization
  // opcode.
  options.declarations["%mv_shape"] =
      "OpSpecConstantComposite %a4 %one %one %two %five";
  CompileSuccessfully(GenerateModule(options), SPV_ENV_UNIVERSAL_1_6);
  EXPECT_EQ(SPV_ERROR_INVALID_DATA,
            ValidateInstructions(SPV_ENV_UNIVERSAL_1_6));
  EXPECT_THAT(
      getDiagnosticString(),
      HasSubstr("motion-vector result shape must be [N, C, OH, 2 * OW]"));
}

TEST_F(ValidateArmMotionEngine, InvalidOutsideGraph) {
  ModuleOptions options;
  options.in_graph = false;
  CompileSuccessfully(GenerateModule(options), SPV_ENV_UNIVERSAL_1_6);
  EXPECT_EQ(SPV_ERROR_INVALID_DATA,
            ValidateInstructions(SPV_ENV_UNIVERSAL_1_6));
  EXPECT_THAT(getDiagnosticString(), HasSubstr("must appear in a graph body"));
}

TEST_F(ValidateArmMotionEngine, InvalidMismatchedInputShapes) {
  ModuleOptions options;
  options.input1_type = "%mv";
  options.input1_variable = "%outvar";
  CompileSuccessfully(GenerateModule(options), SPV_ENV_UNIVERSAL_1_6);
  EXPECT_EQ(SPV_ERROR_INVALID_DATA,
            ValidateInstructions(SPV_ENV_UNIVERSAL_1_6));
  EXPECT_THAT(getDiagnosticString(), HasSubstr("must have the same shape"));
}

TEST_F(ValidateArmMotionEngine, InvalidInputRank) {
  ModuleOptions options;
  options.shaped = false;
  options.declarations["%input"] = "OpTypeTensorARM %u8 %three";
  CompileSuccessfully(GenerateModule(options), SPV_ENV_UNIVERSAL_1_6);
  EXPECT_EQ(SPV_ERROR_INVALID_DATA,
            ValidateInstructions(SPV_ENV_UNIVERSAL_1_6));
  EXPECT_THAT(getDiagnosticString(),
              HasSubstr("input0 and input1 must be rank-4"));
}

TEST_F(ValidateArmMotionEngine, InvalidParameterShape) {
  ModuleOptions options;
  options.declarations["%pair_shape"] = "OpConstantComposite %a1 %one";
  for (const auto* id :
       {"%kernel", "%window", "%stride", "%wstride", "%offset"}) {
    options.declarations[id] = "OpConstantNull %pair";
  }
  CompileSuccessfully(GenerateModule(options), SPV_ENV_UNIVERSAL_1_6);
  EXPECT_EQ(SPV_ERROR_INVALID_DATA,
            ValidateInstructions(SPV_ENV_UNIVERSAL_1_6));
  EXPECT_THAT(
      getDiagnosticString(),
      HasSubstr("kernel_sizes must be a constant rank-1 tensor of two"));
}

TEST_F(ValidateArmMotionEngine, ValidDisplacementBoundary) {
  for (const auto* op : {"MIN_SAD", "MIN_SAD_COST", "RAW_SAD"}) {
    for (unsigned axis : {0u, 1u}) {
      SCOPED_TRACE(std::string(op) + " axis " + std::to_string(axis));
      ModuleOptions options;
      options.instruction = op;
      options.shaped = false;
      options.declarations["%large"] = "OpConstant %u32 129";
      options.declarations["%window"] =
          std::string("OpConstantComposite %pair ") +
          (axis == 0 ? "%large %three" : "%three %large");
      if (std::string(op) != "RAW_SAD")
        options.operands["search_pattern"] = "%zero";
      CompileSuccessfully(GenerateModule(options), SPV_ENV_UNIVERSAL_1_6);
      EXPECT_EQ(SPV_SUCCESS, ValidateInstructions(SPV_ENV_UNIVERSAL_1_6))
          << getDiagnosticString();
    }
  }
}

TEST_F(ValidateArmMotionEngine, InvalidDisplacementBoundary) {
  for (const auto* op : {"MIN_SAD", "MIN_SAD_COST", "RAW_SAD"}) {
    for (unsigned axis : {0u, 1u}) {
      SCOPED_TRACE(std::string(op) + " axis " + std::to_string(axis));
      ModuleOptions options;
      options.instruction = op;
      options.shaped = false;
      options.declarations["%large"] = "OpConstant %u32 130";
      options.declarations["%window"] =
          std::string("OpConstantComposite %pair ") +
          (axis == 0 ? "%large %three" : "%three %large");
      if (std::string(op) != "RAW_SAD")
        options.operands["search_pattern"] = "%zero";
      CompileSuccessfully(GenerateModule(options), SPV_ENV_UNIVERSAL_1_6);
      EXPECT_EQ(SPV_ERROR_INVALID_DATA,
                ValidateInstructions(SPV_ENV_UNIVERSAL_1_6))
          << getDiagnosticString();
      EXPECT_THAT(getDiagnosticString(),
                  HasSubstr("displacement must be at most 127"));
    }
  }
}

TEST_F(ValidateArmMotionEngine, ValidRawSearchAreaBoundary) {
  ModuleOptions options;
  options.instruction = "RAW_SAD";
  options.shaped = false;
  options.declarations["%window"] = "OpConstantComposite %pair %v255 %v257";
  options.declarations["%offset"] = "OpConstantComposite %pair %large %large";
  CompileSuccessfully(GenerateModule(options), SPV_ENV_UNIVERSAL_1_6);
  EXPECT_EQ(SPV_SUCCESS, ValidateInstructions(SPV_ENV_UNIVERSAL_1_6))
      << getDiagnosticString();
}

TEST_F(ValidateArmMotionEngine, InvalidOutsideGraphWithoutGraphCapabilities) {
  const std::string text = R"(
OpCapability Shader
%me = OpExtInstImport "Arm.MotionEngine.100"
OpMemoryModel Logical GLSL450
OpEntryPoint GLCompute %main "main"
OpExecutionMode %main LocalSize 1 1 1
%void = OpTypeVoid
%u32 = OpTypeInt 32 0
%zero = OpConstant %u32 0
%ft = OpTypeFunction %void
%main = OpFunction %void None %ft
%label = OpLabel
%result = OpExtInst %u32 %me MIN_SAD %zero %zero %zero %zero %zero %zero %zero %zero %zero
OpReturn
OpFunctionEnd
)";
  CompileSuccessfully(text, SPV_ENV_UNIVERSAL_1_6);
  EXPECT_EQ(SPV_ERROR_INVALID_DATA,
            ValidateInstructions(SPV_ENV_UNIVERSAL_1_6));
  EXPECT_THAT(getDiagnosticString(),
              HasSubstr("instructions must appear in a graph body"));
}

TEST_F(ValidateArmMotionEngine, InvalidCostShapesWithUnshapedInputs) {
  ModuleOptions options;
  options.instruction = "MIN_SAD_COST";
  options.declarations["%input"] = "OpTypeTensorARM %u8 %four";
  options.declarations["%cost_shape"] =
      "OpConstantComposite %a4 %one %one %two %five";
  CompileSuccessfully(GenerateModule(options), SPV_ENV_UNIVERSAL_1_6);
  EXPECT_EQ(SPV_ERROR_INVALID_DATA,
            ValidateInstructions(SPV_ENV_UNIVERSAL_1_6));
  EXPECT_THAT(getDiagnosticString(), HasSubstr("cost result shape must match"));
}

// These two cases pass the per-axis SH/SW == 2 * OY/OX + 1 checks (or
// defer them for specialization), isolating the cross-axis SPIRAL checks.
TEST_F(ValidateArmMotionEngine, InvalidSpiralUnequalWindowDimensions) {
  for (const auto* op : {"MIN_SAD", "MIN_SAD_COST"}) {
    SCOPED_TRACE(op);
    ModuleOptions options;
    options.instruction = op;
    options.declarations["%window"] = "OpConstantComposite %pair %three %five";
    options.declarations["%offset"] = "OpConstantComposite %pair %one %two";
    CompileSuccessfully(GenerateModule(options), SPV_ENV_UNIVERSAL_1_6);
    EXPECT_EQ(SPV_ERROR_INVALID_DATA,
              ValidateInstructions(SPV_ENV_UNIVERSAL_1_6));
    EXPECT_THAT(
        getDiagnosticString(),
        HasSubstr("SPIRAL requires SH == SW == 2 * OY + 1 and OY == OX"));
  }
}

TEST_F(ValidateArmMotionEngine, InvalidSpiralUnequalOffsets) {
  for (const auto* op : {"MIN_SAD", "MIN_SAD_COST"}) {
    SCOPED_TRACE(op);
    ModuleOptions options;
    options.instruction = op;
    options.declarations["%large"] = "OpSpecConstant %u32 3";
    options.declarations["%window"] =
        "OpSpecConstantComposite %pair %large %large";
    options.declarations["%offset"] = "OpConstantComposite %pair %one %two";
    CompileSuccessfully(GenerateModule(options), SPV_ENV_UNIVERSAL_1_6);
    EXPECT_EQ(SPV_ERROR_INVALID_DATA,
              ValidateInstructions(SPV_ENV_UNIVERSAL_1_6));
    EXPECT_THAT(
        getDiagnosticString(),
        HasSubstr("SPIRAL requires SH == SW == 2 * OY + 1 and OY == OX"));
  }
}

TEST_F(ValidateArmMotionEngine, InvalidCostShapeComparedWithInput) {
  ModuleOptions options;
  options.instruction = "MIN_SAD_COST";
  // Both outputs agree with each other, but their heights disagree with OH.
  options.declarations["%mv_shape"] =
      "OpConstantComposite %a4 %one %one %three %six";
  options.declarations["%cost_shape"] =
      "OpConstantComposite %a4 %one %one %three %three";
  CompileSuccessfully(GenerateModule(options), SPV_ENV_UNIVERSAL_1_6);
  EXPECT_EQ(SPV_ERROR_INVALID_DATA,
            ValidateInstructions(SPV_ENV_UNIVERSAL_1_6));
  EXPECT_THAT(getDiagnosticString(),
              HasSubstr("cost result shape must be [N, C, OH, OW]"));
}

TEST_F(ValidateArmMotionEngine, InvalidCostShapeWidthOverflow) {
  ModuleOptions options;
  options.instruction = "MIN_SAD_COST";
  options.declarations["%input"] = "OpTypeTensorARM %u8 %four";
  // Twice the cost width would wrap to the declared motion-vector width, 2.
  options.declarations["%cost_shape"] =
      "OpConstantComposite %a4_64 %u64_1 %u64_1 %u64_2 %huge_width";
  options.declarations["%mv_shape"] =
      "OpConstantComposite %a4 %one %one %two %two";
  CompileSuccessfully(GenerateModule(options), SPV_ENV_UNIVERSAL_1_6);
  EXPECT_EQ(SPV_ERROR_INVALID_DATA,
            ValidateInstructions(SPV_ENV_UNIVERSAL_1_6));
  EXPECT_THAT(
      getDiagnosticString(),
      HasSubstr("cost result shape must match the motion-vector result shape"));
}

TEST_F(ValidateArmMotionEngine, InvalidMotionVectorShapeWidthOverflow) {
  ModuleOptions options;
  options.declarations["%stride"] = "OpConstantComposite %pair %one %one";
  options.declarations["%input_shape"] =
      "OpConstantComposite %a4_64 %u64_1 %u64_1 %u64_5 %huge_width";
  // 2 * OW wraps to 2 without the overflow check.
  options.declarations["%mv_shape"] =
      "OpConstantComposite %a4 %one %one %five %two";
  CompileSuccessfully(GenerateModule(options), SPV_ENV_UNIVERSAL_1_6);
  EXPECT_EQ(SPV_ERROR_INVALID_DATA,
            ValidateInstructions(SPV_ENV_UNIVERSAL_1_6));
  EXPECT_THAT(
      getDiagnosticString(),
      HasSubstr("motion-vector result shape must be [N, C, OH, 2 * OW]"));
}

TEST_F(ValidateArmMotionEngine, InvalidRawShapeChannelOverflow) {
  ModuleOptions options;
  options.instruction = "RAW_SAD";
  options.declarations["%input_shape"] =
      "OpConstantComposite %a4_64 %u64_1 %huge_channels %u64_5 %u64_6";
  // C * 3 * 3 wraps to 2 without the overflow check.
  options.declarations["%raw_shape"] =
      "OpConstantComposite %a4 %one %two %two %three";
  CompileSuccessfully(GenerateModule(options), SPV_ENV_UNIVERSAL_1_6);
  EXPECT_EQ(SPV_ERROR_INVALID_DATA,
            ValidateInstructions(SPV_ENV_UNIVERSAL_1_6));
  EXPECT_THAT(
      getDiagnosticString(),
      HasSubstr("RAW_SAD result shape must be [N, C * SH * SW, OH, OW]"));
}

TEST_F(ValidateArmMotionEngine, InvalidScalarConstantOperands) {
  for (const auto* op : {"MIN_SAD", "MIN_SAD_COST"}) {
    for (const auto* operand : {"search_pattern", "radial_penalty"}) {
      for (const auto* definition :
           {"%bad = OpUndef %u32", "%bad = OpConstant %u8 1",
            "%bad = OpConstant %u16 1", "%bad = OpConstant %i32 1"}) {
        SCOPED_TRACE(std::string(op) + " " + operand + " " + definition);
        ModuleOptions options;
        options.instruction = op;
        options.operands["radial_penalty"] = "%large";
        options.extra_declarations = definition;
        options.operands[operand] = "%bad";
        CompileSuccessfully(GenerateModule(options), SPV_ENV_UNIVERSAL_1_6);
        EXPECT_EQ(SPV_ERROR_INVALID_DATA,
                  ValidateInstructions(SPV_ENV_UNIVERSAL_1_6));
        EXPECT_THAT(getDiagnosticString(),
                    HasSubstr(std::string(operand) +
                              " must be a constant unsigned 32-bit integer"));
      }
    }
  }
}

TEST_F(ValidateArmMotionEngine, InvalidSecondInputType) {
  for (const auto* op : {"MIN_SAD", "MIN_SAD_COST", "RAW_SAD"}) {
    for (const auto* type :
         {"%u32", "%cost", "%signed_tensor", "%rank3", "%unranked"}) {
      SCOPED_TRACE(std::string(op) + " " + type);
      ModuleOptions options;
      options.instruction = op;
      options.extra_declarations = R"(
%i8 = OpTypeInt 8 1
%signed_tensor = OpTypeTensorARM %i8 %four
%rank3 = OpTypeTensorARM %u8 %three
%unranked = OpTypeTensorARM %u8
)" + std::string("%bad = OpUndef ") +
                                   type;
      options.operands["input1"] = "%bad";
      CompileSuccessfully(GenerateModule(options), SPV_ENV_UNIVERSAL_1_6);
      EXPECT_EQ(SPV_ERROR_INVALID_DATA,
                ValidateInstructions(SPV_ENV_UNIVERSAL_1_6));
      EXPECT_THAT(getDiagnosticString(),
                  HasSubstr("input0 and input1 must be rank-4 tensors of "
                            "unsigned 8-bit integers"));
    }
  }
}

TEST_F(ValidateArmMotionEngine, InvalidHorizontalParameters) {
  const InvalidCase cases[] = {
      {"%window", "OpConstantComposite %pair %three %zero",
       "search_window_sizes must be greater than zero"},
      {"%stride", "OpConstantComposite %pair %two %zero",
       "input_strides must be greater than zero"},
      {"%kernel", "OpConstantComposite %pair %three %large",
       "kernel_sizes must not exceed the input spatial dimensions"},
  };
  for (const auto* op : {"MIN_SAD", "MIN_SAD_COST", "RAW_SAD"}) {
    for (const auto& c : cases) {
      SCOPED_TRACE(std::string(op) + " " + c.name);
      ModuleOptions options;
      options.instruction = op;
      options.declarations[c.name] = c.value;
      CompileSuccessfully(GenerateModule(options), SPV_ENV_UNIVERSAL_1_6);
      EXPECT_EQ(SPV_ERROR_INVALID_DATA,
                ValidateInstructions(SPV_ENV_UNIVERSAL_1_6));
      EXPECT_THAT(getDiagnosticString(), HasSubstr(c.diagnostic));
    }
  }
}

}  // namespace
}  // namespace val
}  // namespace spvtools
