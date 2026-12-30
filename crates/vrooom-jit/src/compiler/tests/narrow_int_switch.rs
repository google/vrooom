// Copyright 2026 Google LLC
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     https://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

//! `OpSwitch` on 8/16-bit selectors. Written as SPIR-V text because `glslangValidator` rejects
//! 8/16-bit `switch` statements.

use super::untyped_pointers::{assemble, bytes, run_compiled, words};
use super::*;

/// Reads `uint in[lane]`, narrows it to unsigned 8 and 16 bits, reinterprets both as signed and
/// writes the case each switch takes to `out[2 * lane]` and `out[2 * lane + 1]`.
const SHADER: &str = r#"
    OpCapability Shader
    OpCapability Int8
    OpCapability Int16
    OpMemoryModel Logical GLSL450
    OpEntryPoint GLCompute %main "main" %lane_var %in %out
    OpExecutionMode %main LocalSize 4 1 1
    OpDecorate %lane_var BuiltIn LocalInvocationIndex
    OpDecorate %array ArrayStride 4
    OpDecorate %block Block
    OpMemberDecorate %block 0 Offset 0
    OpDecorate %in DescriptorSet 0
    OpDecorate %in Binding 0
    OpDecorate %out DescriptorSet 0
    OpDecorate %out Binding 1
    %void = OpTypeVoid
    %main_type = OpTypeFunction %void
    %uint = OpTypeInt 32 0
    %uchar = OpTypeInt 8 0
    %char = OpTypeInt 8 1
    %ushort = OpTypeInt 16 0
    %short = OpTypeInt 16 1
    %array = OpTypeRuntimeArray %uint
    %block = OpTypeStruct %array
    %ptr_block = OpTypePointer StorageBuffer %block
    %ptr_uint = OpTypePointer StorageBuffer %uint
    %ptr_input = OpTypePointer Input %uint
    %lane_var = OpVariable %ptr_input Input
    %in = OpVariable %ptr_block StorageBuffer
    %out = OpVariable %ptr_block StorageBuffer
    %u0 = OpConstant %uint 0
    %u1 = OpConstant %uint 1
    %u2 = OpConstant %uint 2
    %u3 = OpConstant %uint 3
    %main = OpFunction %void None %main_type
    %entry = OpLabel
    %lane = OpLoad %uint %lane_var
    %in_ptr = OpAccessChain %ptr_uint %in %u0 %lane
    %value = OpLoad %uint %in_ptr
    %narrow8 = OpUConvert %uchar %value
    %signed8 = OpBitcast %char %narrow8
    %narrow16 = OpUConvert %ushort %value
    %signed16 = OpBitcast %short %narrow16
    OpSelectionMerge %merge8 None
    OpSwitch %signed8 %default8 -128 %min8 -1 %minus_one8 127 %max8
    %min8 = OpLabel
    OpBranch %merge8
    %minus_one8 = OpLabel
    OpBranch %merge8
    %max8 = OpLabel
    OpBranch %merge8
    %default8 = OpLabel
    OpBranch %merge8
    %merge8 = OpLabel
    %case8 = OpPhi %uint %u1 %min8 %u2 %minus_one8 %u3 %max8 %u0 %default8
    OpSelectionMerge %merge16 None
    OpSwitch %signed16 %default16 -32768 %min16 -1 %minus_one16 32767 %max16
    %min16 = OpLabel
    OpBranch %merge16
    %minus_one16 = OpLabel
    OpBranch %merge16
    %max16 = OpLabel
    OpBranch %merge16
    %default16 = OpLabel
    OpBranch %merge16
    %merge16 = OpLabel
    %case16 = OpPhi %uint %u1 %min16 %u2 %minus_one16 %u3 %max16 %u0 %default16
    %slot8 = OpIMul %uint %lane %u2
    %slot16 = OpIAdd %uint %slot8 %u1
    %out8 = OpAccessChain %ptr_uint %out %u0 %slot8
    OpStore %out8 %case8
    %out16 = OpAccessChain %ptr_uint %out %u0 %slot16
    OpStore %out16 %case16
    OpReturn
    OpFunctionEnd
"#;

#[test]
fn switch_on_8_and_16_bit_selectors_takes_spec_branch() {
    let cs = compile_compute_shader(&assemble(SHADER), "main").unwrap();
    let inputs: [u32; 12] = [
        0,
        0x7f,
        0x80,
        0xff,
        0x180,
        0x7fff,
        0x8000,
        0xffff,
        0x1_8000,
        0xffff_ff80,
        0xffff_8000,
        0x1234_567f,
    ];
    let case = |value: i32, min: i32, max: i32| match value {
        v if v == min => 1,
        -1 => 2,
        v if v == max => 3,
        _ => 0,
    };
    let mut got = Vec::new();
    for lanes in inputs.chunks(4) {
        let mut input = bytes(lanes);
        let mut out = bytes(&[u32::MAX; 8]);
        run_compiled(&cs, &mut [&mut input, &mut out], &[], &mut []);
        got.extend(words(&out));
    }
    let want: Vec<u32> = inputs
        .iter()
        .flat_map(|&v| {
            [
                case((v as i8).into(), i8::MIN.into(), i8::MAX.into()),
                case((v as i16).into(), i16::MIN.into(), i16::MAX.into()),
            ]
        })
        .collect();
    assert_eq!(
        got, want,
        "OpSwitch took the wrong case; [i8, i16] per input {inputs:x?}"
    );
}
