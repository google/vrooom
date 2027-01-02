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

//! Persistent compiled-shader machine-code serialization and zero-panic relinker for
//! `VkPipelineCache` (`VRMCAC02`).
//!
//! Captures the machine code, anonymous read-only constant pools (`demote_loop_hoisted_vconsts`),
//! closed-set relocations, and stage metadata produced by Cranelift during a cold shader compile,
//! and relinks them directly into a fresh [`JitArenaPool`] slab on cache hit — bypassing SPIR-V
//! parsing, IR prepasses, Cranelift lowering, e-graph optimization, and regalloc completely.
//!
//! ## Security Posture
//! - Under `#[cfg(feature = "hardened")]`, `VkPipelineCache` NEVER serializes or executes
//!   caller-supplied machine code (keys-only mode) because untrusted `pInitialData` machine code
//!   would constitute arbitrary code execution.
//! - On non-hardened builds, cache blobs are bound to a 256-bit [`code_cache_fingerprint`]
//!   covering ABI struct sizes/offsets, ordered `RUNTIME_SYMBOLS`, CPU ISA feature flags, target
//!   arch/OS, driver version, and feature flags, verified by SHA-256 before parsing, and every
//!   relocation offset/kind/target is bounds-checked before a single byte is written. External
//!   symbol resolution is strictly restricted to indexed entries of `RUNTIME_SYMBOLS` and a closed
//!   allowlist of Cranelift math/memory `LibCall`s (zero `dlsym`).

use core::mem::{offset_of, size_of};
use std::collections::HashMap;
use std::sync::{Arc, OnceLock};

use cranelift_codegen::binemit::Reloc;
use cranelift_codegen::ir::LibCall;
#[cfg(not(feature = "hardened"))]
use cranelift_jit::{BranchProtection, JITMemoryKind};
use cranelift_module::{DataId, FuncId, ModuleDeclarations, ModuleReloc, ModuleRelocTarget};
use vrooom_rast::TriangleSetup;
use vrooom_spirv::{GeomInputTopology, GeomOutputTopology};
use vrooom_tex::abi::ResolvedQuadSampler;

use crate::compiler::{
    CompiledComputeShader, CompiledFragmentShader, CompiledGeometryShader, CompiledVertexShader,
    FastColorSource, XfbLayout, XfbOutputEntry, XfbSource,
};
use crate::jit_arena::{
    cached_native_isa, fast_f16_enabled, host_page_size, verify_ir_enabled, JitArenaPool,
    JitCodeLease, Sha256,
};
#[cfg(not(feature = "hardened"))]
use crate::jit_arena::{perf_map_enabled, record_perf_map_symbol};
use crate::runtime::{
    ComputeWaveContext, ComputeWaveFn, DescriptorBufferBinding, DescriptorImageBinding,
    DescriptorSamplerBinding, DescriptorTable, FragmentWaveContext, FragmentWaveFn,
    GeometryWaveContext, GeometryWaveFn, SubgroupScratch, VertexWaveContext, VertexWaveFn,
    MAX_SAMPLE_SITES, RUNTIME_SYMBOLS,
};
use crate::sampler_jit::SampleSiteDesc;

/// Binary format version for [`SerializedCompiledStage`].
pub const CODE_CACHE_FORMAT_VERSION: u32 = 1;
/// ABI version bumped whenever JIT calling convention or runtime ABI changes incompatibly.
pub const CODE_CACHE_ABI_VERSION: u32 = 2;

/// Hard bounds enforced while decoding untrusted or corrupted stage blobs.
pub const MAX_STAGE_RO_DATA: usize = 64;
pub const MAX_STAGE_FUNCS: usize = 1024;
pub const MAX_STAGE_CODE_BYTES: usize = 16 * 1024 * 1024;
pub const MAX_STAGE_RELOCS: usize = 65_536;
pub const MAX_STAGE_XFB_ENTRIES: usize = 1024;
pub const MAX_ENTRY_NAME_BYTES: usize = 512;

/// Veneer reservation matching `cranelift-jit`'s `CompiledBlob` layout (`[code][veneers][GOT]`).
#[cfg(not(feature = "hardened"))]
const VENEER_SIZE: usize = 16;
#[cfg(not(feature = "hardened"))]
const GOT_ENTRY_SIZE: usize = 8;

/// Error returned when decoding or relinking a [`SerializedCompiledStage`] fails.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CodeCacheError {
    Truncated,
    InvalidFormat(&'static str),
    LimitExceeded(&'static str),
    UnsupportedReloc,
    InvalidReloc(&'static str),
    AllocationFailed(String),
    FinalizeFailed(String),
    StageMismatch,
}

/// Ordered list of every runtime helper symbol linkable from cached JIT code.
fn all_runtime_symbols() -> &'static [(&'static str, usize)] {
    static SYMS: OnceLock<Vec<(&'static str, usize)>> = OnceLock::new();
    SYMS.get_or_init(|| {
        #[allow(unused_mut)]
        let mut v: Vec<(&'static str, usize)> = RUNTIME_SYMBOLS
            .iter()
            .map(|&(name, ptr)| (name, ptr as usize))
            .collect();
        #[cfg(feature = "workload-hist")]
        {
            v.push((
                "vrooom_hist_inline_sample",
                crate::hist::vrooom_hist_inline_sample as *const u8 as usize,
            ));
            v.push((
                "vrooom_hist_inline_img_op",
                crate::hist::vrooom_hist_inline_img_op as *const u8 as usize,
            ));
        }
        v
    })
    .as_slice()
}

fn runtime_sym_index_by_name(name: &str) -> Option<u16> {
    static INDEX: OnceLock<HashMap<&'static str, u16>> = OnceLock::new();
    let map = INDEX.get_or_init(|| {
        all_runtime_symbols()
            .iter()
            .enumerate()
            .filter_map(|(i, &(sym, _))| u16::try_from(i).ok().map(|idx| (sym, idx)))
            .collect()
    });
    map.get(name).copied()
}

/// Compute a 256-bit environment fingerprint binding cached machine code to this exact build,
/// ABI layout, runtime symbol table, CPU ISA flags, and compilation toggles.
pub fn code_cache_fingerprint() -> [u8; 32] {
    static FP: OnceLock<[u8; 32]> = OnceLock::new();
    *FP.get_or_init(|| {
        compute_fingerprint_inner(
            CODE_CACHE_FORMAT_VERSION,
            CODE_CACHE_ABI_VERSION,
            cfg!(feature = "hardened"),
            cfg!(feature = "workload-hist"),
            verify_ir_enabled(),
            fast_f16_enabled(),
            "",
        )
    })
}

/// 16-byte `VkPhysicalDeviceProperties::pipelineCacheUUID` derived from [`code_cache_fingerprint`].
pub fn pipeline_cache_uuid() -> [u8; 16] {
    let fp = code_cache_fingerprint();
    let mut uuid = [0u8; 16];
    uuid.copy_from_slice(&fp[..16]);
    uuid
}

fn compute_fingerprint_inner(
    format_ver: u32,
    abi_ver: u32,
    hardened: bool,
    workload_hist: bool,
    verify_ir: bool,
    fast_f16: bool,
    extra_salt: &str,
) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(b"VROOOM-CODE-CACHE-FP-V1");
    h.update_u32(format_ver);
    h.update_u32(abi_ver);
    h.update(env!("CARGO_PKG_VERSION").as_bytes());
    h.update_u8(0);
    h.update(
        option_env!("VROOOM_CRANELIFT_VERSION")
            .unwrap_or("unknown")
            .as_bytes(),
    );
    h.update_u8(0);
    h.update(std::env::consts::ARCH.as_bytes());
    h.update_u8(0);
    h.update(std::env::consts::OS.as_bytes());
    h.update_u8(0);
    h.update_u32(size_of::<usize>() as u32);
    h.update_u8(u8::from(hardened));
    h.update_u8(u8::from(workload_hist));
    h.update_u8(u8::from(verify_ir));
    h.update_u8(u8::from(fast_f16));
    h.update_u8(u8::from(cfg!(debug_assertions)));

    // ABI layout guards for every host struct & field offset accessed directly by JIT machine code.
    let layout_nums: &[usize] = &[
        size_of::<ComputeWaveContext>(),
        offset_of!(ComputeWaveContext, wave_width),
        offset_of!(ComputeWaveContext, local_linear_base),
        offset_of!(ComputeWaveContext, exec_mask),
        offset_of!(ComputeWaveContext, workgroup_id),
        offset_of!(ComputeWaveContext, num_workgroups),
        offset_of!(ComputeWaveContext, local_size),
        offset_of!(ComputeWaveContext, descriptors),
        offset_of!(ComputeWaveContext, push_constants),
        offset_of!(ComputeWaveContext, push_constants_size),
        offset_of!(ComputeWaveContext, resume_phase),
        offset_of!(ComputeWaveContext, workgroup_mem),
        offset_of!(ComputeWaveContext, workgroup_mem_size),
        offset_of!(ComputeWaveContext, spill_stride),
        offset_of!(ComputeWaveContext, spill_ptr),
        offset_of!(ComputeWaveContext, sg_scratch_write),
        offset_of!(ComputeWaveContext, sg_scratch_read),
        size_of::<VertexWaveContext>(),
        offset_of!(VertexWaveContext, wave_width),
        offset_of!(VertexWaveContext, instance_index),
        offset_of!(VertexWaveContext, exec_mask),
        offset_of!(VertexWaveContext, vertex_indices),
        offset_of!(VertexWaveContext, in_attrs),
        offset_of!(VertexWaveContext, out_pos),
        offset_of!(VertexWaveContext, out_attrs),
        offset_of!(VertexWaveContext, descriptors),
        offset_of!(VertexWaveContext, push_constants),
        offset_of!(VertexWaveContext, push_constants_size),
        offset_of!(VertexWaveContext, base_vertex),
        offset_of!(VertexWaveContext, base_instance),
        offset_of!(VertexWaveContext, draw_index),
        offset_of!(VertexWaveContext, out_point_size),
        offset_of!(VertexWaveContext, out_clip_dist),
        offset_of!(VertexWaveContext, out_cull_dist),
        offset_of!(VertexWaveContext, out_viewport_index),
        offset_of!(VertexWaveContext, out_layer),
        offset_of!(VertexWaveContext, view_index),
        size_of::<GeometryWaveContext>(),
        offset_of!(GeometryWaveContext, in_verts),
        offset_of!(GeometryWaveContext, in_vert_count),
        offset_of!(GeometryWaveContext, in_prim_id),
        offset_of!(GeometryWaveContext, invocation_id),
        offset_of!(GeometryWaveContext, max_vertices),
        offset_of!(GeometryWaveContext, out_varying_count),
        offset_of!(GeometryWaveContext, out_buf),
        offset_of!(GeometryWaveContext, out_cap),
        offset_of!(GeometryWaveContext, out_len),
        offset_of!(GeometryWaveContext, emitted_verts),
        offset_of!(GeometryWaveContext, descriptors),
        offset_of!(GeometryWaveContext, push_constants),
        offset_of!(GeometryWaveContext, push_constants_size),
        offset_of!(GeometryWaveContext, cur_pos),
        offset_of!(GeometryWaveContext, cur_attrs),
        offset_of!(GeometryWaveContext, cur_clip_dist),
        offset_of!(GeometryWaveContext, cur_cull_dist),
        offset_of!(GeometryWaveContext, cur_point_size),
        offset_of!(GeometryWaveContext, cur_prim_id),
        offset_of!(GeometryWaveContext, cur_layer),
        offset_of!(GeometryWaveContext, cur_viewport_index),
        offset_of!(GeometryWaveContext, view_index),
        size_of::<FragmentWaveContext>(),
        offset_of!(FragmentWaveContext, wave_width),
        offset_of!(FragmentWaveContext, quad_base),
        offset_of!(FragmentWaveContext, tile_px_x),
        offset_of!(FragmentWaveContext, tile_px_y),
        offset_of!(FragmentWaveContext, exec_mask),
        offset_of!(FragmentWaveContext, live_mask),
        offset_of!(FragmentWaveContext, tri),
        offset_of!(FragmentWaveContext, z_lut),
        offset_of!(FragmentWaveContext, out_color),
        offset_of!(FragmentWaveContext, out_depth),
        offset_of!(FragmentWaveContext, descriptors),
        offset_of!(FragmentWaveContext, push_constants),
        offset_of!(FragmentWaveContext, push_constants_size),
        offset_of!(FragmentWaveContext, flags),
        offset_of!(FragmentWaveContext, sample_id),
        offset_of!(FragmentWaveContext, sample_pos_x),
        offset_of!(FragmentWaveContext, sample_pos_y),
        offset_of!(FragmentWaveContext, sample_locs_xy),
        offset_of!(FragmentWaveContext, sample_mask_in),
        offset_of!(FragmentWaveContext, sample_mask_out),
        offset_of!(FragmentWaveContext, centroid_dx),
        offset_of!(FragmentWaveContext, centroid_dy),
        offset_of!(FragmentWaveContext, out_stencil_ref),
        offset_of!(FragmentWaveContext, view_index),
        size_of::<vrooom_rast::WaveVaryingDst>(),
        offset_of!(vrooom_rast::WaveVaryingDst, dst),
        offset_of!(vrooom_rast::WaveVaryingDst, slot),
        size_of::<DescriptorTable>(),
        offset_of!(DescriptorTable, buffers),
        offset_of!(DescriptorTable, images),
        offset_of!(DescriptorTable, samplers),
        offset_of!(DescriptorTable, set_ext),
        offset_of!(DescriptorTable, db_sets),
        offset_of!(DescriptorTable, site_fns),
        offset_of!(DescriptorTable, site_wave_fns),
        size_of::<DescriptorBufferBinding>(),
        offset_of!(DescriptorBufferBinding, ptr),
        offset_of!(DescriptorBufferBinding, size),
        size_of::<DescriptorImageBinding>(),
        offset_of!(DescriptorImageBinding, ptr),
        offset_of!(DescriptorImageBinding, size),
        offset_of!(DescriptorImageBinding, layer_stride),
        offset_of!(DescriptorImageBinding, width),
        offset_of!(DescriptorImageBinding, height),
        offset_of!(DescriptorImageBinding, depth),
        offset_of!(DescriptorImageBinding, format),
        offset_of!(DescriptorImageBinding, mip0_stride),
        offset_of!(DescriptorImageBinding, bpp),
        offset_of!(DescriptorImageBinding, aux),
        size_of::<DescriptorSamplerBinding>(),
        offset_of!(DescriptorSamplerBinding, mag_filter),
        offset_of!(DescriptorSamplerBinding, min_filter),
        offset_of!(DescriptorSamplerBinding, address_u),
        size_of::<crate::runtime::DescriptorSetExt>(),
        offset_of!(crate::runtime::DescriptorSetExt, buffers_dir),
        offset_of!(crate::runtime::DescriptorSetExt, buffers_page0),
        offset_of!(crate::runtime::DescriptorSetExt, images_dir),
        offset_of!(crate::runtime::DescriptorSetExt, samplers_dir),
        offset_of!(crate::runtime::DescriptorSetExt, buffers_len),
        offset_of!(crate::runtime::DescriptorSetExt, images_len),
        offset_of!(crate::runtime::DescriptorSetExt, samplers_len),
        size_of::<crate::runtime::DescriptorBufferSetBinding>(),
        offset_of!(crate::runtime::DescriptorBufferSetBinding, base_ptr),
        offset_of!(crate::runtime::DescriptorBufferSetBinding, range_bytes),
        size_of::<crate::runtime::DbBindingDesc>(),
        size_of::<crate::runtime::DbSetLayoutDesc>(),
        size_of::<crate::runtime::DbPipelineLayoutDesc>(),
        size_of::<vrooom_tex::abi::ImageMipsAux>(),
        size_of::<vrooom_tex::abi::ImageMsaaAux>(),
        size_of::<vrooom_tex::abi::ImageYcbcrAux>(),
        size_of::<crate::runtime::TexWaveRequest>(),
        offset_of!(crate::runtime::TexWaveRequest, img),
        offset_of!(crate::runtime::TexWaveRequest, samp),
        offset_of!(crate::runtime::TexWaveRequest, lane_count),
        offset_of!(crate::runtime::TexWaveRequest, flags),
        offset_of!(crate::runtime::TexWaveRequest, lod_offset),
        offset_of!(crate::runtime::TexWaveRequest, active_quad_mask),
        offset_of!(crate::runtime::TexWaveRequest, data),
        size_of::<crate::runtime::GsInVertex>(),
        offset_of!(crate::runtime::GsInVertex, pos),
        offset_of!(crate::runtime::GsInVertex, attrs),
        offset_of!(crate::runtime::GsInVertex, clip_dist),
        offset_of!(crate::runtime::GsInVertex, cull_dist),
        offset_of!(crate::runtime::GsInVertex, point_size),
        offset_of!(crate::runtime::GsInVertex, layer),
        size_of::<crate::runtime::GsOutVertex>(),
        offset_of!(crate::runtime::GsOutVertex, pos),
        offset_of!(crate::runtime::GsOutVertex, attrs),
        offset_of!(crate::runtime::GsOutVertex, clip_dist),
        offset_of!(crate::runtime::GsOutVertex, cull_dist),
        offset_of!(crate::runtime::GsOutVertex, point_size),
        offset_of!(crate::runtime::GsOutVertex, prim_id),
        offset_of!(crate::runtime::GsOutVertex, layer),
        offset_of!(crate::runtime::GsOutVertex, viewport_index),
        offset_of!(crate::runtime::GsOutVertex, is_end_prim),
        offset_of!(crate::runtime::GsOutVertex, stream),
        size_of::<SubgroupScratch>(),
        offset_of!(SubgroupScratch, strip_active),
        offset_of!(SubgroupScratch, strip_pred),
        offset_of!(SubgroupScratch, data32),
        offset_of!(SubgroupScratch, data64),
        offset_of!(SubgroupScratch, coopmat_a),
        offset_of!(SubgroupScratch, coopmat_b),
        offset_of!(SubgroupScratch, coopmat_c),
        offset_of!(SubgroupScratch, coopmat_out),
        size_of::<TriangleSetup>(),
        offset_of!(TriangleSetup, x0),
        offset_of!(TriangleSetup, y0),
        offset_of!(TriangleSetup, z0),
        offset_of!(TriangleSetup, q0),
        offset_of!(TriangleSetup, db1_dx),
        offset_of!(TriangleSetup, db2_dx),
        offset_of!(TriangleSetup, active_varying_count),
        offset_of!(TriangleSetup, is_front_facing),
        offset_of!(TriangleSetup, prim_id),
        offset_of!(TriangleSetup, layer),
        offset_of!(TriangleSetup, viewport_index),
        offset_of!(TriangleSetup, is_point),
        offset_of!(TriangleSetup, z_clamp_min),
        offset_of!(TriangleSetup, varyings),
        size_of::<ResolvedQuadSampler>(),
        crate::rt::RAY_QUERY_QUAD_BYTES,
    ];
    h.update_u32(layout_nums.len() as u32);
    for &n in layout_nums {
        h.update_u64(n as u64);
    }

    // Exact ordered runtime symbol list (indices are embedded in `RuntimeSym(u16)`).
    let syms = all_runtime_symbols();
    h.update_u32(syms.len() as u32);
    for &(name, _) in syms {
        h.update_u32(name.len() as u32);
        h.update(name.as_bytes());
    }

    // Target triple + all Cranelift shared & CPU ISA flags (AVX2/AVX-512/FMA/NEON/BTI/etc.).
    match cached_native_isa("speed") {
        Ok(isa) => {
            let triple_str = isa.triple().to_string();
            h.update_u32(triple_str.len() as u32);
            h.update(triple_str.as_bytes());
            for flag in isa.flags().iter() {
                h.update(flag.name.as_bytes());
                h.update_u8(b'=');
                h.update(flag.value_string().as_bytes());
                h.update_u8(0);
            }
            for flag in isa.isa_flags() {
                h.update(flag.name.as_bytes());
                h.update_u8(b'=');
                h.update(flag.value_string().as_bytes());
                h.update_u8(0);
            }
        }
        Err(_) => {
            // Fail-closed: mix an ephemeral per-process nonce so an environment where native
            // ISA detection failed can never match cached machine code from another CPU/ISA.
            h.update(b"ISA_UNAVAILABLE:");
            h.update_u32(std::process::id());
            let now_ns = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0);
            h.update(&now_ns.to_le_bytes());
            h.update(&(&h as *const Sha256 as usize as u64).to_le_bytes());
        }
    }
    if !extra_salt.is_empty() {
        h.update(extra_salt.as_bytes());
    }
    h.finalize()
}

// ============================================================================
// Closed LibCall & Relocation Enums (Zero `dlsym`)
// ============================================================================

#[cfg(not(feature = "hardened"))]
extern "C" fn libcall_ceil_f32(x: f32) -> f32 {
    x.ceil()
}
#[cfg(not(feature = "hardened"))]
extern "C" fn libcall_floor_f32(x: f32) -> f32 {
    x.floor()
}
#[cfg(not(feature = "hardened"))]
extern "C" fn libcall_trunc_f32(x: f32) -> f32 {
    x.trunc()
}
#[cfg(not(feature = "hardened"))]
extern "C" fn libcall_nearest_f32(x: f32) -> f32 {
    x.round_ties_even()
}
#[cfg(not(feature = "hardened"))]
extern "C" fn libcall_fma_f32(a: f32, b: f32, c: f32) -> f32 {
    a.mul_add(b, c)
}
#[cfg(not(feature = "hardened"))]
extern "C" fn libcall_ceil_f64(x: f64) -> f64 {
    x.ceil()
}
#[cfg(not(feature = "hardened"))]
extern "C" fn libcall_floor_f64(x: f64) -> f64 {
    x.floor()
}
#[cfg(not(feature = "hardened"))]
extern "C" fn libcall_trunc_f64(x: f64) -> f64 {
    x.trunc()
}
#[cfg(not(feature = "hardened"))]
extern "C" fn libcall_nearest_f64(x: f64) -> f64 {
    x.round_ties_even()
}
#[cfg(not(feature = "hardened"))]
extern "C" fn libcall_fma_f64(a: f64, b: f64, c: f64) -> f64 {
    a.mul_add(b, c)
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum SerializedLibCall {
    CeilF32 = 0,
    FloorF32 = 1,
    TruncF32 = 2,
    NearestF32 = 3,
    FmaF32 = 4,
    CeilF64 = 5,
    FloorF64 = 6,
    TruncF64 = 7,
    NearestF64 = 8,
    FmaF64 = 9,
    Memcpy = 10,
    Memset = 11,
    Memmove = 12,
    Memcmp = 13,
}

impl SerializedLibCall {
    fn from_ir(lc: LibCall) -> Option<Self> {
        Some(match lc {
            LibCall::CeilF32 => Self::CeilF32,
            LibCall::FloorF32 => Self::FloorF32,
            LibCall::TruncF32 => Self::TruncF32,
            LibCall::NearestF32 => Self::NearestF32,
            LibCall::FmaF32 => Self::FmaF32,
            LibCall::CeilF64 => Self::CeilF64,
            LibCall::FloorF64 => Self::FloorF64,
            LibCall::TruncF64 => Self::TruncF64,
            LibCall::NearestF64 => Self::NearestF64,
            LibCall::FmaF64 => Self::FmaF64,
            LibCall::Memcpy => Self::Memcpy,
            LibCall::Memset => Self::Memset,
            LibCall::Memmove => Self::Memmove,
            LibCall::Memcmp => Self::Memcmp,
            _ => return None,
        })
    }

    fn from_u8(v: u8) -> Option<Self> {
        Some(match v {
            0 => Self::CeilF32,
            1 => Self::FloorF32,
            2 => Self::TruncF32,
            3 => Self::NearestF32,
            4 => Self::FmaF32,
            5 => Self::CeilF64,
            6 => Self::FloorF64,
            7 => Self::TruncF64,
            8 => Self::NearestF64,
            9 => Self::FmaF64,
            10 => Self::Memcpy,
            11 => Self::Memset,
            12 => Self::Memmove,
            13 => Self::Memcmp,
            _ => return None,
        })
    }

    #[cfg(not(feature = "hardened"))]
    fn resolve_addr(self) -> *const u8 {
        match self {
            Self::CeilF32 => libcall_ceil_f32 as *const u8,
            Self::FloorF32 => libcall_floor_f32 as *const u8,
            Self::TruncF32 => libcall_trunc_f32 as *const u8,
            Self::NearestF32 => libcall_nearest_f32 as *const u8,
            Self::FmaF32 => libcall_fma_f32 as *const u8,
            Self::CeilF64 => libcall_ceil_f64 as *const u8,
            Self::FloorF64 => libcall_floor_f64 as *const u8,
            Self::TruncF64 => libcall_trunc_f64 as *const u8,
            Self::NearestF64 => libcall_nearest_f64 as *const u8,
            Self::FmaF64 => libcall_fma_f64 as *const u8,
            Self::Memcpy => libc::memcpy as *const u8,
            Self::Memset => libc::memset as *const u8,
            Self::Memmove => libc::memmove as *const u8,
            Self::Memcmp => libc::memcmp as *const u8,
        }
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum SerializedRelocKind {
    Abs4 = 0,
    Abs8 = 1,
    X86PCRel4 = 2,
    X86CallPCRel4 = 3,
    X86CallPLTRel4 = 4,
    X86GOTPCRel4 = 5,
    Arm64Call = 6,
    Aarch64AdrPrelPgHi21 = 7,
    Aarch64AddAbsLo12Nc = 8,
}

impl SerializedRelocKind {
    fn from_reloc(r: Reloc) -> Option<Self> {
        Some(match r {
            Reloc::Abs4 => Self::Abs4,
            Reloc::Abs8 => Self::Abs8,
            Reloc::X86PCRel4 => Self::X86PCRel4,
            Reloc::X86CallPCRel4 => Self::X86CallPCRel4,
            Reloc::X86CallPLTRel4 => Self::X86CallPLTRel4,
            Reloc::X86GOTPCRel4 => Self::X86GOTPCRel4,
            Reloc::Arm64Call => Self::Arm64Call,
            Reloc::Aarch64AdrPrelPgHi21 => Self::Aarch64AdrPrelPgHi21,
            Reloc::Aarch64AddAbsLo12Nc => Self::Aarch64AddAbsLo12Nc,
            _ => return None,
        })
    }

    fn from_u8(v: u8) -> Option<Self> {
        Some(match v {
            0 => Self::Abs4,
            1 => Self::Abs8,
            2 => Self::X86PCRel4,
            3 => Self::X86CallPCRel4,
            4 => Self::X86CallPLTRel4,
            5 => Self::X86GOTPCRel4,
            6 => Self::Arm64Call,
            7 => Self::Aarch64AdrPrelPgHi21,
            8 => Self::Aarch64AddAbsLo12Nc,
            _ => return None,
        })
    }

    fn is_supported_on_host(self) -> bool {
        match self {
            Self::Abs4 | Self::Abs8 => true,
            Self::X86PCRel4 | Self::X86CallPCRel4 | Self::X86CallPLTRel4 | Self::X86GOTPCRel4 => {
                cfg!(target_arch = "x86_64")
            }
            Self::Arm64Call | Self::Aarch64AdrPrelPgHi21 | Self::Aarch64AddAbsLo12Nc => {
                cfg!(target_arch = "aarch64")
            }
        }
    }

    fn patch_width(self) -> usize {
        match self {
            Self::Abs8 => 8,
            _ => 4,
        }
    }

    fn needs_4byte_align(self) -> bool {
        matches!(
            self,
            Self::Arm64Call | Self::Aarch64AdrPrelPgHi21 | Self::Aarch64AddAbsLo12Nc
        )
    }

    #[cfg(not(feature = "hardened"))]
    fn needs_veneer(self) -> bool {
        matches!(
            self,
            Self::Arm64Call | Self::X86CallPCRel4 | Self::X86CallPLTRel4
        )
    }

    #[cfg(not(feature = "hardened"))]
    fn needs_got(self) -> bool {
        matches!(self, Self::X86GOTPCRel4)
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum SerializedRelocTarget {
    LocalFunc(u16),
    LocalFuncOffset(u16, u32),
    LocalData(u16),
    RuntimeSym(u16),
    LibCall(SerializedLibCall),
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct SerializedReloc {
    pub kind: SerializedRelocKind,
    pub offset: u32,
    pub addend: i64,
    pub target: SerializedRelocTarget,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum SerializedFuncRole {
    Main = 0,
    Fast = 1,
    FastPersp = 2,
    OutlinedHelper = 3,
}

impl SerializedFuncRole {
    fn from_u8(v: u8) -> Option<Self> {
        Some(match v {
            0 => Self::Main,
            1 => Self::Fast,
            2 => Self::FastPersp,
            3 => Self::OutlinedHelper,
            _ => return None,
        })
    }
}

#[derive(Clone, Debug)]
pub struct SerializedRoData {
    pub align: u16,
    pub bytes: Vec<u8>,
}

#[derive(Clone, Debug)]
pub struct SerializedFunc {
    pub role: SerializedFuncRole,
    pub helper_id: u32,
    pub align: u16,
    pub code: Vec<u8>,
    pub relocs: Vec<SerializedReloc>,
}

#[derive(Clone, Debug)]
pub enum SerializedStageMeta {
    Compute {
        local_size: [u32; 3],
        subgroup_size: u32,
        has_control_barrier: bool,
        has_cross_strip_subgroup_ops: bool,
        has_mem_writes: bool,
        workgroup_mem_bytes: u32,
        spill_frame_bytes: u32,
        sample_sites: Vec<SampleSiteDesc>,
    },
    Vertex {
        output_varying_scalars: u16,
        clip_distance_count: u8,
        cull_distance_count: u8,
        uses_instance_index: bool,
        writes_viewport_index: bool,
        writes_layer: bool,
        has_mem_writes: bool,
        input_loc_mask: u32,
        input_int_loc_mask: u32,
        xfb: XfbLayout,
        sample_sites: Vec<SampleSiteDesc>,
    },
    Geometry {
        input_topology: GeomInputTopology,
        output_topology: GeomOutputTopology,
        max_vertices: u32,
        invocations: u32,
        output_varying_scalars: u16,
        clip_distance_count: u8,
        cull_distance_count: u8,
        writes_prim_id: bool,
        writes_layer: bool,
        writes_viewport_index: bool,
        has_mem_writes: bool,
        xfb: XfbLayout,
        sample_sites: Vec<SampleSiteDesc>,
    },
    Fragment {
        fast_color_source: Option<FastColorSource>,
        input_varying_scalars: u16,
        uses_discard: bool,
        writes_depth: bool,
        uses_frag_coord: bool,
        uses_sample_id: bool,
        sample_id_only_for_subpass_load: bool,
        uses_sample_pos: bool,
        uses_sample_mask_in: bool,
        writes_sample_mask: bool,
        writes_stencil_ref: bool,
        uses_sample_interp: bool,
        uses_centroid_interp: bool,
        uses_subgroup_ops: bool,
        reads_helper_invocation: bool,
        has_mem_writes: bool,
        early_fragment_tests: bool,
        flat_varying_mask: u128,
        nopersp_varying_mask: u128,
        color_output_mask: u8,
        full_color_output_mask: u8,
        writes_dual_src: bool,
        full_dual_src_output: bool,
        sample_sites: Vec<SampleSiteDesc>,
    },
}

/// Complete serializable compiled shader artifact (machine code + RO vconst pools + relocs + meta).
#[derive(Clone, Debug)]
pub struct SerializedCompiledStage {
    pub shader_hash: [u8; 32],
    pub entry_name: String,
    pub meta: SerializedStageMeta,
    pub ro_data: Vec<SerializedRoData>,
    pub funcs: Vec<SerializedFunc>,
}

impl SerializedCompiledStage {
    #[inline]
    pub fn stage_tag(&self) -> u8 {
        match self.meta {
            SerializedStageMeta::Compute { .. } => 0,
            SerializedStageMeta::Vertex { .. } => 1,
            SerializedStageMeta::Geometry { .. } => 2,
            SerializedStageMeta::Fragment { .. } => 3,
        }
    }

    /// Exact serialized wire length produced by [`encode_stage`] in bytes.
    pub fn encoded_len(&self) -> usize {
        fn sample_sites_len(sites: &[SampleSiteDesc]) -> usize {
            2usize.saturating_add(sites.len().saturating_mul(12))
        }
        fn xfb_len(xfb: &XfbLayout) -> usize {
            if !xfb.active {
                return 1;
            }
            let entries_len: usize = xfb
                .entries
                .iter()
                .map(|e| {
                    let src_extra = match e.source {
                        XfbSource::Varying(_) => 2,
                        XfbSource::Position(_)
                        | XfbSource::ClipDistance(_)
                        | XfbSource::CullDistance(_) => 1,
                        XfbSource::PointSize
                        | XfbSource::PrimitiveId
                        | XfbSource::Layer
                        | XfbSource::ViewportIndex => 0,
                    };
                    8usize.saturating_add(src_extra)
                })
                .sum();
            (1 + 4 * 6 + 2usize).saturating_add(entries_len)
        }
        let mut total = (1 + 32 + 4usize).saturating_add(self.entry_name.len());
        let meta_len = match &self.meta {
            SerializedStageMeta::Compute { sample_sites, .. } => {
                27usize.saturating_add(sample_sites_len(sample_sites))
            }
            SerializedStageMeta::Vertex {
                xfb, sample_sites, ..
            } => 16usize
                .saturating_add(xfb_len(xfb))
                .saturating_add(sample_sites_len(sample_sites)),
            SerializedStageMeta::Geometry {
                xfb, sample_sites, ..
            } => 18usize
                .saturating_add(xfb_len(xfb))
                .saturating_add(sample_sites_len(sample_sites)),
            SerializedStageMeta::Fragment {
                fast_color_source,
                sample_sites,
                ..
            } => {
                let fcs_len = match fast_color_source {
                    None => 1,
                    Some(FastColorSource::Literal(_)) => 1 + 16,
                    Some(FastColorSource::PushConstant { offsets, .. }) => {
                        1 + offsets
                            .iter()
                            .map(|o| if o.is_some() { 5 } else { 1 })
                            .sum::<usize>()
                            + 16
                    }
                    Some(FastColorSource::Varying { slots, .. }) => {
                        1 + slots
                            .iter()
                            .map(|s| if s.is_some() { 2 } else { 1 })
                            .sum::<usize>()
                            + 16
                            + 2
                    }
                };
                fcs_len
                    .saturating_add(2 + 4 + 16 + 16 + 1 + 1)
                    .saturating_add(sample_sites_len(sample_sites))
            }
        };
        total = total.saturating_add(meta_len);
        total = total.saturating_add(2);
        for d in &self.ro_data {
            total = total.saturating_add(6usize.saturating_add(d.bytes.len()));
        }
        total = total.saturating_add(2);
        for f in &self.funcs {
            total = total.saturating_add(15usize.saturating_add(f.code.len()));
            for r in &f.relocs {
                let target_extra = match r.target {
                    SerializedRelocTarget::LocalFuncOffset(_, _) => 6,
                    SerializedRelocTarget::LocalFunc(_)
                    | SerializedRelocTarget::LocalData(_)
                    | SerializedRelocTarget::RuntimeSym(_) => 2,
                    SerializedRelocTarget::LibCall(_) => 1,
                };
                total = total.saturating_add(14usize.saturating_add(target_extra));
            }
        }
        total
    }

    /// Approximate in-memory / serialized size in bytes (exact wire length for capacity accounting).
    pub fn approx_bytes(&self) -> usize {
        self.encoded_len()
    }
}

// ============================================================================
// Compile-Time Capture Collector
// ============================================================================

pub(crate) struct StageCapture {
    pub(crate) failed: bool,
    local_data_map: HashMap<DataId, u16>,
    local_func_map: HashMap<FuncId, u16>,
    pub(crate) ro_data: Vec<SerializedRoData>,
    pub(crate) funcs: Vec<SerializedFunc>,
}

impl StageCapture {
    pub(crate) fn new() -> Self {
        Self {
            failed: false,
            local_data_map: HashMap::new(),
            local_func_map: HashMap::new(),
            ro_data: Vec::new(),
            funcs: Vec::new(),
        }
    }

    pub(crate) fn record_ro_data(&mut self, data_id: DataId, align: u64, bytes: &[u8]) {
        if self.failed {
            return;
        }
        let Ok(idx) = u16::try_from(self.ro_data.len()) else {
            self.failed = true;
            return;
        };
        let Ok(al) = u16::try_from(align) else {
            self.failed = true;
            return;
        };
        if self.ro_data.len() >= MAX_STAGE_RO_DATA || bytes.len() > MAX_STAGE_CODE_BYTES {
            self.failed = true;
            return;
        }
        self.local_data_map.insert(data_id, idx);
        self.ro_data.push(SerializedRoData {
            align: al,
            bytes: bytes.to_vec(),
        });
    }

    pub(crate) fn record_func(
        &mut self,
        decls: &ModuleDeclarations,
        func_id: FuncId,
        role: SerializedFuncRole,
        helper_id: u32,
        align: u64,
        code: &[u8],
        relocs: &[ModuleReloc],
    ) {
        if self.failed {
            return;
        }
        if self.funcs.len() >= MAX_STAGE_FUNCS
            || code.is_empty()
            || code.len() > MAX_STAGE_CODE_BYTES
            || relocs.len() > MAX_STAGE_RELOCS
        {
            self.failed = true;
            return;
        }
        let Ok(f_idx) = u16::try_from(self.funcs.len()) else {
            self.failed = true;
            return;
        };
        let Ok(al) = u16::try_from(align) else {
            self.failed = true;
            return;
        };
        // Register this function before mapping its relocs so intra-function jump-table
        // `FunctionOffset(func_id, off)` relocs resolve to `f_idx`.
        self.local_func_map.insert(func_id, f_idx);

        let mut ser_relocs = Vec::with_capacity(relocs.len());
        for rel in relocs {
            let Some(kind) = SerializedRelocKind::from_reloc(rel.kind) else {
                self.failed = true;
                return;
            };
            let target = match &rel.name {
                ModuleRelocTarget::User { .. } => {
                    if ModuleDeclarations::is_function(&rel.name) {
                        let fid = FuncId::from_name(&rel.name);
                        if let Some(&lidx) = self.local_func_map.get(&fid) {
                            SerializedRelocTarget::LocalFunc(lidx)
                        } else {
                            let fdecl = decls.get_function_decl(fid);
                            let Some(sym_name) = fdecl.name.as_deref() else {
                                self.failed = true;
                                return;
                            };
                            let Some(sidx) = runtime_sym_index_by_name(sym_name) else {
                                self.failed = true;
                                return;
                            };
                            SerializedRelocTarget::RuntimeSym(sidx)
                        }
                    } else {
                        let did = DataId::from_name(&rel.name);
                        if let Some(&didx) = self.local_data_map.get(&did) {
                            SerializedRelocTarget::LocalData(didx)
                        } else {
                            let ddecl = decls.get_data_decl(did);
                            let Some(sym_name) = ddecl.name.as_deref() else {
                                self.failed = true;
                                return;
                            };
                            let Some(sidx) = runtime_sym_index_by_name(sym_name) else {
                                self.failed = true;
                                return;
                            };
                            SerializedRelocTarget::RuntimeSym(sidx)
                        }
                    }
                }
                ModuleRelocTarget::FunctionOffset(fid, off) => {
                    let Some(&lidx) = self.local_func_map.get(fid) else {
                        self.failed = true;
                        return;
                    };
                    SerializedRelocTarget::LocalFuncOffset(lidx, *off)
                }
                ModuleRelocTarget::LibCall(lc) => {
                    let Some(slc) = SerializedLibCall::from_ir(*lc) else {
                        self.failed = true;
                        return;
                    };
                    SerializedRelocTarget::LibCall(slc)
                }
                _ => {
                    self.failed = true;
                    return;
                }
            };
            ser_relocs.push(SerializedReloc {
                kind,
                offset: rel.offset,
                addend: rel.addend,
                target,
            });
        }

        self.funcs.push(SerializedFunc {
            role,
            helper_id,
            align: al,
            code: code.to_vec(),
            relocs: ser_relocs,
        });
    }

    pub(crate) fn finish(
        self,
        shader_hash: [u8; 32],
        entry_name: String,
        meta: SerializedStageMeta,
    ) -> Option<SerializedCompiledStage> {
        if self.failed || self.funcs.is_empty() || entry_name.len() > MAX_ENTRY_NAME_BYTES {
            return None;
        }
        Some(SerializedCompiledStage {
            shader_hash,
            entry_name,
            meta,
            ro_data: self.ro_data,
            funcs: self.funcs,
        })
    }
}

// ============================================================================
// Compact Bounds-Checked Binary Codec
// ============================================================================

struct BinWriter(Vec<u8>);

impl BinWriter {
    fn new() -> Self {
        Self(Vec::new())
    }
    fn u8(&mut self, v: u8) {
        self.0.push(v);
    }
    fn bool(&mut self, v: bool) {
        self.u8(u8::from(v));
    }
    fn u16(&mut self, v: u16) {
        self.0.extend_from_slice(&v.to_le_bytes());
    }
    fn u32(&mut self, v: u32) {
        self.0.extend_from_slice(&v.to_le_bytes());
    }
    fn i64(&mut self, v: i64) {
        self.0.extend_from_slice(&v.to_le_bytes());
    }
    fn u128(&mut self, v: u128) {
        self.0.extend_from_slice(&v.to_le_bytes());
    }
    fn f32(&mut self, v: f32) {
        self.u32(v.to_bits());
    }
    fn bytes(&mut self, b: &[u8]) {
        self.u32(b.len() as u32);
        self.0.extend_from_slice(b);
    }
    fn sample_sites(&mut self, sites: &[SampleSiteDesc]) {
        self.u16(sites.len() as u16);
        for s in sites {
            self.u8(s.img_set);
            self.u32(s.img_binding);
            self.u8(s.samp_set);
            self.u32(s.samp_binding);
            let bits = u8::from(s.is_explicit_lod)
                | (u8::from(s.is_dref) << 1)
                | (u8::from(s.is_arrayed) << 2)
                | (u8::from(s.has_bias) << 3)
                | (u8::from(s.has_offset) << 4)
                | (u8::from(s.has_grad) << 5)
                | (u8::from(s.has_min_lod) << 6);
            self.u8(bits);
            self.u8(s.dim_kind);
        }
    }
    fn xfb(&mut self, xfb: &XfbLayout) {
        self.bool(xfb.active);
        if !xfb.active {
            return;
        }
        for i in 0..4 {
            self.u32(xfb.buffer_strides[i]);
            self.u8(xfb.buffer_stream[i]);
            self.bool(xfb.buffer_used[i]);
        }
        self.u16(xfb.entries.len() as u16);
        for e in &xfb.entries {
            self.u8(e.buffer);
            self.u8(e.stream);
            self.u32(e.offset);
            self.u8(e.size);
            match e.source {
                XfbSource::Varying(s) => {
                    self.u8(0);
                    self.u16(s);
                }
                XfbSource::Position(c) => {
                    self.u8(1);
                    self.u8(c);
                }
                XfbSource::PointSize => self.u8(2),
                XfbSource::ClipDistance(c) => {
                    self.u8(3);
                    self.u8(c);
                }
                XfbSource::CullDistance(c) => {
                    self.u8(4);
                    self.u8(c);
                }
                XfbSource::PrimitiveId => self.u8(5),
                XfbSource::Layer => self.u8(6),
                XfbSource::ViewportIndex => self.u8(7),
            }
        }
    }
}

struct BinReader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> BinReader<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }
    fn take(&mut self, n: usize) -> Result<&'a [u8], CodeCacheError> {
        let end = self.pos.checked_add(n).ok_or(CodeCacheError::Truncated)?;
        if end > self.buf.len() {
            return Err(CodeCacheError::Truncated);
        }
        let s = &self.buf[self.pos..end];
        self.pos = end;
        Ok(s)
    }
    fn u8(&mut self) -> Result<u8, CodeCacheError> {
        Ok(self.take(1)?[0])
    }
    fn bool(&mut self) -> Result<bool, CodeCacheError> {
        match self.u8()? {
            0 => Ok(false),
            1 => Ok(true),
            _ => Err(CodeCacheError::InvalidFormat("invalid bool")),
        }
    }
    fn u16(&mut self) -> Result<u16, CodeCacheError> {
        Ok(u16::from_le_bytes(self.take(2)?.try_into().unwrap()))
    }
    fn u32(&mut self) -> Result<u32, CodeCacheError> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn i64(&mut self) -> Result<i64, CodeCacheError> {
        Ok(i64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    fn u128(&mut self) -> Result<u128, CodeCacheError> {
        Ok(u128::from_le_bytes(self.take(16)?.try_into().unwrap()))
    }
    fn f32(&mut self) -> Result<f32, CodeCacheError> {
        Ok(f32::from_bits(self.u32()?))
    }
    fn alloc_vec<T>(&self, count: usize, min_elem_bytes: usize) -> Result<Vec<T>, CodeCacheError> {
        let rem = self.buf.len().saturating_sub(self.pos);
        if count.saturating_mul(min_elem_bytes) > rem {
            return Err(CodeCacheError::Truncated);
        }
        let mut v = Vec::new();
        v.try_reserve_exact(count)
            .map_err(|_| CodeCacheError::LimitExceeded("allocation failed"))?;
        Ok(v)
    }
    fn bytes(&mut self, max_len: usize) -> Result<Vec<u8>, CodeCacheError> {
        let len = self.u32()? as usize;
        if len > max_len {
            return Err(CodeCacheError::LimitExceeded("byte vector exceeds limit"));
        }
        Ok(self.take(len)?.to_vec())
    }
    fn sample_sites(&mut self) -> Result<Vec<SampleSiteDesc>, CodeCacheError> {
        let n = self.u16()? as usize;
        if n > MAX_SAMPLE_SITES {
            return Err(CodeCacheError::LimitExceeded("sample_sites exceeds cap"));
        }
        let mut out = self.alloc_vec(n, 12)?;
        for _ in 0..n {
            let img_set = self.u8()?;
            let img_binding = self.u32()?;
            let samp_set = self.u8()?;
            let samp_binding = self.u32()?;
            let bits = self.u8()?;
            let dim_kind = self.u8()?;
            if (img_set as usize) >= crate::runtime::MAX_DESCRIPTOR_SETS
                || (samp_set as usize) >= crate::runtime::MAX_DESCRIPTOR_SETS
                || dim_kind > 3
            {
                return Err(CodeCacheError::InvalidFormat("invalid sample_site field"));
            }
            out.push(SampleSiteDesc {
                img_set,
                img_binding,
                samp_set,
                samp_binding,
                is_explicit_lod: (bits & 1) != 0,
                is_dref: (bits & 2) != 0,
                is_arrayed: (bits & 4) != 0,
                has_bias: (bits & 8) != 0,
                has_offset: (bits & 16) != 0,
                has_grad: (bits & 32) != 0,
                has_min_lod: (bits & 64) != 0,
                dim_kind,
            });
        }
        Ok(out)
    }
    fn xfb(&mut self) -> Result<XfbLayout, CodeCacheError> {
        let active = self.bool()?;
        if !active {
            return Ok(XfbLayout::default());
        }
        let mut buffer_strides = [0u32; 4];
        let mut buffer_stream = [0u8; 4];
        let mut buffer_used = [false; 4];
        for i in 0..4 {
            buffer_strides[i] = self.u32()?;
            buffer_stream[i] = self.u8()?;
            if buffer_stream[i] >= 4 {
                return Err(CodeCacheError::InvalidFormat("invalid xfb buffer_stream"));
            }
            buffer_used[i] = self.bool()?;
        }
        let n = self.u16()? as usize;
        if n > MAX_STAGE_XFB_ENTRIES {
            return Err(CodeCacheError::LimitExceeded("xfb entries exceeds cap"));
        }
        let mut entries = self.alloc_vec(n, 8)?;
        for _ in 0..n {
            let buffer = self.u8()?;
            let stream = self.u8()?;
            let offset = self.u32()?;
            let size = self.u8()?;
            if buffer >= 4
                || stream >= 4
                || !buffer_used[buffer as usize]
                || (size != 2 && size != 4)
            {
                return Err(CodeCacheError::InvalidFormat("invalid xfb entry bounds"));
            }
            let source = match self.u8()? {
                0 => {
                    let s = self.u16()?;
                    if (s as usize) >= vrooom_rast::MAX_VARYING_SCALARS {
                        return Err(CodeCacheError::InvalidFormat("invalid xfb varying slot"));
                    }
                    XfbSource::Varying(s)
                }
                1 => {
                    let c = self.u8()?;
                    if c >= 4 {
                        return Err(CodeCacheError::InvalidFormat("invalid xfb position comp"));
                    }
                    XfbSource::Position(c)
                }
                2 => XfbSource::PointSize,
                3 => {
                    let c = self.u8()?;
                    if c >= 8 {
                        return Err(CodeCacheError::InvalidFormat("invalid xfb clip index"));
                    }
                    XfbSource::ClipDistance(c)
                }
                4 => {
                    let c = self.u8()?;
                    if c >= 8 {
                        return Err(CodeCacheError::InvalidFormat("invalid xfb cull index"));
                    }
                    XfbSource::CullDistance(c)
                }
                5 => XfbSource::PrimitiveId,
                6 => XfbSource::Layer,
                7 => XfbSource::ViewportIndex,
                _ => return Err(CodeCacheError::InvalidFormat("invalid xfb source")),
            };
            entries.push(XfbOutputEntry {
                buffer,
                stream,
                offset,
                size,
                source,
            });
        }
        Ok(XfbLayout {
            active: true,
            buffer_strides,
            buffer_stream,
            buffer_used,
            entries,
        })
    }
}

fn encode_geom_in(t: GeomInputTopology) -> u8 {
    match t {
        GeomInputTopology::Points => 0,
        GeomInputTopology::Lines => 1,
        GeomInputTopology::LinesAdjacency => 2,
        GeomInputTopology::Triangles => 3,
        GeomInputTopology::TrianglesAdjacency => 4,
    }
}
fn decode_geom_in(v: u8) -> Result<GeomInputTopology, CodeCacheError> {
    Ok(match v {
        0 => GeomInputTopology::Points,
        1 => GeomInputTopology::Lines,
        2 => GeomInputTopology::LinesAdjacency,
        3 => GeomInputTopology::Triangles,
        4 => GeomInputTopology::TrianglesAdjacency,
        _ => return Err(CodeCacheError::InvalidFormat("invalid geom input topology")),
    })
}
fn encode_geom_out(t: GeomOutputTopology) -> u8 {
    match t {
        GeomOutputTopology::Points => 0,
        GeomOutputTopology::LineStrip => 1,
        GeomOutputTopology::TriangleStrip => 2,
    }
}
fn decode_geom_out(v: u8) -> Result<GeomOutputTopology, CodeCacheError> {
    Ok(match v {
        0 => GeomOutputTopology::Points,
        1 => GeomOutputTopology::LineStrip,
        2 => GeomOutputTopology::TriangleStrip,
        _ => {
            return Err(CodeCacheError::InvalidFormat(
                "invalid geom output topology",
            ))
        }
    })
}

/// Encode a [`SerializedCompiledStage`] into compact little-endian bytes.
pub fn encode_stage(stage: &SerializedCompiledStage) -> Vec<u8> {
    let mut w = BinWriter::new();
    w.u8(stage.stage_tag());
    w.0.extend_from_slice(&stage.shader_hash);
    w.bytes(stage.entry_name.as_bytes());

    match &stage.meta {
        SerializedStageMeta::Compute {
            local_size,
            subgroup_size,
            has_control_barrier,
            has_cross_strip_subgroup_ops,
            has_mem_writes,
            workgroup_mem_bytes,
            spill_frame_bytes,
            sample_sites,
        } => {
            for &d in local_size {
                w.u32(d);
            }
            w.u32(*subgroup_size);
            w.bool(*has_control_barrier);
            w.bool(*has_cross_strip_subgroup_ops);
            w.bool(*has_mem_writes);
            w.u32(*workgroup_mem_bytes);
            w.u32(*spill_frame_bytes);
            w.sample_sites(sample_sites);
        }
        SerializedStageMeta::Vertex {
            output_varying_scalars,
            clip_distance_count,
            cull_distance_count,
            uses_instance_index,
            writes_viewport_index,
            writes_layer,
            has_mem_writes,
            input_loc_mask,
            input_int_loc_mask,
            xfb,
            sample_sites,
        } => {
            w.u16(*output_varying_scalars);
            w.u8(*clip_distance_count);
            w.u8(*cull_distance_count);
            w.bool(*uses_instance_index);
            w.bool(*writes_viewport_index);
            w.bool(*writes_layer);
            w.bool(*has_mem_writes);
            w.u32(*input_loc_mask);
            w.u32(*input_int_loc_mask);
            w.xfb(xfb);
            w.sample_sites(sample_sites);
        }
        SerializedStageMeta::Geometry {
            input_topology,
            output_topology,
            max_vertices,
            invocations,
            output_varying_scalars,
            clip_distance_count,
            cull_distance_count,
            writes_prim_id,
            writes_layer,
            writes_viewport_index,
            has_mem_writes,
            xfb,
            sample_sites,
        } => {
            w.u8(encode_geom_in(*input_topology));
            w.u8(encode_geom_out(*output_topology));
            w.u32(*max_vertices);
            w.u32(*invocations);
            w.u16(*output_varying_scalars);
            w.u8(*clip_distance_count);
            w.u8(*cull_distance_count);
            w.bool(*writes_prim_id);
            w.bool(*writes_layer);
            w.bool(*writes_viewport_index);
            w.bool(*has_mem_writes);
            w.xfb(xfb);
            w.sample_sites(sample_sites);
        }
        SerializedStageMeta::Fragment {
            fast_color_source,
            input_varying_scalars,
            uses_discard,
            writes_depth,
            uses_frag_coord,
            uses_sample_id,
            sample_id_only_for_subpass_load,
            uses_sample_pos,
            uses_sample_mask_in,
            writes_sample_mask,
            writes_stencil_ref,
            uses_sample_interp,
            uses_centroid_interp,
            uses_subgroup_ops,
            reads_helper_invocation,
            has_mem_writes,
            early_fragment_tests,
            flat_varying_mask,
            nopersp_varying_mask,
            color_output_mask,
            full_color_output_mask,
            writes_dual_src,
            full_dual_src_output,
            sample_sites,
        } => {
            match fast_color_source {
                None => w.u8(0),
                Some(FastColorSource::Literal(c)) => {
                    w.u8(1);
                    for &f in c {
                        w.f32(f);
                    }
                }
                Some(FastColorSource::PushConstant { offsets, fallback }) => {
                    w.u8(2);
                    for &o in offsets {
                        match o {
                            None => w.u8(0),
                            Some(v) => {
                                w.u8(1);
                                w.u32(v);
                            }
                        }
                    }
                    for &f in fallback {
                        w.f32(f);
                    }
                }
                Some(FastColorSource::Varying {
                    slots,
                    fallback,
                    flat_mask,
                    nopersp_mask,
                }) => {
                    w.u8(3);
                    for &s in slots {
                        match s {
                            None => w.u8(0),
                            Some(v) => {
                                w.u8(1);
                                w.u8(v);
                            }
                        }
                    }
                    for &f in fallback {
                        w.f32(f);
                    }
                    w.u8(*flat_mask);
                    w.u8(*nopersp_mask);
                }
            }
            w.u16(*input_varying_scalars);
            let flags: u32 = u32::from(*uses_discard)
                | (u32::from(*writes_depth) << 1)
                | (u32::from(*uses_frag_coord) << 2)
                | (u32::from(*uses_sample_id) << 3)
                | (u32::from(*sample_id_only_for_subpass_load) << 4)
                | (u32::from(*uses_sample_pos) << 5)
                | (u32::from(*uses_sample_mask_in) << 6)
                | (u32::from(*writes_sample_mask) << 7)
                | (u32::from(*writes_stencil_ref) << 8)
                | (u32::from(*uses_sample_interp) << 9)
                | (u32::from(*uses_centroid_interp) << 10)
                | (u32::from(*uses_subgroup_ops) << 11)
                | (u32::from(*reads_helper_invocation) << 12)
                | (u32::from(*has_mem_writes) << 13)
                | (u32::from(*early_fragment_tests) << 14)
                | (u32::from(*writes_dual_src) << 15)
                | (u32::from(*full_dual_src_output) << 16);
            w.u32(flags);
            w.u128(*flat_varying_mask);
            w.u128(*nopersp_varying_mask);
            w.u8(*color_output_mask);
            w.u8(*full_color_output_mask);
            w.sample_sites(sample_sites);
        }
    }

    w.u16(stage.ro_data.len() as u16);
    for ro in &stage.ro_data {
        w.u16(ro.align);
        w.bytes(&ro.bytes);
    }

    w.u16(stage.funcs.len() as u16);
    for f in &stage.funcs {
        w.u8(f.role as u8);
        w.u32(f.helper_id);
        w.u16(f.align);
        w.bytes(&f.code);
        w.u32(f.relocs.len() as u32);
        for r in &f.relocs {
            w.u8(r.kind as u8);
            w.u32(r.offset);
            w.i64(r.addend);
            match r.target {
                SerializedRelocTarget::LocalFunc(i) => {
                    w.u8(0);
                    w.u16(i);
                }
                SerializedRelocTarget::LocalFuncOffset(i, off) => {
                    w.u8(1);
                    w.u16(i);
                    w.u32(off);
                }
                SerializedRelocTarget::LocalData(i) => {
                    w.u8(2);
                    w.u16(i);
                }
                SerializedRelocTarget::RuntimeSym(i) => {
                    w.u8(3);
                    w.u16(i);
                }
                SerializedRelocTarget::LibCall(lc) => {
                    w.u8(4);
                    w.u8(lc as u8);
                }
            }
        }
    }
    w.0
}

/// Decode and strictly bounds-check a [`SerializedCompiledStage`].
pub fn decode_stage(bytes: &[u8]) -> Result<SerializedCompiledStage, CodeCacheError> {
    let mut r = BinReader::new(bytes);
    let stage_tag = r.u8()?;
    let mut shader_hash = [0u8; 32];
    shader_hash.copy_from_slice(r.take(32)?);
    let name_bytes = r.bytes(MAX_ENTRY_NAME_BYTES)?;
    let entry_name = String::from_utf8(name_bytes)
        .map_err(|_| CodeCacheError::InvalidFormat("invalid UTF-8 entry_name"))?;

    let meta = match stage_tag {
        0 => {
            let local_size = [r.u32()?, r.u32()?, r.u32()?];
            let total_inv = (local_size[0] as u64)
                .saturating_mul(local_size[1] as u64)
                .saturating_mul(local_size[2] as u64);
            if local_size.contains(&0)
                || local_size[0] > 1024
                || local_size[1] > 1024
                || local_size[2] > 64
                || total_inv > 1024
            {
                return Err(CodeCacheError::InvalidFormat("invalid local_size"));
            }
            let subgroup_size = r.u32()?;
            if !matches!(subgroup_size, 4 | 8 | 16 | 32 | 64) {
                return Err(CodeCacheError::InvalidFormat("invalid subgroup_size"));
            }
            let has_control_barrier = r.bool()?;
            let has_cross_strip_subgroup_ops = r.bool()?;
            let has_mem_writes = r.bool()?;
            let workgroup_mem_bytes = r.u32()?;
            let spill_frame_bytes = r.u32()?;
            if workgroup_mem_bytes > 65_536
                || (spill_frame_bytes as usize) > crate::compiler::MAX_CU_OVERFLOW_SPILL
            {
                return Err(CodeCacheError::InvalidFormat(
                    "compute memory metadata exceeds cap",
                ));
            }
            let sample_sites = r.sample_sites()?;
            SerializedStageMeta::Compute {
                local_size,
                subgroup_size,
                has_control_barrier,
                has_cross_strip_subgroup_ops,
                has_mem_writes,
                workgroup_mem_bytes,
                spill_frame_bytes,
                sample_sites,
            }
        }
        1 => {
            let output_varying_scalars = r.u16()?;
            let clip_distance_count = r.u8()?;
            let cull_distance_count = r.u8()?;
            if (output_varying_scalars as usize) > vrooom_rast::MAX_VARYING_SCALARS
                || clip_distance_count > 8
                || cull_distance_count > 8
            {
                return Err(CodeCacheError::InvalidFormat(
                    "vertex output counts exceed cap",
                ));
            }
            let uses_instance_index = r.bool()?;
            let writes_viewport_index = r.bool()?;
            let writes_layer = r.bool()?;
            let has_mem_writes = r.bool()?;
            let input_loc_mask = r.u32()?;
            let input_int_loc_mask = r.u32()?;
            let xfb = r.xfb()?;
            let sample_sites = r.sample_sites()?;
            SerializedStageMeta::Vertex {
                output_varying_scalars,
                clip_distance_count,
                cull_distance_count,
                uses_instance_index,
                writes_viewport_index,
                writes_layer,
                has_mem_writes,
                input_loc_mask,
                input_int_loc_mask,
                xfb,
                sample_sites,
            }
        }
        2 => {
            let input_topology = decode_geom_in(r.u8()?)?;
            let output_topology = decode_geom_out(r.u8()?)?;
            let max_vertices = r.u32()?;
            let invocations = r.u32()?;
            let output_varying_scalars = r.u16()?;
            let clip_distance_count = r.u8()?;
            let cull_distance_count = r.u8()?;
            if max_vertices > vrooom_spirv::MAX_GEOMETRY_OUTPUT_VERTICES
                || invocations == 0
                || invocations > vrooom_spirv::MAX_GEOMETRY_INVOCATIONS
                || (output_varying_scalars as usize) > vrooom_rast::MAX_VARYING_SCALARS
                || clip_distance_count > 8
                || cull_distance_count > 8
            {
                return Err(CodeCacheError::InvalidFormat(
                    "geometry metadata exceeds cap",
                ));
            }
            let writes_prim_id = r.bool()?;
            let writes_layer = r.bool()?;
            let writes_viewport_index = r.bool()?;
            let has_mem_writes = r.bool()?;
            let xfb = r.xfb()?;
            let sample_sites = r.sample_sites()?;
            SerializedStageMeta::Geometry {
                input_topology,
                output_topology,
                max_vertices,
                invocations,
                output_varying_scalars,
                clip_distance_count,
                cull_distance_count,
                writes_prim_id,
                writes_layer,
                writes_viewport_index,
                has_mem_writes,
                xfb,
                sample_sites,
            }
        }
        3 => {
            let fast_color_source = match r.u8()? {
                0 => None,
                1 => Some(FastColorSource::Literal([
                    r.f32()?,
                    r.f32()?,
                    r.f32()?,
                    r.f32()?,
                ])),
                2 => {
                    let mut offsets = [None; 4];
                    for slot in &mut offsets {
                        *slot = match r.u8()? {
                            0 => None,
                            1 => {
                                let off = r.u32()?;
                                if off.checked_add(4).is_none_or(|end| {
                                    end > crate::runtime::MAX_PUSH_CONSTANT_BYTES as u32
                                }) {
                                    return Err(CodeCacheError::InvalidFormat(
                                        "invalid push constant offset",
                                    ));
                                }
                                Some(off)
                            }
                            _ => return Err(CodeCacheError::InvalidFormat("invalid pc opt")),
                        };
                    }
                    let fallback = [r.f32()?, r.f32()?, r.f32()?, r.f32()?];
                    Some(FastColorSource::PushConstant { offsets, fallback })
                }
                3 => {
                    let mut slots = [None; 4];
                    for slot in &mut slots {
                        *slot = match r.u8()? {
                            0 => None,
                            1 => {
                                let s = r.u8()?;
                                if (s as usize) >= vrooom_rast::MAX_VARYING_SCALARS {
                                    return Err(CodeCacheError::InvalidFormat(
                                        "invalid varying slot",
                                    ));
                                }
                                Some(s)
                            }
                            _ => return Err(CodeCacheError::InvalidFormat("invalid var opt")),
                        };
                    }
                    let fallback = [r.f32()?, r.f32()?, r.f32()?, r.f32()?];
                    let flat_mask = r.u8()?;
                    let nopersp_mask = r.u8()?;
                    Some(FastColorSource::Varying {
                        slots,
                        fallback,
                        flat_mask,
                        nopersp_mask,
                    })
                }
                _ => return Err(CodeCacheError::InvalidFormat("invalid fast_color_source")),
            };
            let input_varying_scalars = r.u16()?;
            if (input_varying_scalars as usize) > vrooom_rast::MAX_VARYING_SCALARS {
                return Err(CodeCacheError::InvalidFormat(
                    "fragment input_varying_scalars exceeds cap",
                ));
            }
            let flags = r.u32()?;
            let flat_varying_mask = r.u128()?;
            let nopersp_varying_mask = r.u128()?;
            let color_output_mask = r.u8()?;
            let full_color_output_mask = r.u8()?;
            let sample_sites = r.sample_sites()?;
            SerializedStageMeta::Fragment {
                fast_color_source,
                input_varying_scalars,
                uses_discard: (flags & (1 << 0)) != 0,
                writes_depth: (flags & (1 << 1)) != 0,
                uses_frag_coord: (flags & (1 << 2)) != 0,
                uses_sample_id: (flags & (1 << 3)) != 0,
                sample_id_only_for_subpass_load: (flags & (1 << 4)) != 0,
                uses_sample_pos: (flags & (1 << 5)) != 0,
                uses_sample_mask_in: (flags & (1 << 6)) != 0,
                writes_sample_mask: (flags & (1 << 7)) != 0,
                writes_stencil_ref: (flags & (1 << 8)) != 0,
                uses_sample_interp: (flags & (1 << 9)) != 0,
                uses_centroid_interp: (flags & (1 << 10)) != 0,
                uses_subgroup_ops: (flags & (1 << 11)) != 0,
                reads_helper_invocation: (flags & (1 << 12)) != 0,
                has_mem_writes: (flags & (1 << 13)) != 0,
                early_fragment_tests: (flags & (1 << 14)) != 0,
                flat_varying_mask,
                nopersp_varying_mask,
                color_output_mask,
                full_color_output_mask,
                writes_dual_src: (flags & (1 << 15)) != 0,
                full_dual_src_output: (flags & (1 << 16)) != 0,
                sample_sites,
            }
        }
        _ => return Err(CodeCacheError::InvalidFormat("invalid stage tag")),
    };

    let ro_count = r.u16()? as usize;
    if ro_count > MAX_STAGE_RO_DATA {
        return Err(CodeCacheError::LimitExceeded("ro_data count exceeds cap"));
    }
    let mut ro_data = r.alloc_vec(ro_count, 6)?;
    let mut total_bytes = 0usize;
    for _ in 0..ro_count {
        let align = r.u16()?;
        let data = r.bytes(MAX_STAGE_CODE_BYTES)?;
        total_bytes = total_bytes
            .checked_add(data.len())
            .ok_or(CodeCacheError::LimitExceeded("stage byte size overflow"))?;
        if total_bytes > MAX_STAGE_CODE_BYTES {
            return Err(CodeCacheError::LimitExceeded(
                "total stage bytes exceeds cap",
            ));
        }
        ro_data.push(SerializedRoData { align, bytes: data });
    }

    let func_count = r.u16()? as usize;
    if func_count == 0 || func_count > MAX_STAGE_FUNCS {
        return Err(CodeCacheError::LimitExceeded("func count invalid"));
    }
    let mut funcs = r.alloc_vec(func_count, 15)?;
    let mut total_relocs = 0usize;
    for _ in 0..func_count {
        let role = SerializedFuncRole::from_u8(r.u8()?)
            .ok_or(CodeCacheError::InvalidFormat("invalid func role"))?;
        let helper_id = r.u32()?;
        let align = r.u16()?;
        let code = r.bytes(MAX_STAGE_CODE_BYTES)?;
        total_bytes = total_bytes
            .checked_add(code.len())
            .ok_or(CodeCacheError::LimitExceeded("stage byte size overflow"))?;
        if total_bytes > MAX_STAGE_CODE_BYTES {
            return Err(CodeCacheError::LimitExceeded(
                "total stage bytes exceeds cap",
            ));
        }
        let rel_count = r.u32()? as usize;
        total_relocs = total_relocs
            .checked_add(rel_count)
            .ok_or(CodeCacheError::LimitExceeded("reloc count overflow"))?;
        if total_relocs > MAX_STAGE_RELOCS {
            return Err(CodeCacheError::LimitExceeded("total relocs exceeds cap"));
        }
        let mut relocs = r.alloc_vec(rel_count, 15)?;
        for _ in 0..rel_count {
            let kind = SerializedRelocKind::from_u8(r.u8()?)
                .ok_or(CodeCacheError::InvalidFormat("invalid reloc kind"))?;
            let offset = r.u32()?;
            let addend = r.i64()?;
            let target = match r.u8()? {
                0 => SerializedRelocTarget::LocalFunc(r.u16()?),
                1 => SerializedRelocTarget::LocalFuncOffset(r.u16()?, r.u32()?),
                2 => SerializedRelocTarget::LocalData(r.u16()?),
                3 => SerializedRelocTarget::RuntimeSym(r.u16()?),
                4 => {
                    let lc = SerializedLibCall::from_u8(r.u8()?)
                        .ok_or(CodeCacheError::InvalidFormat("invalid libcall"))?;
                    SerializedRelocTarget::LibCall(lc)
                }
                _ => return Err(CodeCacheError::InvalidFormat("invalid reloc target tag")),
            };
            relocs.push(SerializedReloc {
                kind,
                offset,
                addend,
                target,
            });
        }
        funcs.push(SerializedFunc {
            role,
            helper_id,
            align,
            code,
            relocs,
        });
    }

    if r.pos != bytes.len() {
        return Err(CodeCacheError::InvalidFormat("trailing bytes in stage"));
    }

    let stage = SerializedCompiledStage {
        shader_hash,
        entry_name,
        meta,
        ro_data,
        funcs,
    };
    validate_stage_before_relink(&stage)?;
    Ok(stage)
}

// ============================================================================
// Zero-Panic Relinker into `JitArenaPool`
// ============================================================================

struct RelinkedStage {
    lease: JitCodeLease,
    main_ptr: *const u8,
    fast_ptr: Option<*const u8>,
    fast_persp_ptr: Option<*const u8>,
}

#[cfg(not(feature = "hardened"))]
fn host_branch_protection() -> BranchProtection {
    #[cfg(target_arch = "aarch64")]
    {
        if let Ok(isa) = cached_native_isa("speed") {
            if isa
                .isa_flags()
                .iter()
                .any(|f| f.name == "use_bti" && f.as_bool() == Some(true))
            {
                return BranchProtection::BTI;
            }
        }
    }
    BranchProtection::None
}

fn validate_stage_before_relink(stage: &SerializedCompiledStage) -> Result<(), CodeCacheError> {
    let ps = host_page_size();
    let syms_len = all_runtime_symbols().len();
    let is_fragment = matches!(stage.meta, SerializedStageMeta::Fragment { .. });

    for ro in &stage.ro_data {
        let al = ro.align as usize;
        if al == 0 || !al.is_power_of_two() || al > ps {
            return Err(CodeCacheError::InvalidFormat("invalid ro_data alignment"));
        }
    }

    let mut main_count = 0usize;
    let mut fast_count = 0usize;
    let mut fast_persp_count = 0usize;

    for f in &stage.funcs {
        match f.role {
            SerializedFuncRole::Main => main_count += 1,
            SerializedFuncRole::Fast => {
                if !is_fragment {
                    return Err(CodeCacheError::InvalidFormat("Fast func on non-FS stage"));
                }
                fast_count += 1;
            }
            SerializedFuncRole::FastPersp => {
                if !is_fragment {
                    return Err(CodeCacheError::InvalidFormat(
                        "FastPersp func on non-FS stage",
                    ));
                }
                fast_persp_count += 1;
            }
            SerializedFuncRole::OutlinedHelper => {}
        }
        let al = f.align as usize;
        if al == 0 || !al.is_power_of_two() || al > ps {
            return Err(CodeCacheError::InvalidFormat("invalid func alignment"));
        }
        if f.code.is_empty() || f.code.len() > MAX_STAGE_CODE_BYTES {
            return Err(CodeCacheError::InvalidFormat("invalid func code len"));
        }
        #[cfg(target_arch = "aarch64")]
        if al < 4 || (f.code.len() & 3) != 0 {
            return Err(CodeCacheError::InvalidFormat(
                "aarch64 func alignment/length must be 4-byte aligned",
            ));
        }
        for rel in &f.relocs {
            if !rel.kind.is_supported_on_host() {
                return Err(CodeCacheError::UnsupportedReloc);
            }
            let off = rel.offset as usize;
            let width = rel.kind.patch_width();
            let end = off
                .checked_add(width)
                .ok_or(CodeCacheError::InvalidReloc("reloc offset overflow"))?;
            if end > f.code.len() {
                return Err(CodeCacheError::InvalidReloc("reloc out of code bounds"));
            }
            if rel.kind.needs_4byte_align() && (off & 3) != 0 {
                return Err(CodeCacheError::InvalidReloc(
                    "aarch64 reloc offset misaligned",
                ));
            }
            match rel.target {
                SerializedRelocTarget::LocalFunc(i) => {
                    if (i as usize) >= stage.funcs.len() {
                        return Err(CodeCacheError::InvalidReloc("LocalFunc out of bounds"));
                    }
                }
                SerializedRelocTarget::LocalFuncOffset(i, foff) => {
                    let Some(tf) = stage.funcs.get(i as usize) else {
                        return Err(CodeCacheError::InvalidReloc(
                            "LocalFuncOffset func out of bounds",
                        ));
                    };
                    if (foff as usize) >= tf.code.len() {
                        return Err(CodeCacheError::InvalidReloc(
                            "LocalFuncOffset offset out of bounds",
                        ));
                    }
                    if rel.kind == SerializedRelocKind::Arm64Call && (foff & 3) != 0 {
                        return Err(CodeCacheError::InvalidReloc(
                            "Arm64Call LocalFuncOffset misaligned",
                        ));
                    }
                }
                SerializedRelocTarget::LocalData(i) => {
                    if (i as usize) >= stage.ro_data.len() {
                        return Err(CodeCacheError::InvalidReloc("LocalData out of bounds"));
                    }
                }
                SerializedRelocTarget::RuntimeSym(i) => {
                    if (i as usize) >= syms_len {
                        return Err(CodeCacheError::InvalidReloc("RuntimeSym out of bounds"));
                    }
                }
                SerializedRelocTarget::LibCall(_) => {}
            }
        }
    }

    if main_count != 1 || fast_count > 1 || fast_persp_count > 1 {
        return Err(CodeCacheError::InvalidFormat(
            "unexpected Main/Fast/FastPersp func count",
        ));
    }
    Ok(())
}

fn relink_raw(
    arena: &Arc<JitArenaPool>,
    stage: &SerializedCompiledStage,
) -> Result<RelinkedStage, CodeCacheError> {
    #[cfg(feature = "hardened")]
    {
        let _ = (arena, stage);
        Err(CodeCacheError::InvalidFormat(
            "code cache relinking is disabled under --features hardened",
        ))
    }
    #[cfg(not(feature = "hardened"))]
    {
        validate_stage_before_relink(stage)?;
        let syms = all_runtime_symbols();
        let (mut provider, lease_rx) = arena.make_provider();

        // 1. Allocate and populate read-only data objects.
        let mut ro_ptrs: Vec<*mut u8> = Vec::with_capacity(stage.ro_data.len());
        for ro in &stage.ro_data {
            let alloc_sz = ro.bytes.len().max(1);
            let ptr = provider
                .allocate(alloc_sz, ro.align as u64, JITMemoryKind::ReadOnly)
                .map_err(|e| CodeCacheError::AllocationFailed(e.to_string()))?;
            if !ro.bytes.is_empty() {
                unsafe {
                    core::ptr::copy_nonoverlapping(ro.bytes.as_ptr(), ptr, ro.bytes.len());
                }
            }
            ro_ptrs.push(ptr);
        }

        // 2. Allocate and populate executable functions (with 8B-aligned veneer + GOT tail space).
        struct AllocFunc {
            ptr: *mut u8,
            code_len: usize,
            veneer_offset: usize,
            veneer_count: usize,
            got_count: usize,
            got_offset: usize,
        }
        let mut alloc_funcs: Vec<AllocFunc> = Vec::with_capacity(stage.funcs.len());
        for f in &stage.funcs {
            let mut veneer_count = 0usize;
            let mut got_count = 0usize;
            for rel in &f.relocs {
                if rel.kind.needs_veneer() {
                    veneer_count += 1;
                }
                if rel.kind.needs_got() {
                    got_count += 1;
                }
            }
            // Align AArch64 veneers to 8 bytes so `ldr x16, #8` at `veneer + 0` reads an
            // 8-byte aligned 64-bit literal at `veneer + 8`.
            let veneer_offset = if veneer_count > 0 {
                f.code
                    .len()
                    .checked_next_multiple_of(8)
                    .ok_or(CodeCacheError::LimitExceeded("veneer offset overflow"))?
            } else {
                f.code.len()
            };
            let after_veneers = if veneer_count > 0 {
                veneer_offset
                    .checked_add(
                        veneer_count
                            .checked_mul(VENEER_SIZE)
                            .ok_or(CodeCacheError::LimitExceeded("veneer size overflow"))?,
                    )
                    .ok_or(CodeCacheError::LimitExceeded("func alloc size overflow"))?
            } else {
                f.code.len()
            };
            let got_offset = after_veneers
                .checked_next_multiple_of(GOT_ENTRY_SIZE)
                .ok_or(CodeCacheError::LimitExceeded("GOT offset overflow"))?;
            let alloc_size = if got_count > 0 {
                got_offset
                    .checked_add(
                        got_count
                            .checked_mul(GOT_ENTRY_SIZE)
                            .ok_or(CodeCacheError::LimitExceeded("GOT size overflow"))?,
                    )
                    .ok_or(CodeCacheError::LimitExceeded("func alloc size overflow"))?
            } else {
                after_veneers
            };
            let func_align = (f.align as u64).max(if veneer_count > 0 || got_count > 0 {
                8
            } else {
                1
            });
            let ptr = provider
                .allocate(alloc_size, func_align, JITMemoryKind::Executable)
                .map_err(|e| CodeCacheError::AllocationFailed(e.to_string()))?;
            unsafe {
                core::ptr::copy_nonoverlapping(f.code.as_ptr(), ptr, f.code.len());
            }
            alloc_funcs.push(AllocFunc {
                ptr,
                code_len: f.code.len(),
                veneer_offset,
                veneer_count,
                got_count,
                got_offset,
            });
        }

        // 3. Apply relocations (zero panics; every arithmetic step checked).
        let resolve_target = |t: SerializedRelocTarget| -> Result<usize, CodeCacheError> {
            match t {
                SerializedRelocTarget::LocalFunc(i) => Ok(alloc_funcs[i as usize].ptr as usize),
                SerializedRelocTarget::LocalFuncOffset(i, off) => (alloc_funcs[i as usize].ptr
                    as usize)
                    .checked_add(off as usize)
                    .ok_or(CodeCacheError::InvalidReloc("func offset overflow")),
                SerializedRelocTarget::LocalData(i) => Ok(ro_ptrs[i as usize] as usize),
                SerializedRelocTarget::RuntimeSym(i) => Ok(syms[i as usize].1),
                SerializedRelocTarget::LibCall(lc) => Ok(lc.resolve_addr() as usize),
            }
        };

        for (fi, f) in stage.funcs.iter().enumerate() {
            let af = &alloc_funcs[fi];
            let mut next_veneer = 0usize;
            let mut next_got = 0usize;

            for rel in &f.relocs {
                let base = resolve_target(rel.target)?;
                let addend = isize::try_from(rel.addend)
                    .map_err(|_| CodeCacheError::InvalidReloc("addend out of isize"))?;
                let what = base
                    .checked_add_signed(addend)
                    .ok_or(CodeCacheError::InvalidReloc("reloc target overflow"))?;
                let at = unsafe { af.ptr.add(rel.offset as usize) };
                let at_addr = at as usize;

                match rel.kind {
                    SerializedRelocKind::Abs4 => {
                        let v = u32::try_from(what)
                            .map_err(|_| CodeCacheError::InvalidReloc("Abs4 overflow"))?;
                        unsafe { (at as *mut u32).write_unaligned(v) };
                    }
                    SerializedRelocKind::Abs8 => {
                        let v = u64::try_from(what)
                            .map_err(|_| CodeCacheError::InvalidReloc("Abs8 overflow"))?;
                        unsafe { (at as *mut u64).write_unaligned(v) };
                    }
                    SerializedRelocKind::X86PCRel4 => {
                        let delta = (what as isize)
                            .checked_sub(at_addr as isize)
                            .ok_or(CodeCacheError::InvalidReloc("X86PCRel4 delta overflow"))?;
                        let pcrel = i32::try_from(delta).map_err(|_| {
                            CodeCacheError::InvalidReloc("X86PCRel4 out of i32 range")
                        })?;
                        unsafe { (at as *mut i32).write_unaligned(pcrel) };
                    }
                    SerializedRelocKind::X86CallPCRel4 | SerializedRelocKind::X86CallPLTRel4 => {
                        let delta = (what as isize)
                            .checked_sub(at_addr as isize)
                            .ok_or(CodeCacheError::InvalidReloc("X86Call delta overflow"))?;
                        if let Ok(pcrel) = i32::try_from(delta) {
                            unsafe { (at as *mut i32).write_unaligned(pcrel) };
                        } else {
                            if next_veneer >= af.veneer_count {
                                return Err(CodeCacheError::InvalidReloc("veneer count exhausted"));
                            }
                            let veneer =
                                unsafe { af.ptr.add(af.veneer_offset + next_veneer * VENEER_SIZE) };
                            next_veneer += 1;
                            let target_addr = what
                                .checked_add(4)
                                .ok_or(CodeCacheError::InvalidReloc("x86 veneer target overflow"))?
                                as u64;
                            let v_delta = (veneer as isize)
                                .checked_sub(at_addr as isize)
                                .and_then(|d| d.checked_sub(4))
                                .ok_or(CodeCacheError::InvalidReloc("x86 veneer delta overflow"))?;
                            let pcrel = i32::try_from(v_delta).map_err(|_| {
                                CodeCacheError::InvalidReloc("x86 veneer unreachable")
                            })?;
                            unsafe {
                                core::ptr::copy_nonoverlapping(
                                    [0xffu8, 0x25, 0, 0, 0, 0].as_ptr(),
                                    veneer,
                                    6,
                                );
                                veneer.add(6).cast::<u64>().write_unaligned(target_addr);
                                (at as *mut i32).write_unaligned(pcrel);
                            }
                        }
                    }
                    SerializedRelocKind::X86GOTPCRel4 => {
                        let symbol_addr = what
                            .checked_add(4)
                            .ok_or(CodeCacheError::InvalidReloc("GOT symbol addr overflow"))?
                            as u64;
                        let is_rip_mov = rel.offset >= 3 && {
                            let insn = unsafe { at.cast_const().sub(3).cast::<[u8; 3]>().read() };
                            matches!(insn, [0x48..=0x4f, 0x8b, modrm] if modrm & 0xc7 == 0x05)
                        };
                        let direct_pcrel = (what as isize)
                            .checked_sub(at_addr as isize)
                            .and_then(|d| i32::try_from(d).ok());
                        match (is_rip_mov, direct_pcrel) {
                            (true, Some(pcrel)) => unsafe {
                                at.sub(2).write(0x8d); // mov -> lea relaxation
                                (at as *mut i32).write_unaligned(pcrel);
                            },
                            _ => {
                                if next_got >= af.got_count {
                                    return Err(CodeCacheError::InvalidReloc(
                                        "GOT count exhausted",
                                    ));
                                }
                                let entry = unsafe {
                                    af.ptr.add(af.got_offset + next_got * GOT_ENTRY_SIZE)
                                };
                                next_got += 1;
                                let g_delta = (entry as isize)
                                    .checked_sub(at_addr as isize)
                                    .and_then(|d| d.checked_sub(4))
                                    .ok_or(CodeCacheError::InvalidReloc("GOT delta overflow"))?;
                                let pcrel = i32::try_from(g_delta)
                                    .map_err(|_| CodeCacheError::InvalidReloc("GOT unreachable"))?;
                                unsafe {
                                    entry.cast::<u64>().write_unaligned(symbol_addr);
                                    (at as *mut i32).write_unaligned(pcrel);
                                }
                            }
                        }
                    }
                    SerializedRelocKind::Arm64Call => {
                        if (what & 3) != 0 {
                            return Err(CodeCacheError::InvalidReloc(
                                "Arm64Call target address misaligned",
                            ));
                        }
                        let iptr = at as *mut u32;
                        let diff = (what as isize).wrapping_sub(at_addr as isize) >> 2;
                        if (diff >> 25 == -1) || (diff >> 25 == 0) {
                            let imm26 = (diff as u32) & 0x03ff_ffff;
                            unsafe {
                                let inst = iptr.read_unaligned();
                                iptr.write_unaligned((inst & !0x03ff_ffff) | imm26);
                            }
                        } else {
                            if next_veneer >= af.veneer_count {
                                return Err(CodeCacheError::InvalidReloc("arm64 veneer exhausted"));
                            }
                            let veneer =
                                unsafe { af.ptr.add(af.veneer_offset + next_veneer * VENEER_SIZE) };
                            next_veneer += 1;
                            let v_diff = (veneer as isize).wrapping_sub(at_addr as isize) >> 2;
                            if !((v_diff >> 25 == -1) || (v_diff >> 25 == 0)) {
                                return Err(CodeCacheError::InvalidReloc(
                                    "arm64 veneer unreachable",
                                ));
                            }
                            let imm26 = (v_diff as u32) & 0x03ff_ffff;
                            unsafe {
                                veneer.cast::<u32>().write_unaligned(0x5800_0050); // ldr x16, #8
                                veneer.add(4).cast::<u32>().write_unaligned(0xd61f_0200); // br x16
                                veneer.add(8).cast::<u64>().write_unaligned(what as u64);
                                let inst = iptr.read_unaligned();
                                iptr.write_unaligned((inst & !0x03ff_ffff) | imm26);
                            }
                        }
                    }
                    SerializedRelocKind::Aarch64AdrPrelPgHi21 => {
                        let what_page = (what as i128) & !0xfff;
                        let at_page = (at_addr as i128) & !0xfff;
                        let page_diff = (what_page - at_page) >> 12;
                        if !(-(1i128 << 20)..(1i128 << 20)).contains(&page_diff) {
                            return Err(CodeCacheError::InvalidReloc(
                                "Aarch64AdrPrelPgHi21 out of ±4 GiB range",
                            ));
                        }
                        let hi21 = (page_diff as i32) as u32;
                        let lo = (hi21 & 0x3) << 29;
                        let hi = (hi21 & 0x1f_fffc) << 3;
                        const ADRP_IMM_MASK: u32 = (0x3u32 << 29) | (0x7_ffffu32 << 5);
                        let iptr = at as *mut u32;
                        unsafe {
                            let inst = iptr.read_unaligned();
                            iptr.write_unaligned((inst & !ADRP_IMM_MASK) | lo | hi);
                        }
                    }
                    SerializedRelocKind::Aarch64AddAbsLo12Nc => {
                        let imm12 = ((what as u32) & 0xfff) << 10;
                        const ADD_IMM12_MASK: u32 = 0xfffu32 << 10;
                        let iptr = at as *mut u32;
                        unsafe {
                            let inst = iptr.read_unaligned();
                            iptr.write_unaligned((inst & !ADD_IMM12_MASK) | imm12);
                        }
                    }
                }
            }
        }

        // 4. Finalize W^X permissions, flush AArch64 icache + membarrier, and acquire `JitCodeLease`.
        provider
            .finalize(host_branch_protection())
            .map_err(|e| CodeCacheError::FinalizeFailed(e.to_string()))?;
        drop(provider);
        let lease = lease_rx.take(arena);

        let mut main_ptr = core::ptr::null();
        let mut fast_ptr = None;
        let mut fast_persp_ptr = None;
        let perf_tag = if perf_map_enabled() {
            let h = u64::from_le_bytes(stage.shader_hash[..8].try_into().unwrap());
            let st = match stage.meta {
                SerializedStageMeta::Compute { .. } => "cs",
                SerializedStageMeta::Vertex { .. } => "vs",
                SerializedStageMeta::Geometry { .. } => "gs",
                SerializedStageMeta::Fragment { .. } => "fs",
            };
            Some(format!("vrooom_{st}_{h:016x}_{}", stage.entry_name))
        } else {
            None
        };

        for (f, af) in stage.funcs.iter().zip(alloc_funcs.iter()) {
            let p = af.ptr as *const u8;
            match f.role {
                SerializedFuncRole::Main => {
                    main_ptr = p;
                    if let Some(ref tag) = perf_tag {
                        record_perf_map_symbol(p, af.code_len, tag);
                    }
                }
                SerializedFuncRole::Fast => {
                    fast_ptr = Some(p);
                    if let Some(ref tag) = perf_tag {
                        record_perf_map_symbol(p, af.code_len, &format!("{tag}_fast"));
                    }
                }
                SerializedFuncRole::FastPersp => {
                    fast_persp_ptr = Some(p);
                    if let Some(ref tag) = perf_tag {
                        record_perf_map_symbol(p, af.code_len, &format!("{tag}_fast_persp"));
                    }
                }
                SerializedFuncRole::OutlinedHelper => {
                    if let Some(ref tag) = perf_tag {
                        record_perf_map_symbol(p, af.code_len, &format!("{tag}_h{}", f.helper_id));
                    }
                }
            }
        }

        arena.record_pipeline_cache_relink();
        Ok(RelinkedStage {
            lease,
            main_ptr,
            fast_ptr,
            fast_persp_ptr,
        })
    }
}

/// Relink a cached compute stage directly into `arena`, bypassing Cranelift completely.
pub fn relink_compute_shader(
    arena: &Arc<JitArenaPool>,
    stage: &Arc<SerializedCompiledStage>,
) -> Result<CompiledComputeShader, CodeCacheError> {
    let SerializedStageMeta::Compute {
        local_size,
        subgroup_size,
        has_control_barrier,
        has_cross_strip_subgroup_ops,
        has_mem_writes,
        workgroup_mem_bytes,
        spill_frame_bytes,
        ref sample_sites,
    } = stage.meta
    else {
        return Err(CodeCacheError::StageMismatch);
    };
    let rel = relink_raw(arena, stage)?;
    let entry_fn: ComputeWaveFn = unsafe { core::mem::transmute(rel.main_ptr) };
    Ok(CompiledComputeShader::from_relinked(
        rel.lease,
        entry_fn,
        local_size,
        subgroup_size,
        has_control_barrier,
        has_cross_strip_subgroup_ops,
        has_mem_writes,
        workgroup_mem_bytes,
        spill_frame_bytes as usize,
        sample_sites.clone(),
        Some(Arc::clone(stage)),
    ))
}

/// Relink a cached vertex stage directly into `arena`.
pub fn relink_vertex_shader(
    arena: &Arc<JitArenaPool>,
    stage: &Arc<SerializedCompiledStage>,
) -> Result<CompiledVertexShader, CodeCacheError> {
    let SerializedStageMeta::Vertex {
        output_varying_scalars,
        clip_distance_count,
        cull_distance_count,
        uses_instance_index,
        writes_viewport_index,
        writes_layer,
        has_mem_writes,
        input_loc_mask,
        input_int_loc_mask,
        ref xfb,
        ref sample_sites,
    } = stage.meta
    else {
        return Err(CodeCacheError::StageMismatch);
    };
    let rel = relink_raw(arena, stage)?;
    let entry_fn: VertexWaveFn = unsafe { core::mem::transmute(rel.main_ptr) };
    Ok(CompiledVertexShader::from_relinked(
        rel.lease,
        entry_fn,
        output_varying_scalars as usize,
        clip_distance_count as usize,
        cull_distance_count as usize,
        uses_instance_index,
        writes_viewport_index,
        writes_layer,
        has_mem_writes,
        input_loc_mask,
        input_int_loc_mask,
        xfb.clone(),
        sample_sites.clone(),
        Some(Arc::clone(stage)),
    ))
}

/// Relink a cached geometry stage directly into `arena`.
pub fn relink_geometry_shader(
    arena: &Arc<JitArenaPool>,
    stage: &Arc<SerializedCompiledStage>,
) -> Result<CompiledGeometryShader, CodeCacheError> {
    let SerializedStageMeta::Geometry {
        input_topology,
        output_topology,
        max_vertices,
        invocations,
        output_varying_scalars,
        clip_distance_count,
        cull_distance_count,
        writes_prim_id,
        writes_layer,
        writes_viewport_index,
        has_mem_writes,
        ref xfb,
        ref sample_sites,
    } = stage.meta
    else {
        return Err(CodeCacheError::StageMismatch);
    };
    let rel = relink_raw(arena, stage)?;
    let entry_fn: GeometryWaveFn = unsafe { core::mem::transmute(rel.main_ptr) };
    Ok(CompiledGeometryShader::from_relinked(
        rel.lease,
        entry_fn,
        input_topology,
        output_topology,
        max_vertices,
        invocations,
        output_varying_scalars as usize,
        clip_distance_count as usize,
        cull_distance_count as usize,
        writes_prim_id,
        writes_layer,
        writes_viewport_index,
        has_mem_writes,
        xfb.clone(),
        sample_sites.clone(),
        Some(Arc::clone(stage)),
    ))
}

/// Relink a cached fragment stage (including `_fast` and `_fast_persp` variants) into `arena`.
pub fn relink_fragment_shader(
    arena: &Arc<JitArenaPool>,
    stage: &Arc<SerializedCompiledStage>,
) -> Result<CompiledFragmentShader, CodeCacheError> {
    let SerializedStageMeta::Fragment {
        fast_color_source,
        input_varying_scalars,
        uses_discard,
        writes_depth,
        uses_frag_coord,
        uses_sample_id,
        sample_id_only_for_subpass_load,
        uses_sample_pos,
        uses_sample_mask_in,
        writes_sample_mask,
        writes_stencil_ref,
        uses_sample_interp,
        uses_centroid_interp,
        uses_subgroup_ops,
        reads_helper_invocation,
        has_mem_writes,
        early_fragment_tests,
        flat_varying_mask,
        nopersp_varying_mask,
        color_output_mask,
        full_color_output_mask,
        writes_dual_src,
        full_dual_src_output,
        ref sample_sites,
    } = stage.meta
    else {
        return Err(CodeCacheError::StageMismatch);
    };
    let rel = relink_raw(arena, stage)?;
    let entry_fn: FragmentWaveFn = unsafe { core::mem::transmute(rel.main_ptr) };
    let fast_fn: Option<FragmentWaveFn> = rel.fast_ptr.map(|p| unsafe { core::mem::transmute(p) });
    let fast_persp_fn: Option<FragmentWaveFn> = rel
        .fast_persp_ptr
        .map(|p| unsafe { core::mem::transmute(p) });
    Ok(CompiledFragmentShader::from_relinked(
        rel.lease,
        entry_fn,
        fast_fn,
        fast_persp_fn,
        fast_color_source,
        input_varying_scalars as usize,
        uses_discard,
        writes_depth,
        uses_frag_coord,
        uses_sample_id,
        sample_id_only_for_subpass_load,
        uses_sample_pos,
        uses_sample_mask_in,
        writes_sample_mask,
        writes_stencil_ref,
        uses_sample_interp,
        uses_centroid_interp,
        uses_subgroup_ops,
        reads_helper_invocation,
        has_mem_writes,
        early_fragment_tests,
        flat_varying_mask,
        nopersp_varying_mask,
        color_output_mask,
        full_color_output_mask,
        writes_dual_src,
        full_dual_src_output,
        sample_sites.clone(),
        Some(Arc::clone(stage)),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(not(feature = "hardened"))]
    use crate::runtime::{DescriptorBufferBinding, DescriptorTable};
    #[cfg(not(feature = "hardened"))]
    use std::process::Command;

    #[cfg(not(feature = "hardened"))]
    fn compile_glsl_to_spirv(stage: &str, src: &str) -> Vec<u32> {
        use std::sync::atomic::{AtomicU64, Ordering};
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let id = SEQ.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let src_path = format!("/tmp/vrooom_cc_test_{pid}_{id}.{stage}");
        let spv_path = format!("/tmp/vrooom_cc_test_{pid}_{id}.{stage}.spv");
        std::fs::write(&src_path, src).expect("write test glsl");
        let out = Command::new("glslangValidator")
            .args([
                "-V",
                "--target-env",
                "vulkan1.2",
                "-o",
                &spv_path,
                &src_path,
            ])
            .output()
            .expect("invoke glslangValidator");
        let _ = std::fs::remove_file(&src_path);
        assert!(
            out.status.success(),
            "glslangValidator failed:\n{}\n{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr),
        );
        let bytes = std::fs::read(&spv_path).expect("read spv");
        let _ = std::fs::remove_file(&spv_path);
        bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| u32::from_le_bytes(c))
            .collect()
    }

    #[test]
    fn fingerprint_changes_on_any_axis() {
        let base = compute_fingerprint_inner(1, 1, false, false, false, false, "");
        assert_ne!(
            base,
            compute_fingerprint_inner(2, 1, false, false, false, false, "")
        );
        assert_ne!(
            base,
            compute_fingerprint_inner(1, 2, false, false, false, false, "")
        );
        assert_ne!(
            base,
            compute_fingerprint_inner(1, 1, true, false, false, false, "")
        );
        assert_ne!(
            base,
            compute_fingerprint_inner(1, 1, false, true, false, false, "")
        );
        assert_ne!(
            base,
            compute_fingerprint_inner(1, 1, false, false, true, false, "")
        );
        assert_ne!(
            base,
            compute_fingerprint_inner(1, 1, false, false, false, true, "")
        );
        assert_ne!(
            base,
            compute_fingerprint_inner(1, 1, false, false, false, false, "isa-diff")
        );
        assert_eq!(&code_cache_fingerprint()[..16], &pipeline_cache_uuid());
    }

    #[cfg(not(feature = "hardened"))]
    #[test]
    fn compute_and_fragment_relink_matches_fresh_jit_and_rejects_corruption() {
        // Compute shader with outlined helper, runtime helper call (`sinh`), jump-table switch,
        // and loop-hoisted vconsts (exercises LocalFunc, LocalData, LocalFuncOffset, RuntimeSym).
        let cs_spv = compile_glsl_to_spirv(
            "comp",
            r#"#version 450
            layout(local_size_x = 16) in;
            layout(set = 0, binding = 0) buffer Out { float data[]; };
            layout(push_constant) uniform PC { int mode; float scale; } pc;
            float helper_fn(float x) {
                float a = sinh(x * 0.125) + 0.375;
                for (int i = 0; i < 6; i++) {
                    a = a * 1.07 + 0.13 + sin(a * 0.5) * 0.03;
                }
                return a;
            }
            void main() {
                uint idx = gl_GlobalInvocationID.x;
                float x = float(idx) * pc.scale;
                float r = helper_fn(x) + helper_fn(x + 0.5) + helper_fn(x + 1.0);
                switch (pc.mode) {
                    case 0: r += 1.0; break;
                    case 1: r += 2.5; break;
                    case 2: r += 4.25; break;
                    case 3: r += 8.75; break;
                    default: r += 0.5; break;
                }
                data[idx] = r;
            }"#,
        );

        let arena1 = JitArenaPool::new();
        let compiled = crate::compile_compute_shader_in_arena(
            &arena1,
            &cs_spv,
            "main",
            &HashMap::new(),
            &[],
            4,
        )
        .expect("compile cs");
        let ser = compiled
            .serialized_stage()
            .expect("serialized stage captured on non-hardened build");
        assert!(
            !ser.funcs.is_empty(),
            "expected at least one serialized func"
        );

        let wire = encode_stage(&ser);
        let decoded = Arc::new(decode_stage(&wire).expect("decode stage"));

        // Relink into a completely separate arena (fresh slabs, fresh VA addresses!).
        let arena2 = JitArenaPool::new();
        assert_eq!(arena2.stats().pipeline_cache_relinks, 0);
        let relinked = relink_compute_shader(&arena2, &decoded).expect("relink cs");
        assert_eq!(arena2.stats().pipeline_cache_relinks, 1);

        let run_cs = |shader: &CompiledComputeShader| -> [f32; 16] {
            let mut out = [0.0f32; 16];
            let mut pc = [0u8; 8];
            pc[0..4].copy_from_slice(&2i32.to_le_bytes());
            pc[4..8].copy_from_slice(&0.25f32.to_le_bytes());
            let mut desc = DescriptorTable::default();
            desc.buffers[0][0] = DescriptorBufferBinding {
                ptr: out.as_mut_ptr() as *mut u8,
                size: core::mem::size_of_val(&out) as u64,
            };
            let mut ctx = ComputeWaveContext {
                wave_width: 16,
                local_linear_base: 0,
                exec_mask: 0xFFFF,
                workgroup_id: [0, 0, 0],
                _pad0: 0,
                num_workgroups: [1, 1, 1],
                _pad1: 0,
                local_size: [16, 1, 1],
                _pad2: 0,
                descriptors: &desc,
                push_constants: pc.as_ptr(),
                push_constants_size: pc.len() as u32,
                resume_phase: 0,
                workgroup_mem: core::ptr::null_mut(),
                workgroup_mem_size: 0,
                spill_stride: 0,
                spill_ptr: core::ptr::null_mut(),
                sg_scratch_write: core::ptr::null_mut(),
                sg_scratch_read: core::ptr::null(),
            };
            unsafe {
                (shader.entry_fn)(&mut ctx);
            }
            out
        };

        let ref_out = run_cs(&compiled);
        let rel_out = run_cs(&relinked);
        for i in 0..16 {
            assert_eq!(
                ref_out[i].to_bits(),
                rel_out[i].to_bits(),
                "lane {i} mismatch: ref={} rel={}",
                ref_out[i],
                rel_out[i]
            );
        }

        // Corruption / bounds checks: out-of-bounds reloc offset & target index must Err, never panic.
        let mut bad_off = (*decoded).clone();
        let bad_len = bad_off.funcs[0].code.len() as u32;
        bad_off.funcs[0].relocs.push(SerializedReloc {
            kind: SerializedRelocKind::Abs8,
            offset: bad_len,
            addend: 0,
            target: SerializedRelocTarget::LocalFunc(0),
        });
        assert!(relink_compute_shader(&arena2, &Arc::new(bad_off)).is_err());

        let mut bad_sym = (*decoded).clone();
        bad_sym.funcs[0].relocs.push(SerializedReloc {
            kind: SerializedRelocKind::Abs8,
            offset: 0,
            addend: 0,
            target: SerializedRelocTarget::RuntimeSym(u16::MAX),
        });
        assert!(relink_compute_shader(&arena2, &Arc::new(bad_sym)).is_err());

        // Truncated wire bytes must return Err cleanly.
        for cut in [0, 1, 16, wire.len() / 2, wire.len() - 1] {
            assert!(decode_stage(&wire[..cut]).is_err());
        }

        // Fragment shader with `_fast` + `_fast_persp` variants also round-trips cleanly.
        let fs_spv = compile_glsl_to_spirv(
            "frag",
            r#"#version 450
            layout(location = 0) in vec4 vCol;
            layout(location = 0) out vec4 outCol;
            void main() {
                outCol = vCol * vec4(0.5, 0.75, 1.0, 1.0) + vec4(0.1, 0.2, 0.3, 0.0);
            }"#,
        );
        let compiled_fs =
            crate::compile_fragment_shader_in_arena(&arena1, &fs_spv, "main", &HashMap::new(), &[])
                .expect("compile fs");
        let fs_ser = compiled_fs.serialized_stage().expect("fs serialized");
        let fs_dec = Arc::new(decode_stage(&encode_stage(&fs_ser)).expect("decode fs"));
        let rel_fs = relink_fragment_shader(&arena2, &fs_dec).expect("relink fs");
        assert_eq!(
            compiled_fs.fast_affine_nodepth_fn.is_some(),
            rel_fs.fast_affine_nodepth_fn.is_some()
        );
        assert_eq!(
            compiled_fs.fast_persp_nodepth_fn.is_some(),
            rel_fs.fast_persp_nodepth_fn.is_some()
        );
        assert_eq!(compiled_fs.fast_color_source, rel_fs.fast_color_source);

        // Regression test: serialized machine code must NEVER embed raw process-local ASLR
        // addresses of static sentinel pages/directories (ZERO_UBO_PAGE, EMPTY_*_PAGE/DIR).
        // Every reference must go through `SerializedRelocTarget::RuntimeSym` so cached
        // VkPipelineCache blobs relink cleanly in subsequent processes under ASLR.
        let sentinel_addrs: [usize; 7] = [
            crate::compiler::ZERO_UBO_PAGE.0.as_ptr() as usize,
            vrooom_tex::abi::EMPTY_BUF_PAGE.as_ptr() as usize,
            vrooom_tex::abi::EMPTY_BUF_DIR.as_ptr() as usize,
            vrooom_tex::abi::EMPTY_IMG_PAGE.as_ptr() as usize,
            vrooom_tex::abi::EMPTY_IMG_DIR.as_ptr() as usize,
            vrooom_tex::abi::EMPTY_SAMP_PAGE.as_ptr() as usize,
            vrooom_tex::abi::EMPTY_SAMP_DIR.as_ptr() as usize,
        ];
        let mut saw_runtime_data_reloc = false;
        for f in &decoded.funcs {
            for &addr in &sentinel_addrs {
                let needle = (addr as u64).to_le_bytes();
                assert!(
                    !f.code.windows(8).any(|w| w == needle),
                    "raw process address 0x{addr:x} leaked into serialized JIT machine code!"
                );
            }
            for r in &f.relocs {
                if let SerializedRelocTarget::RuntimeSym(idx) = r.target {
                    let sym_name = all_runtime_symbols()[idx as usize].0;
                    if sym_name.starts_with("vrooom_zero_ubo_")
                        || sym_name.starts_with("vrooom_empty_")
                    {
                        saw_runtime_data_reloc = true;
                    }
                }
            }
        }
        assert!(
            saw_runtime_data_reloc,
            "expected at least one RuntimeSym data relocation for sentinel page/dir"
        );
    }

    #[cfg(feature = "hardened")]
    #[test]
    fn hardened_mode_refuses_relinking_serialized_code() {
        let arena = JitArenaPool::new();
        let stage = Arc::new(SerializedCompiledStage {
            shader_hash: [0u8; 32],
            entry_name: "main".into(),
            meta: SerializedStageMeta::Compute {
                local_size: [1, 1, 1],
                subgroup_size: 4,
                has_control_barrier: false,
                has_cross_strip_subgroup_ops: false,
                has_mem_writes: false,
                workgroup_mem_bytes: 0,
                spill_frame_bytes: 0,
                sample_sites: Vec::new(),
            },
            ro_data: Vec::new(),
            funcs: vec![SerializedFunc {
                role: SerializedFuncRole::Main,
                helper_id: 0,
                align: 16,
                code: vec![0xC3],
                relocs: Vec::new(),
            }],
        });
        assert!(relink_compute_shader(&arena, &stage).is_err());
    }

    #[test]
    fn encoded_len_matches_encode_stage_limits_and_malformed_counts_rejected() {
        let base_func = SerializedFunc {
            role: SerializedFuncRole::Main,
            helper_id: 0,
            align: 16,
            code: vec![0x90, 0x90, 0x90, 0xC3],
            relocs: Vec::new(),
        };
        let stages = [
            SerializedCompiledStage {
                shader_hash: [0x11; 32],
                entry_name: "comp_main".into(),
                meta: SerializedStageMeta::Compute {
                    local_size: [8, 1, 1],
                    subgroup_size: 4,
                    has_control_barrier: true,
                    has_cross_strip_subgroup_ops: false,
                    has_mem_writes: true,
                    workgroup_mem_bytes: 256,
                    spill_frame_bytes: 64,
                    sample_sites: Vec::new(),
                },
                ro_data: vec![SerializedRoData {
                    align: 16,
                    bytes: vec![1, 2, 3, 4],
                }],
                funcs: vec![base_func.clone()],
            },
            SerializedCompiledStage {
                shader_hash: [0x22; 32],
                entry_name: "vert_main".into(),
                meta: SerializedStageMeta::Vertex {
                    // P1 #16: 144 varying scalars (MAX_VARYING_SCALARS) must decode cleanly!
                    output_varying_scalars: vrooom_rast::MAX_VARYING_SCALARS as u16,
                    clip_distance_count: 8,
                    cull_distance_count: 8,
                    uses_instance_index: true,
                    writes_viewport_index: false,
                    writes_layer: true,
                    has_mem_writes: false,
                    input_loc_mask: 0x3,
                    input_int_loc_mask: 0x1,
                    xfb: XfbLayout::default(),
                    sample_sites: Vec::new(),
                },
                ro_data: Vec::new(),
                funcs: vec![base_func.clone()],
            },
            SerializedCompiledStage {
                shader_hash: [0x33; 32],
                entry_name: "geom_main".into(),
                meta: SerializedStageMeta::Geometry {
                    input_topology: GeomInputTopology::Triangles,
                    output_topology: GeomOutputTopology::TriangleStrip,
                    max_vertices: vrooom_spirv::MAX_GEOMETRY_OUTPUT_VERTICES,
                    // P1 #16: 128 invocations (MAX_GEOMETRY_INVOCATIONS) must decode cleanly!
                    invocations: vrooom_spirv::MAX_GEOMETRY_INVOCATIONS,
                    output_varying_scalars: vrooom_rast::MAX_VARYING_SCALARS as u16,
                    clip_distance_count: 4,
                    cull_distance_count: 4,
                    writes_prim_id: true,
                    writes_layer: false,
                    writes_viewport_index: false,
                    has_mem_writes: false,
                    xfb: XfbLayout::default(),
                    sample_sites: Vec::new(),
                },
                ro_data: Vec::new(),
                funcs: vec![base_func.clone()],
            },
            SerializedCompiledStage {
                shader_hash: [0x44; 32],
                entry_name: "frag_main".into(),
                meta: SerializedStageMeta::Fragment {
                    fast_color_source: Some(FastColorSource::Varying {
                        slots: [Some(0), Some(1), Some(2), Some(3)],
                        fallback: [0.0, 0.0, 0.0, 1.0],
                        flat_mask: 0,
                        nopersp_mask: 0,
                    }),
                    input_varying_scalars: vrooom_rast::MAX_VARYING_SCALARS as u16,
                    uses_discard: false,
                    writes_depth: true,
                    uses_frag_coord: true,
                    uses_sample_id: false,
                    sample_id_only_for_subpass_load: false,
                    uses_sample_pos: false,
                    uses_sample_mask_in: false,
                    writes_sample_mask: false,
                    writes_stencil_ref: false,
                    uses_sample_interp: false,
                    uses_centroid_interp: false,
                    uses_subgroup_ops: false,
                    reads_helper_invocation: false,
                    has_mem_writes: false,
                    early_fragment_tests: true,
                    flat_varying_mask: 0x5,
                    nopersp_varying_mask: 0xA,
                    color_output_mask: 0x3,
                    full_color_output_mask: 0x1,
                    writes_dual_src: false,
                    full_dual_src_output: false,
                    sample_sites: Vec::new(),
                },
                ro_data: Vec::new(),
                funcs: vec![base_func],
            },
        ];

        for st in &stages {
            let wire = encode_stage(st);
            assert_eq!(
                st.encoded_len(),
                wire.len(),
                "P1 #17: encoded_len mismatch for stage {}",
                st.entry_name
            );
            let dec = decode_stage(&wire)
                .unwrap_or_else(|e| panic!("decode_stage failed for {}: {e:?}", st.entry_name));
            assert_eq!(dec.entry_name, st.entry_name);
        }

        // P1 #16: GS exceeding MAX_GEOMETRY_OUTPUT_VERTICES must be rejected cleanly.
        let mut bad_gs = stages[2].clone();
        if let SerializedStageMeta::Geometry { max_vertices, .. } = &mut bad_gs.meta {
            *max_vertices = vrooom_spirv::MAX_GEOMETRY_OUTPUT_VERTICES + 1;
        }
        assert!(decode_stage(&encode_stage(&bad_gs)).is_err());

        // P2: Inflated `ro_data` / `funcs` length in a tiny truncated wire buffer must return
        // `Err(CodeCacheError::Truncated)` without OOM-panicking in `Vec::with_capacity`.
        let mut empty_cs = stages[0].clone();
        empty_cs.ro_data.clear();
        empty_cs.funcs.clear();
        let mut bogus = encode_stage(&empty_cs);
        // Trailing bytes are `ro_data_len (u16 = 0)` + `funcs_len (u16 = 0)` (4 bytes total).
        // Replace with `ro_data_len = 64` and zero trailing bytes so `alloc_vec` catches count > rem.
        let cut = bogus.len() - 4;
        bogus.truncate(cut);
        bogus.extend_from_slice(&64u16.to_le_bytes());
        assert_eq!(decode_stage(&bogus).unwrap_err(), CodeCacheError::Truncated);
    }
}
