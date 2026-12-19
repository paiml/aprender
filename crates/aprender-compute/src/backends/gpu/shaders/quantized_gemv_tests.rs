//! MHW-WGPU-02 unit tests: dual subgroup / workgroup WGSL selection for Q4_K and Q8_0.

use super::WgpuSubgroupCapability;

#[test]
fn mhw_wgpu_02_subgroup_shader_selection() {
    let sg = WgpuSubgroupCapability::from_supported(true);
    let wg = WgpuSubgroupCapability::from_supported(false);

    assert!(sg.q4k_gemv_wgsl().contains("enable subgroups;"));
    assert!(sg.q4k_gemv_wgsl().contains("subgroupAdd"));
    assert!(sg.q4k_gemv_wgsl().contains("fn f16_to_f32("));
    assert!(sg.q4k_gemv_wgsl().contains("if (sg_lid == 0u)"));
    assert!(!wg.q4k_gemv_wgsl().contains("enable subgroups;"));
    assert!(wg.q4k_gemv_wgsl().contains("var<workgroup> sdata"));

    assert!(sg.q8_0_gemv_wgsl().contains("enable subgroups;"));
    assert!(sg.q8_0_gemv_wgsl().contains("subgroupAdd"));
    assert!(sg.q8_0_gemv_wgsl().contains("fn f16_to_f32("));
    assert!(sg.q8_0_gemv_wgsl().contains("if (sg_lid == 0u)"));
    assert!(!wg.q8_0_gemv_wgsl().contains("enable subgroups;"));
    assert!(wg.q8_0_gemv_wgsl().contains("fn f16_to_f32("));
    assert!(wg.q8_0_gemv_wgsl().contains("var<workgroup> sdata"));
}

#[test]
fn mhw_wgpu_02_q8_0_block_stride_matches_gguf_spec() {
    let sg = WgpuSubgroupCapability::from_supported(true);
    let wg = WgpuSubgroupCapability::from_supported(false);
    // Q8_0 block = 2 bytes f16 scale + 32 bytes i8 = 34 bytes
    assert!(sg.q8_0_gemv_wgsl().contains("34u"));
    assert!(wg.q8_0_gemv_wgsl().contains("34u"));
    // WebGPU allows subgroup_size == 4 -> 256 / 4 = 64 partials; array<f32, 32> would overflow
    assert!(sg.q4k_gemv_wgsl().contains("sg_partials: array<f32, 64>"));
    assert!(!sg.q4k_gemv_wgsl().contains("sg_partials: array<f32, 32>"));
    assert!(sg.q8_0_gemv_wgsl().contains("sg_partials: array<f32, 64>"));
    assert!(!sg.q8_0_gemv_wgsl().contains("sg_partials: array<f32, 32>"));
}
