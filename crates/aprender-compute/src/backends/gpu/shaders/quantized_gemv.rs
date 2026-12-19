//! MHW-WGPU-02: Dual subgroup / workgroup-fallback WGSL GEMV kernels for `Q4_K` and `Q8_0`.
//!
//! Probes `adapter.features().contains(wgpu::Features::SUBGROUP)` and selects the
//! `enable subgroups;` (`subgroupAdd`) shader when supported, falling back to portable
//! `var<workgroup>` tree reduction otherwise.

/// Subgroup reduction capability detected on a `wgpu::Adapter`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WgpuSubgroupCapability {
    /// True when the adapter advertises `wgpu::Features::SUBGROUP`.
    pub supported: bool,
}

impl WgpuSubgroupCapability {
    /// Probe a live `wgpu::Adapter` for `Features::SUBGROUP`.
    #[must_use]
    pub fn from_adapter(adapter: &wgpu::Adapter) -> Self {
        Self { supported: adapter.features().contains(wgpu::Features::SUBGROUP) }
    }

    /// Construct from a boolean (pure-CPU tests and offline planners).
    #[must_use]
    pub const fn from_supported(supported: bool) -> Self {
        Self { supported }
    }

    /// Build the `Q4_K` GEMV WGSL source matching adapter capability.
    #[must_use]
    pub fn q4k_gemv_wgsl(self) -> String {
        if self.supported {
            format!("enable subgroups;\n{WGSL_F16_HELPER}{Q4K_SUBGROUP_BODY}")
        } else {
            super::Q4K_GEMV_SHADER.to_string()
        }
    }

    /// Build the `Q8_0` GEMV WGSL source matching adapter capability.
    #[must_use]
    pub fn q8_0_gemv_wgsl(self) -> String {
        if self.supported {
            format!("enable subgroups;\n{WGSL_F16_HELPER}{Q8_0_COMMON}{Q8_0_SUBGROUP_MAIN}")
        } else {
            format!("{WGSL_F16_HELPER}{Q8_0_COMMON}{Q8_0_WORKGROUP_MAIN}")
        }
    }
}

const WGSL_F16_HELPER: &str = r#"
fn f16_to_f32(lo: u32, hi: u32) -> f32 {
    let bits = lo | (hi << 8u);
    let sign = (bits >> 15u) & 1u;
    let exp = (bits >> 10u) & 0x1Fu;
    let man = bits & 0x3FFu;
    let out = sign << 31u;
    if (exp == 0u) {
        if (man == 0u) { return bitcast<f32>(out); }
        var m = man; var e = 0i;
        while ((m & 0x400u) == 0u) { m = m << 1u; e -= 1i; }
        return bitcast<f32>(out | (u32(113 + e) << 23u) | ((m & 0x3FFu) << 13u));
    }
    if (exp == 31u) { return bitcast<f32>(out | (0xFFu << 23u) | (man << 13u)); }
    return bitcast<f32>(out | ((exp + 112u) << 23u) | (man << 13u));
}
"#;

const Q4K_SUBGROUP_BODY: &str = r#"
@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read> w_q4k: array<u32>;
@group(0) @binding(2) var<storage, read_write> y: array<f32>;
struct Q4kParams { n: u32, k: u32, num_superblocks: u32, _pad: u32 }
@group(0) @binding(3) var<uniform> params: Q4kParams;
var<workgroup> sg_partials: array<f32, 64>;
fn read_u8(base: u32, off: u32) -> u32 { return (w_q4k[base + off / 4u] >> ((off % 4u) * 8u)) & 0xFFu; }
@compute @workgroup_size(256)
fn main(
    @builtin(workgroup_id) wg_id: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(subgroup_invocation_id) sg_lid: u32, @builtin(subgroup_size) sg_size: u32,
) {
    let row = wg_id.x; if (row >= params.n) { return; }
    let tid = lid.x; let row_base = row * params.num_superblocks * 36u;
    var acc: f32 = 0.0;
    for (var sb = tid; sb < params.num_superblocks; sb += 256u) {
        let base = row_base + sb * 36u; let x_off = sb * 256u;
        let d = f16_to_f32(read_u8(base, 0u), read_u8(base, 1u));
        let dmin = f16_to_f32(read_u8(base, 2u), read_u8(base, 3u));
        var sc: array<f32, 8>; var mn: array<f32, 8>;
        for (var j = 0u; j < 4u; j++) {
            let sj = read_u8(base, 4u + j); let mj = read_u8(base, 8u + j); let hj = read_u8(base, 12u + j);
            sc[j] = f32(sj & 0x3Fu); mn[j] = f32(mj & 0x3Fu);
            sc[j + 4u] = f32((hj & 0x0Fu) | ((sj >> 6u) << 4u));
            mn[j + 4u] = f32((hj >> 4u) | ((mj >> 6u) << 4u));
        }
        for (var c = 0u; c < 4u; c++) {
            let d1 = d * sc[c * 2u]; let dm1 = dmin * mn[c * 2u];
            let d2 = d * sc[c * 2u + 1u]; let dm2 = dmin * mn[c * 2u + 1u];
            let qs = 16u + c * 32u; let eb = x_off + c * 64u;
            for (var i = 0u; i < 32u; i++) {
                let qb = read_u8(base, qs + i);
                if (eb + i < params.k) { acc += (d1 * f32(qb & 0x0Fu) - dm1) * x[eb + i]; }
                if (eb + 32u + i < params.k) { acc += (d2 * f32(qb >> 4u) - dm2) * x[eb + 32u + i]; }
            }
        }
    }
    let sg_sum = subgroupAdd(acc);
    if (sg_lid == 0u) { sg_partials[tid / sg_size] = sg_sum; }
    workgroupBarrier();
    if (tid == 0u) {
        var total: f32 = 0.0;
        let num_sg = (256u + sg_size - 1u) / sg_size;
        for (var s = 0u; s < num_sg; s++) { total += sg_partials[s]; }
        y[row] = total;
    }
}
"#;

const Q8_0_COMMON: &str = r#"
@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read> w_q8: array<u32>;
@group(0) @binding(2) var<storage, read_write> y: array<f32>;
struct Q8Params { n: u32, k: u32, num_blocks: u32, _pad: u32 }
@group(0) @binding(3) var<uniform> params: Q8Params;
fn read_u8(idx: u32) -> u32 { return (w_q8[idx / 4u] >> ((idx % 4u) * 8u)) & 0xFFu; }
fn read_i8(idx: u32) -> f32 { let b = i32(read_u8(idx)); return f32(select(b, b - 256, b >= 128)); }
fn q8_row_acc(row: u32, tid: u32) -> f32 {
    let row_base = row * params.num_blocks * 34u;
    var acc: f32 = 0.0;
    for (var blk = tid; blk < params.num_blocks; blk += 256u) {
        let base = row_base + blk * 34u;
        let scale = f16_to_f32(read_u8(base), read_u8(base + 1u));
        let xb = blk * 32u;
        var bsum: f32 = 0.0;
        for (var i = 0u; i < 32u; i++) {
            if (xb + i < params.k) { bsum += read_i8(base + 2u + i) * x[xb + i]; }
        }
        acc += scale * bsum;
    }
    return acc;
}
"#;

const Q8_0_SUBGROUP_MAIN: &str = r#"
var<workgroup> sg_partials: array<f32, 64>;
@compute @workgroup_size(256)
fn main(
    @builtin(workgroup_id) wg_id: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(subgroup_invocation_id) sg_lid: u32, @builtin(subgroup_size) sg_size: u32,
) {
    let row = wg_id.x; if (row >= params.n) { return; }
    let sg_sum = subgroupAdd(q8_row_acc(row, lid.x));
    if (sg_lid == 0u) { sg_partials[lid.x / sg_size] = sg_sum; }
    workgroupBarrier();
    if (lid.x == 0u) {
        var total: f32 = 0.0;
        for (var s = 0u; s < (256u + sg_size - 1u) / sg_size; s++) { total += sg_partials[s]; }
        y[row] = total;
    }
}
"#;

const Q8_0_WORKGROUP_MAIN: &str = r#"
var<workgroup> sdata: array<f32, 256>;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg_id: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let row = wg_id.x; if (row >= params.n) { return; }
    let tid = lid.x;
    sdata[tid] = q8_row_acc(row, tid);
    workgroupBarrier();
    for (var s = 128u; s > 0u; s >>= 1u) {
        if (tid < s) { sdata[tid] += sdata[tid + s]; }
        workgroupBarrier();
    }
    if (tid == 0u) { y[row] = sdata[0]; }
}
"#;

#[cfg(test)]
#[path = "quantized_gemv_tests.rs"]
mod quantized_gemv_tests;
