use super::{Qwen4HcCombinePleKernel, Qwen4HcDownInjectKernel, Qwen4HcUpMixKernel};
use crate::driver::{CudaContext, CudaModule, CudaStream, GpuBuffer, LaunchConfig};
use crate::kernels::Kernel;

#[test]
fn hc_ple_kernels_emit_valid_ptx_and_fixed_grids() {
    let k1 = Qwen4HcDownInjectKernel::new(2, 2048, 64);
    assert_eq!(k1.grid(), (66, 1, 1));
    assert_eq!(k1.block(), (32, 1, 1));
    assert!(k1.emit_ptx().contains(".entry qwen4_hc_down_inject"));

    let k2 = Qwen4HcUpMixKernel::new(2, 2048, 64);
    assert_eq!(k2.grid(), (8, 1, 1));
    assert_eq!(k2.block(), (256, 1, 1));
    assert!(k2.emit_ptx().contains(".entry qwen4_hc_up_mix"));

    let k3 = Qwen4HcCombinePleKernel::new(2, 2048);
    assert_eq!(k3.grid(), (16, 1, 1));
    assert_eq!(k3.block(), (256, 1, 1));
    assert!(k3.emit_ptx().contains(".entry qwen4_hc_combine_ple"));
}

#[test]
#[should_panic(expected = "HC dims must be positive")]
fn hc_down_inject_refuses_zero_dims() {
    let _ = Qwen4HcDownInjectKernel::new(0, 2048, 64);
}

#[test]
#[should_panic(expected = "ch overflow")]
fn hc_combine_ple_refuses_ch_overflow() {
    let _ = Qwen4HcCombinePleKernel::new(u32::MAX, 2);
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn cpu_hc_reference(
    count: usize,
    hidden: usize,
    lowrank: usize,
    xn: &[f32],
    down_inject: &[f32],
    up: &[f32],
) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let ch = count * hidden;
    let mut low = vec![0.0f32; lowrank];
    for r in 0..lowrank {
        let dot: f32 = (0..ch).map(|k| down_inject[r * ch + k] * xn[k]).sum();
        let v = dot / count as f32;
        low[r] = v * sigmoid(v);
    }
    let mut inject = vec![0.0f32; count];
    for c in 0..count {
        let row = lowrank + c;
        let dot: f32 = (0..ch).map(|k| down_inject[row * ch + k] * xn[k]).sum();
        inject[c] = 2.0 * sigmoid(dot / count as f32);
    }
    let mut mixed = vec![0.0f32; hidden];
    for c in 0..count {
        for j in 0..hidden {
            let row = c * hidden + j;
            let dot: f32 = (0..lowrank).map(|r| up[row * lowrank + r] * low[r]).sum();
            mixed[j] += sigmoid(dot) * xn[row] / count as f32;
        }
    }
    (low, inject, mixed)
}

#[test]
fn hc_down_up_combine_and_ple_match_cpu_reference_on_cuda() {
    let Ok(ctx) = CudaContext::new(0) else {
        return;
    };
    let stream = CudaStream::new(&ctx).expect("stream");
    let (count, hidden, lowrank) = (2usize, 512usize, 32usize);
    let ch = count * hidden;
    let xn: Vec<f32> = (0..ch).map(|i| ((i % 29) as f32 - 14.0) * 0.03).collect();
    let down_inject: Vec<f32> = (0..(lowrank + count) * ch)
        .map(|i| ((i * 7 % 23) as f32 - 11.0) * 0.01)
        .collect();
    let up: Vec<f32> = (0..ch * lowrank)
        .map(|i| ((i * 11 % 19) as f32 - 9.0) * 0.02)
        .collect();
    let x_in: Vec<f32> = (0..ch).map(|i| ((i % 17) as f32 - 8.0) * 0.05).collect();
    let block_out: Vec<f32> = (0..hidden)
        .map(|i| ((i % 13) as f32 - 6.0) * 0.04)
        .collect();
    let ple_res: Vec<f32> = (0..ch).map(|i| ((i % 31) as f32 - 15.0) * 0.02).collect();

    let (cpu_low, cpu_inj, cpu_mix) =
        cpu_hc_reference(count, hidden, lowrank, &xn, &down_inject, &up);
    let mut cpu_out_no_ple = x_in.clone();
    let mut cpu_out_with_ple = x_in.clone();
    for c in 0..count {
        for j in 0..hidden {
            let idx = c * hidden + j;
            cpu_out_no_ple[idx] += block_out[j] * cpu_inj[c];
            cpu_out_with_ple[idx] += block_out[j] * cpu_inj[c] + ple_res[idx];
        }
    }

    let d_xn = GpuBuffer::from_host(&ctx, &xn).expect("xn");
    let d_di = GpuBuffer::from_host(&ctx, &down_inject).expect("di");
    let d_up = GpuBuffer::from_host(&ctx, &up).expect("up");
    let d_low = GpuBuffer::<f32>::new(&ctx, lowrank).expect("low");
    let d_inj = GpuBuffer::<f32>::new(&ctx, count).expect("inj");
    let d_mix = GpuBuffer::<f32>::new(&ctx, hidden).expect("mix");
    let d_xin = GpuBuffer::from_host(&ctx, &x_in).expect("xin");
    let d_blk = GpuBuffer::from_host(&ctx, &block_out).expect("blk");
    let d_ple = GpuBuffer::from_host(&ctx, &ple_res).expect("ple");
    let d_out0 = GpuBuffer::<f32>::new(&ctx, ch).expect("out0");
    let d_out1 = GpuBuffer::<f32>::new(&ctx, ch).expect("out1");

    let k1 = Qwen4HcDownInjectKernel::new(count as u32, hidden as u32, lowrank as u32);
    let k2 = Qwen4HcUpMixKernel::new(count as u32, hidden as u32, lowrank as u32);
    let k3 = Qwen4HcCombinePleKernel::new(count as u32, hidden as u32);
    let mut m1 = CudaModule::from_ptx(&ctx, &k1.emit_ptx()).expect("m1");
    let mut m2 = CudaModule::from_ptx(&ctx, &k2.emit_ptx()).expect("m2");
    let mut m3 = CudaModule::from_ptx(&ctx, &k3.emit_ptx()).expect("m3");

    let mut a1: [*mut std::ffi::c_void; 4] = [
        &mut d_xn.as_ptr() as *mut _ as *mut _,
        &mut d_di.as_ptr() as *mut _ as *mut _,
        &mut d_low.as_ptr() as *mut _ as *mut _,
        &mut d_inj.as_ptr() as *mut _ as *mut _,
    ];
    let mut a2: [*mut std::ffi::c_void; 4] = [
        &mut d_xn.as_ptr() as *mut _ as *mut _,
        &mut d_up.as_ptr() as *mut _ as *mut _,
        &mut d_low.as_ptr() as *mut _ as *mut _,
        &mut d_mix.as_ptr() as *mut _ as *mut _,
    ];
    let mut null_ptr = 0u64;
    let mut ple_off = 0u32;
    let mut a3_off: [*mut std::ffi::c_void; 6] = [
        &mut d_xin.as_ptr() as *mut _ as *mut _,
        &mut d_blk.as_ptr() as *mut _ as *mut _,
        &mut d_inj.as_ptr() as *mut _ as *mut _,
        &mut null_ptr as *mut _ as *mut _,
        &mut d_out0.as_ptr() as *mut _ as *mut _,
        &mut ple_off as *mut _ as *mut _,
    ];
    let mut ple_on = 1u32;
    let mut a3_on: [*mut std::ffi::c_void; 6] = [
        &mut d_xin.as_ptr() as *mut _ as *mut _,
        &mut d_blk.as_ptr() as *mut _ as *mut _,
        &mut d_inj.as_ptr() as *mut _ as *mut _,
        &mut d_ple.as_ptr() as *mut _ as *mut _,
        &mut d_out1.as_ptr() as *mut _ as *mut _,
        &mut ple_on as *mut _ as *mut _,
    ];
    let cfg = |g, b| LaunchConfig {
        grid: g,
        block: b,
        shared_mem: 0,
    };
    unsafe {
        stream
            .launch_kernel(&mut m1, k1.name(), &cfg(k1.grid(), k1.block()), &mut a1)
            .expect("k1");
        stream
            .launch_kernel(&mut m2, k2.name(), &cfg(k2.grid(), k2.block()), &mut a2)
            .expect("k2");
        stream
            .launch_kernel(&mut m3, k3.name(), &cfg(k3.grid(), k3.block()), &mut a3_off)
            .expect("k3_off");
        stream
            .launch_kernel(&mut m3, k3.name(), &cfg(k3.grid(), k3.block()), &mut a3_on)
            .expect("k3_on");
    }
    stream.synchronize().expect("sync");

    let max_diff = |a: &[f32], b: &[f32]| -> f32 {
        a.iter()
            .zip(b)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max)
    };
    let (mut g_low, mut g_inj, mut g_mix) = (
        vec![0.0f32; lowrank],
        vec![0.0f32; count],
        vec![0.0f32; hidden],
    );
    let (mut g_out0, mut g_out1) = (vec![0.0f32; ch], vec![0.0f32; ch]);
    d_low.copy_to_host(&mut g_low).expect("d2h low");
    d_inj.copy_to_host(&mut g_inj).expect("d2h inj");
    d_mix.copy_to_host(&mut g_mix).expect("d2h mix");
    d_out0.copy_to_host(&mut g_out0).expect("d2h out0");
    d_out1.copy_to_host(&mut g_out1).expect("d2h out1");

    assert!(max_diff(&g_low, &cpu_low) < 1e-4, "low mismatch");
    assert!(max_diff(&g_inj, &cpu_inj) < 1e-4, "inject mismatch");
    assert!(max_diff(&g_mix, &cpu_mix) < 1e-4, "mixed mismatch");
    assert!(
        max_diff(&g_out0, &cpu_out_no_ple) < 1e-4,
        "combine no-PLE mismatch"
    );
    assert!(
        max_diff(&g_out1, &cpu_out_with_ple) < 1e-4,
        "combine +PLE mismatch"
    );
}
