use super::*;
use crate::kernels::{
    Qwen4PleDilatedConv1dKernel as ReExportConv1d, Qwen4PleGateValKernel as ReExportGateVal,
};

#[test]
fn qwen4_ple_conv1d_and_gate_val_contract_and_grids() {
    let g = ReExportGateVal::new(2, 2048);
    assert_eq!(g.name(), "qwen4_ple_gate_val");
    assert_eq!(g.grid_for(1), (2, 1, 1));
    assert_eq!(g.grid_for(17), (2, 17, 1));
    assert_eq!(g.grid_for(64), (2, 64, 1));
    assert_eq!(g.block(), (256, 1, 1));
    assert_eq!(g.shared_mem_bytes(), 32);
    let pg = g.emit_ptx();
    assert!(pg.contains(".entry qwen4_ple_gate_val"), "{pg}");
    assert_eq!(pg.matches("bar.sync").count(), 2, "2 barriers required");
    assert!(
        pg.contains("sqrt.approx.f32") || pg.contains("sqrt.rn.f32"),
        "{pg}"
    );
    assert!(pg.contains("selp.f32"), "{pg}");
    assert!(pg.contains("ex2.approx.f32"), "{pg}");

    let c = ReExportConv1d::new(4096, 4, 2);
    assert_eq!(c.name(), "qwen4_ple_dilated_conv1d");
    assert_eq!(c.grid_for(1), (16, 1, 1));
    assert_eq!(c.grid_for(17), (16, 17, 1));
    assert_eq!(c.grid_for(64), (16, 64, 1));
    assert_eq!(c.block(), (256, 1, 1));
    assert_eq!(ReExportConv1d::new(256, 4, 2).grid_for(1), (1, 1, 1));
    assert_eq!(ReExportConv1d::new(257, 4, 2).grid_for(1), (2, 1, 1));
    assert_eq!(ReExportConv1d::new(513, 4, 2).grid_for(1), (3, 1, 1));
    let pc = c.emit_ptx();
    assert!(pc.contains(".entry qwen4_ple_dilated_conv1d"), "{pc}");
    assert!(
        pc.contains("fma.rn.f32") && pc.contains("ex2.approx.f32"),
        "{pc}"
    );
    assert!(pc.contains("st.global.f32"), "{pc}");

    // Exact boundary accepts + large-dim non-truncation checks
    assert_eq!(Qwen4PleGateValKernel::new(1, 1).grid_for(1), (1, 1, 1));
    assert_eq!(
        Qwen4PleGateValKernel::new(1, u32::MAX - 255).grid_for(1),
        (1, 1, 1)
    );
    assert_eq!(
        Qwen4PleGateValKernel::new(u32::MAX, 1).grid_for(1),
        (u32::MAX, 1, 1)
    );
    assert_eq!(
        Qwen4PleGateValKernel::new(65535, 65537).grid_for(1),
        (65535, 1, 1)
    );
    assert!(Qwen4PleGateValKernel::new(1, 65537)
        .emit_ptx()
        .contains("65537"));
    assert!(Qwen4PleDilatedConv1dKernel::new(65537, 4, 2)
        .emit_ptx()
        .contains("65537"));
    assert_eq!(
        Qwen4PleDilatedConv1dKernel::new(1, 1, 1).grid_for(1),
        (1, 1, 1)
    );
    assert_eq!(
        Qwen4PleDilatedConv1dKernel::new(u32::MAX, 1, u32::MAX).grid_for(1),
        (16_777_216, 1, 1)
    );
    assert_eq!(
        Qwen4PleDilatedConv1dKernel::new(65535, 65537, 1).grid_for(1),
        (256, 1, 1)
    );
    assert_eq!(
        Qwen4PleDilatedConv1dKernel::new(1, 65536, 65537).grid_for(1),
        (1, 1, 1)
    );
}

#[test]
#[should_panic(expected = "c and h must be positive")]
fn gate_val_rejects_zero_c() {
    let _ = Qwen4PleGateValKernel::new(0, 2048);
}

#[test]
#[should_panic(expected = "c and h must be positive")]
fn gate_val_rejects_zero_h() {
    let _ = Qwen4PleGateValKernel::new(2, 0);
}

#[test]
#[should_panic(expected = "h exceeds stride-256 loop bound")]
fn gate_val_rejects_h_stride_overflow() {
    let _ = Qwen4PleGateValKernel::new(1, u32::MAX - 254);
}

#[test]
#[should_panic(expected = "c * h overflow")]
fn gate_val_rejects_ch_overflow() {
    let _ = Qwen4PleGateValKernel::new(65536, 65536);
}

#[test]
#[should_panic(expected = "seq must be positive")]
fn gate_val_rejects_zero_seq() {
    let _ = Qwen4PleGateValKernel::new(2, 2048).grid_for(0);
}

#[test]
#[should_panic(expected = "ch, k, dil must be positive")]
fn conv1d_rejects_zero_ch() {
    let _ = Qwen4PleDilatedConv1dKernel::new(0, 4, 2);
}

#[test]
#[should_panic(expected = "ch, k, dil must be positive")]
fn conv1d_rejects_zero_k() {
    let _ = Qwen4PleDilatedConv1dKernel::new(4096, 0, 2);
}

#[test]
#[should_panic(expected = "ch, k, dil must be positive")]
fn conv1d_rejects_zero_dil() {
    let _ = Qwen4PleDilatedConv1dKernel::new(4096, 4, 0);
}

#[test]
#[should_panic(expected = "ch * k overflow")]
fn conv1d_rejects_chk_overflow() {
    let _ = Qwen4PleDilatedConv1dKernel::new(65536, 65536, 1);
}

#[test]
#[should_panic(expected = "(k - 1) * dil overflow")]
fn conv1d_rejects_hist_overflow() {
    let _ = Qwen4PleDilatedConv1dKernel::new(1, 65537, 65536);
}

#[test]
#[should_panic(expected = "seq must be positive")]
fn conv1d_rejects_zero_seq() {
    let _ = Qwen4PleDilatedConv1dKernel::new(4096, 4, 2).grid_for(0);
}

#[cfg(feature = "cuda")]
mod cuda_parity {
    use super::*;
    use crate::driver::{CudaContext, CudaModule, CudaStream, GpuBuffer, LaunchConfig};

    fn cpu_sigmoid(x: f32) -> f32 {
        1.0 / (1.0 + (-x).exp())
    }

    fn cpu_gate_val(
        key: &[f32],
        qry: &[f32],
        val: &[f32],
        seq: usize,
        c: usize,
        h: usize,
    ) -> Vec<f32> {
        let (ch, sc) = (c * h, (h as f32).sqrt());
        let mut out = vec![0.0f32; seq * ch];
        for t in 0..seq {
            let vr = &val[t * h..(t + 1) * h];
            for s in 0..c {
                let b = t * ch + s * h;
                let r = (0..h).map(|d| key[b + d] * qry[b + d]).sum::<f32>() / sc;
                let g =
                    cpu_sigmoid(r.abs().max(1e-6).sqrt() * if r == 0.0 { 0.0 } else { r.signum() });
                for d in 0..h {
                    out[b + d] = g * vr[d];
                }
            }
        }
        out
    }

    fn cpu_dilated_conv1d(
        ext: &[f32],
        conv_w: &[f32],
        hid: &[f32],
        gv: &[f32],
        seq: usize,
        ch: usize,
        k: usize,
        dil: usize,
    ) -> Vec<f32> {
        let hist_len = (k - 1) * dil;
        let mut out = vec![0.0f32; seq * ch];
        for t in 0..seq {
            let base = hist_len + t;
            for ci in 0..ch {
                let mut acc = 0.0f32;
                for j in 0..k {
                    acc += conv_w[ci * k + j] * ext[(base - (k - 1 - j) * dil) * ch + ci];
                }
                let silu = acc * cpu_sigmoid(acc);
                out[t * ch + ci] = hid[t * ch + ci] + gv[t * ch + ci] + silu;
            }
        }
        out
    }

    /// F-CCG-102a (kernel level): Production-shape parity (c=2, h=2048, ch=4096, k=4, dil=2, seq in {1, 17, 64}).
    #[test]
    fn f_ccg_102a_ple_gate_val_and_dilated_conv1d_production_shape_parity() {
        let Ok(ctx) = CudaContext::new(0) else {
            println!("ple conv1d parity: no CUDA device — SKIPPED");
            return;
        };
        let stream = CudaStream::new(&ctx).expect("stream");
        let (c, h, k, dil) = (2usize, 2048usize, 4usize, 2usize);
        let ch = c * h;
        let kg = Qwen4PleGateValKernel::new(c as u32, h as u32);
        let kc = Qwen4PleDilatedConv1dKernel::new(ch as u32, k as u32, dil as u32);
        let mut mg = CudaModule::from_ptx(&ctx, &kg.emit_ptx()).expect("mg");
        let mut mc = CudaModule::from_ptx(&ctx, &kc.emit_ptx()).expect("mc");
        let conv_w: Vec<f32> = (0..ch * k)
            .map(|i| (((i * 17 + 5) % 23) as f32 - 11.0) * 0.05)
            .collect();
        let d_cw = GpuBuffer::from_host(&ctx, &conv_w).expect("cw");

        for seq in [1usize, 17, 64] {
            let mut key: Vec<f32> = (0..seq * ch)
                .map(|i| (((i * 7 + 3) % 19) as f32 - 9.0) * 0.02)
                .collect();
            let mut qry: Vec<f32> = (0..seq * ch)
                .map(|i| (((i * 11 + 1) % 17) as f32 - 8.0) * 0.02)
                .collect();
            // Force stream 0 at t=0 to exact 0.0 dot product to exercise r == 0.0 branch.
            for d in 0..h {
                key[d] = 0.0;
                qry[d] = 0.0;
            }
            let val: Vec<f32> = (0..seq * h)
                .map(|i| (((i * 13 + 7) % 29) as f32 - 14.0) * 0.03)
                .collect();
            let want_gv = cpu_gate_val(&key, &qry, &val, seq, c, h);

            let d_key = GpuBuffer::from_host(&ctx, &key).expect("key");
            let d_qry = GpuBuffer::from_host(&ctx, &qry).expect("qry");
            let d_val = GpuBuffer::from_host(&ctx, &val).expect("val");
            let d_gv = GpuBuffer::<f32>::new(&ctx, seq * ch).expect("gv");
            let mut args_g = [
                d_key.as_ptr(),
                d_qry.as_ptr(),
                d_val.as_ptr(),
                d_gv.as_ptr(),
                seq as u64,
            ];
            let mut raw_g: Vec<*mut std::ffi::c_void> = args_g
                .iter_mut()
                .map(|a| std::ptr::from_mut(a).cast())
                .collect();
            let cfg_g = LaunchConfig {
                grid: kg.grid_for(seq as u32),
                block: kg.block(),
                shared_mem: kg.shared_mem_bytes(),
            };
            unsafe {
                stream
                    .launch_kernel(&mut mg, kg.name(), &cfg_g, &mut raw_g)
                    .expect("launch g");
            }
            stream.synchronize().expect("sync g");
            let mut got_gv = vec![0.0f32; seq * ch];
            d_gv.copy_to_host(&mut got_gv).expect("copy gv");
            let max_gv = got_gv
                .iter()
                .zip(&want_gv)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_gv <= 1e-5,
                "gate_val seq={seq} max_err={max_gv:e} > 1e-5"
            );

            let hist_len = (k - 1) * dil;
            let ext: Vec<f32> = (0..(hist_len + seq) * ch)
                .map(|i| (((i * 23 + 9) % 31) as f32 - 15.0) * 0.04)
                .collect();
            let hid: Vec<f32> = (0..seq * ch)
                .map(|i| (((i * 5 + 13) % 21) as f32 - 10.0) * 0.05)
                .collect();
            let want_out = cpu_dilated_conv1d(&ext, &conv_w, &hid, &got_gv, seq, ch, k, dil);

            let d_ext = GpuBuffer::from_host(&ctx, &ext).expect("ext");
            let d_hid = GpuBuffer::from_host(&ctx, &hid).expect("hid");
            let d_out = GpuBuffer::<f32>::new(&ctx, seq * ch).expect("out");
            let mut args_c = [
                d_ext.as_ptr(),
                d_cw.as_ptr(),
                d_hid.as_ptr(),
                d_gv.as_ptr(),
                d_out.as_ptr(),
                seq as u64,
            ];
            let mut raw_c: Vec<*mut std::ffi::c_void> = args_c
                .iter_mut()
                .map(|a| std::ptr::from_mut(a).cast())
                .collect();
            let cfg_c = LaunchConfig {
                grid: kc.grid_for(seq as u32),
                block: kc.block(),
                shared_mem: 0,
            };
            unsafe {
                stream
                    .launch_kernel(&mut mc, kc.name(), &cfg_c, &mut raw_c)
                    .expect("launch c");
            }
            stream.synchronize().expect("sync c");
            let mut got_out = vec![0.0f32; seq * ch];
            d_out.copy_to_host(&mut got_out).expect("copy out");
            let max_out = got_out
                .iter()
                .zip(&want_out)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_out <= 1e-5,
                "conv1d seq={seq} max_err={max_out:e} > 1e-5"
            );
            println!("F-CCG-102a kernel parity seq={seq} ch={ch} k={k} dil={dil}: gate_val={max_gv:e} conv1d={max_out:e}");
        }
    }
}
