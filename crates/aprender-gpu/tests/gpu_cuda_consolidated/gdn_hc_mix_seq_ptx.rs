#![cfg(feature = "cuda")]
//! PTX emission tests for `HcMixSeqFwdKernel` and `HcMixSeqBwdKernel` (G9 S9i).

use std::collections::HashSet;

use trueno_gpu::kernels::gdn::{HcMixSeqBwdKernel, HcMixSeqFwdKernel};
use trueno_gpu::kernels::Kernel;

#[test]
fn fwd_kernel_emits_valid_ptx_across_configs() {
    let configs = [(1, 4, 64), (8, 4, 256), (32, 4, 1024), (32, 8, 512)];
    let mut names = HashSet::new();

    for (seq_len, hc, hidden_dim) in configs {
        let kernel = HcMixSeqFwdKernel::new(seq_len, hc, hidden_dim);
        let ptx = kernel.emit_ptx();
        assert!(!ptx.is_empty(), "PTX should be non-empty");
        assert!(ptx.contains(".entry"), "PTX must contain .entry");
        assert!(ptx.contains(kernel.name()), "PTX must contain kernel name");
        assert!(ptx.contains("x_ptr"), "PTX must contain x_ptr");
        assert!(ptx.contains("w_ptr"), "PTX must contain w_ptr");
        assert!(ptx.contains("out_ptr"), "PTX must contain out_ptr");
        assert!(
            ptx.contains("%ctaid.y"),
            "PTX must index seq_len via %ctaid.y"
        );
        assert_eq!(kernel.grid().1, seq_len);
        assert_eq!(kernel.block(), (256, 1, 1));
        assert!(
            names.insert(kernel.name().to_string()),
            "kernel names must be distinct across configs"
        );
    }
}

#[test]
fn bwd_kernel_emits_valid_ptx_across_configs() {
    let configs = [(1, 4, 64), (8, 4, 256), (32, 4, 1024), (32, 8, 512)];
    let mut names = HashSet::new();

    for (seq_len, hc, hidden_dim) in configs {
        let kernel = HcMixSeqBwdKernel::new(seq_len, hc, hidden_dim);
        let ptx = kernel.emit_ptx();
        assert!(!ptx.is_empty(), "PTX should be non-empty");
        assert!(ptx.contains(".entry"), "PTX must contain .entry");
        assert!(ptx.contains(kernel.name()), "PTX must contain kernel name");
        assert!(ptx.contains("d_out_ptr"), "PTX must contain d_out_ptr");
        assert!(ptx.contains("x_ptr"), "PTX must contain x_ptr");
        assert!(ptx.contains("w_ptr"), "PTX must contain w_ptr");
        assert!(ptx.contains("d_x_ptr"), "PTX must contain d_x_ptr");
        assert!(ptx.contains("d_w_ptr"), "PTX must contain d_w_ptr");
        assert!(
            ptx.contains("%ctaid.y"),
            "PTX must index seq_len via %ctaid.y"
        );
        assert_eq!(kernel.grid().1, seq_len);
        assert_eq!(kernel.block(), (256, 1, 1));
        assert!(
            names.insert(kernel.name().to_string()),
            "kernel names must be distinct across configs"
        );
    }
}

#[cfg(feature = "cuda")]
mod cuda_numeric {
    use std::ffi::c_void;
    use trueno_gpu::driver::{CudaContext, CudaModule, CudaStream, GpuBuffer, LaunchConfig};
    use trueno_gpu::kernels::gdn::{HcMixSeqBwdKernel, HcMixSeqFwdKernel};
    use trueno_gpu::kernels::Kernel;

    fn assert_close_rel(got: &[f32], want: &[f32], rel_tol: f32, label: &str) {
        assert_eq!(got.len(), want.len(), "{label}: length mismatch");
        for (i, (&g, &w)) in got.iter().zip(want.iter()).enumerate() {
            let denom = w.abs().max(1e-6);
            let rel = (g - w).abs() / denom;
            assert!(
                rel <= rel_tol,
                "{label}[{i}]: got={g}, want={w}, rel={rel} > {rel_tol}"
            );
        }
    }

    fn deterministic_data(len: usize, seed: f32, scale: f32) -> Vec<f32> {
        (0..len)
            .map(|i| (((i as f32 * 0.37 + seed).sin() * 1.73) + 0.15) * scale)
            .collect()
    }

    #[test]
    fn fwd_kernel_matches_cpu_reference() {
        let Ok(ctx) = CudaContext::new(0) else {
            return;
        };
        let (seq_len, hc, hidden_dim) = (5u32, 3u32, 263u32);
        let n_x = (seq_len * hc * hidden_dim) as usize;
        let n_w = (hc * hc) as usize;

        let x = deterministic_data(n_x, 0.5, 1.0);
        let w = deterministic_data(n_w, 1.2, 0.5);

        let mut want = vec![0.0f32; n_x];
        for t in 0..seq_len as usize {
            for so in 0..hc as usize {
                for d in 0..hidden_dim as usize {
                    let mut acc = 0.0f32;
                    for si in 0..hc as usize {
                        acc += w[so * hc as usize + si]
                            * x[(t * hc as usize + si) * hidden_dim as usize + d];
                    }
                    want[(t * hc as usize + so) * hidden_dim as usize + d] = acc;
                }
            }
        }

        let kernel = HcMixSeqFwdKernel::new(seq_len, hc, hidden_dim);
        let mut module = CudaModule::from_ptx(&ctx, &kernel.emit_ptx()).expect("load fwd PTX");
        let stream = CudaStream::new(&ctx).expect("stream");

        let d_x = GpuBuffer::from_host(&ctx, &x).expect("d_x");
        let d_w = GpuBuffer::from_host(&ctx, &w).expect("d_w");
        let d_out = GpuBuffer::from_host(&ctx, &vec![0.0f32; n_x]).expect("d_out");

        let mut args: [*mut c_void; 3] = [
            &mut d_x.as_ptr() as *mut _ as *mut c_void,
            &mut d_w.as_ptr() as *mut _ as *mut c_void,
            &mut d_out.as_ptr() as *mut _ as *mut c_void,
        ];
        let cfg = LaunchConfig {
            grid: kernel.grid(),
            block: kernel.block(),
            shared_mem: 0,
        };
        unsafe {
            stream
                .launch_kernel(&mut module, kernel.name(), &cfg, &mut args)
                .expect("launch fwd");
        }
        stream.synchronize().expect("sync fwd");

        let mut got = vec![0.0f32; n_x];
        d_out.copy_to_host(&mut got).expect("copy fwd");
        assert_close_rel(&got, &want, 1e-3, "hc_mix_seq_fwd");
    }

    #[test]
    fn bwd_kernel_matches_cpu_reference() {
        let Ok(ctx) = CudaContext::new(0) else {
            return;
        };
        let (seq_len, hc, hidden_dim) = (5u32, 3u32, 263u32);
        let n_x = (seq_len * hc * hidden_dim) as usize;
        let n_w = (hc * hc) as usize;

        let d_out = deterministic_data(n_x, 0.3, 0.8);
        let x = deterministic_data(n_x, 0.9, 1.0);
        let w = deterministic_data(n_w, 1.7, 0.5);

        let mut want_dx = vec![0.0f32; n_x];
        let mut want_dw = vec![0.0f32; n_w];
        for t in 0..seq_len as usize {
            for si in 0..hc as usize {
                for d in 0..hidden_dim as usize {
                    let mut acc = 0.0f32;
                    for so in 0..hc as usize {
                        let dy = d_out[(t * hc as usize + so) * hidden_dim as usize + d];
                        acc += w[so * hc as usize + si] * dy;
                        want_dw[so * hc as usize + si] +=
                            dy * x[(t * hc as usize + si) * hidden_dim as usize + d];
                    }
                    want_dx[(t * hc as usize + si) * hidden_dim as usize + d] = acc;
                }
            }
        }

        let kernel = HcMixSeqBwdKernel::new(seq_len, hc, hidden_dim);
        let mut module = CudaModule::from_ptx(&ctx, &kernel.emit_ptx()).expect("load bwd PTX");
        let stream = CudaStream::new(&ctx).expect("stream");

        let d_dout = GpuBuffer::from_host(&ctx, &d_out).expect("d_dout");
        let d_x = GpuBuffer::from_host(&ctx, &x).expect("d_x");
        let d_w = GpuBuffer::from_host(&ctx, &w).expect("d_w");
        let d_dx = GpuBuffer::from_host(&ctx, &vec![0.0f32; n_x]).expect("d_dx");
        let d_dw = GpuBuffer::from_host(&ctx, &vec![0.0f32; n_w]).expect("d_dw");

        let mut args: [*mut c_void; 5] = [
            &mut d_dout.as_ptr() as *mut _ as *mut c_void,
            &mut d_x.as_ptr() as *mut _ as *mut c_void,
            &mut d_w.as_ptr() as *mut _ as *mut c_void,
            &mut d_dx.as_ptr() as *mut _ as *mut c_void,
            &mut d_dw.as_ptr() as *mut _ as *mut c_void,
        ];
        let cfg = LaunchConfig {
            grid: kernel.grid(),
            block: kernel.block(),
            shared_mem: 0,
        };
        unsafe {
            stream
                .launch_kernel(&mut module, kernel.name(), &cfg, &mut args)
                .expect("launch bwd");
        }
        stream.synchronize().expect("sync bwd");

        let mut got_dx = vec![0.0f32; n_x];
        let mut got_dw = vec![0.0f32; n_w];
        d_dx.copy_to_host(&mut got_dx).expect("copy d_x");
        d_dw.copy_to_host(&mut got_dw).expect("copy d_w");
        assert_close_rel(&got_dx, &want_dx, 1e-3, "hc_mix_seq_bwd.d_x");
        assert_close_rel(&got_dw, &want_dw, 1e-3, "hc_mix_seq_bwd.d_w");
    }
}
