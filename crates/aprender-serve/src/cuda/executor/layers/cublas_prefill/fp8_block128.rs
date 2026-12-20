//! #9389 (Gap 3a-1/3a-2): CUDA wrapper for 1x128/128x128 dynamic FP8 block-scale GEMM.
use super::super::super::*;
use crate::quantize::fp8_absmax_group128::{self as g128, Fp8ActSrcPtr, Fp8ScaleOutPtr};
use crate::quantize::fp8_block128::{block128_fp8_gemm, quantize_blocks, FP8_BLOCK_SIZE as BS};

impl CudaExecutor {
    pub(super) fn fp8_absmax_group128(
        &mut self,
        s: Fp8ActSrcPtr,
        o: Fp8ScaleOutPtr,
        rc: [u32; 2],
    ) -> Result<(), GpuError> {
        let p =
            g128::build_fp8_absmax_group128_plan(s, o, rc).map_err(GpuError::InvalidParameter)?;
        if !self.modules.contains_key("fp8_absmax_group128") {
            let m = self.compile_ptx(g128::FP8_ABSMAX_GROUP128_PTX)?;
            self.modules.insert("fp8_absmax_group128".into(), m);
        }
        let m = self
            .modules
            .get_mut("fp8_absmax_group128")
            .expect("compiled");
        let cfg = LaunchConfig {
            grid: p.3 .0,
            block: p.4 .0,
            shared_mem: 0,
        };
        let (mut po, mut ps, mut pc) = (p.1 .0, p.0 .0, p.2);
        let mut a = [
            std::ptr::from_mut(&mut po) as *mut std::ffi::c_void,
            std::ptr::from_mut(&mut ps) as *mut std::ffi::c_void,
            std::ptr::from_mut(&mut pc) as *mut std::ffi::c_void,
        ];
        // SAFETY: validated non-null aligned device ptrs & dims; args match PTX entry signature.
        unsafe {
            self.stream
                .launch_kernel(m, "fp8_absmax_group128", &cfg, &mut a)
        }
    }

    pub(super) fn fp8_block128_gemm(&mut self, p: [u64; 3], d: [u32; 3]) -> Result<(), GpuError> {
        let [mu, nu, ku] = d.map(|v| v as usize);
        let amax = GpuBuffer::<f32>::new(&self.context, mu * ku.div_ceil(BS))?;
        self.fp8_absmax_group128(
            Fp8ActSrcPtr(p[1]),
            Fp8ScaleOutPtr(amax.as_ptr()),
            [d[0], d[2]],
        )?;
        self.stream.synchronize()?;
        let mut amax_h = vec![0.0f32; mu * ku.div_ceil(BS)];
        amax.copy_to_host(&mut amax_h)?;
        if amax_h.iter().any(|v| !v.is_finite()) {
            return Err(GpuError::InvalidParameter(
                "fp8_absmax_group128: non-finite".into(),
            ));
        }
        let (mut ah, mut wh) = (vec![0.0f32; mu * ku], vec![0.0f32; nu * ku]);
        // SAFETY: non-owning device views; ManuallyDrop prevents cuMemFree on Drop.
        let dv = |ptr, n| {
            std::mem::ManuallyDrop::new(unsafe { GpuBuffer::<f32>::from_raw_parts(ptr, n) })
        };
        dv(p[1], mu * ku).copy_to_host(&mut ah)?;
        dv(p[0], nu * ku).copy_to_host(&mut wh)?;
        let q = |x, dm, b| quantize_blocks(x, dm, b).map_err(GpuError::InvalidParameter);
        let ((aq, as_), (wq, ws)) = (q(&ah, [mu, ku], [1, BS])?, q(&wh, [nu, ku], [BS, BS])?);
        dv(p[2], mu * nu).copy_from_host(&block128_fp8_gemm((&aq, &as_), (&wq, &ws), [mu, nu, ku]))
    }
}
