//! #9389 (Gap 3a-1): CUDA device-view wrapper for 1x128/128x128 dynamic FP8 block-scale GEMM.
use super::super::super::*;
use crate::quantize::fp8_block128::{block128_fp8_gemm, quantize_blocks, FP8_BLOCK_SIZE as BS};

impl CudaExecutor {
    pub(super) fn fp8_block128_gemm(&mut self, p: [u64; 3], d: [u32; 3]) -> Result<(), GpuError> {
        self.stream.synchronize()?;
        let [mu, nu, ku] = d.map(|v| v as usize);
        let (mut ah, mut wh) = (vec![0.0f32; mu * ku], vec![0.0f32; nu * ku]);
        let dv = |ptr, n| {
            // SAFETY: non-owning device views; ManuallyDrop prevents cuMemFree on Drop.
            std::mem::ManuallyDrop::new(unsafe { GpuBuffer::<f32>::from_raw_parts(ptr, n) })
        };
        dv(p[1], mu * ku).copy_to_host(&mut ah)?;
        dv(p[0], nu * ku).copy_to_host(&mut wh)?;
        let q = |x, dm, b| quantize_blocks(x, dm, b).map_err(GpuError::InvalidParameter);
        let ((aq, as_), (wq, ws)) = (q(&ah, [mu, ku], [1, BS])?, q(&wh, [nu, ku], [BS, BS])?);
        dv(p[2], mu * nu).copy_from_host(&block128_fp8_gemm((&aq, &as_), (&wq, &ws), [mu, nu, ku]))
    }
}
