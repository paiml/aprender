//! Deterministic contextual bandit policy for `apr learn` (APR-LEARN-001).
use crate::error::{AprenderError, Result};
use crate::format::v2::{AprV2Metadata, AprV2Reader, AprV2Writer};
use crate::primitives::{Matrix, Vector};

pub const NUM_ARMS: usize = 4;
#[repr(u8)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum QuantFormat {
    #[default]
    Q4K = 1,
    Q5K = 2,
    Q6K = 3,
    Iq4Nl = 4,
    Q8_0 = 5,
}
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct KernelContext {
    pub m: u32,
    pub k: u32,
    pub n: u32,
    pub quant: QuantFormat,
    pub batch: u32,
    pub sm_tier: u32,
}
impl KernelContext {
    pub fn features(&self) -> [f32; 6] {
        let f = |v: u32| ((v as f32) + 1.0).ln();
        [
            f(self.m),
            f(self.k),
            f(self.n),
            f32::from(self.quant as u8) * 0.2,
            f(self.batch),
            (self.sm_tier as f32) / 100.0,
        ]
    }
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KernelAction {
    pub num_warps: u8,
    pub tile_size: u16,
    pub prefetch_dist: u8,
    pub dispatch_path: u8,
}
impl KernelAction {
    pub const fn for_arm(arm: usize) -> Self {
        let (num_warps, tile_size, prefetch_dist, dispatch_path) = [
            (4, 64, 1, 0),
            (8, 128, 2, 1),
            (8, 256, 3, 2),
            (4, 128, 2, 3),
        ][arm];
        Self {
            num_warps,
            tile_size,
            prefetch_dist,
            dispatch_path,
        }
    }
}
pub trait LearnEnvironment {
    fn context(&self) -> KernelContext;
    fn evaluate(&mut self, action: KernelAction) -> f32;
}
#[derive(Debug, Clone, PartialEq)]
pub struct BanditArmState {
    pub a_mat: [f32; 36],
    pub b_vec: [f32; 6],
    pub theta: [f32; 6],
    pub updates: u32,
}
#[derive(Debug, Clone, PartialEq)]
pub struct MacroKernelPolicy {
    pub arms: [BanditArmState; NUM_ARMS],
}
fn err(msg: impl Into<String>) -> AprenderError {
    AprenderError::FormatError {
        message: msg.into(),
    }
}
impl MacroKernelPolicy {
    pub fn new(lambda: f32) -> Result<Self> {
        if !lambda.is_finite() || lambda <= 0.0 {
            return Err(err("lambda must be > 0"));
        }
        let mut a_mat = [0.0f32; 36];
        for i in 0..6 {
            a_mat[i * 6 + i] = lambda;
        }
        Ok(Self {
            arms: std::array::from_fn(|_| BanditArmState {
                a_mat,
                b_vec: [0.0; 6],
                theta: [0.0; 6],
                updates: 0,
            }),
        })
    }
    pub fn select(&self, ctx: &KernelContext) -> (usize, KernelAction) {
        let x = ctx.features();
        let (mut bi, mut bs) = (0, f32::NEG_INFINITY);
        for (i, a) in self.arms.iter().enumerate() {
            let s: f32 = x.iter().zip(&a.theta).map(|(u, v)| u * v).sum();
            if s > bs {
                (bi, bs) = (i, s);
            }
        }
        (bi, KernelAction::for_arm(bi))
    }
    pub fn observe(&mut self, ctx: &KernelContext, arm: usize, reward: f32) -> Result<()> {
        if arm >= NUM_ARMS || !reward.is_finite() || reward < 0.0 {
            return Err(err("invalid arm or reward"));
        }
        let (x, mut a, mut b) = (ctx.features(), self.arms[arm].a_mat, self.arms[arm].b_vec);
        for i in 0..6 {
            b[i] += x[i] * reward;
            for j in 0..6 {
                a[i * 6 + j] += x[i] * x[j];
            }
        }
        let sol = Matrix::from_vec(6, 6, a.to_vec())
            .map_err(err)?
            .cholesky_solve(&Vector::from_slice(&b))
            .map_err(err)?;
        let theta: [f32; 6] = sol.as_slice().try_into().map_err(|_| err("theta"))?;
        if theta.iter().any(|v| !v.is_finite()) {
            return Err(err("non-finite theta"));
        }
        self.arms[arm] = BanditArmState {
            a_mat: a,
            b_vec: b,
            theta,
            updates: self.arms[arm].updates.saturating_add(1),
        };
        Ok(())
    }
    pub fn step_env<E: LearnEnvironment>(
        &mut self,
        env: &mut E,
    ) -> Result<(usize, KernelAction, f32)> {
        let ctx = env.context();
        let (arm, act) = self.select(&ctx);
        let r = env.evaluate(act);
        self.observe(&ctx, arm, r)?;
        Ok((arm, act, r))
    }
    pub fn save_apr_bytes(&self) -> Result<Vec<u8>> {
        let mut flat = Vec::with_capacity(NUM_ARMS * 49);
        for a in &self.arms {
            flat.extend_from_slice(&a.a_mat);
            flat.extend_from_slice(&a.b_vec);
            flat.extend_from_slice(&a.theta);
            flat.push(a.updates as f32);
        }
        let mut w = AprV2Writer::new(AprV2Metadata::new("apr-learn-policy-v1"));
        w.add_f32_tensor("bandit.state", vec![NUM_ARMS, 49], &flat);
        w.write().map_err(|e| err(format!("apr write: {e}")))
    }
    pub fn load_apr_bytes(bytes: &[u8]) -> Result<Self> {
        let r = AprV2Reader::from_bytes(bytes).map_err(|e| err(format!("apr read: {e}")))?;
        let flat = (r.metadata().model_type == "apr-learn-policy-v1")
            .then(|| r.get_f32_tensor("bandit.state"))
            .flatten()
            .filter(|v| v.len() == NUM_ARMS * 49 && v.iter().all(|x| x.is_finite()))
            .ok_or_else(|| err("invalid checkpoint"))?;
        let mut out = Self::new(1.0)?;
        for (arm, row) in out.arms.iter_mut().zip(flat.chunks_exact(49)) {
            if (0..6).any(|i| row[i * 6 + i] <= 0.0) || row[48] < 0.0 || row[48].fract() != 0.0 {
                return Err(err("bad arm"));
            }
            arm.a_mat.copy_from_slice(&row[..36]);
            arm.b_vec.copy_from_slice(&row[36..42]);
            arm.theta.copy_from_slice(&row[42..48]);
            arm.updates = row[48] as u32;
        }
        Ok(out)
    }
}

#[cfg(test)]
#[path = "learn_policy_tests.rs"]
mod tests;
