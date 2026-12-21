//! Deterministic contextual bandit policy for `apr learn` (APR-LEARN-001).
use crate::error::{AprenderError, Result};
use crate::primitives::{Matrix, Vector};
pub const NUM_ARMS: usize = 4;
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QuantFormat {
    Q4K = 1,
    Q5K = 2,
    Q6K = 3,
    Iq4Nl = 4,
    Q8_0 = 5,
}
impl QuantFormat {
    pub fn parse(s: &str) -> Result<Self> {
        let q = [Self::Q4K, Self::Q5K, Self::Q6K, Self::Iq4Nl, Self::Q8_0];
        let p = ["q4k", "q5k", "q6k", "iq4nl", "q8_0"]
            .iter()
            .position(|&x| x == s);
        p.map(|i| q[i]).ok_or_else(|| err("unknown quant"))
    }
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KernelContext {
    pub shape: [u32; 3],
    pub quant: QuantFormat,
    pub batch: u32,
    pub sm_tier: u32,
}
impl KernelContext {
    pub fn features(&self) -> [f32; 6] {
        let (l, [m, k, n]) = (|v: u32| (v as f32 + 1.0).ln(), self.shape);
        let (q, t) = (
            f32::from(self.quant as u8) * 0.2,
            self.sm_tier as f32 / 100.0,
        );
        [l(m), l(k), l(n), q, l(self.batch), t]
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
        let i = if arm < 4 { arm } else { 3 };
        Self {
            num_warps: [4, 8, 8, 4][i],
            tile_size: [64, 128, 256, 128][i],
            prefetch_dist: [1, 2, 3, 2][i],
            dispatch_path: i as u8,
        }
    }
}
pub trait LearnEnvironment {
    fn context(&self) -> KernelContext;
    fn evaluate(&mut self, action: KernelAction) -> f32;
}
impl LearnEnvironment for (KernelContext, f32) {
    fn context(&self) -> KernelContext {
        self.0
    }
    fn evaluate(&mut self, _: KernelAction) -> f32 {
        self.1
    }
}
#[derive(Debug, Clone, PartialEq)]
pub struct MacroKernelPolicy {
    pub a_mat: [[f32; 36]; 4],
    pub b_vec: [[f32; 6]; 4],
    pub theta: [[f32; 6]; 4],
    pub updates: [u64; 4],
}
fn err(m: impl Into<String>) -> AprenderError {
    AprenderError::FormatError { message: m.into() }
}
impl MacroKernelPolicy {
    pub fn new(lambda: f32) -> Result<Self> {
        if !lambda.is_finite() || lambda <= 0.0 {
            return Err(err("lambda must be > 0"));
        }
        let (mut a, z) = ([0.0f32; 36], [[0.0; 6]; 4]);
        (0..6).for_each(|i| a[i * 6 + i] = lambda);
        let (a_mat, b_vec, theta, updates) = ([a; 4], z, z, [0; 4]);
        Ok(Self {
            a_mat,
            b_vec,
            theta,
            updates,
        })
    }
    pub fn select(&self, ctx: &KernelContext) -> (usize, KernelAction) {
        let (x, mut bi, mut bs) = (ctx.features(), 0, f32::NEG_INFINITY);
        for (i, t) in self.theta.iter().enumerate() {
            let s: f32 = x.iter().zip(t).map(|(u, v)| u * v).sum();
            if s > bs {
                (bi, bs) = (i, s);
            }
        }
        (bi, KernelAction::for_arm(bi))
    }
    pub fn observe(&mut self, ctx: &KernelContext, arm: usize, r: f32) -> Result<()> {
        if arm >= NUM_ARMS || !r.is_finite() || r < 0.0 {
            return Err(err("invalid arm or reward"));
        }
        let (x, mut a, mut b) = (ctx.features(), self.a_mat[arm], self.b_vec[arm]);
        for i in 0..6 {
            b[i] += x[i] * r;
            (0..6).for_each(|j| a[i * 6 + j] += x[i] * x[j]);
        }
        let s = Matrix::from_vec(6, 6, a.to_vec())
            .and_then(|m| m.cholesky_solve(&Vector::from_slice(&b)))
            .map_err(err)?;
        let theta: [f32; 6] = s.as_slice().try_into().map_err(|_| err("theta"))?;
        if theta.iter().any(|v| !v.is_finite()) {
            return Err(err("non-finite theta"));
        }
        (self.a_mat[arm], self.b_vec[arm], self.theta[arm]) = (a, b, theta);
        self.updates[arm] = self.updates[arm].saturating_add(1);
        Ok(())
    }
    pub fn step_env(
        &mut self,
        env: &mut impl LearnEnvironment,
    ) -> Result<(usize, KernelAction, f32)> {
        let ctx = env.context();
        let (arm, act) = self.select(&ctx);
        let r = env.evaluate(act);
        self.observe(&ctx, arm, r).map(|()| (arm, act, r))
    }
}
#[cfg(test)]
#[path = "learn_policy_tests.rs"]
mod tests;
