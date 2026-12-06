//! SIM-L1: the bit-exact simulation kernel surface (PR 1a).
//!
//! * [`Sim`]: one step function plus a canonical state hash and an energy
//!   functional, so a run can be hashed and held to a drift bound.
//! * [`CanonicalHasher`]: SHA-256 over floats with one byte encoding on every
//!   target (`-0.0` becomes `+0.0`, every NaN becomes one quiet NaN, little
//!   endian).
//! * [`Yoshida4`] / [`ExplicitEuler`]: the Earth-Sun two-body problem under the
//!   4th-order symplectic Yoshida integrator and the planted falsifier.
//!
//! Math rule: only `+ - * /` and `sqrt`. IEEE-754 requires those five to be
//! correctly rounded, so they agree on x86_64, aarch64 and wasm32; the
//! libm transcendentals (`sin`, `cos`, `exp`, `ln`, `powf`, `powi`, `cbrt`, ...)
//! differ between libms and are banned in this file (checked by a test that
//! scans this source). Rust never fuses `a * b + c` into an FMA by itself.

use sha2::{Digest, Sha256};

/// Bits of the one NaN this module hashes.
pub const CANONICAL_NAN_BITS: u64 = 0x7ff8_0000_0000_0000;

/// Canonical bit pattern of a float: `-0.0 -> +0.0`, any NaN -> one NaN.
#[must_use]
pub fn canonical_f64_bits(x: f64) -> u64 {
    if x.is_nan() {
        CANONICAL_NAN_BITS
    } else if x == 0.0 {
        0
    } else {
        x.to_bits()
    }
}

/// SHA-256 over canonical float bytes.
#[derive(Clone, Default)]
pub struct CanonicalHasher {
    inner: Sha256,
}

impl CanonicalHasher {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    pub fn update_f64(&mut self, x: f64) {
        self.inner.update(canonical_f64_bits(x).to_le_bytes());
    }

    pub fn update_u64(&mut self, x: u64) {
        self.inner.update(x.to_le_bytes());
    }

    pub fn update_bytes(&mut self, b: &[u8]) {
        self.inner.update(b);
    }

    #[must_use]
    pub fn finalize(self) -> [u8; 32] {
        self.inner.finalize().into()
    }
}

/// Lowercase hex of a digest.
#[must_use]
pub fn hex(d: &[u8; 32]) -> String {
    use std::fmt::Write;
    d.iter().fold(String::with_capacity(64), |mut s, b| {
        let _ = write!(s, "{b:02x}");
        s
    })
}

/// A deterministic simulation.
pub trait Sim {
    /// Advance one fixed step.
    fn step(&mut self);
    /// Feed the full state, in a fixed order, to the hasher.
    fn hash_state(&self, h: &mut CanonicalHasher);
    /// Conserved quantity the drift bound is stated on.
    fn energy(&self) -> f64;
}

/// Hash chain `h_k = sha256(h_(k-1) || state_k)`, `h_(-1) = [0; 32]`, one link per
/// step after `step()`. Returns the final hash.
pub fn run_chain<S: Sim>(sim: &mut S, steps: usize) -> [u8; 32] {
    let mut prev = [0u8; 32];
    for _ in 0..steps {
        sim.step();
        let mut h = CanonicalHasher::new();
        h.update_bytes(&prev);
        sim.hash_state(&mut h);
        prev = h.finalize();
    }
    prev
}

/// Relative energy drift `|E_k - E_0| / |E_0|` after each step; stops at the
/// first step that exceeds `tol` and returns it, else `None`.
pub fn first_step_over_drift<S: Sim>(sim: &mut S, steps: usize, tol: f64) -> Option<usize> {
    let e0 = sim.energy();
    for k in 1..=steps {
        sim.step();
        let drift = (sim.energy() - e0).abs() / e0.abs();
        if drift.is_nan() || drift > tol {
            return Some(k);
        }
    }
    None
}

/// Largest relative energy drift over `steps` steps.
pub fn max_drift<S: Sim>(sim: &mut S, steps: usize) -> f64 {
    let e0 = sim.energy();
    let mut worst = 0.0f64;
    for _ in 0..steps {
        sim.step();
        let d = (sim.energy() - e0).abs() / e0.abs();
        if d > worst || d.is_nan() {
            worst = d;
        }
    }
    worst
}

/// 4 pi^2: GM of the Sun in AU^3 / yr^2.
pub const GM_SUN: f64 = 39.478_417_604_357_434;
/// Earth orbital eccentricity (J2000 mean).
pub const EARTH_ECC: f64 = 0.016_710_22;
/// Yoshida (1990) coefficients, `w1 = 1/(2 - 2^(1/3))`, `w0 = -2^(1/3) w1`,
/// written as literals because `cbrt`/`powf` are banned here.
pub const YOSHIDA_W1: f64 = 1.351_207_191_959_657_6;
pub const YOSHIDA_W0: f64 = -1.702_414_383_919_315_3;

/// Earth in the field of a fixed Sun (planar), units AU / yr.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TwoBody {
    pub x: f64,
    pub y: f64,
    pub vx: f64,
    pub vy: f64,
    pub dt: f64,
}

impl TwoBody {
    /// Earth at perihelion: `r = 1 - e`, `v = 2 pi sqrt((1 + e) / (1 - e))`.
    #[must_use]
    pub fn earth_sun(dt: f64) -> Self {
        let two_pi = 6.283_185_307_179_586;
        let v = two_pi * ((1.0 + EARTH_ECC) / (1.0 - EARTH_ECC)).sqrt();
        Self {
            x: 1.0 - EARTH_ECC,
            y: 0.0,
            vx: 0.0,
            vy: v,
            dt,
        }
    }

    fn accel(x: f64, y: f64) -> (f64, f64) {
        let r2 = x * x + y * y;
        let r = r2.sqrt();
        let k = GM_SUN / (r2 * r);
        (-k * x, -k * y)
    }

    fn total_energy(&self) -> f64 {
        let r = (self.x * self.x + self.y * self.y).sqrt();
        0.5 * (self.vx * self.vx + self.vy * self.vy) - GM_SUN / r
    }

    fn hash(&self, h: &mut CanonicalHasher) {
        for v in [self.x, self.y, self.vx, self.vy] {
            h.update_f64(v);
        }
    }

    /// One velocity-Verlet (leapfrog) sub-step of size `c * dt`.
    fn leapfrog(&mut self, h: f64) {
        let (ax, ay) = Self::accel(self.x, self.y);
        self.vx += 0.5 * h * ax;
        self.vy += 0.5 * h * ay;
        self.x += h * self.vx;
        self.y += h * self.vy;
        let (ax, ay) = Self::accel(self.x, self.y);
        self.vx += 0.5 * h * ax;
        self.vy += 0.5 * h * ay;
    }
}

/// 4th-order symplectic Yoshida: leapfrog at `w1 dt`, `w0 dt`, `w1 dt`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Yoshida4(pub TwoBody);

impl Sim for Yoshida4 {
    fn step(&mut self) {
        let dt = self.0.dt;
        self.0.leapfrog(YOSHIDA_W1 * dt);
        self.0.leapfrog(YOSHIDA_W0 * dt);
        self.0.leapfrog(YOSHIDA_W1 * dt);
    }
    fn hash_state(&self, h: &mut CanonicalHasher) {
        self.0.hash(h);
    }
    fn energy(&self) -> f64 {
        self.0.total_energy()
    }
}

/// Planted falsifier: explicit (forward) Euler, not symplectic.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ExplicitEuler(pub TwoBody);

impl Sim for ExplicitEuler {
    fn step(&mut self) {
        let b = &mut self.0;
        let (ax, ay) = TwoBody::accel(b.x, b.y);
        b.x += b.dt * b.vx;
        b.y += b.dt * b.vy;
        b.vx += b.dt * ax;
        b.vy += b.dt * ay;
    }
    fn hash_state(&self, h: &mut CanonicalHasher) {
        self.0.hash(h);
    }
    fn energy(&self) -> f64 {
        self.0.total_energy()
    }
}

// END-PROD
