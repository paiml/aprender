//! Precision Quantization Compiler (`nagi-quant` mathematical core).
//!
//! Pure-Rust implementation of the mathematical quantization compiler primitives
//! from `nagisanzenin/nagi-quant` (Apache-2.0):
//!
//! - `allocator`: Budget-constrained mixed-precision bit-allocation solver.
//! - `gauge`: Gauge-invariant transform & rotation primitives.
//! - `schur_cdq`: Inversion-free Block-Newton Schur-CDQ, Ledoit-Wolf shrinkage,
//!   IEEE-754 FP16 bracketing, coupled 2D `(d, dmin)` 4-corner KKT, softcap-Fisher
//!   curvature, and deployed-stream `hv_q` Pareto guards.
//! - `predictive_bridge`: Pillar XVIII predictive bridge, surrogate identifiability
//!   envelopes, 4-tier screening gate, 3-channel repetition loop detector, and
//!   boilerplate-masked zero-leak scanner.

pub mod allocator;
pub mod gauge;
pub mod predictive_bridge;
pub mod schur_cdq;
