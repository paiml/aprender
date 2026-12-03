#![doc = include_str!("../README.md")]

pub mod error;
pub mod instance;
pub mod model;
pub mod solver;

// Re-exports for convenience
pub use error::{TspError, TspResult};
pub use instance::TspInstance;
pub use model::TspModel;
pub use solver::{
    AcoSolver, Budget, GaSolver, HybridSolver, SolutionTier, TabuSolver, TspAlgorithm, TspSolution,
    TspSolver,
};
