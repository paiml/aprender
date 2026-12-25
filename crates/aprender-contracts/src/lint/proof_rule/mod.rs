//! A change to code that serves or trains a model needs a Lean theorem, bound by a contract and run as a test.
//! Nothing here is enforced until the refinement gate calls it.

pub mod change;
pub mod claims;
pub mod extras;
pub mod gate;
pub mod items;
pub mod judge;
pub mod names;
pub mod paths;
pub mod scope;
pub mod statement;
pub mod theorems;
pub mod tokens;
pub mod walk;
