// Compiled witness for README.md "## Library usage" (F-FR-U00-010).
// readme_contract.rs asserts this file contains the README block verbatim (the
// whole of examples/linear_regression.rs), so the snippet the README promises
// is compiled here and its `main` is executed by `readme_library_snippet`.
// rustfmt is skipped on purpose: the README block must stay byte-for-byte here.
#[rustfmt::skip]
mod verbatim {
// Fit a line with the `aprender` library. The README includes this file verbatim.

use aprender::linear_model::LinearRegression;
use aprender::prelude::{Matrix, Vector};
use aprender::traits::Estimator;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // y = 2x + 1
    let x = Matrix::from_vec(4, 1, vec![1.0, 2.0, 3.0, 4.0])?;
    let y = Vector::from_slice(&[3.0, 5.0, 7.0, 9.0]);

    let mut model = LinearRegression::new();
    model.fit(&x, &y)?;
    assert!(model.score(&x, &y) > 0.99);
    Ok(())
}
pub fn run() { main().expect("README example runs"); }
}

pub fn readme_library_snippet() {
    verbatim::run();
}
