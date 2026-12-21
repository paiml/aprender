//! Minimal GRPO loss example (`cargo run --example grpo`).
use aprender::online::grpo::{GrpoConfig, GrpoLoss};

fn main() -> aprender::error::Result<()> {
    let grpo = GrpoLoss::new(GrpoConfig::default())?;
    let loss = grpo.compute_loss(&[-1.0, -1.2], &[-1.0, -1.0], &[-1.1, -1.1], &[1.0, 0.0])?;
    println!("GRPO loss: {loss:.6}");
    Ok(())
}
