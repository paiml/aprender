//! Minimal GRPO loss + enforcing ABBA promotion gate example (`cargo run --example grpo`).
use aprender::online::grpo::{GrpoConfig, GrpoLoss};
use aprender::online::promotion_gate::{require_abba_promotion, AbbaRound, PromotionConfig};

fn main() -> aprender::error::Result<()> {
    let grpo = GrpoLoss::new(GrpoConfig::default())?;
    let loss = grpo.compute_loss(&[-1.0, -1.2], &[-1.0, -1.0], &[-1.1, -1.1], &[1.0, 0.0])?;
    let s1 = [AbbaRound {
        a1: 10.0,
        b1: 11.0,
        b2: 11.5,
        a2: 10.5,
    }; 3];
    let s2 = [AbbaRound {
        a1: 10.0,
        b1: 12.0,
        b2: 12.5,
        a2: 10.5,
    }; 3];
    let median_gain = require_abba_promotion(&[&s1, &s2], &PromotionConfig::default())?;
    println!("GRPO loss: {loss:.6}, promoted median_gain: {median_gain:.4}");
    Ok(())
}
