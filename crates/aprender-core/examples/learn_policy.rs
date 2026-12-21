//! Minimal `MacroKernelPolicy` example (`cargo run --example learn_policy`).
use aprender::online::learn_policy::{KernelContext, MacroKernelPolicy};
fn main() -> aprender::error::Result<()> {
    let (mut pol, ctx) = (MacroKernelPolicy::new(1.0)?, KernelContext::default());
    let (arm, act) = pol.select(&ctx);
    pol.observe(&ctx, arm, 1.25)?;
    let n = MacroKernelPolicy::load_apr_bytes(&pol.save_apr_bytes()?)?.arms[arm].updates;
    println!("arm={arm} warps={} updates={n}", act.num_warps);
    Ok(())
}
