#[cfg(target_arch = "wasm32")]
fn gated() -> u32 {
    1
}

fn ungated() -> u32 {
    0
}
