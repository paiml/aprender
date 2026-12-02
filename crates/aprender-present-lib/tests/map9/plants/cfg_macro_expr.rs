fn is_wasm() -> bool {
    cfg!(target_arch = "wasm32")
}
