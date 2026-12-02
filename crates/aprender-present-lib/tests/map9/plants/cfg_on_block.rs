fn with_block() -> u32 {
    #[cfg(target_arch = "wasm32")]
    {
        let _x = 1;
    }
    0
}
