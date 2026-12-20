//! Enforces the 256 MiB linear memory ceiling on `wasm32` `cdylib` builds (`WSC-05`).

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    if std::env::var("CARGO_CFG_TARGET_ARCH").as_deref() == Ok("wasm32") {
        println!("cargo:rustc-cdylib-link-arg=--max-memory=268435456");
    }
}
