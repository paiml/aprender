//! Live CLI entrypoint printing the 6-capability WASM showcase manifest JSON.

fn main() {
    println!("{}", aprender_wasm_showcase::showcase_capabilities_json());
}
