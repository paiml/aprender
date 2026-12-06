//! Emits `sim_boot.js` for the wasm-bindgen loader named by the first CLI argument.
//!
//! Usage:
//! ```sh
//! cargo run -p aprender-simulate-webgl --example sim_boot -- aprender_simulate_webgl.js > sim_boot.js
//! ```

use aprender_simulate_webgl::boot::{boot_js, DEFAULT_LOADER_FILENAME};

fn main() {
    let loader = std::env::args()
        .nth(1)
        .unwrap_or_else(|| DEFAULT_LOADER_FILENAME.to_string());
    match boot_js(&loader) {
        Ok(js) => print!("{js}"),
        Err(err) => {
            eprintln!("error: {err}");
            std::process::exit(1);
        }
    }
}
