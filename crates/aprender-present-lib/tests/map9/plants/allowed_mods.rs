#[cfg(target_arch = "wasm32")]
mod browser_only;

#[cfg(not(target_arch = "wasm32"))]
mod native_only;

#[cfg(test)]
mod tests {}
