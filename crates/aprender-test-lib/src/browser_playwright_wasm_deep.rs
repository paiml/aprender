//! Wave 4C: WASM-First Deep Inspection & Linear Memory Verification for [`crate::browser::Page`]:
//! - `wasm_memory_stats(expr)` (exact 64KiB page count, `byteLength`, `SharedArrayBuffer` check)
//! - `measure_wasm_memory_delta(expr, action_js)` (detects `WebAssembly.Memory.grow()` leaks)
//! - `assert_wasm_memory_bounded(expr, max_bytes)` (budget gate for WASM linear memory)
//! - `verify_wasm_exports(expr, required)` (contract check on live `WebAssembly.Instance.exports`)

use serde::{Deserialize, Serialize};

#[cfg(feature = "browser")]
use crate::browser::Page;
#[cfg(feature = "browser")]
use crate::result::{ProbarError, ProbarResult};

/// WASM page size constant (64 KiB per WebAssembly specification).
pub const WASM_PAGE_BYTES: u64 = 65_536;

/// Snapshot of a live `WebAssembly.Memory` buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct WasmMemoryStats {
    /// Number of 64 KiB WebAssembly linear memory pages.
    pub pages: u64,
    /// Total `buffer.byteLength` in bytes.
    pub byte_length: u64,
    /// True if backed by a `SharedArrayBuffer` (threaded WASM / COOP+COEP).
    pub is_shared: bool,
}

/// Measured change in a `WebAssembly.Memory` buffer across an action.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct WasmMemoryDelta {
    /// Byte length before the action.
    pub before_bytes: u64,
    /// Byte length after the action.
    pub after_bytes: u64,
    /// Signed change in bytes (`after_bytes - before_bytes`).
    pub delta_bytes: i64,
    /// Page count before the action.
    pub before_pages: u64,
    /// Page count after the action.
    pub after_pages: u64,
}

impl WasmMemoryDelta {
    /// Construct a delta from before/after snapshots.
    #[must_use]
    pub fn from_snapshots(before: WasmMemoryStats, after: WasmMemoryStats) -> Self {
        let delta_bytes = i64::try_from(after.byte_length)
            .unwrap_or(i64::MAX)
            .saturating_sub(i64::try_from(before.byte_length).unwrap_or(i64::MAX));
        Self {
            before_bytes: before.byte_length,
            after_bytes: after.byte_length,
            delta_bytes,
            before_pages: before.pages,
            after_pages: after.pages,
        }
    }
}

#[cfg(feature = "browser")]
mod wasm_deep_impl {
    use super::*;

    impl Page {
        /// Inspect a live `WebAssembly.Memory` object referenced by `memory_js_expr`
        /// (for example `"window.__wasm.memory"`).
        pub async fn wasm_memory_stats(
            &self,
            memory_js_expr: &str,
        ) -> ProbarResult<WasmMemoryStats> {
            #[derive(Deserialize)]
            struct Raw {
                ok: bool,
                pages: u64,
                byte_length: u64,
                is_shared: bool,
                reason: String,
            }
            let script = format!(
                r#"(() => {{
                    const mem = ({memory_js_expr});
                    if (!(mem instanceof WebAssembly.Memory) || !mem.buffer || typeof mem.buffer.byteLength !== 'number') {{
                        return {{ ok: false, pages: 0, byte_length: 0, is_shared: false, reason: 'expression did not resolve to WebAssembly.Memory' }};
                    }}
                    const len = mem.buffer.byteLength;
                    if (len === 0 || (len % 65536) !== 0) {{
                        return {{ ok: false, pages: 0, byte_length: 0, is_shared: false, reason: 'detached or non-page-aligned WebAssembly.Memory buffer' }};
                    }}
                    const shared = typeof SharedArrayBuffer !== 'undefined' && (mem.buffer instanceof SharedArrayBuffer);
                    return {{
                        ok: true,
                        pages: Math.floor(len / 65536),
                        byte_length: len,
                        is_shared: shared,
                        reason: ''
                    }};
                }})()"#
            );
            let raw: Raw = self.eval_wasm(&script).await?;
            if !raw.ok {
                return Err(ProbarError::PageError {
                    message: format!("wasm_memory_stats({memory_js_expr}): {}", raw.reason),
                });
            }
            Ok(WasmMemoryStats {
                pages: raw.pages,
                byte_length: raw.byte_length,
                is_shared: raw.is_shared,
            })
        }

        /// Execute `action_js` and measure exact `WebAssembly.Memory` growth in pages and bytes.
        pub async fn measure_wasm_memory_delta(
            &self,
            memory_js_expr: &str,
            action_js: &str,
        ) -> ProbarResult<WasmMemoryDelta> {
            let before = self.wasm_memory_stats(memory_js_expr).await?;
            let wrapped = format!("(async () => {{ await ({action_js}); return true; }})()");
            let _: bool = self.eval_wasm(&wrapped).await?;
            let after = self.wasm_memory_stats(memory_js_expr).await?;
            Ok(WasmMemoryDelta::from_snapshots(before, after))
        }

        /// Assert that a live `WebAssembly.Memory` instance stays at or below `max_bytes`.
        pub async fn assert_wasm_memory_bounded(
            &self,
            memory_js_expr: &str,
            max_bytes: u64,
        ) -> ProbarResult<WasmMemoryStats> {
            let stats = self.wasm_memory_stats(memory_js_expr).await?;
            if stats.byte_length > max_bytes {
                return Err(ProbarError::AssertionError {
                    message: format!(
                        "WASM linear memory exceeded budget: {} bytes ({} pages) > {} max_bytes",
                        stats.byte_length, stats.pages, max_bytes
                    ),
                });
            }
            Ok(stats)
        }

        /// Verify that a live `WebAssembly.Instance` (or its `.exports` object) exposes every
        /// symbol in `required_exports`, returning the sorted list of all discovered exports.
        pub async fn verify_wasm_exports(
            &self,
            exports_js_expr: &str,
            required_exports: &[&str],
        ) -> ProbarResult<Vec<String>> {
            #[derive(Deserialize)]
            struct Raw {
                ok: bool,
                names: Vec<String>,
            }
            let script = format!(
                r#"(() => {{
                    const obj = ({exports_js_expr});
                    if (!obj || typeof obj !== 'object') return {{ ok: false, names: [] }};
                    const target = obj.exports && typeof obj.exports === 'object' ? obj.exports : obj;
                    return {{ ok: true, names: Object.keys(target).sort() }};
                }})()"#
            );
            let raw: Raw = self.eval_wasm(&script).await?;
            if !raw.ok {
                return Err(ProbarError::PageError {
                    message: format!(
                        "verify_wasm_exports({exports_js_expr}): target is not a WebAssembly instance or exports object"
                    ),
                });
            }
            let missing: Vec<&str> = required_exports
                .iter()
                .copied()
                .filter(|req| !raw.names.iter().any(|n| n == req))
                .collect();
            if !missing.is_empty() {
                return Err(ProbarError::AssertionError {
                    message: format!(
                        "WASM instance missing required exports: {:?} (found: {:?})",
                        missing, raw.names
                    ),
                });
            }
            Ok(raw.names)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wasm_memory_delta_computes_exact_growth() {
        let before = WasmMemoryStats {
            pages: 1,
            byte_length: WASM_PAGE_BYTES,
            is_shared: false,
        };
        let after = WasmMemoryStats {
            pages: 3,
            byte_length: 3 * WASM_PAGE_BYTES,
            is_shared: false,
        };
        let delta = WasmMemoryDelta::from_snapshots(before, after);
        assert_eq!(delta.delta_bytes, 131_072);
        assert_eq!(delta.before_pages, 1);
        assert_eq!(delta.after_pages, 3);
    }
}
