//! MAP-4 browser bundle loader (APR-MAP-001 MAP-4 slice S6a, PMAT-7512).
//!
//! The browser side of `bundle::store`. `MapBundle::open_url` fetches `<base>/manifest.json` and
//! every eager part over `window.fetch`, then opens. `MapBundle::from_buffers` takes the bytes
//! from the caller instead. A lazy part is fetched once, on the first `lazy_rows` call for its
//! table, and only when the bundle was opened by URL. Every error is a JS string naming the part.

use js_sys::{Array, Uint8Array};
use wasm_bindgen::prelude::*;
use wasm_bindgen::JsCast;
use wasm_bindgen_futures::JsFuture;
use web_sys::{Response, Window};

use crate::bundle::decode::BundleError;
use crate::bundle::store::{Loader, OpenBundle, SharedStore};

fn js_err(e: BundleError) -> JsValue {
    JsValue::from_str(&e.to_string())
}

/// GET `url` and return the body bytes. A non-2xx status is an error that names the URL.
async fn fetch_bytes(url: &str) -> Result<Vec<u8>, JsValue> {
    let window: Window = web_sys::window().ok_or_else(|| JsValue::from_str("no window"))?;
    let response: Response = JsFuture::from(window.fetch_with_str(url)).await?.dyn_into()?;
    if !response.ok() {
        let status = response.status();
        return Err(JsValue::from_str(&format!("fetch of `{url}` failed with status {status}")));
    }
    let buffer = JsFuture::from(response.array_buffer()?).await?;
    Ok(Uint8Array::new(&buffer).to_vec())
}

/// A bundle opened in the browser.
#[wasm_bindgen]
pub struct MapBundle {
    open: OpenBundle,
    store: SharedStore,
    /// The URL base when opened by URL; `None` for `from_buffers`, where nothing can be fetched.
    base: Option<String>,
}

#[wasm_bindgen]
impl MapBundle {
    /// Fetch `<base>/manifest.json` and every eager part, then open the bundle. Lazy parts are
    /// not fetched here.
    ///
    /// # Errors
    ///
    /// A JS error naming the URL that failed, or the bundle error that refused the open.
    pub async fn open_url(base: String) -> Result<MapBundle, JsValue> {
        let manifest = fetch_bytes(&format!("{base}/manifest.json")).await?;
        let loader = Loader::from_manifest(&manifest).map_err(js_err)?;
        let store = SharedStore::new();
        for name in loader.eager_names() {
            let bytes = fetch_bytes(&format!("{base}/{name}")).await?;
            store.insert(&name, bytes);
        }
        let open = loader.open(store.clone()).map_err(js_err)?;
        Ok(MapBundle { open, store, base: Some(base) })
    }

    /// Open from buffers: `parts[i]` holds the bytes of the part `names[i]`. Eager parts must be
    /// supplied here; a lazy part that is missing is refused by name on its first `lazy_rows`.
    ///
    /// # Errors
    ///
    /// A JS error when `names` and `parts` differ in length, a part is not a `Uint8Array`, or a
    /// name is not in the manifest or is given twice (the message names the part); and the
    /// bundle error that refuses the open.
    pub fn from_buffers(
        manifest: &[u8],
        names: Vec<String>,
        parts: Array,
    ) -> Result<MapBundle, JsValue> {
        if names.len() != parts.length() as usize {
            let msg = format!("from_buffers: {} names for {} parts", names.len(), parts.length());
            return Err(JsValue::from_str(&msg));
        }
        let loader = Loader::from_manifest(manifest).map_err(js_err)?;
        loader.check_supplied(&names).map_err(|e| JsValue::from_str(&e.to_string()))?;
        let store = SharedStore::new();
        for (i, name) in names.iter().enumerate() {
            let bytes: Uint8Array = parts.get(i as u32).dyn_into()?;
            store.insert(name, bytes.to_vec());
        }
        let open = loader.open(store.clone()).map_err(js_err)?;
        Ok(MapBundle { open, store, base: None })
    }

    /// Row count of a lazy table. When its part is not yet in the store and the bundle was
    /// opened by URL, fetch `<base>/<name>` once and insert it before reading. A call that
    /// overlaps a fetch already in flight for the same part is refused at once, with
    /// "already loading", and does not fetch: the first call's fetch is the only one.
    ///
    /// # Errors
    ///
    /// A JS error naming the part that is already loading or failed to fetch, or the bundle
    /// error for the table.
    pub async fn lazy_rows(&self, table: String) -> Result<u32, JsValue> {
        if let (Some(name), Some(base)) = (self.open.lazy_name(&table), self.base.as_ref()) {
            if !self.store.contains(&name) {
                if !self.store.begin_fetch(&name) {
                    return Err(JsValue::from_str(&format!(
                        "lazy part `{name}` is already loading"
                    )));
                }
                match fetch_bytes(&format!("{base}/{name}")).await {
                    Ok(bytes) => self.store.insert(&name, bytes),
                    Err(e) => {
                        self.store.fail_fetch(&name);
                        return Err(e);
                    }
                }
            }
        }
        let rows = self.open.lazy(&table).map_err(js_err)?;
        u32::try_from(rows).map_err(|_| JsValue::from_str("row count exceeds u32"))
    }

    /// Row count of an eager table, or `undefined` when the manifest has no eager table by that
    /// name.
    #[must_use]
    pub fn eager_rows(&self, table: &str) -> Option<u32> {
        self.open.eager_rows(table).and_then(|n| u32::try_from(n).ok())
    }

    /// Every part name asked of the store, in request order.
    #[must_use]
    pub fn requests(&self) -> Vec<String> {
        self.store.requests()
    }
}
