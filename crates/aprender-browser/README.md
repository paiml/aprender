# aprender-browser

Pure-Rust, zero-cloud-relay, `#![forbid(unsafe_code)]` browser automation core (`APR-BROWSER-001` Track A PR-1).

## Security & Correctness Invariants
- **Policy (`policy`)**: Deterministic `BrowserPolicy::evaluate(&ActionCtx) -> PolicyDecision` mirroring `BrowserPolicy.lean`. Strict IP-only loopback (`Host::Ipv4(LOCALHOST)` / `Host::Ipv6(LOCALHOST)`, never DNS `"localhost"`), `allow_loopback_any_port = false` with explicit port allowlist, `EvalJs` structurally impossible on `Authenticated` profiles, `Other` schemes (`file:`, `javascript:`, `data:`, `chrome:`, `blob:`) always denied, and operator-maintained static WebMCP mutation class map (unknown = mutating = denied).
- **Pre-Egress Gating (`egress`)**: `Fetch.enable` (`requestStage: "Request"`) across main frame, OOPIF `iframe`, `worker`, `shared_worker`, and `service_worker`, issuing `Fetch.failRequest("BlockedByClient")` before egress on non-allowlisted redirects or sub-resources (`BR-003c`), plus belt-and-braces `Page.frameNavigated` abort.
- **Canonical Redactor (`redactor`)**: Single canonical regex + header-class redactor covering console output, URL query & fragment (`#access_token=...`), `postData`, WebSocket frames, `Log.entryAdded`, JS dialog messages, password inputs, per-tab dynamic secrets, and per-response nonce `<untrusted_browser_data>` echo refusal (`BR-004`).
- **A11y Pruner (`a11y`)**: Interactive-roles-first priority queue enforcing a single byte budget (default `12,288` bytes, `max_nodes = 400`) returning `{ truncated, frontier }` (`BR-005`).
- **SPA `nav_epoch` (`nav`)**: Increments on both `Page.frameNavigated` and `Page.navigatedWithinDocument` (`history.pushState`), rejecting stale refs (`BR-006`).
- **Anti-Clickjacking (`occlusion`)**: Verifies visibility, opacity, viewport containment, and `DOM.getNodeForLocation(center) == backendNodeId`, else `E_OCCLUDED` (`BR-007`).

Part of the [aprender](https://github.com/paiml/aprender) monorepo.
