# aprender-cdp

Canonical pure-Rust Chrome DevTools Protocol (CDP) transport shared by `aprender-browser` and `probar` (`aprender-test-lib`).

## Transport Priority
1. **Primary (`--remote-debugging-pipe`, fd 3/4):** NUL-delimited (`0x00`) JSON-RPC 2.0 over anonymous pipes. Zero TCP listeners, zero `DevToolsActivePort` races, zero `/json` HTTP endpoints, zero DNS-rebinding exposure.
2. **Opt-in TCP loopback fallback:** Enforces `SocketAddr::ip().is_loopback()`, explicit `--remote-allow-origins=<random-token>`, and refuses stale/forged `DevToolsActivePort` files.

## Included Modules
- `protocol`: Distinct CDP identifier newtypes (`BackendNodeId`, `NodeId`, `RemoteObjectId`, `SessionId`, `TargetId`) and typed JSON-RPC 2.0 builders for `Browser`, `Target`, `Fetch`, `Page`, `Accessibility`, `DOM`, `Input`, `Network`, and `Log`.
- `transport`: `CdpTransport` trait, `PipeTransport` (bounded NUL-framed multiplexer), and `TcpFallbackConfig`.
- `dialog`: `tokio::select!` load-time dialog race resolver preventing `Page.navigate` deadlocks on `alert()`/`confirm()`/`prompt()` (`BR-006`).
- `chrome_args`: Strict allowlist builder for Chrome launch arguments.

Part of the [aprender](https://github.com/paiml/aprender) monorepo.
