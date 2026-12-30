#[cfg(test)]
mod compile_server_codegen_tests {
    use super::*;

    #[test]
    fn generate_cli_and_server_default_to_localhost_with_api_key_auth() {
        let info = ModelInfo {
            name: "test".to_string(),
            model_type: "gpt".to_string(),
            param_count: 1000,
            tensor_count: 2,
            file_size: 100,
        };
        let src = generate_main_rs("test", &info);
        assert!(src.contains("DEFAULT_HOST: &str = \"127.0.0.1\""));
        assert!(src.contains("default_value = DEFAULT_HOST"));
        assert!(src.contains("host: String"));
        assert!(src.contains("api_key: Option<String>"));
        assert!(src.contains("subtle::ConstantTimeEq"));
        assert!(src.contains("APR_API_KEY_HASH"));
        assert!(src.contains("APR_API_KEY"));
        assert!(
            !src.contains("0.0.0.0"),
            "generated server must not hardcode 0.0.0.0"
        );

        let toml = generate_cargo_toml("test");
        assert!(toml.contains("sha2 = \"0.10\""));
        assert!(toml.contains("subtle = \"2\""));

        // In --serve mode, API-key validation must run BEFORE writing model bytes to disk.
        let main_body = src.split("fn main()").nth(1).expect("fn main present");
        let (pre_serve, after_serve) = main_body
            .split_once("if cli.serve")
            .expect("if cli.serve branch");
        assert!(
            !pre_serve.contains("materialize_model"),
            "materialize_model must not run before if cli.serve"
        );
        let (serve_block, _) = after_serve
            .split_once("return;")
            .expect("if cli.serve block must end with return;");
        let key_pos = serve_block
            .find("resolve_api_key_hash(")
            .expect("resolve_api_key_hash in serve block");
        let mat_pos = serve_block
            .find("materialize_model()")
            .expect("materialize_model in serve block");
        assert!(
            key_pos < mat_pos,
            "resolve_api_key_hash must precede materialize_model() in --serve block"
        );
        let (_, start_server_body) = src
            .split_once("fn start_server(")
            .expect("fn start_server present");
        assert!(
            start_server_body.contains("format_listen_addr("),
            "generated start_server must format listen address with IPv6 bracketing"
        );
        assert!(
            start_server_body.contains("serve_compiled_with_shutdown("),
            "generated start_server must delegate to shared serve_compiled_with_shutdown"
        );
    }
}

#[cfg(all(test, feature = "inference"))]
#[path = "compile_server_template.rs"]
mod compiled_server_template;

#[cfg(all(test, feature = "inference"))]
mod compiled_server_auth_tests {
    use super::compiled_server_template as template;

    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    async fn send_http(addr: std::net::SocketAddr, raw_req: &str) -> String {
        let mut stream = tokio::net::TcpStream::connect(addr)
            .await
            .expect("connect to test server");
        stream
            .write_all(raw_req.as_bytes())
            .await
            .expect("write HTTP request");
        stream.flush().await.expect("flush HTTP request");
        let mut buf = Vec::new();
        stream
            .read_to_end(&mut buf)
            .await
            .expect("read HTTP response");
        String::from_utf8_lossy(&buf).into_owned()
    }

    #[test]
    fn resolve_api_key_hash_precedence_and_fail_closed() {
        let secret = "test-secret-key";
        let secret_hash = template::sha256_32(secret.as_bytes());
        let mut hex = String::with_capacity(64);
        for b in secret_hash {
            hex.push_str(&format!("{b:02x}"));
        }

        // Empty or whitespace-only --api-key fails closed.
        assert!(template::resolve_api_key_hash_from(Some(""), None, None).is_err());
        assert!(template::resolve_api_key_hash_from(Some("   "), None, None).is_err());
        assert!(template::resolve_api_key_hash(Some("")).is_err());
        assert_eq!(
            template::resolve_api_key_hash(Some(secret)).expect("flag hash"),
            Some(secret_hash)
        );

        // Malformed or whitespace-only APR_API_KEY_HASH fails closed even when APR_API_KEY is set.
        assert!(
            template::resolve_api_key_hash_from(None, Some("not-a-hash"), Some("fallback"))
                .is_err()
        );
        assert!(template::resolve_api_key_hash_from(None, Some("   "), Some("fallback")).is_err());
        assert!(template::resolve_api_key_hash_from(None, Some(&"z".repeat(64)), None).is_err());

        // Plaintext APR_API_KEY fallback when APR_API_KEY_HASH is unset.
        assert_eq!(
            template::resolve_api_key_hash_from(None, None, Some(secret)).expect("plain key"),
            Some(secret_hash)
        );

        // APR_API_KEY_HASH wins over APR_API_KEY.
        let from_hash = template::resolve_api_key_hash_from(None, Some(&hex), Some("other"))
            .expect("valid hash");
        assert_eq!(from_hash, Some(secret_hash));

        // Explicit --api-key overrides even a malformed APR_API_KEY_HASH.
        let from_flag =
            template::resolve_api_key_hash_from(Some(secret), Some("bad"), Some("other"))
                .expect("flag overrides env");
        assert_eq!(from_flag, Some(secret_hash));

        // Neither set -> disabled.
        assert_eq!(
            template::resolve_api_key_hash_from(None, None, None).expect("disabled"),
            None
        );
    }

    #[tokio::test]
    async fn compiled_server_binds_loopback_and_enforces_api_key_on_real_calls() {
        let secret = "compile-server-secret";
        let expected =
            template::resolve_api_key_hash_from(Some(secret), None, None).expect("valid key");

        let app = template::build_compiled_server_router(expected, |prompt, _max| {
            Ok((format!("echo:{prompt}"), 2, 1))
        });

        let listener = template::bind_compiled_listener(template::DEFAULT_HOST, 0)
            .await
            .expect("bind default host");
        let addr = listener.local_addr().expect("local addr");
        assert!(
            addr.ip().is_loopback(),
            "default bind must be 127.0.0.1, got {addr}"
        );

        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        // 1. GET /health without key -> 401 + WWW-Authenticate: Bearer
        let resp = send_http(
            addr,
            "GET /health HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n",
        )
        .await;
        assert!(
            resp.starts_with("HTTP/1.1 401 "),
            "expected 401, got: {resp}"
        );
        assert!(resp
            .to_ascii_lowercase()
            .contains("www-authenticate: bearer"));
        assert!(resp.contains("\"unauthorized\""));

        // 2. POST /v1/chat/completions without key -> 401
        let body = r#"{"messages":[{"role":"user","content":"hi"}]}"#;
        let post_no_key = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            body.len(),
            body
        );
        let resp = send_http(addr, &post_no_key).await;
        assert!(
            resp.starts_with("HTTP/1.1 401 "),
            "expected 401 on POST, got: {resp}"
        );

        // 3. Wrong key -> 401
        let resp = send_http(
            addr,
            "GET /health HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer wrong\r\nConnection: close\r\n\r\n",
        )
        .await;
        assert!(
            resp.starts_with("HTTP/1.1 401 "),
            "expected 401 on wrong Bearer, got: {resp}"
        );

        // 4. Valid Authorization: Bearer -> 200 on /health and /v1/chat/completions
        let resp = send_http(
            addr,
            &format!(
                "GET /health HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer {secret}\r\nConnection: close\r\n\r\n"
            ),
        )
        .await;
        assert!(
            resp.starts_with("HTTP/1.1 200 "),
            "expected 200 with Bearer, got: {resp}"
        );
        assert!(resp.contains("\"ok\""));

        let post_with_key = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer {secret}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            body.len(),
            body
        );
        let resp = send_http(addr, &post_with_key).await;
        assert!(
            resp.starts_with("HTTP/1.1 200 "),
            "expected 200 on POST with Bearer, got: {resp}"
        );
        assert!(resp.contains("echo:hi"));

        // 5. Valid x-api-key header -> 200 on /health
        let resp = send_http(
            addr,
            &format!(
                "GET /health HTTP/1.1\r\nHost: localhost\r\nx-api-key: {secret}\r\nConnection: close\r\n\r\n"
            ),
        )
        .await;
        assert!(
            resp.starts_with("HTTP/1.1 200 "),
            "expected 200 with x-api-key, got: {resp}"
        );

        // 6. Unknown path and wrong HTTP method still return 401 (whole-router .layer).
        let resp = send_http(
            addr,
            "GET /nonexistent HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n",
        )
        .await;
        assert!(
            resp.starts_with("HTTP/1.1 401 "),
            "expected 401 on unknown path, got: {resp}"
        );
        let resp = send_http(
            addr,
            "GET /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n",
        )
        .await;
        assert!(
            resp.starts_with("HTTP/1.1 401 "),
            "expected 401 on wrong method, got: {resp}"
        );

        server.abort();

        // 7. Auth disabled (None) -> GET /health returns 200 without headers.
        let open_app =
            template::build_compiled_server_router(None, |prompt, _max| Ok((prompt, 1, 1)));
        let open_listener = template::bind_compiled_listener(template::DEFAULT_HOST, 0)
            .await
            .expect("bind open listener");
        let open_addr = open_listener.local_addr().expect("open addr");
        let open_server = tokio::spawn(async move {
            let _ = axum::serve(open_listener, open_app).await;
        });
        let resp = send_http(
            open_addr,
            "GET /health HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n",
        )
        .await;
        assert!(
            resp.starts_with("HTTP/1.1 200 "),
            "expected 200 when auth disabled, got: {resp}"
        );
        open_server.abort();
    }

    #[test]
    fn format_listen_addr_brackets_ipv6_and_preserves_ipv4_and_hostnames() {
        assert_eq!(
            template::format_listen_addr("127.0.0.1", 8080),
            "127.0.0.1:8080"
        );
        assert_eq!(
            template::format_listen_addr("localhost", 8080),
            "localhost:8080"
        );
        assert_eq!(template::format_listen_addr("::1", 8080), "[::1]:8080");
        assert_eq!(template::format_listen_addr("[::1]", 8080), "[::1]:8080");
        assert_eq!(
            template::format_listen_addr("2001:db8::1", 443),
            "[2001:db8::1]:443"
        );
    }

    #[tokio::test]
    async fn serve_compiled_with_shutdown_enforces_auth_and_exits_cleanly() {
        let secret = "start-server-test-key";
        let expected = template::resolve_api_key_hash_from(Some(secret), None, None)
            .expect("hash")
            .expect("some");
        let (ready_tx, ready_rx) = std::sync::mpsc::channel();
        let (shut_tx, shut_rx) = tokio::sync::oneshot::channel::<()>();

        let srv = tokio::spawn(template::serve_compiled_with_shutdown(
            template::DEFAULT_HOST,
            0,
            Some(expected),
            |prompt, _max| Ok((format!("ok:{prompt}"), 1, 1)),
            Some(ready_tx),
            async move {
                let _ = shut_rx.await;
            },
        ));

        let addr = tokio::task::spawn_blocking(move || {
            ready_rx.recv_timeout(std::time::Duration::from_secs(2))
        })
        .await
        .expect("join ready_rx task")
        .expect("server must report bound SocketAddr");
        assert_eq!(addr.ip().to_string(), template::DEFAULT_HOST);
        assert_ne!(addr.port(), 0);

        let unauth = send_http(
            addr,
            "GET /health HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n",
        )
        .await;
        assert!(
            unauth.starts_with("HTTP/1.1 401 "),
            "expected 401 without key, got: {unauth}"
        );

        let authed = send_http(
            addr,
            &format!(
                "GET /health HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer {secret}\r\nConnection: close\r\n\r\n"
            ),
        )
        .await;
        assert!(
            authed.starts_with("HTTP/1.1 200 "),
            "expected 200 with valid Bearer key, got: {authed}"
        );

        shut_tx.send(()).expect("send shutdown");
        let bound = tokio::time::timeout(std::time::Duration::from_secs(2), srv)
            .await
            .expect("server must shut down within 2s")
            .expect("join server task")
            .expect("serve_compiled_with_shutdown ok");
        assert_eq!(bound, addr);
    }
}
