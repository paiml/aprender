use super::*;

#[test]
fn w3c_traceparent_valid_and_refusals() {
    let valid = "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01";
    assert_eq!(
        parse_traceparent(valid),
        Some((
            "4bf92f3577b34da6a3ce929d0e0e4736".to_string(),
            "00f067aa0ba902b7".to_string()
        ))
    );

    // All-zero trace-id and all-zero parent-id MUST be refused.
    assert_eq!(
        parse_traceparent("00-00000000000000000000000000000000-00f067aa0ba902b7-01"),
        None
    );
    assert_eq!(
        parse_traceparent("00-4bf92f3577b34da6a3ce929d0e0e4736-0000000000000000-01"),
        None
    );

    // Malformed version, uppercase, wrong lengths, extra parts, CRLF injection MUST be refused.
    for bad in [
        "",
        "01-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01",
        "00-4BF92F3577B34DA6A3CE929D0E0E4736-00f067aa0ba902b7-01",
        "00-4bf92f3577b34da6-00f067aa0ba902b7-01",
        "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa-01",
        "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01-extra",
        "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01\r\nX-Injected: 1",
    ] {
        assert_eq!(parse_traceparent(bad), None, "must refuse: {bad:?}");
    }
}

#[test]
fn server_timing_formatting_and_crlf_sanitization() {
    let mut ctx = RequestTraceContext::from_headers(
        Some("00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01"),
        Some("req-42\r\nEvil: 1"),
        TraceSurface::Http,
        "/v1/chat/completions",
    );
    assert_eq!(ctx.trace_id, "4bf92f3577b34da6a3ce929d0e0e4736");
    assert_eq!(ctx.parent_span_id.as_deref(), Some("00f067aa0ba902b7"));
    assert!(!ctx.request_id.contains('\r') && !ctx.request_id.contains('\n'));

    ctx.ttft_ms = 12.5;
    ctx.total_ms = 84.25;
    ctx.brick_timings = vec![
        ("q4k_gemv".to_string(), 31.2),
        ("bad\r\nX-Hdr: 1;evil".to_string(), 4.5),
        ("!!!".to_string(), f64::NAN),
    ];

    let header = ctx.to_server_timing_header();
    assert!(!header.contains('\r') && !header.contains('\n'), "{header}");
    assert!(header.contains("ttft;dur=12.500"), "{header}");
    assert!(header.contains("total;dur=84.250"), "{header}");
    assert!(header.contains("brick.q4k_gemv;dur=31.200"), "{header}");
    assert!(header.contains("brick.badX-Hdr1evil;dur=4.500"), "{header}");
    assert!(header.contains("brick.unknown;dur=0.000"), "{header}");
}

#[test]
fn chrome_trace_event_json_for_http_and_mcp() {
    for (surface, route, expected_surface) in [
        (TraceSurface::Http, "/v1/completions", "http"),
        (TraceSurface::Mcp, "mcp://tools/apr_inspect", "mcp"),
    ] {
        let mut ctx = RequestTraceContext::from_headers(None, None, surface, route);
        ctx.ttft_ms = 5.0;
        ctx.total_ms = 20.0;
        ctx.brick_timings = vec![("rmsnorm".to_string(), 1.25)];

        let ev = ctx.to_chrome_trace_event_json();
        assert_eq!(ev["ph"], "X");
        assert_eq!(ev["cat"], "apr.request");
        assert_eq!(ev["name"], route);
        assert_eq!(ev["ts"], 0);
        assert_eq!(ev["dur"], 20_000);
        assert_eq!(ev["args"]["surface"], expected_surface);
        assert_eq!(ev["args"]["trace_id"], ctx.trace_id);
        assert_eq!(ev["args"]["brick_timings"][0][0], "rmsnorm");
    }
}

#[test]
fn request_trace_ring_bounds_eviction_and_clear() {
    // Capacity 0 clamps to 1 (never panics).
    let tiny = RequestTraceRing::new(0);
    assert_eq!(tiny.capacity, 1);
    assert!(tiny.is_empty());

    let ring = RequestTraceRing::new(16);
    for i in 0..1000 {
        let ctx = RequestTraceContext::from_headers(
            None,
            Some(&format!("req-{i}")),
            TraceSurface::Https,
            &format!("/r/{i}"),
        );
        ring.push(ctx);
    }

    assert_eq!(ring.len(), 16);
    assert_eq!(ring.dropped_count(), 984);
    let snap = ring.snapshot();
    assert_eq!(snap.len(), 16);
    assert_eq!(snap.first().expect("oldest").request_id, "req-984");
    assert_eq!(snap.last().expect("newest").request_id, "req-999");

    ring.clear();
    assert!(ring.is_empty());
    assert_eq!(ring.dropped_count(), 0);
}
