//! MHW-DIST-02 unit tests: loopback `TCP_NODELAY` framed activation send/recv & fail-closed guards.

use super::{ActivationTransport, TransportFrame, MAX_FRAME_BYTES, TRANSPORT_MAGIC};
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::thread;
use std::time::Duration;

#[test]
fn mhw_dist_02_loopback_tcp_nodelay_frame_roundtrip() {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind loopback");
    let addr = listener.local_addr().expect("local addr");

    let server = thread::spawn(move || {
        let (stream, _) = listener.accept().expect("accept");
        stream.set_read_timeout(Some(Duration::from_secs(2))).expect("server read timeout");
        let mut rx = ActivationTransport::from_stream(stream).expect("server transport");
        assert!(rx.nodelay().expect("server nodelay"));
        rx.recv_frame().expect("recv valid frame")
    });

    let mut tx =
        ActivationTransport::connect(addr, Duration::from_secs(2)).expect("client connect");
    assert!(tx.nodelay().expect("client nodelay"));
    let frame = TransportFrame {
        stage_id: 3,
        seq_pos: 128,
        payload: vec![0x3C, 0x00, 0x40, 0x00, 0x42, 0x00],
    };
    tx.send_frame(&frame).expect("send frame");
    let got = server.join().expect("server join");
    assert_eq!(got, frame);

    // Pin exact little-endian wire header bytes (kills LE->BE flip on send and recv)
    let raw_l = TcpListener::bind("127.0.0.1:0").expect("bind raw");
    let raw_a = raw_l.local_addr().expect("raw addr");
    let raw_srv = thread::spawn(move || {
        let (mut s, _) = raw_l.accept().expect("raw accept");
        s.set_read_timeout(Some(Duration::from_secs(2))).expect("raw read timeout");
        let mut buf = [0u8; 22];
        s.read_exact(&mut buf).expect("read raw wire");
        buf
    });
    let mut raw_tx = ActivationTransport::connect(raw_a, Duration::from_secs(2)).expect("raw conn");
    raw_tx.send_frame(&frame).expect("raw send");
    let wire = raw_srv.join().expect("raw join");
    assert_eq!(&wire[0..4], &TRANSPORT_MAGIC);
    assert_eq!(wire[4], 1);
    assert_eq!(wire[5], 0);
    assert_eq!(&wire[6..8], &[3, 0]);
    assert_eq!(&wire[8..12], &[128, 0, 0, 0]);
    assert_eq!(&wire[12..16], &[6, 0, 0, 0]);

    // Test bind("127.0.0.1:0") resolves ephemeral port (kills local->bind_addr) + accept() nodelay + read_timeout
    let bind_zero: std::net::SocketAddr = "127.0.0.1:0".parse().expect("parse zero addr");
    let (bound_listener, local) = ActivationTransport::bind(bind_zero).expect("bind port 0");
    assert_ne!(local.port(), 0);
    let acceptor = thread::spawn(move || {
        let mut rx = ActivationTransport::accept(&bound_listener).expect("accept");
        rx.set_read_timeout(Some(Duration::from_secs(2))).expect("accept read timeout");
        assert!(rx.nodelay().expect("accept nodelay"));
        rx.recv_frame().expect("accept recv")
    });
    let mut cli =
        ActivationTransport::connect(local, Duration::from_secs(2)).expect("connect to local");
    cli.send_frame(&frame).expect("send to accepted");
    assert_eq!(acceptor.join().expect("acceptor join"), frame);

    // Verify set_read_timeout bounds blocking recv_frame (<2s) & bind fails on occupied addr
    let (to_listener, to_local) = ActivationTransport::bind(bind_zero).expect("bind timeout");
    assert!(ActivationTransport::bind(to_local).is_err(), "occupied addr must fail bind");
    let (to_tx, to_rx) = std::sync::mpsc::channel::<()>();
    let silent_peer = thread::spawn(move || {
        let _cli = ActivationTransport::connect(to_local, Duration::from_secs(2)).expect("conn");
        let _ = to_rx.recv();
    });
    let mut to_srv = ActivationTransport::accept(&to_listener).expect("accept silent");
    to_srv.set_read_timeout(Some(Duration::from_millis(100))).expect("set 100ms timeout");
    assert_eq!(
        to_srv.stream.read_timeout().expect("get read timeout"),
        Some(Duration::from_millis(100))
    );
    let started = std::time::Instant::now();
    assert!(to_srv.recv_frame().is_err(), "silent peer must time out on recv_frame");
    assert!(started.elapsed() < Duration::from_secs(2), "timeout exceeded 2s");
    let _ = to_tx.send(());
    silent_peer.join().expect("silent peer join");
}

#[test]
fn mhw_dist_02_rejects_bad_magic_bad_version_and_oversized_frame() {
    // Exact-cap patterned payload (MAX_FRAME_BYTES) verifies full read_exact & kills > -> >=
    let expected_cap: Vec<u8> = (0..MAX_FRAME_BYTES)
        .map(|i| u8::try_from((i.wrapping_mul(31) ^ (i >> 8)) & 0xFF).expect("masked u8"))
        .collect();
    let cap_check = expected_cap.clone();
    let cap_listener = TcpListener::bind("127.0.0.1:0").expect("bind cap loopback");
    let cap_addr = cap_listener.local_addr().expect("cap local addr");
    let cap_srv = thread::spawn(move || {
        let (stream, _) = cap_listener.accept().expect("cap accept");
        stream.set_read_timeout(Some(Duration::from_secs(5))).expect("read timeout");
        let mut rx = ActivationTransport::from_stream(stream).expect("cap rx");
        assert!(rx.nodelay().expect("cap rx nodelay"));
        let got = rx.recv_frame().expect("exact MAX_FRAME_BYTES must succeed");
        assert_eq!(got.payload, cap_check);
    });
    let mut cap_tx =
        ActivationTransport::connect(cap_addr, Duration::from_secs(2)).expect("cap connect");
    assert!(cap_tx.nodelay().expect("cap tx nodelay"));
    let exact_cap = TransportFrame { stage_id: 1, seq_pos: 7, payload: expected_cap };
    cap_tx.send_frame(&exact_cap).expect("exact MAX_FRAME_BYTES send must succeed");
    cap_srv.join().expect("cap server join");

    // Oversized send fails closed with specific MAX_FRAME_BYTES error before writing (peer kept alive)
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind loopback");
    let addr = listener.local_addr().expect("local addr");
    let (done_tx, done_rx) = std::sync::mpsc::channel::<()>();
    let srv = thread::spawn(move || {
        let (_s, _) = listener.accept().expect("accept");
        let _ = done_rx.recv();
    });
    let raw_stream = TcpStream::connect_timeout(&addr, Duration::from_secs(2)).expect("connect");
    raw_stream.set_write_timeout(Some(Duration::from_secs(2))).expect("write timeout");
    let mut tx = ActivationTransport::from_stream(raw_stream).expect("tx");
    let huge = TransportFrame { stage_id: 0, seq_pos: 0, payload: vec![0u8; MAX_FRAME_BYTES + 1] };
    let send_err = tx.send_frame(&huge).expect_err("oversized send must fail closed");
    assert!(
        send_err.contains("exceeds MAX_FRAME_BYTES"),
        "expected MAX_FRAME_BYTES cap error on send, got: {send_err}"
    );
    let _ = done_tx.send(());
    srv.join().expect("srv join");

    // Bad magic, bad version, and oversized header length on recv all fail closed with specific errors
    for (bad_hdr, expected_msg) in [
        (
            {
                let mut h = [0u8; 16];
                h[0..4].copy_from_slice(b"NOPE");
                h[4] = 1;
                h
            },
            "bad frame magic",
        ),
        (
            {
                let mut h = [0u8; 16];
                h[0..4].copy_from_slice(&TRANSPORT_MAGIC);
                h[4] = 99;
                h
            },
            "unsupported version",
        ),
        (
            {
                let mut h = [0u8; 16];
                h[0..4].copy_from_slice(&TRANSPORT_MAGIC);
                h[4] = 1;
                let over = u32::try_from(MAX_FRAME_BYTES + 1).expect("fits u32");
                h[12..16].copy_from_slice(&over.to_le_bytes());
                h
            },
            "exceeds MAX_FRAME_BYTES",
        ),
    ] {
        let l = TcpListener::bind("127.0.0.1:0").expect("bind");
        let a = l.local_addr().expect("addr");
        let (k_tx, k_rx) = std::sync::mpsc::channel::<()>();
        let t = thread::spawn(move || {
            let mut s = TcpStream::connect(a).expect("connect");
            let _ = s.write_all(&bad_hdr);
            let _ = s.flush();
            let _ = k_rx.recv();
        });
        let (s, _) = l.accept().expect("accept");
        s.set_read_timeout(Some(Duration::from_secs(2))).expect("rx read timeout");
        let mut rx = ActivationTransport::from_stream(s).expect("rx");
        let err = rx.recv_frame().expect_err("bad header must fail closed");
        assert!(err.contains(expected_msg), "expected `{expected_msg}`, got: {err}");
        let _ = k_tx.send(());
        t.join().expect("join");
    }
}
