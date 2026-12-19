//! MHW-DIST-02 unit tests: loopback `TCP_NODELAY` framed activation send/recv & fail-closed guards.

use super::{ActivationTransport, TransportFrame, MAX_FRAME_BYTES, TRANSPORT_MAGIC};
use std::io::Write;
use std::net::{TcpListener, TcpStream};
use std::thread;
use std::time::Duration;

#[test]
fn mhw_dist_02_loopback_tcp_nodelay_frame_roundtrip() {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind loopback");
    let addr = listener.local_addr().expect("local addr");

    let server = thread::spawn(move || {
        let (stream, _) = listener.accept().expect("accept");
        let mut rx = ActivationTransport::from_stream(stream).expect("server transport");
        rx.recv_frame().expect("recv valid frame")
    });

    let mut tx =
        ActivationTransport::connect(addr, Duration::from_secs(2)).expect("client connect");
    let frame = TransportFrame {
        stage_id: 3,
        seq_pos: 128,
        payload: vec![0x3C, 0x00, 0x40, 0x00, 0x42, 0x00],
    };
    tx.send_frame(&frame).expect("send frame");
    let got = server.join().expect("server join");
    assert_eq!(got, frame);
}

#[test]
fn mhw_dist_02_rejects_bad_magic_bad_version_and_oversized_frame() {
    // Oversized send fails closed before writing
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind loopback");
    let addr = listener.local_addr().expect("local addr");
    let _srv = thread::spawn(move || {
        let _ = listener.accept();
    });
    let mut tx = ActivationTransport::connect(addr, Duration::from_secs(2)).expect("connect");
    let huge = TransportFrame { stage_id: 0, seq_pos: 0, payload: vec![0u8; MAX_FRAME_BYTES + 1] };
    assert!(tx.send_frame(&huge).is_err());

    // Bad magic, bad version, and oversized header length on recv all fail closed
    for bad_hdr in [
        {
            let mut h = [0u8; 16];
            h[0..4].copy_from_slice(b"NOPE");
            h[4] = 1;
            h
        },
        {
            let mut h = [0u8; 16];
            h[0..4].copy_from_slice(&TRANSPORT_MAGIC);
            h[4] = 99;
            h
        },
        {
            let mut h = [0u8; 16];
            h[0..4].copy_from_slice(&TRANSPORT_MAGIC);
            h[4] = 1;
            let over = u32::try_from(MAX_FRAME_BYTES + 1).expect("fits u32");
            h[12..16].copy_from_slice(&over.to_le_bytes());
            h
        },
    ] {
        let l = TcpListener::bind("127.0.0.1:0").expect("bind");
        let a = l.local_addr().expect("addr");
        let t = thread::spawn(move || {
            let mut s = TcpStream::connect(a).expect("connect");
            let _ = s.write_all(&bad_hdr);
            let _ = s.flush();
        });
        let (s, _) = l.accept().expect("accept");
        let mut rx = ActivationTransport::from_stream(s).expect("rx");
        assert!(rx.recv_frame().is_err());
        t.join().expect("join");
    }
}
