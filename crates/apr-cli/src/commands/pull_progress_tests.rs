use super::{
    download_response_with_progress, emit_download_progress, format_download_progress,
    stream_download_with_progress,
};
use std::io::{self, Read, Write};
use std::net::TcpListener;
use std::time::{Duration, Instant};

#[test]
fn formats_percent_gb_mbps_and_eta_minutes_and_seconds() {
    assert_eq!(
        format_download_progress(10_000_000_000, 20_000_000_000, 100.0),
        "50% • 10.00/20.00 GB • 100.0 MB/s • ETA 1m40s"
    );
    // Boundary: 59s stays seconds, 60s switches to 1m00s.
    assert_eq!(
        format_download_progress(100_000_000, 690_000_000, 10.0),
        "14% • 0.10/0.69 GB • 10.0 MB/s • ETA 59s"
    );
    assert_eq!(
        format_download_progress(100_000_000, 700_000_000, 10.0),
        "14% • 0.10/0.70 GB • 10.0 MB/s • ETA 1m00s"
    );
    // Pin ETA .round() (1.5s -> 2s kills floor/trunc; 2.333s -> 2s kills ceil) and integer pct (66% kills round-half-up).
    assert_eq!(
        format_download_progress(2, 5, 1.0),
        "40% • 0.00/0.00 GB • 0.0 MB/s • ETA 2s"
    );
    assert_eq!(
        format_download_progress(3, 10, 1.0),
        "30% • 0.00/0.00 GB • 0.0 MB/s • ETA 2s"
    );
    assert_eq!(
        format_download_progress(2, 3, 1.0),
        "66% • 0.00/0.00 GB • 0.0 MB/s • ETA 1s"
    );
    // Pin .round() vs .round_ties_even(): rem = 2.5 -> 3s (ties-even gives 2s).
    assert_eq!(
        format_download_progress(2, 3, 5.0),
        "66% • 0.00/0.00 GB • 0.0 MB/s • ETA 3s"
    );
}

#[test]
fn handles_completion_clamping_zero_and_non_finite_elapsed() {
    assert_eq!(
        format_download_progress(20_000_000_000, 20_000_000_000, 200.0),
        "100% • 20.00/20.00 GB • 100.0 MB/s • ETA 0s"
    );
    assert_eq!(
        format_download_progress(25_000_000_000, 20_000_000_000, 200.0),
        "100% • 25.00/20.00 GB • 125.0 MB/s • ETA 0s"
    );
    for bad_t in [0.0, -5.0, f64::NAN, f64::INFINITY] {
        assert_eq!(
            format_download_progress(1_000_000_000, 2_000_000_000, bad_t),
            "50% • 1.00/2.00 GB • 0.0 MB/s • ETA --"
        );
    }
    assert_eq!(
        format_download_progress(0, 0, 1.0),
        "0% • 0.00/0.00 GB • 0.0 MB/s • ETA --"
    );
    assert_eq!(
        format_download_progress(0, 1_000_000_000, 1.0),
        "0% • 0.00/1.00 GB • 0.0 MB/s • ETA --"
    );
    // downloaded > 0 with total == 0 (unknown Content-Length): ETA -- and no u64 underflow.
    assert_eq!(
        format_download_progress(500_000_000, 0, 1.0),
        "0% • 0.50/0.00 GB • 500.0 MB/s • ETA --"
    );
    // Tiny positive elapsed (1e-6s) kills `elapsed_secs > 0.0` -> `> 1e-3`.
    assert_eq!(
        format_download_progress(1_000_000_000, 2_000_000_000, 1e-6),
        "50% • 1.00/2.00 GB • 1000000000.0 MB/s • ETA 0s"
    );
    // 1-byte total kills `total > 0` -> `total > 1`.
    assert_eq!(
        format_download_progress(1, 1, 1.0),
        "100% • 0.00/0.00 GB • 0.0 MB/s • ETA 0s"
    );
    // Overflow-safe u128 percentage on huge u64 totals (exact 49%, not 50%).
    let huge = format_download_progress(u64::MAX / 2, u64::MAX, 10.0);
    assert!(huge.starts_with("49% • "), "got: {huge}");
}

struct FailingWriter;
impl io::Write for FailingWriter {
    fn write(&mut self, _buf: &[u8]) -> io::Result<usize> {
        Err(io::Error::new(io::ErrorKind::BrokenPipe, "pipe closed"))
    }
    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

struct FlushFailWriter;
impl io::Write for FlushFailWriter {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        Ok(buf.len())
    }
    fn flush(&mut self) -> io::Result<()> {
        Err(io::Error::new(io::ErrorKind::BrokenPipe, "flush failed"))
    }
}

#[test]
fn emit_download_progress_gates_10pct_buckets_newlines_at_100_and_propagates_errors() {
    let mut out = Vec::new();
    let mut bucket = 0;

    // total == 0 emits nothing.
    assert!(!emit_download_progress(&mut out, 100, 0, 1.0, &mut bucket).expect("ok"));
    assert!(out.is_empty());

    // 9% stays in bucket 0 -> does not emit.
    assert!(
        !emit_download_progress(&mut out, 90_000_000, 1_000_000_000, 1.0, &mut bucket).expect("ok")
    );
    assert!(out.is_empty());

    // 10% enters bucket 1 -> emits \r... without newline.
    assert!(
        emit_download_progress(&mut out, 100_000_000, 1_000_000_000, 1.0, &mut bucket).expect("ok")
    );
    assert_eq!(bucket, 1);
    let s1 = String::from_utf8(out.clone()).expect("utf8");
    assert_eq!(s1, "\r10% • 0.10/1.00 GB • 100.0 MB/s • ETA 9s");

    // 19% stays in bucket 1 -> does not emit.
    assert!(
        !emit_download_progress(&mut out, 190_000_000, 1_000_000_000, 2.0, &mut bucket)
            .expect("ok")
    );
    assert_eq!(out.len(), s1.len());

    // 100% enters bucket 10 -> emits \r...\n.
    out.clear();
    assert!(
        emit_download_progress(&mut out, 1_000_000_000, 1_000_000_000, 10.0, &mut bucket)
            .expect("ok")
    );
    assert_eq!(bucket, 10);
    assert_eq!(
        String::from_utf8(out).expect("utf8"),
        "\r100% • 1.00/1.00 GB • 100.0 MB/s • ETA 0s\n"
    );

    // Write and flush failures propagate cleanly (both <100% write! and 100% writeln! arms).
    let mut b2 = 0;
    let err = emit_download_progress(&mut FailingWriter, 500_000_000, 1_000_000_000, 5.0, &mut b2)
        .expect_err("write error must propagate");
    assert_eq!(err.kind(), io::ErrorKind::BrokenPipe);
    let mut b2_full = 0;
    let err_100 = emit_download_progress(
        &mut FailingWriter,
        1_000_000_000,
        1_000_000_000,
        10.0,
        &mut b2_full,
    )
    .expect_err("100% writeln error must propagate");
    assert_eq!(err_100.kind(), io::ErrorKind::BrokenPipe);
    let mut b3 = 0;
    let err_f = emit_download_progress(
        &mut FlushFailWriter,
        500_000_000,
        1_000_000_000,
        5.0,
        &mut b3,
    )
    .expect_err("flush error must propagate");
    assert_eq!(err_f.kind(), io::ErrorKind::BrokenPipe);

    // Over-total call after 100% stays clamped at bucket 10 (kills deleting .min(total)).
    let mut out2 = Vec::new();
    assert!(
        !emit_download_progress(&mut out2, 2_000_000_000, 1_000_000_000, 20.0, &mut bucket)
            .expect("ok")
    );
    assert!(out2.is_empty());

    // Huge u64 total does not overflow u128 percentage in emit_download_progress.
    let mut b4 = 0;
    assert!(emit_download_progress(&mut out2, u64::MAX / 2, u64::MAX, 10.0, &mut b4).expect("ok"));
    assert_eq!(b4, 4);

    // 1-byte total kills `total == 0` -> `total <= 1` in emit_download_progress.
    let mut b5 = 0;
    let mut out3 = Vec::new();
    assert!(emit_download_progress(&mut out3, 1, 1, 1.0, &mut b5).expect("ok"));
    assert_eq!(b5, 10);
}

struct ChunkedReader<'a> {
    chunks: &'a [&'a [u8]],
    idx: usize,
}
impl io::Read for ChunkedReader<'_> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        let Some(c) = self.chunks.get(self.idx) else {
            return Ok(0);
        };
        self.idx += 1;
        buf[..c.len()].copy_from_slice(c);
        Ok(c.len())
    }
}

#[test]
fn stream_download_with_progress_emits_monotonic_buckets_with_live_elapsed() {
    // 4 chunks <= 64 KiB (50k, 25k, 2.5k, 22.5k; total 100k): 50%, 75%, 77% (same bucket 7), 100%.
    let c1 = vec![b'a'; 50_000];
    let c2 = vec![b'b'; 25_000];
    let c3 = vec![b'c'; 2_500];
    let c4 = vec![b'd'; 22_500];
    let chunks: &[&[u8]] = &[&c1, &c2, &c3, &c4];
    let mut reader = ChunkedReader { chunks, idx: 0 };
    let mut file = Vec::new();
    let mut progress = Vec::new();
    let mut ticks = [0.5_f64, 0.75, 0.775, 1.0].into_iter();
    let mut clock = || ticks.next().unwrap_or(1.0);

    let (downloaded, hash) =
        stream_download_with_progress(&mut reader, &mut file, &mut progress, 100_000, &mut clock)
            .expect("stream must succeed");

    assert_eq!(downloaded, 100_000);
    assert_eq!(file.len(), 100_000);
    assert_eq!(hash, blake3::hash(&file));
    let out = String::from_utf8(progress).expect("utf8");
    // Chunk 1 (50%, 0.5s): 0.1 MB/s, ETA 1s (0.5 rounds to 1).
    // Chunk 2 (75%, 0.75s): 0.1 MB/s, ETA 0s (0.25 rounds to 0).
    // Chunk 3 (77%, bucket 7 again): MUST NOT emit (kills fresh last_bucket each iteration).
    // Chunk 4 (100%, 1.0s): 0.1 MB/s, ETA 0s + trailing newline.
    assert_eq!(
        out,
        "\r50% • 0.00/0.00 GB • 0.1 MB/s • ETA 1s\r75% • 0.00/0.00 GB • 0.1 MB/s • ETA 0s\r100% • 0.00/0.00 GB • 0.1 MB/s • ETA 0s\n"
    );
}

struct FailingReader;
impl io::Read for FailingReader {
    fn read(&mut self, _buf: &mut [u8]) -> io::Result<usize> {
        Err(io::Error::new(io::ErrorKind::ConnectionReset, "peer reset"))
    }
}

#[test]
fn stream_download_propagates_progress_file_and_reader_errors() {
    let payload = [b'x'; 16];
    let mut clock = || 1.0_f64;

    // Progress writer failure propagates through stream_download_with_progress.
    let mut file = Vec::new();
    let err_p = stream_download_with_progress(
        &mut &payload[..],
        &mut file,
        &mut FailingWriter,
        16,
        &mut clock,
    )
    .expect_err("progress write failure must abort stream");
    assert!(err_p.to_string().contains("pipe closed"), "got: {err_p}");

    // File writer failure propagates.
    let mut prog = Vec::new();
    let err_f = stream_download_with_progress(
        &mut &payload[..],
        &mut FailingWriter,
        &mut prog,
        16,
        &mut clock,
    )
    .expect_err("file write failure must abort stream");
    assert!(err_f.to_string().contains("pipe closed"), "got: {err_f}");

    // Reader failure surfaces as NetworkError("Read failed").
    let mut file2 = Vec::new();
    let mut prog2 = Vec::new();
    let err_r =
        stream_download_with_progress(&mut FailingReader, &mut file2, &mut prog2, 16, &mut clock)
            .expect_err("reader failure must return NetworkError");
    assert!(err_r.to_string().contains("Read failed"), "got: {err_r}");
}

#[test]
fn download_response_with_progress_captures_nonzero_mbps_and_blake3_over_local_http() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let dst = tmp.path().join("model.gguf");
    let body = vec![b'z'; 100_000];
    let mut resp = format!(
        "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        body.len()
    )
    .into_bytes();
    resp.extend_from_slice(&body);

    let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
    listener.set_nonblocking(true).expect("nonblocking");
    let addr = listener.local_addr().expect("addr");
    let handle = std::thread::spawn(move || {
        let deadline = Instant::now() + Duration::from_secs(5);
        let mut stream = loop {
            match listener.accept() {
                Ok((s, _)) => break s,
                Err(e) if e.kind() == io::ErrorKind::WouldBlock => {
                    assert!(Instant::now() < deadline, "mock server accept timed out");
                    std::thread::sleep(Duration::from_millis(5));
                }
                Err(e) => panic!("accept failed: {e}"),
            }
        };
        let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
        let _ = stream.set_write_timeout(Some(Duration::from_secs(5)));
        let mut req_buf = [0u8; 2048];
        let _ = stream.read(&mut req_buf);
        let _ = stream.write_all(&resp);
        let _ = stream.flush();
    });

    // Proxy-disabled, timeout-bounded agent (host-independent on proxied hosts).
    let agent = ureq::Agent::config_builder()
        .proxy(None)
        .timeout_global(Some(Duration::from_secs(5)))
        .build()
        .new_agent();
    let http_resp = agent
        .get(&format!("http://{addr}/model.gguf"))
        .call()
        .expect("local HTTP GET");
    let mut progress = Vec::new();
    let mut clock = || 1.0_f64;
    let ck = download_response_with_progress(http_resp, &dst, &mut progress, &mut clock)
        .expect("download_response_with_progress must succeed");
    handle.join().expect("server thread");

    assert_eq!(ck.size, 100_000);
    assert_eq!(ck.blake3, blake3::hash(&body).to_hex().to_string());
    assert_eq!(std::fs::read(&dst).expect("read dst"), body);
    let prog_s = String::from_utf8(progress).expect("utf8");
    assert!(
        prog_s.contains("100% • 0.00/0.00 GB • 0.1 MB/s • ETA 0s\n"),
        "expected non-zero MB/s 100% progress line, got: {prog_s:?}"
    );
}
