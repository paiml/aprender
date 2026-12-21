use super::{emit_download_progress, format_download_progress};
use std::io;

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

    // Write and flush failures propagate cleanly.
    let mut b2 = 0;
    let err = emit_download_progress(&mut FailingWriter, 500_000_000, 1_000_000_000, 5.0, &mut b2)
        .expect_err("write error must propagate");
    assert_eq!(err.kind(), io::ErrorKind::BrokenPipe);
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
}
