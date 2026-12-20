//! TileStats and BrickProfiler core tests.

use super::super::*;

// ========================================================================
// TileStats Tests
// ========================================================================

#[test]
fn test_tile_stats_new() {
    let stats = TileStats::new(TileLevel::Macro);
    assert_eq!(stats.level, TileLevel::Macro);
    assert_eq!(stats.count, 0);
    assert_eq!(stats.total_ns, 0);
    assert_eq!(stats.min_ns, u64::MAX);
    assert_eq!(stats.max_ns, 0);
}

#[test]
fn test_tile_stats_add_sample() {
    let mut stats = TileStats::new(TileLevel::Midi);
    stats.add_sample(1000, 100, 200);
    assert_eq!(stats.count, 1);
    assert_eq!(stats.total_ns, 1000);
    assert_eq!(stats.min_ns, 1000);
    assert_eq!(stats.max_ns, 1000);
    assert_eq!(stats.total_elements, 100);
    assert_eq!(stats.total_flops, 200);

    stats.add_sample(2000, 150, 300);
    assert_eq!(stats.count, 2);
    assert_eq!(stats.total_ns, 3000);
    assert_eq!(stats.min_ns, 1000);
    assert_eq!(stats.max_ns, 2000);
}

#[test]
fn test_tile_stats_avg_us() {
    let mut stats = TileStats::new(TileLevel::Micro);
    assert_eq!(stats.avg_us(), 0.0);

    stats.add_sample(2_000_000, 100, 200); // 2000 us
    assert!((stats.avg_us() - 2000.0).abs() < 0.01);

    stats.add_sample(4_000_000, 100, 200); // 4000 us
    assert!((stats.avg_us() - 3000.0).abs() < 0.01); // (2000 + 4000) / 2
}

#[test]
fn test_tile_stats_throughput() {
    let mut stats = TileStats::new(TileLevel::Macro);
    assert_eq!(stats.throughput(), 0.0);

    // 1 billion ns = 1 second, 1000 elements = 1000 elem/s
    stats.add_sample(1_000_000_000, 1000, 0);
    assert!((stats.throughput() - 1000.0).abs() < 1.0);
}

#[test]
fn test_tile_stats_gflops() {
    let mut stats = TileStats::new(TileLevel::Macro);
    assert_eq!(stats.gflops(), 0.0);

    // 1 second, 1 billion FLOPs = 1 GFLOP/s
    stats.add_sample(1_000_000_000, 100, 1_000_000_000);
    assert!((stats.gflops() - 1.0).abs() < 0.01);
}

#[test]
fn test_tile_stats_arithmetic_intensity() {
    let mut stats = TileStats::new(TileLevel::Midi);
    assert_eq!(stats.arithmetic_intensity(), 0.0);

    // 1000 elements * 4 bytes = 4000 bytes, 4000 flops = 1.0 AI
    stats.add_sample(1000, 1000, 4000);
    assert!((stats.arithmetic_intensity() - 1.0).abs() < 0.01);
}

#[test]
fn test_tile_level_name() {
    assert_eq!(TileLevel::Macro.name(), "macro");
    assert_eq!(TileLevel::Midi.name(), "midi");
    assert_eq!(TileLevel::Micro.name(), "micro");
}

// ========================================================================
// BrickProfiler Tests
// ========================================================================

#[test]
fn test_brick_profiler_new() {
    let profiler = BrickProfiler::new();
    assert!(!profiler.is_enabled());
    assert_eq!(profiler.total_tokens(), 0);
    assert_eq!(profiler.total_ns(), 0);
}

#[test]
fn test_brick_profiler_enabled() {
    let profiler = BrickProfiler::enabled();
    assert!(profiler.is_enabled());
}

#[test]
fn test_brick_profiler_enable_disable() {
    let mut profiler = BrickProfiler::new();
    assert!(!profiler.is_enabled());

    profiler.enable();
    assert!(profiler.is_enabled());

    profiler.disable();
    assert!(!profiler.is_enabled());
}

#[test]
fn test_brick_profiler_sync_mode() {
    let mut profiler = BrickProfiler::new();
    assert_eq!(profiler.sync_mode(), SyncMode::Deferred);

    profiler.set_sync_mode(SyncMode::Immediate);
    assert_eq!(profiler.sync_mode(), SyncMode::Immediate);
}

#[test]
fn test_brick_profiler_start_stop() {
    let mut profiler = BrickProfiler::new();
    profiler.enable();

    let timer = profiler.start("TestBrick");
    std::thread::sleep(std::time::Duration::from_micros(100));
    profiler.stop(timer, 10);

    // Should have recorded something
    assert!(profiler.total_tokens() >= 10);
    assert!(profiler.total_ns() > 0);
}

#[test]
fn test_brick_profiler_start_stop_disabled() {
    let mut profiler = BrickProfiler::new();
    // profiler is disabled by default

    let timer = profiler.start("TestBrick");
    profiler.stop(timer, 10);

    // Should NOT have recorded anything
    assert_eq!(profiler.total_tokens(), 0);
    assert_eq!(profiler.total_ns(), 0);
}

#[test]
fn test_brick_profiler_brick_id_api() {
    let mut profiler = BrickProfiler::new();
    profiler.enable();

    let timer = profiler.start_brick(BrickId::RmsNorm);
    std::thread::sleep(std::time::Duration::from_micros(50));
    profiler.stop_brick(timer, 5);

    let stats = profiler.brick_stats(BrickId::RmsNorm);
    assert_eq!(stats.count, 1);
    assert!(stats.total_ns > 0);
}

#[test]
fn test_brick_profiler_deferred_api() {
    let mut profiler = BrickProfiler::new();
    profiler.enable();

    let start_ns = profiler.elapsed_ns();
    std::thread::sleep(std::time::Duration::from_micros(100));
    profiler.record_deferred(BrickId::QkvProjection, start_ns, 100);

    assert!(profiler.has_pending());
    assert_eq!(profiler.pending_count(), 1);

    let end_ns = profiler.elapsed_ns();
    profiler.finalize(end_ns);

    assert!(!profiler.has_pending());
    assert_eq!(profiler.pending_count(), 0);

    let stats = profiler.brick_stats(BrickId::QkvProjection);
    assert_eq!(stats.count, 1);
}

#[test]
fn test_brick_profiler_reset() {
    let mut profiler = BrickProfiler::new();
    profiler.enable();

    let timer = profiler.start_brick(BrickId::AttentionSoftmax);
    profiler.stop_brick(timer, 10);

    assert!(profiler.total_tokens() > 0);

    profiler.reset();

    assert_eq!(profiler.total_tokens(), 0);
    assert_eq!(profiler.total_ns(), 0);
}

#[test]
fn test_brick_profiler_tile_profiling() {
    let mut profiler = BrickProfiler::new();
    assert!(!profiler.is_tile_profiling_enabled());

    profiler.enable_tile_profiling();
    assert!(profiler.is_tile_profiling_enabled());

    let timer = profiler.start_tile(TileLevel::Macro, 0, 0);
    std::thread::sleep(std::time::Duration::from_micros(50));
    profiler.stop_tile(timer, 1024, 2048);

    let stats = profiler.tile_stats(TileLevel::Macro);
    assert_eq!(stats.count, 1);
    assert!(stats.total_ns > 0);
}

#[test]
fn test_brick_profiler_tile_profiling_disabled() {
    let mut profiler = BrickProfiler::new();
    // Tile profiling disabled by default

    let timer = profiler.start_tile(TileLevel::Midi, 1, 1);
    profiler.stop_tile(timer, 512, 1024);

    let stats = profiler.tile_stats(TileLevel::Midi);
    assert_eq!(stats.count, 0);
}

#[test]
fn test_profiler_timers_saturate_on_clock_skew() {
    let mut profiler = BrickProfiler::enabled();
    profiler.enable_tile_profiling();
    profiler.epoch_ns = u64::MAX;
    assert_eq!(profiler.elapsed_ns(), 0, "elapsed_ns must saturate to 0 on future epoch");

    profiler.stop_brick(
        BrickIdTimer { brick_id: BrickId::RmsNorm, start_ns: u64::MAX, epoch_ns: 0 },
        1,
    );
    assert_eq!(profiler.brick_stats(BrickId::RmsNorm).total_ns, 0, "stop_brick must saturate");

    profiler.stop(BrickTimer { name: "SkewBrick".into(), start_ns: u64::MAX }, 1);
    assert_eq!(profiler.stats("SkewBrick").unwrap().total_ns, 0, "stop must saturate");

    profiler.stop_tile(
        TileTimer { level: TileLevel::Macro, _row: 0, _col: 0, start_ns: u64::MAX },
        1,
        1,
    );
    assert_eq!(profiler.tile_stats(TileLevel::Macro).total_ns, 0, "stop_tile must saturate");
}

#[test]
fn test_compute_brick_elapsed_us_scale_and_time_service_monotonic() {
    use crate::brick::{Backend, ComputeBrick, ComputeOp};
    struct SleepOp;
    impl ComputeOp for SleepOp {
        type Input = ();
        type Output = ();
        fn name(&self) -> &'static str {
            "sleep_5ms"
        }
        fn execute(&self, _: (), _: Backend) -> Result<(), crate::TruenoError> {
            std::thread::sleep(std::time::Duration::from_millis(5));
            Ok(())
        }
        fn tokens(&self, _: &()) -> usize {
            1
        }
    }

    let before_init = crate::brick::cached_nanos_or_now();
    crate::brick::init_time_service();
    let after_init = crate::brick::cached_nanos_or_now();
    assert!(after_init >= before_init, "timebase must stay monotonic across init_time_service");

    let brick = ComputeBrick::new(SleepOp).assert_finite();
    let res = brick.run(()).expect("sleep op succeeds");
    assert!(
        res.us_per_token >= 2_000.0 && res.us_per_token < 500_000.0,
        "elapsed_us must be in microseconds (~5000us), got {}",
        res.us_per_token
    );
    let ver = brick.verify();
    assert!(ver.passed && ver.verification_us >= 0.0 && ver.verification_us < 100_000.0);
}

#[test]
fn test_fixed_span_ring_boundaries_and_wraparound() {
    use crate::brick::{FixedSpan, FixedSpanRing, FIXED_SPAN_RING_CAPACITY};

    let mut ring = FixedSpanRing::new();
    assert!(ring.is_empty());
    assert_eq!(ring.len(), 0);
    assert_eq!(ring.dropped(), 0);

    let make_span = |i: usize| FixedSpan {
        ts_ns: (i as u64) * 1_000,
        dur_ns: 250,
        brick_id: (i % 16) as u16,
        elements: i as u32,
    };

    // Exact capacity boundaries: 4095, 4096, 4097
    for i in 0..(FIXED_SPAN_RING_CAPACITY - 1) {
        ring.push(make_span(i));
    }
    assert_eq!(ring.len(), FIXED_SPAN_RING_CAPACITY - 1);
    assert_eq!(ring.dropped(), 0);

    ring.push(make_span(FIXED_SPAN_RING_CAPACITY - 1));
    assert_eq!(ring.len(), FIXED_SPAN_RING_CAPACITY);
    assert_eq!(ring.dropped(), 0);
    assert_eq!(ring.iter().next().unwrap().elements, 0);

    ring.push(make_span(FIXED_SPAN_RING_CAPACITY));
    assert_eq!(ring.len(), FIXED_SPAN_RING_CAPACITY);
    assert_eq!(ring.dropped(), 1);
    assert_eq!(ring.iter().next().unwrap().elements, 1);

    let total = FIXED_SPAN_RING_CAPACITY + 5;
    for i in (FIXED_SPAN_RING_CAPACITY + 1)..total {
        ring.push(make_span(i));
    }
    assert_eq!(ring.len(), FIXED_SPAN_RING_CAPACITY);
    assert_eq!(ring.dropped(), 5);
    assert_eq!(ring.iter().next().unwrap().elements, 5);
    assert_eq!(ring.iter().last().unwrap().elements, (total - 1) as u32);
}

#[test]
fn test_brick_profiler_span_ring_live_caller_and_reset_epoch() {
    let disabled = BrickProfiler::new();
    assert!(disabled.span_ring().is_none(), "disabled profiler allocates no span ring");

    let mut profiler = BrickProfiler::enabled();
    assert!(profiler.span_ring().is_some(), "enable() pre-allocates span ring in prod");

    // 1. Exact ts_ns math and inter-brick gap preservation
    std::thread::sleep(std::time::Duration::from_millis(2));
    let t0 = profiler.start_brick(BrickId::RmsNorm);
    let expected_ts0 = t0.start_ns - t0.epoch_ns;
    std::thread::sleep(std::time::Duration::from_millis(2));
    profiler.stop_brick(t0, 16);

    std::thread::sleep(std::time::Duration::from_millis(3));

    // 2. In-flight brick across reset_epoch() keeps its launch epoch (never saturates to 0)
    let t1 = profiler.start_brick(BrickId::QkvProjection);
    let expected_ts1 = t1.start_ns - t1.epoch_ns;
    std::thread::sleep(std::time::Duration::from_millis(2));
    profiler.reset_epoch();
    std::thread::sleep(std::time::Duration::from_millis(1));
    profiler.stop_brick(t1, 8);

    let spans: Vec<_> = profiler.span_ring().unwrap().iter().copied().collect();
    assert_eq!(spans.len(), 2);
    assert_eq!(spans[0].brick_id, BrickId::RmsNorm as u16);
    assert_eq!(spans[0].elements, 16);
    assert_eq!(spans[0].ts_ns, expected_ts0);
    assert!(
        spans[0].dur_ns >= 1_500_000 && spans[0].dur_ns < 200_000_000,
        "dur_ns must reflect ~2ms work, got {}",
        spans[0].dur_ns
    );

    assert_eq!(spans[1].brick_id, BrickId::QkvProjection as u16);
    assert_eq!(spans[1].elements, 8);
    assert_eq!(spans[1].ts_ns, expected_ts1);
    assert!(spans[1].ts_ns > spans[0].ts_ns + spans[0].dur_ns + 1_000_000);
    assert!(
        spans[1].dur_ns >= 2_500_000 && spans[1].dur_ns < 200_000_000,
        "in-flight dur_ns must reflect ~3ms work across reset_epoch, got {}",
        spans[1].dur_ns
    );

    // 3. Pin u64 -> u32 saturation clamp for elements > u32::MAX
    let t2 = profiler.start_brick(BrickId::RmsNorm);
    profiler.stop_brick(t2, 0x1_0000_0000);
    let clamped = profiler.span_ring().unwrap().iter().last().unwrap();
    assert_eq!(clamped.elements, u32::MAX, "elements > u32::MAX must clamp to u32::MAX");

    // 4. Live production caller BrickProfiler::to_json() surfaces span_ring metrics
    let json: serde_json::Value = serde_json::from_str(&profiler.to_json()).unwrap();
    assert_eq!(json["span_ring_len"], 3);
    assert_eq!(json["span_ring_dropped"], 0);
    assert_eq!(json["span_ring_last_ts_ns"], clamped.ts_ns);
    let disabled_json: serde_json::Value = serde_json::from_str(&disabled.to_json()).unwrap();
    assert_eq!(disabled_json["span_ring_len"], 0);

    // 5. reset() clears span_ring without freeing capacity
    profiler.reset();
    let reset_json: serde_json::Value = serde_json::from_str(&profiler.to_json()).unwrap();
    assert!(profiler.span_ring().unwrap().is_empty());
    assert_eq!(reset_json["span_ring_len"], 0);
    assert_eq!(reset_json["span_ring_dropped"], 0);
    assert_eq!(reset_json["span_ring_last_ts_ns"], 0);
}
