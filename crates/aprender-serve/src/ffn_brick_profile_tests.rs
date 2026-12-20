use super::*;
use trueno::BrickProfiler;

struct MockExec {
    profiler: BrickProfiler,
    log: Vec<&'static str>,
    starts: usize,
    stops: usize,
}

impl MockExec {
    fn new(enabled: bool) -> Self {
        Self {
            profiler: if enabled {
                BrickProfiler::enabled()
            } else {
                BrickProfiler::new()
            },
            log: Vec::new(),
            starts: 0,
            stops: 0,
        }
    }

    fn start(&mut self, id: BrickId) -> Option<BrickIdTimer> {
        self.starts += 1;
        self.profiler
            .is_enabled()
            .then(|| self.profiler.start_brick(id))
    }

    fn stop(&mut self, timer: Option<BrickIdTimer>, elements: u64) {
        self.stops += 1;
        if let Some(t) = timer {
            self.profiler.stop_brick(t, elements);
        }
    }
}

fn spin_ns() {
    let t0 = std::time::Instant::now();
    while t0.elapsed().as_nanos() == 0 {
        std::hint::spin_loop();
    }
}

#[test]
fn fused_ffn_path_attributes_gate_projection_brick_with_nonzero_timing() {
    assert_eq!(FUSED_GATE_UP_SWIGLU_BRICK, BrickId::GateProjection);
    assert_eq!(SEPARATE_GATE_UP_BRICK, BrickId::GateProjection);
    assert_eq!(SEPARATE_SWIGLU_BRICK, BrickId::Activation);

    let mut exec = MockExec::new(true);
    run_ffn_gate_up_swiglu_profiled(
        &mut exec,
        true,
        true,
        MockExec::start,
        MockExec::stop,
        |e| -> Result<(), &'static str> {
            e.log.push("fused");
            spin_ns();
            Ok(())
        },
        |e| {
            e.log.push("sep_gate_up");
            Ok(())
        },
        |e| {
            e.log.push("sep_swiglu");
            Ok(())
        },
    )
    .expect("fused ok");

    assert_eq!(exec.log, vec!["fused"]);
    assert_eq!(exec.starts, 1);
    assert_eq!(exec.stops, 1);
    let gate = exec.profiler.brick_stats(BrickId::GateProjection);
    assert_eq!(gate.count, 1);
    assert_eq!(gate.total_elements, 1);
    assert!(gate.total_ns > 0, "fused FFN must record real non-zero ns");
    assert_eq!(exec.profiler.brick_stats(BrickId::Activation).count, 0);
}

#[test]
fn separate_ffn_path_attributes_both_gate_projection_and_activation_bricks() {
    let mut exec = MockExec::new(true);
    run_ffn_gate_up_swiglu_profiled(
        &mut exec,
        false,
        true,
        MockExec::start,
        MockExec::stop,
        |e| -> Result<(), &'static str> {
            e.log.push("fused");
            Ok(())
        },
        |e| {
            e.log.push("sep_gate_up");
            spin_ns();
            Ok(())
        },
        |e| {
            e.log.push("sep_swiglu");
            spin_ns();
            Ok(())
        },
    )
    .expect("separate ok");

    assert_eq!(exec.log, vec!["sep_gate_up", "sep_swiglu"]);
    assert_eq!(exec.starts, 2);
    assert_eq!(exec.stops, 2);
    let gate = exec.profiler.brick_stats(BrickId::GateProjection);
    let act = exec.profiler.brick_stats(BrickId::Activation);
    assert_eq!(gate.count, 1);
    assert_eq!(gate.total_elements, 1);
    assert!(gate.total_ns > 0);
    assert_eq!(act.count, 1);
    assert_eq!(act.total_elements, 1);
    assert!(
        act.total_ns > 0,
        "separate SwiGLU must record real non-zero ns"
    );
}

#[test]
fn disabled_profiling_skips_start_and_stop_and_errors_do_not_record_samples() {
    // Profiling disabled: zero timer calls on both fused and separate paths.
    for use_fused in [true, false] {
        let mut exec = MockExec::new(true);
        run_ffn_gate_up_swiglu_profiled(
            &mut exec,
            use_fused,
            false,
            MockExec::start,
            MockExec::stop,
            |_| -> Result<(), &'static str> { Ok(()) },
            |_| Ok(()),
            |_| Ok(()),
        )
        .expect("ok");
        assert_eq!(exec.starts, 0);
        assert_eq!(exec.stops, 0);
        assert_eq!(exec.profiler.brick_stats(BrickId::GateProjection).count, 0);
        assert_eq!(exec.profiler.brick_stats(BrickId::Activation).count, 0);
    }

    // Fused error: stop not called, 0 samples recorded.
    let mut exec_fused_err = MockExec::new(true);
    let err = run_ffn_gate_up_swiglu_profiled(
        &mut exec_fused_err,
        true,
        true,
        MockExec::start,
        MockExec::stop,
        |_| Err("fused failed"),
        |_| Ok(()),
        |_| Ok(()),
    )
    .expect_err("fused error must propagate");
    assert_eq!(err, "fused failed");
    assert_eq!(exec_fused_err.stops, 0);
    assert_eq!(
        exec_fused_err
            .profiler
            .brick_stats(BrickId::GateProjection)
            .count,
        0
    );

    // Separate gate+up error: SwiGLU skipped, 0 samples recorded.
    let mut exec_gate_err = MockExec::new(true);
    let err2 = run_ffn_gate_up_swiglu_profiled(
        &mut exec_gate_err,
        false,
        true,
        MockExec::start,
        MockExec::stop,
        |_| Ok(()),
        |_| Err("gate failed"),
        |e| {
            e.log.push("should_not_run");
            Ok(())
        },
    )
    .expect_err("gate error must propagate");
    assert_eq!(err2, "gate failed");
    assert!(exec_gate_err.log.is_empty());
    assert_eq!(
        exec_gate_err
            .profiler
            .brick_stats(BrickId::GateProjection)
            .count,
        0
    );
    assert_eq!(
        exec_gate_err
            .profiler
            .brick_stats(BrickId::Activation)
            .count,
        0
    );

    // Separate SwiGLU error: GateProjection recorded (1), Activation NOT recorded (0).
    let mut exec_act_err = MockExec::new(true);
    let err3 = run_ffn_gate_up_swiglu_profiled(
        &mut exec_act_err,
        false,
        true,
        MockExec::start,
        MockExec::stop,
        |_| Ok(()),
        |_| Ok(()),
        |_| Err("swiglu failed"),
    )
    .expect_err("swiglu error must propagate");
    assert_eq!(err3, "swiglu failed");
    assert_eq!(
        exec_act_err
            .profiler
            .brick_stats(BrickId::GateProjection)
            .count,
        1
    );
    assert_eq!(
        exec_act_err.profiler.brick_stats(BrickId::Activation).count,
        0
    );
}

#[test]
fn post_layer_stream_sync_runs_only_on_blackwell_or_unknown_cc_and_propagates_errors() {
    assert_eq!(BLACKWELL_MIN_CC, 100);

    // Pre-Blackwell GPUs (Ampere, Ada sm_89, Hopper sm_90, boundary 99): 0 sync calls.
    for cc in [0, 70, 75, 80, 86, 89, 90, 99] {
        assert!(
            !needs_post_layer_stream_sync(Some(cc)),
            "cc={cc} must not stall with post-layer sync"
        );
        let mut called = 0usize;
        run_post_layer_stream_sync(Some(cc), || -> Result<(), &'static str> {
            called += 1;
            Err("must not be invoked on pre-Blackwell")
        })
        .expect("pre-Blackwell must skip sync closure");
        assert_eq!(called, 0, "cc={cc} must invoke sync_fn 0 times");
    }

    // Fail-closed: unreadable CC (None) AND datacenter/consumer Blackwell (100, 101, 103, 120, 121)
    // MUST invoke sync_fn once and propagate errors.
    for detected_cc in [None, Some(100), Some(101), Some(103), Some(120), Some(121)] {
        assert!(
            needs_post_layer_stream_sync(detected_cc),
            "detected_cc={detected_cc:?} must keep GH-559 post-layer sync"
        );
        let mut called = 0usize;
        run_post_layer_stream_sync(detected_cc, || -> Result<(), &'static str> {
            called += 1;
            Ok(())
        })
        .expect("Blackwell/unknown sync Ok");
        assert_eq!(
            called, 1,
            "detected_cc={detected_cc:?} must invoke sync_fn once"
        );

        let err = run_post_layer_stream_sync(detected_cc, || Err("cuda sync failed"))
            .expect_err("Blackwell/unknown sync error must propagate");
        assert_eq!(err, "cuda sync failed");
    }
}

#[test]
fn indexed_ffn_call_site_uses_detected_cc_post_layer_sync() {
    let strip_comments = |src: &str| -> String {
        src.lines()
            .map(|l| l.split("//").next().unwrap_or(""))
            .collect::<Vec<_>>()
            .join("\n")
    };
    let manifest_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let ffn_code = strip_comments(
        &std::fs::read_to_string(manifest_dir.join("src/cuda/executor/layers/indexed_ffn.rs"))
            .expect("read indexed_ffn.rs"),
    );
    assert!(
        ffn_code.contains("run_post_layer_stream_sync(self.gpu_profile.detected_cc,"),
        "indexed_ffn.rs code (non-comment) must pass self.gpu_profile.detected_cc into run_post_layer_stream_sync"
    );
    assert!(
        !ffn_code
            .lines()
            .any(|l| l.trim() == "self.stream.synchronize()?;"),
        "indexed_ffn.rs must not contain an unconditional self.stream.synchronize()?;"
    );

    let profile_code = strip_comments(
        &std::fs::read_to_string(manifest_dir.join("src/cuda/gpu_profile.rs"))
            .expect("read gpu_profile.rs"),
    );
    assert!(
        profile_code.contains("let raw_cc = context.compute_capability().ok();")
            && profile_code.contains(
                "let detected_cc = raw_cc.map(|(maj, min)| maj as u32 * 10 + min as u32);"
            ),
        "gpu_profile.rs code (non-comment) must derive detected_cc from context.compute_capability().ok()"
    );
}
