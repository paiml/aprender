//! #5293: the Qwen3.5 batch engine behind the real scheduler, on the real
//! Qwen3.5-0.8B file.

use super::*;
use crate::api::cuda_batch_scheduler::spawn_cuda_batch_scheduler;

/// The real hybrid file, as in the session and per-layer parity tests.
const MODEL_PATH: &str = "/home/noah/models/Qwen3.5-0.8B-Q4_K_M.gguf";

/// Greedy tokens each request asks for.
const STEPS: usize = 8;

/// Four ragged prompts (1, 4, 7 and 2 tokens), all distinct, so a slot that
/// read another slot's state would decode a different stream.
const PROMPTS: [&[u32]; 4] = [
    &[9707],
    &[785, 6722, 315, 9625],
    &[22043, 374, 264, 3974, 11, 1879, 13],
    &[16, 10],
];

/// What one request got: its tokens, and with logprobs one record per token.
type Reply = (Vec<u32>, Vec<StepLogprobs>);

/// The greedy config every band but the sampled one asks with.
fn greedy() -> QuantizedGenerateConfig {
    QuantizedGenerateConfig {
        max_tokens: STEPS,
        temperature: 0.0,
        top_k: 1,
        stop_tokens: Vec::new(),
        ..QuantizedGenerateConfig::default()
    }
}

/// Send `prompts` to the scheduler at once, each asking for `top_n` logprobs
/// when `Some`, and wait for every reply.
fn band(
    tx: &tokio::sync::mpsc::Sender<CudaBatchRequest>,
    prompts: &[&[u32]],
    top_n: Option<usize>,
) -> Vec<Reply> {
    band_with(tx, prompts, top_n, &greedy())
}

/// [`band`], every request asking with `config`.
fn band_with(
    tx: &tokio::sync::mpsc::Sender<CudaBatchRequest>,
    prompts: &[&[u32]],
    top_n: Option<usize>,
    config: &QuantizedGenerateConfig,
) -> Vec<Reply> {
    let receivers: Vec<_> = prompts
        .iter()
        .map(|p| {
            let (token_tx, rx) = tokio::sync::mpsc::channel(64);
            let (records, records_rx) = tokio::sync::mpsc::unbounded_channel();
            let config = config.clone();
            tx.try_send(CudaBatchRequest {
                prompt_ids: p.to_vec(),
                config,
                token_tx,
                non_streaming: false,
                enqueue_time: std::time::Instant::now(),
                timing_tx: None,
                logprobs: top_n.map(|top_n| RecordSink { top_n, records }),
            })
            .unwrap_or_else(|e| panic!("queue {p:?}: {e}"));
            (rx, records_rx)
        })
        .collect();
    receivers
        .into_iter()
        .map(|(mut rx, mut records_rx)| {
            let mut got = Vec::new();
            while let Some(t) = rx.blocking_recv() {
                got.push(t.expect("no error"));
            }
            let mut steps = Vec::new();
            while let Ok(step) = records_rx.try_recv() {
                steps.push(step);
            }
            (got, steps)
        })
        .collect()
}

/// The scheduler over the real 0.8B file on the GPU, with its in-flight
/// counter.
struct Scheduler {
    tx: Option<tokio::sync::mpsc::Sender<CudaBatchRequest>>,
    counter: Arc<crate::api::InFlightCounter>,
    /// The session, so the test can wait for the scheduler to let it go.
    served: std::sync::Weak<Qwen35Served>,
    /// The engine, for its counters; weak, so it never outlives the scheduler.
    engine: std::sync::Weak<std::sync::RwLock<Qwen35BatchEngine>>,
}

impl Scheduler {
    fn tx(&self) -> &tokio::sync::mpsc::Sender<CudaBatchRequest> {
        self.tx.as_ref().expect("held until drop")
    }

    /// Prompt rows the engine resumed from kept copies so far.
    fn reused(&self) -> u64 {
        let engine = self
            .engine
            .upgrade()
            .expect("the scheduler holds its engine");
        let rows = engine.read().expect("the engine lock").reused_rows();
        rows
    }
}

impl Drop for Scheduler {
    /// Close the queue and wait for the scheduler thread to drop the session.
    /// A test that returned first would race that drop (`cublasDestroy`)
    /// against the process's exit handlers unloading cuBLAS: SIGSEGV after
    /// every test passed (gx10).
    fn drop(&mut self) {
        drop(self.tx.take());
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(60);
        while self.served.strong_count() > 0 && std::time::Instant::now() < deadline {
            std::thread::sleep(std::time::Duration::from_millis(20));
        }
    }
}

/// Env var that makes the GPU fixtures fail-closed (#8025 QM-01): when set to
/// `1` (for manual gx10 verification or an opt-in CI gate), a missing model or
/// CUDA device panics instead of skipping.
const REQUIRE_ENV: &str = "APR_QM01_REQUIRE_CUDA";

/// Pure parser for [`REQUIRE_ENV`]: only exact `"1"` enables fail-closed mode.
fn gpu_required_from(val: Option<&str>) -> bool {
    val == Some("1")
}

/// Check both GPU prerequisites lazily (`model_exists`, then `cuda_ok` only if
/// the model is present) under the given [`REQUIRE_ENV`] value: panics on
/// missing fixture when fail-closed, skips (`false`) otherwise.
fn check_gpu_fixtures(
    model_exists: impl FnOnce() -> bool,
    cuda_ok: impl FnOnce() -> bool,
    env_val: Option<&str>,
) -> bool {
    let required = gpu_required_from(env_val);
    if !fixture_holds(model_exists(), &format!("{MODEL_PATH} is absent"), required) {
        return false;
    }
    fixture_holds(cuda_ok(), "no CUDA device", required)
}

/// Whether a GPU fixture holds. When it does not: with `required` it panics, so
/// a run that never reached the GPU cannot pass vacuously; otherwise it prints
/// `SKIP` and the caller returns early.
fn fixture_holds(holds: bool, reason: &str, required: bool) -> bool {
    if holds {
        return true;
    }
    assert!(
        !required,
        "{REQUIRE_ENV}=1 but {reason}: refusing to skip the GPU test"
    );
    eprintln!("SKIP: {reason}");
    false
}

/// Read [`REQUIRE_ENV`] from the process environment and enforce the GPU
/// fixtures via [`check_gpu_fixtures`]. Factored so a `#[serial]` unit test
/// exercises the live `std::env::var(REQUIRE_ENV)` wiring without loading the
/// 9B GGUF on hosts where the model is present.
fn check_gpu_fixtures_from_env(
    model_exists: impl FnOnce() -> bool,
    cuda_ok: impl FnOnce() -> bool,
) -> bool {
    let env_val = std::env::var(REQUIRE_ENV).ok();
    check_gpu_fixtures(model_exists, cuda_ok, env_val.as_deref())
}

/// The scheduler, or `None` (the test skips) without the file or a device. Under
/// [`REQUIRE_ENV`] a missing file or device panics instead.
fn scheduler() -> Option<Scheduler> {
    if !check_gpu_fixtures_from_env(
        || std::path::Path::new(MODEL_PATH).exists(),
        || crate::cuda::CudaExecutor::new(0).is_ok(),
    ) {
        return None;
    }
    let mapped = crate::gguf::MappedGGUFModel::from_path(MODEL_PATH).expect("map the GGUF");
    let session = Qwen35Session::load_cached(std::path::Path::new(MODEL_PATH), &mapped, false)
        .expect("load the session");
    assert!(
        session.on_gpu(),
        "the session must hold the GPU for this test"
    );
    let served = Arc::new(Qwen35Served {
        context_length: session.context_length(),
        session: std::sync::Mutex::new(session),
        on_gpu: std::sync::atomic::AtomicBool::new(true),
    });
    let engine = Arc::new(std::sync::RwLock::new(Qwen35BatchEngine::new(Arc::clone(
        &served,
    ))));
    let counter = crate::api::InFlightCounter::new();
    let config = CudaBatchConfig {
        max_batch: 4,
        window_ms: 200,
    };
    Some(Scheduler {
        tx: Some(spawn_cuda_batch_scheduler(
            Arc::clone(&engine),
            config,
            counter.clone(),
        )),
        counter,
        served: Arc::downgrade(&served),
        engine: Arc::downgrade(&engine),
    })
}

/// Each prompt served alone, one band per prompt.
fn solo(tx: &tokio::sync::mpsc::Sender<CudaBatchRequest>, top_n: Option<usize>) -> Vec<Reply> {
    PROMPTS
        .iter()
        .map(|p| band(tx, &[p], top_n).remove(0))
        .collect()
}

/// FALSIFY (#5293): four concurrent greedy requests form one batch of m = 4
/// on the GPU, and each gets exactly the tokens it got when it was served
/// alone (one turn of the session).
#[test]
#[serial_test::serial]
fn four_concurrent_requests_batch_and_match_their_solo_turns() {
    let Some(s) = scheduler() else {
        return;
    };
    let alone: Vec<Vec<u32>> = solo(s.tx(), None).into_iter().map(|r| r.0).collect();
    assert!(
        s.counter.peak_in_flight() <= 1,
        "a lone request is never batched"
    );
    assert!(
        alone.iter().all(|s| s.len() == STEPS),
        "each solo turn decodes its whole budget: {alone:?}"
    );
    assert!(
        alone.windows(2).any(|w| w[0] != w[1]),
        "the solo streams are all equal, so they cannot tell slots apart: {alone:?}"
    );

    let together = band(s.tx(), &PROMPTS, None);
    assert_eq!(
        s.counter.peak_in_flight(),
        4,
        "the band of 4 formed one batch of m = 4"
    );
    for (i, (got, _)) in together.iter().enumerate() {
        assert_eq!(got, &alone[i], "request {i} diverged from its solo turn");
    }
    eprintln!("[#5293] m=4: 4 requests x {STEPS} tokens equal their solo turns");
}

/// FALSIFY (#5279 P7): a band whose prompts extend an earlier band's resumes
/// each slot from the copy the earlier slot kept, so the shared rows (the
/// earlier prompts but their last tokens: 0 + 3 + 6 + 1) are not prefilled
/// again, and every request still gets exactly the tokens its solo turn got.
#[test]
#[serial_test::serial]
fn a_band_extending_an_earlier_one_resumes_its_prefixes_and_matches_solo() {
    let Some(s) = scheduler() else {
        return;
    };
    let longer: Vec<Vec<u32>> = PROMPTS
        .iter()
        .map(|p| [p, &[11, 13][..]].concat())
        .collect();
    let longer: Vec<&[u32]> = longer.iter().map(Vec::as_slice).collect();
    let alone: Vec<Vec<u32>> = longer
        .iter()
        .map(|p| band(s.tx(), &[p], None).remove(0).0)
        .collect();
    assert_eq!(s.reused(), 0, "a lone request is the session's turn");

    let _ = band(s.tx(), &PROMPTS, None);
    assert_eq!(s.reused(), 0, "the first band has nothing to resume");
    let together = band(s.tx(), &longer, None);
    assert_eq!(s.counter.peak_in_flight(), 4, "both bands formed m = 4");
    assert_eq!(
        s.reused(),
        3 + 6 + 1,
        "each slot resumed its earlier prompt's head"
    );
    for (i, (got, _)) in together.iter().enumerate() {
        assert_eq!(got, &alone[i], "request {i} diverged from its solo turn");
    }
    eprintln!("[#5279] P7: 10 shared rows resumed, 4 requests equal their solo turns");
}

/// How far a batched slot's logprob may sit from its solo turn's. The solo
/// turn reads step 0 from the session's batched prefill and the batch from the
/// single-token forward of the prompt's last token, so their logits differ in
/// the last bits (2e-4 measured on gx10); the tokens may not differ at all.
const LOGPROB_TOLERANCE: f32 = 1e-2;

/// FALSIFY (#5293/#4971): four concurrent requests that ask for logprobs still
/// form one batch of m = 4, and each gets the tokens it got alone, and records
/// with the same steps, chosen tokens and top 3, logprobs within
/// [`LOGPROB_TOLERANCE`].
#[test]
#[serial_test::serial]
fn logprobs_requests_batch_and_record_what_their_solo_turns_record() {
    let Some(s) = scheduler() else {
        return;
    };
    let alone = solo(s.tx(), Some(3));
    assert!(
        alone
            .iter()
            .all(|(t, r)| t.len() == STEPS && r.len() == STEPS),
        "each solo turn decodes and records its whole budget"
    );

    let together = band(s.tx(), &PROMPTS, Some(3));
    assert_eq!(
        s.counter.peak_in_flight(),
        4,
        "the band of 4 asking for logprobs formed one batch of m = 4"
    );
    let mut drift = 0.0_f32;
    for (i, (tokens, records)) in together.iter().enumerate() {
        assert_eq!(tokens, &alone[i].0, "request {i}'s tokens diverged");
        assert_eq!(
            records.len(),
            alone[i].1.len(),
            "request {i}'s record count"
        );
        for (got, want) in records.iter().zip(&alone[i].1) {
            let ids = |r: &StepLogprobs| r.top.iter().map(|t| t.token_id).collect::<Vec<_>>();
            assert_eq!(
                (got.step, got.chosen, ids(got)),
                (want.step, want.chosen, ids(want)),
                "request {i}'s record diverged"
            );
            let pairs = std::iter::once((got.chosen_logprob, want.chosen_logprob)).chain(
                got.top
                    .iter()
                    .zip(&want.top)
                    .map(|(g, w)| (g.logprob, w.logprob)),
            );
            for (g, w) in pairs {
                drift = drift.max((g - w).abs());
            }
        }
    }
    assert!(
        drift <= LOGPROB_TOLERANCE,
        "a batched logprob sits {drift} from its solo turn's"
    );
    eprintln!("[#5293] m=4 with logprobs: tokens equal their solo turns, logprob drift {drift:e}");
}

/// A greedy slot is one that temperature 0 or `top_k` 1 makes argmax.
#[test]
fn greedy_is_temperature_zero_or_top_k_one() {
    let at = |temperature, top_k| QuantizedGenerateConfig {
        temperature,
        top_k,
        ..QuantizedGenerateConfig::default()
    };
    assert!(is_greedy(&at(0.0, 40)));
    assert!(is_greedy(&at(0.8, 1)));
    assert!(!is_greedy(&at(0.8, 40)));
}

/// FALSIFY (#5312): four concurrent requests that sample (temperature 0.8,
/// top 40, one fixed seed) form one batch of m = 4, and each draws exactly
/// the tokens its solo turn draws with that seed; a second seed draws other
/// tokens, so the seed is what decides them.
#[test]
#[serial_test::serial]
fn sampled_requests_batch_and_draw_what_their_seeded_solo_turns_draw() {
    let Some(s) = scheduler() else {
        return;
    };
    let sampled = |seed| QuantizedGenerateConfig {
        temperature: 0.8,
        top_k: 40,
        seed,
        ..greedy()
    };
    let solo_at = |seed| -> Vec<Vec<u32>> {
        PROMPTS
            .iter()
            .map(|p| band_with(s.tx(), &[p], None, &sampled(seed)).remove(0).0)
            .collect()
    };
    let alone = solo_at(7);
    assert!(
        alone.iter().all(|t| t.len() == STEPS),
        "each solo turn draws its whole budget: {alone:?}"
    );
    assert_ne!(alone, solo_at(8), "a second seed draws other tokens");

    let together = band_with(s.tx(), &PROMPTS, None, &sampled(7));
    assert_eq!(
        s.counter.peak_in_flight(),
        4,
        "the sampled band of 4 formed one batch of m = 4"
    );
    for (i, (got, _)) in together.iter().enumerate() {
        assert_eq!(got, &alone[i], "request {i} drew other tokens than alone");
    }
    eprintln!("[#5312] m=4 sampled: 4 requests x {STEPS} tokens equal their seeded solo turns");
}

/// FALSIFY (#6570): a reply that ends on a stop token sends that token last,
/// served alone or in a batch of m = 4, as llama.cpp does.
#[test]
#[serial_test::serial]
fn a_reply_sends_the_stop_token_that_ends_it_6570() {
    let Some(s) = scheduler() else {
        return;
    };
    let full: Vec<Vec<u32>> = solo(s.tx(), None).into_iter().map(|r| r.0).collect();
    let stop = full[0][STEPS / 2];
    let want: Vec<Vec<u32>> = full
        .iter()
        .map(|t| match t.iter().position(|&id| id == stop) {
            Some(at) => t[..=at].to_vec(),
            None => t.clone(),
        })
        .collect();
    let stopped = QuantizedGenerateConfig {
        stop_tokens: vec![stop],
        ..greedy()
    };
    for (i, want) in want.iter().enumerate() {
        let got = band_with(s.tx(), &[PROMPTS[i]], None, &stopped).remove(0).0;
        assert_eq!(&got, want, "request {i} alone");
    }
    let together = band_with(s.tx(), &PROMPTS, None, &stopped);
    assert_eq!(s.counter.peak_in_flight(), 4, "one batch of m = 4");
    for (i, (got, _)) in together.iter().enumerate() {
        assert_eq!(got, &want[i], "request {i} in the batch");
    }
}

/// FALSIFY (#8025 QM-01): a cold batch scheduler receiving m = 4 concurrent
/// requests FIRST (with no prior solo request to bind the CUDA context on the
/// scheduler thread) must bind the context, prefill on GPU with 0 refused, and
/// match the solo turns bitwise.
#[test]
#[serial_test::serial]
fn cold_batch_of_four_binds_context_before_any_solo_turn_8025() {
    let Some(s) = scheduler() else {
        return;
    };
    let together = band(s.tx(), &PROMPTS, None);
    assert_eq!(
        s.counter.peak_in_flight(),
        4,
        "a cold band of 4 must form one GPU batch of m = 4"
    );
    let served = s.served.upgrade().expect("scheduler holds session");
    assert!(
        served.on_gpu.load(std::sync::atomic::Ordering::Relaxed),
        "cold batch-4 must stay on GPU, not fall back to CPU"
    );
    let alone: Vec<Vec<u32>> = solo(s.tx(), None).into_iter().map(|r| r.0).collect();
    for (i, (got, _)) in together.iter().enumerate() {
        assert_eq!(
            got, &alone[i],
            "cold batch-4 request {i} diverged from solo"
        );
    }
    eprintln!("[#8025] cold m=4: 4 requests x {STEPS} tokens equal their solo turns (0 refused)");
}

/// FALSIFY (#8025 QM-01): `gpu_required_from` enables fail-closed mode ONLY
/// when `APR_QM01_REQUIRE_CUDA == "1"`.
#[test]
fn fail_closed_env_parser_requires_exact_one() {
    assert!(gpu_required_from(Some("1")));
    assert!(!gpu_required_from(Some("0")));
    assert!(!gpu_required_from(Some("true")));
    assert!(!gpu_required_from(Some("")));
    assert!(!gpu_required_from(None));
}

/// FALSIFY (#8025 QM-01): with `APR_QM01_REQUIRE_CUDA=1`, an absent model file
/// in `check_gpu_fixtures` (the exact gate called by `scheduler()`) must panic
/// rather than let the GPU test skip and pass, and must not probe CUDA.
#[test]
#[should_panic(expected = "refusing to skip the GPU test")]
fn fail_closed_panics_on_absent_model_when_required() {
    let _ = check_gpu_fixtures(
        || false,
        || panic!("must not probe CUDA when model is absent"),
        Some("1"),
    );
}

/// FALSIFY (#8025 QM-01): with `APR_QM01_REQUIRE_CUDA=1`, an absent CUDA device
/// in `check_gpu_fixtures` must also panic rather than skip.
#[test]
#[should_panic(expected = "no CUDA device")]
fn fail_closed_panics_on_absent_cuda_when_required() {
    let _ = check_gpu_fixtures(|| true, || false, Some("1"));
}

/// FALSIFY (#8025 QM-01): without `APR_QM01_REQUIRE_CUDA=1`, missing model skips
/// without touching CUDA, missing CUDA skips cleanly, and present fixtures hold.
#[test]
fn fail_closed_skips_when_not_required() {
    assert!(!check_gpu_fixtures(
        || false,
        || panic!("must not probe CUDA when model is absent"),
        None,
    ));
    assert!(!check_gpu_fixtures(|| true, || false, Some("0")));
    assert!(check_gpu_fixtures(|| true, || true, Some("1")));
    assert!(check_gpu_fixtures(|| true, || true, None));
}

/// FALSIFY (#8025 QM-01): `check_gpu_fixtures_from_env` (the exact helper
/// called by `scheduler()`) reads `APR_QM01_REQUIRE_CUDA` from the live process
/// environment, skipping when unset and panicking on missing model or CUDA when
/// set to `"1"`.
///
/// Safe under `#[serial_test::serial]` because all five GPU tests that call
/// `scheduler()` in this module (lines 234, 270, 312, 382, 423) also carry
/// `#[serial_test::serial]`, so no test reads `REQUIRE_ENV` concurrently.
#[test]
#[serial_test::serial]
fn fail_closed_env_wiring_reads_process_env() {
    struct EnvGuard(Option<String>);
    impl Drop for EnvGuard {
        fn drop(&mut self) {
            match &self.0 {
                Some(v) => std::env::set_var(REQUIRE_ENV, v),
                None => std::env::remove_var(REQUIRE_ENV),
            }
        }
    }
    let _guard = EnvGuard(std::env::var(REQUIRE_ENV).ok());

    std::env::remove_var(REQUIRE_ENV);
    assert!(
        !check_gpu_fixtures_from_env(
            || false,
            || panic!("must not probe CUDA when model is absent"),
        ),
        "unset {REQUIRE_ENV} must skip when model is absent"
    );

    std::env::set_var(REQUIRE_ENV, "1");
    let absent_model = std::panic::catch_unwind(|| {
        check_gpu_fixtures_from_env(
            || false,
            || panic!("must not probe CUDA when model is absent"),
        )
    });
    let err = absent_model.expect_err("REQUIRE_ENV=1 must panic on absent model");
    let msg = err
        .downcast_ref::<String>()
        .map(String::as_str)
        .or_else(|| err.downcast_ref::<&str>().copied())
        .unwrap_or("");
    assert!(
        msg.contains(REQUIRE_ENV) && msg.contains("is absent"),
        "unexpected absent-model panic: {msg}"
    );

    let absent_cuda = std::panic::catch_unwind(|| check_gpu_fixtures_from_env(|| true, || false));
    let err = absent_cuda.expect_err("REQUIRE_ENV=1 must panic on absent CUDA");
    let msg = err
        .downcast_ref::<String>()
        .map(String::as_str)
        .or_else(|| err.downcast_ref::<&str>().copied())
        .unwrap_or("");
    assert!(
        msg.contains(REQUIRE_ENV) && msg.contains("no CUDA device"),
        "unexpected absent-CUDA panic: {msg}"
    );

    assert!(check_gpu_fixtures_from_env(|| true, || true));
}

/// FALSIFY (#8025): `prefill_span_with` runs batched prefill when the plan fits,
/// emits the no-fit diagnostic BEFORE running per-token fallback (even when the
/// fallback itself returns `Err`), and skips `fit`/`batched` for 1-token spans.
#[test]
fn prefill_span_with_logs_nofit_and_falls_back_per_token() {
    let mut log = (Vec::<(Vec<u32>, usize)>::new(), Vec::<(u32, usize)>::new());
    let mut emitted = Vec::<String>::new();
    prefill_span_with(
        &mut log,
        &[10, 20, 30],
        4,
        |_, end_pos| {
            assert_eq!(end_pos, 7);
            Ok(())
        },
        |(batched_calls, _), toks, p0| {
            batched_calls.push((toks.to_vec(), p0));
            Ok(())
        },
        |(_, single_calls), tok, p| {
            single_calls.push((tok, p));
            Ok(())
        },
        |m| emitted.push(m.to_string()),
    )
    .expect("fit ok");
    assert!(emitted.is_empty());
    assert_eq!(log.0, vec![(vec![10, 20, 30], 4)]);
    assert!(log.1.is_empty());

    log.0.clear();
    prefill_span_with(
        &mut log,
        &[10, 20, 30],
        4,
        |_, _| Err("workspace exceeds VRAM budget".to_string()),
        |(batched_calls, _), toks, p0| {
            batched_calls.push((toks.to_vec(), p0));
            Ok(())
        },
        |(_, single_calls), tok, p| {
            single_calls.push((tok, p));
            Ok(())
        },
        |m| emitted.push(m.to_string()),
    )
    .expect("fallback ok");
    assert_eq!(emitted.len(), 1);
    assert!(
        emitted[0].contains("3 tokens at position 4")
            && emitted[0].contains("workspace exceeds VRAM budget")
            && emitted[0].contains("one token at a time"),
        "unexpected no-fit diagnostic: {}",
        emitted[0]
    );
    assert!(log.0.is_empty());
    assert_eq!(log.1, vec![(10, 4), (20, 5), (30, 6)]);

    // Even when the per-token fallback fails (e.g. OOM), the no-fit reason
    // MUST already have been emitted before the error returns.
    emitted.clear();
    let err = prefill_span_with(
        &mut log,
        &[10, 20],
        8,
        |_, _| Err("workspace OOM".to_string()),
        |_, _, _| panic!("must not call batched on Err(why)"),
        |_, _, _| {
            Err(RealizarError::UnsupportedOperation {
                operation: "forward_single".to_string(),
                reason: "simulated CUDA OOM".to_string(),
            })
        },
        |m| emitted.push(m.to_string()),
    );
    assert!(err.is_err(), "fallback error must propagate");
    assert_eq!(
        emitted.len(),
        1,
        "no-fit reason must be logged even when per-token fallback fails"
    );
    assert!(
        emitted[0].contains("2 tokens at position 8") && emitted[0].contains("workspace OOM"),
        "unexpected no-fit diagnostic on fallback error: {}",
        emitted[0]
    );

    emitted.clear();
    log.1.clear();
    prefill_span_with(
        &mut log,
        &[99],
        0,
        |_, _| panic!("1-token span must not call fit"),
        |_, _, _| panic!("1-token span must not call batched"),
        |(_, single_calls), tok, p| {
            single_calls.push((tok, p));
            Ok(())
        },
        |m| emitted.push(m.to_string()),
    )
    .expect("1-token ok");
    assert!(emitted.is_empty());
    assert_eq!(log.1, vec![(99, 0)]);
}
