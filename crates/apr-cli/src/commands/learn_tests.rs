use super::*;
use crate::{Cli, Commands, ModelOpsCommands};
use clap::Parser;
use std::io;
use std::path::Path;

struct FailWriter;
impl Write for FailWriter {
    fn write(&mut self, _buf: &[u8]) -> io::Result<usize> {
        Err(io::Error::other("write failed"))
    }
    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

fn make_args(
    policy: Option<&Path>,
    verify_sha256: Option<&str>,
    m: u32,
    k: u32,
    n: u32,
    quant: &str,
    batch: u32,
    sm_tier: u32,
    reward: Option<f32>,
) -> LearnArgs {
    LearnArgs {
        policy: policy.map(|p| OutputPath::from(p.to_path_buf())),
        verify_sha256: verify_sha256.map(|s| FreeText::from(s.to_string())),
        m,
        k,
        n,
        quant: quant.to_string(),
        batch,
        sm_tier,
        reward,
        num_warps: None,
        tile_size: None,
        verify_parity: false,
        verify_timing: false,
    }
}

#[test]
fn run_to_reflects_all_context_fields_reward_and_sha256_in_text_and_json() {
    let mut text = Vec::new();
    run_to(
        &make_args(None, None, 4096, 2048, 4, "q4k", 2, 89, None),
        false,
        &mut text,
    )
    .expect("text");
    let fresh_sha = sha256_hex(
        &MacroKernelPolicy::new(1.0)
            .expect("new")
            .save_apr_bytes()
            .expect("save"),
    );
    assert_eq!(
        String::from_utf8(text).expect("utf8"),
        format!("arm=0 warps=4 tile=64 prefetch=1 path=0 updates=0 score=0.0000 shape=4096x2048x4 quant=q4k batch=2 sm=89 sha256={fresh_sha}\n")
    );

    let mut j1 = Vec::new();
    run_to(
        &make_args(None, None, 1024, 512, 2, "q5k", 3, 121, Some(1.5)),
        true,
        &mut j1,
    )
    .expect("j1");
    let s1 = String::from_utf8(j1).expect("utf8");
    let mut ref_pol = MacroKernelPolicy::new(1.0).expect("new");
    let ref_ctx = KernelContext([1024, 512, 2], QuantFormat::Q5K, 3, 121);
    ref_pol.observe(&ref_ctx, 0, 1.5).expect("obs");
    let exp_sc = format!("{:.4}", ref_pol.score(&ref_ctx, 0));
    let exp_sha = sha256_hex(&ref_pol.save_apr_bytes().expect("save"));
    assert_eq!(exp_sc.split('.').nth(1).expect("dp").len(), 4);
    assert_eq!(
        s1,
        format!(
            "{{\"arm\":0,\"num_warps\":4,\"tile_size\":64,\"prefetch_dist\":1,\"dispatch_path\":0,\"updates\":1,\"score\":{exp_sc},\"m\":1024,\"k\":512,\"n\":2,\"quant\":\"q5k\",\"batch\":3,\"sm_tier\":121,\"sha256\":\"{exp_sha}\"}}\n"
        )
    );

    let mut j2 = Vec::new();
    run_to(
        &make_args(None, None, 1024, 512, 2, "q5k", 3, 121, Some(0.5)),
        true,
        &mut j2,
    )
    .expect("j2");
    assert_ne!(s1, String::from_utf8(j2).expect("utf8"));
}

#[test]
fn sha256_hex_matches_nist_known_answers() {
    assert_eq!(
        sha256_hex(b""),
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
    );
    assert_eq!(
        sha256_hex(b"abc"),
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    );
}

#[test]
fn run_to_persists_reloads_and_verifies_sha256_fail_closed() {
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("policy.apr");

    // Step 0: reward-less run on a missing --policy path MUST create the file (kills !p.exists() -> p.exists()).
    let fresh = dir.path().join("fresh.apr");
    run_to(
        &make_args(Some(&fresh), None, 4096, 4096, 1, "q4k", 1, 89, None),
        false,
        &mut Vec::new(),
    )
    .expect("create fresh policy");
    assert!(fresh.exists());
    let fresh_pol = MacroKernelPolicy::load_apr_bytes(&std::fs::read(&fresh).expect("read fresh"))
        .expect("load fresh");
    assert_eq!(fresh_pol.updates, [0, 0, 0, 0]);

    // Step 1: create & persist checkpoint with reward 1.5.
    let mut out1 = Vec::new();
    run_to(
        &make_args(Some(&path), None, 4096, 4096, 1, "q4k", 1, 89, Some(1.5)),
        false,
        &mut out1,
    )
    .expect("save1");
    let raw_before = std::fs::read(&path).expect("read1");
    let sha1 = sha256_hex(&raw_before);
    assert!(String::from_utf8(out1).expect("utf8").contains("updates=1"));

    // Reward-less run on an existing --policy must NOT rewrite the file (root-independent mtime sentinel).
    let sentinel = std::time::UNIX_EPOCH + std::time::Duration::from_secs(1_000_000_000);
    std::fs::OpenOptions::new()
        .write(true)
        .open(&path)
        .expect("open for mtime")
        .set_modified(sentinel)
        .expect("set mtime");
    let mtime_before = std::fs::metadata(&path)
        .expect("meta before")
        .modified()
        .expect("modified before");
    let mut out_ro = Vec::new();
    run_to(
        &make_args(Some(&path), Some(&sha1), 4096, 4096, 1, "q4k", 1, 89, None),
        false,
        &mut out_ro,
    )
    .expect("reward-less run must not write existing policy");
    let mtime_after = std::fs::metadata(&path)
        .expect("meta after")
        .modified()
        .expect("modified after");
    assert_eq!(mtime_after, mtime_before);
    assert_eq!(std::fs::read(&path).expect("read after"), raw_before);

    // Step 2: reload with uppercase SHA-256 and add reward 0.5 -> updates=2 persisted on disk.
    let mut out2 = Vec::new();
    run_to(
        &make_args(
            Some(&path),
            Some(&sha1.to_uppercase()),
            4096,
            4096,
            1,
            "q4k",
            1,
            89,
            Some(0.5),
        ),
        false,
        &mut out2,
    )
    .expect("reload+update");
    assert!(String::from_utf8(out2).expect("utf8").contains("updates=2"));
    let raw2 = std::fs::read(&path).expect("read2");
    assert_ne!(raw2, raw_before);
    let reloaded2 = MacroKernelPolicy::load_apr_bytes(&raw2).expect("load2");
    assert_eq!(reloaded2.updates, [2, 0, 0, 0]);

    // Saturating total updates: checkpoint with [u64::MAX, 1, 0, 0] must not panic or wrap.
    let sat_path = dir.path().join("sat.apr");
    let mut sat_pol = MacroKernelPolicy::new(1.0).expect("new");
    sat_pol.updates = [u64::MAX, 1, 0, 0];
    std::fs::write(&sat_path, sat_pol.save_apr_bytes().expect("save sat")).expect("write sat");
    let mut out_sat = Vec::new();
    run_to(
        &make_args(Some(&sat_path), None, 4096, 4096, 1, "q4k", 1, 89, None),
        false,
        &mut out_sat,
    )
    .expect("saturating updates");
    assert!(String::from_utf8(out_sat)
        .expect("utf8")
        .contains(&format!("updates={}", u64::MAX)));

    // Reward-less run on non-canonical on-disk v2 file (extra custom metadata) prints on-disk sha256
    // so feeding printed sha256 back to --verify-sha256 succeeds.
    let extra_path = dir.path().join("extra_meta.apr");
    let base_pol = MacroKernelPolicy::new(1.0).expect("new");
    let mut flat = Vec::with_capacity(NUM_ARMS * 48);
    for i in 0..NUM_ARMS {
        flat.extend_from_slice(&base_pol.a_mat[i]);
        flat.extend_from_slice(&base_pol.b_vec[i]);
        flat.extend_from_slice(&base_pol.theta[i]);
    }
    let mut meta = aprender::format::v2::AprV2Metadata::new("apr-learn-policy-v1");
    meta.custom.insert(
        "updates".into(),
        serde_json::Value::Array(vec![serde_json::Value::from(0u64); NUM_ARMS]),
    );
    meta.custom.insert(
        "note".into(),
        serde_json::Value::String("non-canonical".into()),
    );
    let mut writer = aprender::format::v2::AprV2Writer::new(meta);
    writer.add_f32_tensor("bandit.state", vec![NUM_ARMS, 48], &flat);
    let extra_bytes = writer.write().expect("write extra");
    let canonical_bytes = base_pol.save_apr_bytes().expect("save canonical");
    assert_ne!(extra_bytes, canonical_bytes);
    std::fs::write(&extra_path, &extra_bytes).expect("write extra file");
    let extra_sha = sha256_hex(&extra_bytes);
    let mut out_extra = Vec::new();
    run_to(
        &make_args(Some(&extra_path), None, 4096, 4096, 1, "q4k", 1, 89, None),
        false,
        &mut out_extra,
    )
    .expect("read extra");
    let extra_line = String::from_utf8(out_extra).expect("utf8");
    assert!(extra_line.contains(&format!("sha256={extra_sha}")));
    // Feeding printed sha256 back to --verify-sha256 must succeed.
    run_to(
        &make_args(
            Some(&extra_path),
            Some(&extra_sha),
            4096,
            4096,
            1,
            "q4k",
            1,
            89,
            None,
        ),
        false,
        &mut Vec::new(),
    )
    .expect("roundtrip verify printed sha256");

    // Mismatched SHA-256 fails closed.
    let e_mis = run_to(
        &make_args(
            Some(&path),
            Some(&"0".repeat(64)),
            4096,
            4096,
            1,
            "q4k",
            1,
            89,
            None,
        ),
        false,
        &mut Vec::new(),
    )
    .expect_err("mismatch");
    assert!(e_mis.to_string().contains("policy sha256 mismatch"));

    // Malformed SHA-256 (wrong length + ASCII neighbors) fails closed.
    for bad in [
        &"a".repeat(63),
        &"a".repeat(65),
        &format!("{}:", "a".repeat(63)),
        &format!("{}/", "a".repeat(63)),
        &format!("{}`", "a".repeat(63)),
        &format!("{}g", "a".repeat(63)),
        &format!("{}G", "a".repeat(63)),
    ] {
        let e = run_to(
            &make_args(Some(&path), Some(bad), 4096, 4096, 1, "q4k", 1, 89, None),
            false,
            &mut Vec::new(),
        )
        .expect_err("malformed hex");
        assert!(e.to_string().contains("verify-sha256 must be 64 hex chars"));
    }

    // --verify-sha256 without existing --policy fails closed.
    let missing = dir.path().join("missing.apr");
    let e_miss = run_to(
        &make_args(
            Some(&missing),
            Some(&sha1),
            4096,
            4096,
            1,
            "q4k",
            1,
            89,
            None,
        ),
        false,
        &mut Vec::new(),
    )
    .expect_err("missing policy");
    assert!(e_miss
        .to_string()
        .contains("requires an existing --policy file"));
}

#[test]
fn run_to_fails_closed_on_bad_quant_reward_or_io_error() {
    let e_q = run_to(
        &make_args(None, None, 4096, 4096, 1, "bogus", 1, 89, None),
        false,
        &mut Vec::new(),
    )
    .expect_err("bad quant");
    assert!(e_q.to_string().contains("unknown quant"));
    let e_r = run_to(
        &make_args(None, None, 4096, 4096, 1, "q4k", 1, 89, Some(-0.1)),
        false,
        &mut Vec::new(),
    )
    .expect_err("neg reward");
    assert!(e_r.to_string().contains("invalid arm or reward"));
    assert!(run_to(
        &make_args(None, None, 4096, 4096, 1, "q4k", 1, 89, Some(f32::NAN)),
        false,
        &mut Vec::new()
    )
    .is_err());
    assert!(run_to(
        &make_args(None, None, 4096, 4096, 1, "q4k", 1, 89, None),
        false,
        &mut FailWriter
    )
    .is_err());

    // Write-failure surfacing: writing checkpoint to an uncreatable directory path fails closed.
    let dir = tempfile::tempdir().expect("tempdir");
    let bad_path = dir.path().join("no_such_dir").join("policy.apr");
    assert!(run_to(
        &make_args(
            Some(&bad_path),
            None,
            4096,
            4096,
            1,
            "q4k",
            1,
            89,
            Some(1.0)
        ),
        false,
        &mut Vec::new()
    )
    .is_err());

    // Invalid shape (zero or > MAX_SHAPE_ELEMS) fails closed.
    let e_zero = run_to(
        &make_args(None, None, 0, 4096, 1, "q4k", 1, 89, None),
        false,
        &mut Vec::new(),
    )
    .expect_err("zero shape");
    assert!(e_zero.to_string().contains("invalid shape dimensions"));
    let e_big = run_to(
        &make_args(None, None, 4096, 4097, 1, "q4k", 1, 89, None),
        false,
        &mut Vec::new(),
    )
    .expect_err("oversized shape");
    assert!(e_big.to_string().contains("invalid shape dimensions"));

    // Unsafe user-proposed action fails closed via check_safety (kills check_safety deletion).
    let mut bad_act = make_args(None, None, 4096, 4096, 1, "q4k", 1, 89, None);
    bad_act.num_warps = Some(13);
    bad_act.tile_size = Some(256);
    let e_safe = run_to(&bad_act, false, &mut Vec::new()).expect_err("unsafe smem");
    assert!(e_safe
        .to_string()
        .contains("unsafe kernel action: SafetyBounds"));

    // Live differential parity check via --verify-parity emits exact 2-dp parity_sum.
    let a_ref: Vec<f32> = (0..32).map(|i| i as f32 * 0.25 - 3.75).collect();
    let b_ref: Vec<f32> = (0..32).map(|i| i as f32 * 0.3 - 4.5).collect();
    let oracle_ref: Vec<f32> = (0..2)
        .flat_map(|r| {
            let (ai, bi) = (&a_ref, &b_ref);
            (0..2).map(move |c| {
                (0..16)
                    .map(|t| f64::from(ai[r * 16 + t]) * f64::from(bi[t * 2 + c]))
                    .sum::<f64>() as f32
            })
        })
        .collect();
    let exp_sum: f32 = oracle_ref.iter().copied().sum();
    let exp_2dp = format!("{exp_sum:.2}");
    let mut vp_args = make_args(None, None, 4096, 4096, 1, "q4k", 1, 89, None);
    vp_args.verify_parity = true;
    let mut vp_txt = Vec::new();
    run_to(&vp_args, false, &mut vp_txt).expect("verify parity text");
    assert!(String::from_utf8(vp_txt)
        .expect("utf8")
        .ends_with(&format!(" parity_sum={exp_2dp}\n")));
    let mut vp_json = Vec::new();
    run_to(&vp_args, true, &mut vp_json).expect("verify parity json");
    assert!(String::from_utf8(vp_json)
        .expect("utf8")
        .ends_with(&format!(",\"parity_sum\":{exp_2dp}}}\n")));
    // Pin k=16 vs k=15/k=17 atol window through run_to_with_probe.
    let g0 = f64::from(oracle_ref[0]);
    let bound_k16 = 1e-4 * 4.0 + 1e-4 * g0.abs();
    let mut cand_k15_kill = oracle_ref.clone();
    cand_k15_kill[0] = (g0 + bound_k16 - 5e-6) as f32;
    run_to_with_hooks(&vp_args, false, &mut Vec::new(), Some(&cand_k15_kill), None)
        .expect("within k=16 atol, outside k=15");
    let mut cand_k17_kill = oracle_ref.clone();
    cand_k17_kill[0] = (g0 + bound_k16 + 5e-6) as f32;
    let e_k17 = run_to_with_hooks(&vp_args, false, &mut Vec::new(), Some(&cand_k17_kill), None)
        .expect_err("outside k=16 atol, inside k=17");
    assert!(e_k17
        .to_string()
        .contains("parity check failed: Rejected(ParityMismatch)"));
    let e_par = run_to_with_hooks(&vp_args, false, &mut Vec::new(), Some(&[0.0; 4]), None)
        .expect_err("bad parity via run_to_with_hooks");
    assert!(e_par
        .to_string()
        .contains("parity check failed: Rejected(ParityMismatch)"));
}

#[test]
fn run_to_verify_timing_pins_all_paths_and_injected_clock() {
    let dir = tempfile::tempdir().expect("tempdir");
    let a_ref: Vec<f32> = (0..32).map(|i| i as f32 * 0.25 - 3.75).collect();
    let b_ref: Vec<f32> = (0..32).map(|i| i as f32 * 0.3 - 4.5).collect();
    let exp_sum: f32 = (0..2)
        .flat_map(|r| {
            let (ai, bi) = (&a_ref, &b_ref);
            (0..2).map(move |c| {
                (0..16)
                    .map(|t| f64::from(ai[r * 16 + t]) * f64::from(bi[t * 2 + c]))
                    .sum::<f64>() as f32
            })
        })
        .sum();
    let exp_2dp = format!("{exp_sum:.2}");

    // --verify-timing + --reward are mutually exclusive.
    let mut conflict = make_args(None, None, 4096, 4096, 1, "q4k", 1, 89, Some(1.0));
    conflict.verify_timing = true;
    let e_conf = run_to(&conflict, false, &mut Vec::new()).expect_err("mutually exclusive");
    assert!(e_conf.to_string().contains("mutually exclusive"));

    // Deterministic --verify-timing paths via run_to_with_hooks (zero host dependence).
    let flags = [
        true, false, false, true, true, false, false, true, true, false, false, true,
    ];
    let mut vt_args = make_args(None, None, 4096, 4096, 1, "q4k", 1, 89, None);
    vt_args.verify_timing = true;
    // Verified (2x -> reward=0.25 -> updates=1, score > 0).
    let mut out_v = Vec::new();
    run_to_with_hooks(
        &vt_args,
        false,
        &mut out_v,
        None,
        Some(TimingSamples {
            candidate_us: [500.0; ROUNDS],
            baseline_us: [1000.0; ROUNDS],
            cand_first: flags,
            anchor_us: 1000.0,
        }),
    )
    .expect("verified timing");
    let sv = String::from_utf8(out_v).expect("utf8");
    let mut ref_vt = MacroKernelPolicy::new(1.0).expect("new");
    let ctx_vt = KernelContext([4096, 4096, 1], QuantFormat::Q4K, 1, 89);
    ref_vt.observe(&ctx_vt, 0, 0.25).expect("obs 0.25");
    let exp_vt_sc = format!("score={:.4} ", ref_vt.score(&ctx_vt, 0));
    assert!(
        sv.contains("updates=1 ")
            && sv.contains(&exp_vt_sc)
            && sv.ends_with(" timing_verdict=verified\n")
    );

    // NoSpeedup (1.0x -> reward=0.0 -> updates=1, score=0.0000).
    let mut out_ns = Vec::new();
    run_to_with_hooks(
        &vt_args,
        true,
        &mut out_ns,
        None,
        Some(TimingSamples {
            candidate_us: [1000.0; ROUNDS],
            baseline_us: [1000.0; ROUNDS],
            cand_first: flags,
            anchor_us: 1000.0,
        }),
    )
    .expect("no speedup");
    let sns = String::from_utf8(out_ns).expect("utf8");
    assert!(
        sns.contains("\"updates\":1,\"score\":0.0000")
            && sns.ends_with(",\"timing_verdict\":\"no_speedup\"}\n")
    );

    // Host Inconclusive (BaselineDrift -> bandit_reward=None -> updates=0).
    let mut out_inc = Vec::new();
    run_to_with_hooks(
        &vt_args,
        false,
        &mut out_inc,
        None,
        Some(TimingSamples {
            candidate_us: [500.0; ROUNDS],
            baseline_us: [1000.0; ROUNDS],
            cand_first: flags,
            anchor_us: 850.0,
        }),
    )
    .expect("host inconclusive");
    let sinc = String::from_utf8(out_inc).expect("utf8");
    assert!(sinc.contains("updates=0 ") && sinc.ends_with(" timing_verdict=inconclusive\n"));

    // Candidate-attributable Inconclusive (TailUnstable(Cand) -> bandit_reward=Some(0.0) -> updates=1).
    let mut cand_bad = [500.0; ROUNDS];
    cand_bad[0] = 1001.0;
    let mut out_ca = Vec::new();
    run_to_with_hooks(
        &vt_args,
        false,
        &mut out_ca,
        None,
        Some(TimingSamples {
            candidate_us: cand_bad,
            baseline_us: [1000.0; ROUNDS],
            cand_first: flags,
            anchor_us: 1000.0,
        }),
    )
    .expect("cand-attributable inconclusive");
    let sca = String::from_utf8(out_ca).expect("utf8");
    assert!(sca.contains("updates=1 ") && sca.ends_with(" timing_verdict=inconclusive\n"));

    // Pin collect_paired_samples: anchor median anc[1] (not anc[0]/anc[2]) and cf/!cf assignment.
    let mut anc_seq = [1200.0, 900.0, 1000.0].into_iter();
    let mut call_log = Vec::new();
    let paired = collect_paired_samples(|is_cand| {
        if let Some(a) = anc_seq.next() {
            assert!(!is_cand, "anchor must run baseline");
            return Ok(a);
        }
        call_log.push(is_cand);
        Ok(if is_cand { 500.0 } else { 1000.0 })
    })
    .expect("paired samples");
    assert_eq!(paired.anchor_us, 1000.0);
    assert_eq!(
        paired.cand_first,
        [true, false, false, true, true, false, false, true, true, false, false, true]
    );
    assert_eq!(paired.candidate_us, [500.0; ROUNDS]);
    assert_eq!(paired.baseline_us, [1000.0; ROUNDS]);
    assert_eq!(call_log.len(), ROUNDS * 2);
    for (r, &cf) in paired.cand_first.iter().enumerate() {
        assert_eq!(call_log[2 * r], cf);
        assert_eq!(call_log[2 * r + 1], !cf);
    }

    // Policy persistence with --verify-timing: use non-canonical on-disk policy bytes (extra metadata key)
    // so host-Inconclusive (BaselineDrift) kills moving `observed = true` outside `if let Some(r)`,
    // while Verified persists updated checkpoint (`updates=[1,0,0,0]`, kills `!observed -> a.reward.is_none()`).
    let vt_pol = dir.path().join("vt_policy.apr");
    let base_vt = MacroKernelPolicy::new(1.0).expect("new");
    let mut flat_vt = Vec::with_capacity(NUM_ARMS * 48);
    for i in 0..NUM_ARMS {
        flat_vt.extend_from_slice(&base_vt.a_mat[i]);
        flat_vt.extend_from_slice(&base_vt.b_vec[i]);
        flat_vt.extend_from_slice(&base_vt.theta[i]);
    }
    let mut meta_vt = aprender::format::v2::AprV2Metadata::new("apr-learn-policy-v1");
    meta_vt.custom.insert(
        "updates".into(),
        serde_json::Value::Array(vec![serde_json::Value::from(0u64); NUM_ARMS]),
    );
    meta_vt
        .custom
        .insert("note".into(), serde_json::Value::String("keep".into()));
    let mut w_vt = aprender::format::v2::AprV2Writer::new(meta_vt);
    w_vt.add_f32_tensor("bandit.state", vec![NUM_ARMS, 48], &flat_vt);
    let init_bytes = w_vt.write().expect("write non-canonical vt");
    assert_ne!(init_bytes, base_vt.save_apr_bytes().expect("canonical"));
    std::fs::write(&vt_pol, &init_bytes).expect("write init");
    let mut vt_pol_args = make_args(Some(&vt_pol), None, 4096, 4096, 1, "q4k", 1, 89, None);
    vt_pol_args.verify_timing = true;
    run_to_with_hooks(
        &vt_pol_args,
        false,
        &mut Vec::new(),
        None,
        Some(TimingSamples {
            candidate_us: [500.0; ROUNDS],
            baseline_us: [1000.0; ROUNDS],
            cand_first: flags,
            anchor_us: 850.0, // host-Inconclusive (BaselineDrift) -> must not rewrite
        }),
    )
    .expect("host inconclusive preserves policy");
    assert_eq!(std::fs::read(&vt_pol).expect("read"), init_bytes);
    run_to_with_hooks(
        &vt_pol_args,
        false,
        &mut Vec::new(),
        None,
        Some(TimingSamples {
            candidate_us: [500.0; ROUNDS],
            baseline_us: [1000.0; ROUNDS],
            cand_first: flags,
            anchor_us: 1000.0, // Verified -> must persist updates=[1,0,0,0]
        }),
    )
    .expect("verified persists policy");
    let updated_pol =
        MacroKernelPolicy::load_apr_bytes(&std::fs::read(&vt_pol).expect("read updated"))
            .expect("load updated");
    assert_eq!(updated_pol.updates, [1, 0, 0, 0]);
}

#[test]
fn timing_helpers_pin_calibration_err_and_injected_clock() {
    let dir = tempfile::tempdir().expect("tempdir");
    let flags = [
        true, false, false, true, true, false, false, true, true, false, false, true,
    ];
    let a_ref: Vec<f32> = (0..32).map(|i| i as f32 * 0.25 - 3.75).collect();
    let b_ref: Vec<f32> = (0..32).map(|i| i as f32 * 0.3 - 4.5).collect();
    let exp_sum: f32 = (0..2)
        .flat_map(|r| {
            let (ai, bi) = (&a_ref, &b_ref);
            (0..2).map(move |c| {
                (0..16)
                    .map(|t| f64::from(ai[r * 16 + t]) * f64::from(bi[t * 2 + c]))
                    .sum::<f64>() as f32
            })
        })
        .sum();
    let exp_2dp = format!("{exp_sum:.2}");
    let mut vt_args = make_args(None, None, 4096, 4096, 1, "q4k", 1, 89, None);
    vt_args.verify_timing = true;

    // Pin measure_calibrated (kills reps=1->2, 2*MIN_SAMPLE_US, < vs <=, reps*=2 vs +=1, 1<<16 cap,
    // first-call Err unwrap_or, run(reps)->run(1)) and collect_paired_samples (anchor & round Err).
    let cal300 = measure_calibrated(|r| Ok(f64::from(r) * 300.0)).expect("cal 300");
    assert_eq!(cal300.anchor_us, 300.0);
    let cal199 = measure_calibrated(|r| Ok(f64::from(r) * 199.99)).expect("cal 199.99");
    assert!((cal199.anchor_us - 399.98).abs() < 1e-9);
    let cal50 = measure_calibrated(|r| Ok(f64::from(r) * 50.0)).expect("cal 50");
    assert_eq!(cal50.anchor_us, 200.0);
    let cal70 = measure_calibrated(|r| Ok(f64::from(r) * 70.0)).expect("cal 70");
    assert_eq!(cal70.anchor_us, 280.0);
    assert_eq!(cal70.candidate_us, [280.0; ROUNDS]);
    assert_eq!(cal70.baseline_us, [280.0; ROUNDS]);
    let mut last_reps = 0u32;
    let _ = measure_calibrated(|r| {
        last_reps = r;
        Ok(0.0)
    })
    .expect("cal cap");
    assert_eq!(last_reps, 1 << 16);
    let mut first_err = true;
    assert!(measure_calibrated(|_| {
        if std::mem::take(&mut first_err) {
            Err(fail("first"))
        } else {
            Ok(300.0)
        }
    })
    .is_err());
    for fail_at in [0usize, 3, 4] {
        let mut n = 0usize;
        assert!(collect_paired_samples(|_| {
            let cur = n;
            n += 1;
            if cur == fail_at {
                Err(fail("boom"))
            } else {
                Ok(1000.0)
            }
        })
        .is_err());
    }

    // Pin measure_probe_with deterministically with non-zero-based injected Duration clock (zero sleep/wall-clock!):
    // kills 0..r->0..1, as_nanos->as_micros, /1000.0, t0 subtraction, Ok(0.0), and step->Ok(()).
    let mut clk = [1_000u64, 71_000, 1_000, 141_000, 1_000, 281_500].into_iter();
    let mut phase = false;
    let (probe_s, probe_sum, probe_calls) = measure_probe_with(|| {
        let ns = if let Some(v) = clk.next() {
            v
        } else {
            phase = !phase;
            if phase {
                1_000
            } else {
                281_500
            }
        };
        std::time::Duration::from_nanos(ns)
    })
    .expect("measure_probe_with");
    assert!((probe_s.anchor_us - 280.5).abs() < 1e-9);
    assert_eq!(score_timing(&probe_s), TimingVerdict::NoSpeedup);
    assert!((probe_sum - exp_sum).abs() < 1e-3);
    assert_eq!(probe_calls, 1 + 2 + 4 + (3 + ROUNDS * 2) * 4);

    // Pin observe(&ctx, arm, ..) -> observe(&ctx, 0, ..) with a policy favoring arm 1.
    let arm1_path = dir.path().join("arm1.apr");
    let mut arm1_pol = MacroKernelPolicy::new(1.0).expect("new");
    arm1_pol.theta[1] = [1.0; 6];
    std::fs::write(&arm1_path, arm1_pol.save_apr_bytes().expect("save arm1")).expect("write arm1");
    let mut arm1_args = make_args(Some(&arm1_path), None, 4096, 4096, 1, "q4k", 1, 89, None);
    arm1_args.verify_timing = true;
    run_to_with_hooks(
        &arm1_args,
        false,
        &mut Vec::new(),
        None,
        Some(TimingSamples {
            candidate_us: [500.0; ROUNDS],
            baseline_us: [1000.0; ROUNDS],
            cand_first: flags,
            anchor_us: 1000.0,
        }),
    )
    .expect("arm1 verified");
    let arm1_reloaded =
        MacroKernelPolicy::load_apr_bytes(&std::fs::read(&arm1_path).expect("read arm1"))
            .expect("load arm1");
    assert_eq!(arm1_reloaded.updates, [0, 1, 0, 0]);

    // Pin {pj}{tj} and {pv}{tv} ordering when both --verify-parity and --verify-timing are enabled.
    let mut both_args = make_args(None, None, 4096, 4096, 1, "q4k", 1, 89, None);
    both_args.verify_parity = true;
    both_args.verify_timing = true;
    let good_s = TimingSamples {
        candidate_us: [500.0; ROUNDS],
        baseline_us: [1000.0; ROUNDS],
        cand_first: flags,
        anchor_us: 1000.0,
    };
    let mut both_txt = Vec::new();
    run_to_with_hooks(&both_args, false, &mut both_txt, None, Some(good_s)).expect("both txt");
    assert!(String::from_utf8(both_txt)
        .expect("utf8")
        .ends_with(&format!(" parity_sum={exp_2dp} timing_verdict=verified\n")));
    let mut both_json = Vec::new();
    run_to_with_hooks(&both_args, true, &mut both_json, None, Some(good_s)).expect("both json");
    assert!(String::from_utf8(both_json)
        .expect("utf8")
        .ends_with(&format!(
            ",\"parity_sum\":{exp_2dp},\"timing_verdict\":\"verified\"}}\n"
        )));

    // Exercise live measure_probe_timing (>0.0 kills t0.elapsed()->Duration::ZERO without host speed threshold) and run_to wiring.
    assert!(measure_probe_timing().expect("live timing").anchor_us > 0.0);
    let mut out_live = Vec::new();
    run_to(&vt_args, true, &mut out_live).expect("live self-probe");
    assert!(String::from_utf8(out_live)
        .expect("utf8")
        .contains("\"timing_verdict\":\""));
}

#[test]
fn cli_parses_defaults_all_quants_and_dispatches_json_vs_text() {
    std::thread::Builder::new()
        .stack_size(16 * 1024 * 1024)
        .spawn(|| {
            let def = Cli::try_parse_from(["apr", "learn"]).expect("default learn");
            match def.command.as_ref() {
                Commands::ModelOps(ModelOpsCommands::Learn(a)) => {
                    assert_eq!((a.m, a.k, a.n, a.batch, a.sm_tier), (4096, 4096, 1, 1, 89));
                    assert_eq!(a.quant, "q4k");
                    assert_eq!(a.reward, None);
                    assert!(a.policy.is_none());
                    assert!(a.verify_sha256.is_none());
                }
                other => panic!("expected Learn, got {other:?}"),
            }

            for q in ["q4k", "q5k", "q6k", "iq4nl", "q8_0"] {
                assert!(Cli::try_parse_from(["apr", "learn", "--quant", q]).is_ok());
            }
            assert!(Cli::try_parse_from(["apr", "learn", "--quant", "Q4K"]).is_err());
            assert!(Cli::try_parse_from(["apr", "learn", "--quant", "q8"]).is_err());

            let mut buf_txt = Vec::new();
            crate::commands::learn::dispatch_to(&def, &mut buf_txt)
                .expect("dispatched")
                .expect("ok");
            assert!(String::from_utf8(buf_txt)
                .expect("utf8")
                .starts_with("arm=0 "));

            let jcli =
                Cli::try_parse_from(["apr", "--json", "learn", "--reward", "1.0"]).expect("json");
            let mut buf_json = Vec::new();
            crate::commands::learn::dispatch_to(&jcli, &mut buf_json)
                .expect("dispatched")
                .expect("ok");
            assert!(String::from_utf8(buf_json)
                .expect("utf8")
                .starts_with(r#"{"arm":0,"#));

            crate::execute_command(&def).expect("top-level dispatch routes apr learn");

            let other = Cli::try_parse_from(["apr", "surface"]).expect("surface");
            assert!(crate::commands::learn::dispatch_to(&other, &mut Vec::new()).is_none());
        })
        .expect("spawn")
        .join()
        .expect("join");
}
