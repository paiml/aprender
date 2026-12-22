use super::*;
use tempfile::TempDir;

const SHA: &str = "0123456789abcdef0123456789abcdef01234567";

struct FailWriter;
impl std::io::Write for FailWriter {
    fn write(&mut self, _: &[u8]) -> std::io::Result<usize> {
        Err(std::io::Error::other("disk full"))
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

fn good_json() -> String {
    format!(
        r#"{{"schema_version":"hw-matrix-parity-v1","git_sha":"{SHA}","cells":[{{"host":"gx10","model":"Qwen4-35B-A3B-Q8_0","mode":"run","device":"cuda","correctness":"ok","fell_back":false,"apr_tps_100":7000,"llama_tps_100":5530,"status":"STRETCH_PASS","brick_profile":{{"source":"apr_profile_json","derived":false,"bricks":[{{"name":"moe","ms_per_tok":6.2}}]}}}},{{"host":"mini","model":"Qwen3.5-4B-Q4_K_M","mode":"serve","device":"cpu","correctness":"ok","fell_back":false,"apr_tps_100":1000,"llama_tps_100":1000,"status":"PASS","brick_profile":{{"source":"apr_profile_json","derived":false,"bricks":[{{"name":"q4k","ms_per_tok":0.0}}]}}}}]}}"#
    )
}

fn write_sealed(dir: &Path, name: &str, json: &str, mode: &str) -> PathBuf {
    let p = dir.join(name);
    std::fs::write(&p, json).expect("write receipt");
    let h = sha256_hex(json.as_bytes());
    let seal = match mode {
        "bare" => format!("{h}\n"),
        "bare_nonl" => h,
        "binary" => format!("{h}  *{name}\n"),
        "tab" => format!("{h}\t{name}\n"),
        "sp_tab" => format!("{h} \t{name}\n"),
        _ => format!("{h}  {name}\n"),
    };
    std::fs::write(seal_path_for(&p), seal).expect("write seal");
    p
}

#[test]
fn valid_receipts_and_cli_dispatch_pass() {
    // Independent known-answer SHA-256 vector (empty bytes & "abc")
    assert_eq!(
        sha256_hex(b""),
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
    );
    assert_eq!(
        sha256_hex(b"abc"),
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    );
    let td = TempDir::new().expect("tempdir");
    let j = good_json();
    for mode in ["named", "bare", "bare_nonl", "binary", "tab", "sp_tab"] {
        let p = write_sealed(td.path(), &format!("{mode}.json"), &j, mode);
        let mut buf = Vec::new();
        run_with_writer(&p, Some(SHA), &mut buf).expect(mode);
        let out = String::from_utf8(buf).expect("utf8");
        assert_eq!(
            out,
            format!("PASS: hw-matrix-parity (2 cells, 1/2 STRETCH_PASS, sha={SHA})\n")
        );
    }

    // PASS status at >=1.25x still counts in arithmetic stretch summary; exact 1.25x STRETCH_PASS passes; 1e9 passes
    let exact = j
        .replace(r#""apr_tps_100":1000"#, r#""apr_tps_100":1250"#)
        .replace(r#""status":"PASS""#, r#""status":"STRETCH_PASS""#);
    let p = write_sealed(td.path(), "exact.json", &exact, "named");
    let mut buf = Vec::new();
    run_with_writer(&p, None, &mut buf).expect("exact 1.25x");
    assert!(String::from_utf8(buf).unwrap().contains("2/2 STRETCH_PASS"));

    let pass_stretch = j.replace(r#""apr_tps_100":1000"#, r#""apr_tps_100":1300"#);
    let p2 = write_sealed(td.path(), "ps.json", &pass_stretch, "named");
    let mut buf2 = Vec::new();
    run_with_writer(&p2, None, &mut buf2).expect("pass stretch");
    assert!(String::from_utf8(buf2)
        .unwrap()
        .contains("2/2 STRETCH_PASS"));

    let max1e9 = j.replace(r#""apr_tps_100":7000"#, r#""apr_tps_100":1000000000"#);
    let p3 = write_sealed(td.path(), "max1e9.json", &max1e9, "named");
    run_with_writer(&p3, None, &mut Vec::new()).expect("exact 1e9");

    // Minimum valid throughput boundary (1/1 PASS kills v > 0 -> v > 1)
    let min1 = j
        .replace(r#""apr_tps_100":1000"#, r#""apr_tps_100":1"#)
        .replace(r#""llama_tps_100":1000"#, r#""llama_tps_100":1"#);
    let p_min = write_sealed(td.path(), "min1.json", &min1, "named");
    run_with_writer(&p_min, None, &mut Vec::new()).expect("exact 1/1 throughput");

    // 1-char host, model, brick name, and 1-char filename (kills is_empty() -> len() > 1)
    let one_char = j
        .replace(r#""host":"gx10""#, r#""host":"h""#)
        .replace(r#""model":"Qwen4-35B-A3B-Q8_0""#, r#""model":"m""#)
        .replace(r#""name":"moe""#, r#""name":"b""#);
    let p_one = write_sealed(td.path(), "f", &one_char, "named");
    run_with_writer(&p_one, Some(SHA), &mut Vec::new()).expect("1-char names");

    // Literal ".sha256" path without calling seal_path_for (kills suffix mutation)
    let lit_p = td.path().join("lit.json");
    std::fs::write(&lit_p, &j).unwrap();
    std::fs::write(
        td.path().join("lit.json.sha256"),
        format!("{}  lit.json\n", sha256_hex(j.as_bytes())),
    )
    .unwrap();
    run_with_writer(&lit_p, Some(SHA), &mut Vec::new()).expect("literal .sha256 seal");

    // Same host+model with run+serve pair is allowed (unique on (host, model, mode))
    let run_serve = j.replace(r#""host":"mini""#, r#""host":"gx10""#).replace(
        r#""model":"Qwen3.5-4B-Q4_K_M""#,
        r#""model":"Qwen4-35B-A3B-Q8_0""#,
    );
    let p4 = write_sealed(td.path(), "rs.json", &run_serve, "named");
    run_with_writer(&p4, None, &mut Vec::new()).expect("run+serve pair");

    // Same model+mode different host, and same host+mode different model (kills dropping host/model)
    let diff_host = j
        .replace(
            r#""model":"Qwen3.5-4B-Q4_K_M""#,
            r#""model":"Qwen4-35B-A3B-Q8_0""#,
        )
        .replace(r#""mode":"serve""#, r#""mode":"run""#);
    let p5 = write_sealed(td.path(), "dh.json", &diff_host, "named");
    run_with_writer(&p5, None, &mut Vec::new()).expect("same model+mode different host");

    let diff_model = j
        .replace(r#""host":"mini""#, r#""host":"gx10""#)
        .replace(r#""mode":"serve""#, r#""mode":"run""#);
    let p6 = write_sealed(td.path(), "dm.json", &diff_model, "named");
    run_with_writer(&p6, None, &mut Vec::new()).expect("same host+mode different model");

    // Writer IO error propagates
    let err = run_with_writer(&p, None, &mut FailWriter).expect_err("writer io");
    assert!(err.to_string().contains("disk full"));

    // Live CLI dispatch
    assert_eq!(
        crate::run_cli_code([
            "pv",
            "hw-matrix-verify",
            "--expected-sha",
            SHA,
            p.to_str().unwrap()
        ]),
        0
    );
    assert_eq!(
        crate::run_cli_code([
            "pv",
            "hw-matrix-verify",
            "--expected-sha",
            "ffffffffffffffffffffffffffffffffffffffff",
            p.to_str().unwrap()
        ]),
        1
    );
}

#[test]
fn rejects_bad_seals_symlinks_and_sha_mismatches() {
    let td = TempDir::new().expect("tempdir");
    let j = good_json();
    let p = write_sealed(td.path(), "ok.json", &j, "named");

    for bad_exp in ["", "0123", &format!("{SHA}0"), &SHA.to_uppercase()] {
        let err = run_with_writer(&p, Some(bad_exp), &mut Vec::new()).expect_err(bad_exp);
        assert_eq!(
            err.to_string(),
            format!("malformed --expected-sha \"{bad_exp}\"")
        );
    }
    let err = run_with_writer(
        &p,
        Some("ffffffffffffffffffffffffffffffffffffffff"),
        &mut Vec::new(),
    )
    .expect_err("sha mismatch");
    assert_eq!(err.to_string(), "git_sha mismatch");

    let missing = td.path().join("missing.json");
    assert_eq!(
        run_with_writer(&missing, Some("0123"), &mut Vec::new())
            .unwrap_err()
            .to_string(),
        "malformed --expected-sha \"0123\""
    );
    let expected_missing_err = format!(
        "missing receipt: {}",
        std::fs::symlink_metadata(&missing).unwrap_err()
    );
    assert_eq!(
        run_with_writer(&missing, None, &mut Vec::new())
            .unwrap_err()
            .to_string(),
        expected_missing_err
    );

    let noseal = td.path().join("noseal.json");
    std::fs::write(&noseal, &j).unwrap();
    let expected_noseal_err = format!(
        "missing seal: {}",
        std::fs::symlink_metadata(seal_path_for(&noseal)).unwrap_err()
    );
    assert_eq!(
        run_with_writer(&noseal, None, &mut Vec::new())
            .unwrap_err()
            .to_string(),
        expected_noseal_err
    );

    let h = sha256_hex(j.as_bytes());
    let one = "seal must be exactly 1 line";
    let bad = "malformed seal";
    for (name, seal, want) in [
        ("empty.json", "".to_string(), one.to_string()),
        ("dblnl.json", format!("{h}\n\n"), one.to_string()),
        ("two.json", format!("{h}  two.json\nextra"), one.to_string()),
        ("cr.json", format!("{h}\r\n"), one.to_string()),
        (
            "upper.json",
            format!("{}\n", h.to_uppercase()),
            bad.to_string(),
        ),
        (
            "upper_named.json",
            format!("{}  upper_named.json\n", h.to_uppercase()),
            bad.to_string(),
        ),
        ("sp.json", format!("{h} \n"), bad.to_string()),
        ("bs.json", format!("{h}\\\n"), bad.to_string()),
        (
            "trail.json",
            format!("{h}  trail.json extra\n"),
            bad.to_string(),
        ),
        ("tabname.json", format!("{h}  a\tb.json\n"), bad.to_string()),
        (
            "nospace.json",
            format!("{h}nospace.json\n"),
            bad.to_string(),
        ),
        (
            "wrong.json",
            format!("{h}  other.json\n"),
            "seal filename \"other.json\" != \"wrong.json\"".to_string(),
        ),
        (
            "case.json",
            format!("{h}  CASE.JSON\n"),
            "seal filename \"CASE.JSON\" != \"case.json\"".to_string(),
        ),
        (
            "dblstar.json",
            format!("{h}  **dblstar.json\n"),
            "seal filename \"*dblstar.json\" != \"dblstar.json\"".to_string(),
        ),
        (
            "badhash.json",
            format!("{}  badhash.json\n", "0".repeat(64)),
            format!("sha256 mismatch ({h} != {})", "0".repeat(64)),
        ),
    ] {
        let fp = td.path().join(name);
        std::fs::write(&fp, &j).unwrap();
        std::fs::write(seal_path_for(&fp), seal).unwrap();
        let err = run_with_writer(&fp, None, &mut Vec::new()).expect_err(name);
        assert_eq!(err.to_string(), want, "{name}");
    }

    let dir_r = td.path().join("adir.json");
    std::fs::create_dir(&dir_r).unwrap();
    std::fs::write(seal_path_for(&dir_r), format!("{h}\n")).unwrap();
    assert_eq!(
        run_with_writer(&dir_r, None, &mut Vec::new())
            .unwrap_err()
            .to_string(),
        "non-regular or symlinked receipt"
    );

    let non_utf8_seal = td.path().join("badseal.json");
    std::fs::write(&non_utf8_seal, &j).unwrap();
    std::fs::write(seal_path_for(&non_utf8_seal), [0xff_u8]).unwrap();
    let expected_utf8_err = format!(
        "seal not UTF-8: {}",
        String::from_utf8(vec![0xff]).unwrap_err()
    );
    assert_eq!(
        run_with_writer(&non_utf8_seal, None, &mut Vec::new())
            .unwrap_err()
            .to_string(),
        expected_utf8_err
    );

    let io_err = read_regular(&p, "receipt", |_| Err(std::io::Error::other("io fail")))
        .expect_err("read IO error must propagate");
    assert_eq!(io_err.to_string(), "read receipt: io fail");
    let seal_io_err = read_regular(&seal_path_for(&p), "seal", |_| {
        Err(std::io::Error::other("io fail"))
    })
    .expect_err("read seal IO error must propagate");
    assert_eq!(seal_io_err.to_string(), "read seal: io fail");

    // Two-fault check order: bad sha256 beats malformed JSON
    let bad_both = td.path().join("badboth.json");
    std::fs::write(&bad_both, "{not-json").unwrap();
    std::fs::write(
        seal_path_for(&bad_both),
        format!("{}  badboth.json\n", "0".repeat(64)),
    )
    .unwrap();
    assert_eq!(
        run_with_writer(&bad_both, None, &mut Vec::new())
            .unwrap_err()
            .to_string(),
        format!(
            "sha256 mismatch ({} != {})",
            sha256_hex(b"{not-json"),
            "0".repeat(64)
        )
    );

    #[cfg(unix)]
    {
        use std::os::unix::ffi::OsStrExt;
        let bad_utf8 = Path::new(std::ffi::OsStr::from_bytes(b"bad\xff.json"));
        assert_eq!(
            run_with_writer(bad_utf8, None, &mut Vec::new())
                .unwrap_err()
                .to_string(),
            "non-UTF-8 filename"
        );
        assert_eq!(
            run_with_writer(bad_utf8, Some("0123"), &mut Vec::new())
                .unwrap_err()
                .to_string(),
            "malformed --expected-sha \"0123\""
        );
    }

    // S1: filename check runs before sha256 digest check
    let wrong_and_badsha = td.path().join("wrong.json");
    std::fs::write(&wrong_and_badsha, &j).unwrap();
    std::fs::write(
        seal_path_for(&wrong_and_badsha),
        format!("{}  other.json\n", "0".repeat(64)),
    )
    .unwrap();
    assert_eq!(
        run_with_writer(&wrong_and_badsha, None, &mut Vec::new())
            .unwrap_err()
            .to_string(),
        r#"seal filename "other.json" != "wrong.json""#
    );

    // S2: seal parse runs before receipt JSON/schema semantic checks
    let bad_seal_v0 = td.path().join("bad_seal_v0.json");
    std::fs::write(&bad_seal_v0, j.replace("hw-matrix-parity-v1", "v0")).unwrap();
    std::fs::write(seal_path_for(&bad_seal_v0), "x\n").unwrap();
    assert_eq!(
        run_with_writer(&bad_seal_v0, None, &mut Vec::new())
            .unwrap_err()
            .to_string(),
        "malformed seal"
    );

    #[cfg(unix)]
    {
        let sym = td.path().join("sym.json");
        if std::os::unix::fs::symlink(&p, &sym).is_ok() {
            std::fs::write(seal_path_for(&sym), format!("{h}\n")).unwrap();
            assert_eq!(
                run_with_writer(&sym, None, &mut Vec::new())
                    .unwrap_err()
                    .to_string(),
                "non-regular or symlinked receipt"
            );
        }

        let symseal_r = td.path().join("symseal.json");
        std::fs::write(&symseal_r, &j).unwrap();
        if std::os::unix::fs::symlink(seal_path_for(&p), seal_path_for(&symseal_r)).is_ok() {
            assert_eq!(
                run_with_writer(&symseal_r, None, &mut Vec::new())
                    .unwrap_err()
                    .to_string(),
                "non-regular or symlinked seal"
            );
        }
    }
}

#[test]
fn rejects_invalid_json_duplicates_and_predicate_violations() {
    let td = TempDir::new().expect("tempdir");
    let j = good_json();
    let cases: Vec<(&str, String, &str)> = vec![
        (
            "malformed",
            "{not-json".into(),
            "invalid hw-matrix-parity-v1 JSON: ",
        ),
        (
            "multidoc",
            format!("{j}\n{{\"x\":1}}"),
            "invalid hw-matrix-parity-v1 JSON",
        ),
        (
            "unknown",
            j.replacen("{", r#"{"extra":1,"#, 1),
            "invalid hw-matrix-parity-v1 JSON",
        ),
        (
            "unknown_cell",
            j.replace(r#""host":"gx10""#, r#""extra":1,"host":"gx10""#),
            "invalid hw-matrix-parity-v1 JSON",
        ),
        (
            "unknown_bp",
            j.replace(
                r#""source":"apr_profile_json""#,
                r#""extra":1,"source":"apr_profile_json""#,
            ),
            "invalid hw-matrix-parity-v1 JSON",
        ),
        (
            "unknown_brick",
            j.replace(r#""name":"moe""#, r#""extra":1,"name":"moe""#),
            "invalid hw-matrix-parity-v1 JSON",
        ),
        (
            "dupkey",
            j.replace(r#""derived":false"#, r#""derived":true,"derived":false"#),
            "invalid hw-matrix-parity-v1 JSON",
        ),
        (
            "schema",
            j.replace("hw-matrix-parity-v1", "v0"),
            "wrong schema_version",
        ),
        (
            "schema_v2",
            j.replace("hw-matrix-parity-v1", "hw-matrix-parity-v2"),
            "wrong schema_version",
        ),
        (
            "schema_suffix",
            j.replace("hw-matrix-parity-v1", "hw-matrix-parity-v1x"),
            "wrong schema_version",
        ),
        (
            "schema_prefix",
            j.replace("hw-matrix-parity-v1", "hw-matrix-parity-v"),
            "wrong schema_version",
        ),
        (
            "schema_lead",
            j.replace("hw-matrix-parity-v1", "xhw-matrix-parity-v1"),
            "wrong schema_version",
        ),
        (
            "schema_upper",
            j.replace("hw-matrix-parity-v1", "HW-MATRIX-PARITY-V1"),
            "wrong schema_version",
        ),
        (
            "schema_before_sha",
            j.replace("hw-matrix-parity-v1", "v0")
                .replace(SHA, "deadbeef"),
            "wrong schema_version",
        ),
        (
            "host_before_mode",
            j.replace(r#""host":"gx10""#, r#""host":"""#)
                .replace(r#""mode":"run""#, r#""mode":"bench""#),
            "non-empty host/model",
        ),
        (
            "mode_before_device",
            j.replace(r#""mode":"run""#, r#""mode":"bench""#)
                .replace(r#""device":"cuda""#, r#""device":"tpu""#),
            "invalid mode",
        ),
        (
            "device_before_corr",
            j.replace(r#""device":"cuda""#, r#""device":"tpu""#)
                .replace(r#""correctness":"ok""#, r#""correctness":"mismatch""#),
            "invalid device",
        ),
        (
            "corr_before_throughput",
            j.replace(r#""correctness":"ok""#, r#""correctness":"mismatch""#)
                .replace(r#""apr_tps_100":7000"#, r#""apr_tps_100":0"#),
            "correctness or fell back",
        ),
        (
            "throughput_before_status",
            j.replace(r#""apr_tps_100":7000"#, r#""apr_tps_100":0"#)
                .replace(r#""status":"STRETCH_PASS""#, r#""status":"NOT_MEASURED""#),
            "throughput",
        ),
        (
            "status_before_brick_profile",
            j.replace(r#""status":"STRETCH_PASS""#, r#""status":"NOT_MEASURED""#)
                .replace(r#""derived":false"#, r#""derived":true"#),
            "invalid status or STRETCH_PASS",
        ),
        (
            "brick_profile_before_brick_entry",
            j.replace(r#""derived":false"#, r#""derived":true"#)
                .replace(r#""ms_per_tok":6.2"#, r#""ms_per_tok":-0.1"#),
            "brick_profile",
        ),
        ("badsha", j.replace(SHA, "deadbeef"), "malformed git_sha"),
        (
            "badsha_upper",
            j.replace(SHA, &SHA.to_uppercase()),
            "malformed git_sha",
        ),
        (
            "badsha_slash",
            j.replace(SHA, &format!("{}a/", &SHA[..38])),
            "malformed git_sha",
        ),
        (
            "badsha_colon",
            j.replace(SHA, &format!("{}a:", &SHA[..38])),
            "malformed git_sha",
        ),
        (
            "badsha_backtick",
            j.replace(SHA, &format!("{}a`", &SHA[..38])),
            "malformed git_sha",
        ),
        (
            "badsha_g",
            j.replace(SHA, &format!("{}ag", &SHA[..38])),
            "malformed git_sha",
        ),
        (
            "badsha_before_empty",
            r#"{"schema_version":"hw-matrix-parity-v1","git_sha":"deadbeef","cells":[]}"#
                .to_string(),
            "malformed git_sha",
        ),
        (
            "empty",
            format!(r#"{{"schema_version":"hw-matrix-parity-v1","git_sha":"{SHA}","cells":[]}}"#),
            "empty cells (anti-vacuity)",
        ),
        (
            "dupcell",
            j.replace(r#""host":"mini""#, r#""host":"gx10""#)
                .replace(
                    r#""model":"Qwen3.5-4B-Q4_K_M""#,
                    r#""model":"Qwen4-35B-A3B-Q8_0""#,
                )
                .replace(r#""mode":"serve""#, r#""mode":"run""#),
            "duplicate cell",
        ),
        (
            "dupcell_before_validate",
            j.replace(r#""host":"mini""#, r#""host":"gx10""#)
                .replace(
                    r#""model":"Qwen3.5-4B-Q4_K_M""#,
                    r#""model":"Qwen4-35B-A3B-Q8_0""#,
                )
                .replace(r#""mode":"serve""#, r#""mode":"run""#)
                .replace(r#""device":"cpu""#, r#""device":"tpu""#),
            "duplicate cell",
        ),
        (
            "emptyhost",
            j.replace(r#""host":"gx10""#, r#""host":"""#),
            "non-empty host/model",
        ),
        (
            "emptymodel",
            j.replace(r#""model":"Qwen4-35B-A3B-Q8_0""#, r#""model":"""#),
            "non-empty host/model",
        ),
        (
            "badmode",
            j.replace(r#""mode":"run""#, r#""mode":"bench""#),
            "invalid mode",
        ),
        (
            "mode_upper",
            j.replace(r#""mode":"run""#, r#""mode":"RUN""#),
            "invalid mode",
        ),
        (
            "baddev",
            j.replace(r#""device":"cuda""#, r#""device":"tpu""#),
            "invalid device",
        ),
        (
            "dev_upper",
            j.replace(r#""device":"cuda""#, r#""device":"CUDA""#),
            "invalid device",
        ),
        (
            "badstatus",
            j.replace(r#""status":"PASS""#, r#""status":"NOT_MEASURED""#),
            "invalid status or STRETCH_PASS",
        ),
        (
            "status_lower",
            j.replace(r#""status":"PASS""#, r#""status":"pass""#),
            "invalid status or STRETCH_PASS",
        ),
        (
            "badstatus_stretch",
            j.replace(r#""status":"STRETCH_PASS""#, r#""status":"NOT_MEASURED""#),
            "invalid status or STRETCH_PASS",
        ),
        (
            "stretch_case",
            j.replace(r#""status":"STRETCH_PASS""#, r#""status":"stretch_pass""#),
            "invalid status or STRETCH_PASS",
        ),
        (
            "corr",
            j.replace(r#""correctness":"ok""#, r#""correctness":"mismatch""#),
            "correctness or fell back",
        ),
        (
            "corr_upper",
            j.replace(r#""correctness":"ok""#, r#""correctness":"OK""#),
            "correctness or fell back",
        ),
        (
            "fb",
            j.replace(r#""fell_back":false"#, r#""fell_back":true"#),
            "correctness or fell back",
        ),
        (
            "slow",
            j.replace(r#""apr_tps_100":1000"#, r#""apr_tps_100":999"#),
            "throughput",
        ),
        (
            "zero_apr",
            j.replace(r#""apr_tps_100":1000"#, r#""apr_tps_100":0"#),
            "throughput",
        ),
        (
            "zero_llama",
            j.replace(r#""llama_tps_100":1000"#, r#""llama_tps_100":0"#),
            "throughput",
        ),
        (
            "huge_apr",
            j.replace(r#""apr_tps_100":7000"#, r#""apr_tps_100":1000000001"#),
            "throughput",
        ),
        (
            "overflow_apr_stretch",
            j.replace(
                r#""apr_tps_100":7000"#,
                r#""apr_tps_100":5000000000000000000"#,
            ),
            "throughput",
        ),
        (
            "huge_llama",
            j.replace(r#""llama_tps_100":5530"#, r#""llama_tps_100":1000000001"#),
            "throughput",
        ),
        (
            "float_tps",
            j.replace(r#""apr_tps_100":1000"#, r#""apr_tps_100":1000.5"#),
            "invalid hw-matrix-parity-v1 JSON",
        ),
        (
            "fakestretch",
            j.replace(r#""apr_tps_100":1000"#, r#""apr_tps_100":1249"#)
                .replace(r#""status":"PASS""#, r#""status":"STRETCH_PASS""#),
            "invalid status or STRETCH_PASS",
        ),
        (
            "fakestretch_mod4",
            j.replace(r#""apr_tps_100":1000"#, r#""apr_tps_100":1251"#)
                .replace(r#""llama_tps_100":1000"#, r#""llama_tps_100":1001"#)
                .replace(r#""status":"PASS""#, r#""status":"STRETCH_PASS""#),
            "invalid status or STRETCH_PASS",
        ),
        (
            "badsrc",
            j.replace(r#""source":"apr_profile_json""#, r#""source":"derived""#),
            "brick_profile",
        ),
        (
            "src_upper",
            j.replace(
                r#""source":"apr_profile_json""#,
                r#""source":"APR_PROFILE_JSON""#,
            ),
            "brick_profile",
        ),
        (
            "derived",
            j.replace(r#""derived":false"#, r#""derived":true"#),
            "brick_profile",
        ),
        (
            "nobrick",
            j.replace(r#"[{"name":"moe","ms_per_tok":6.2}]"#, "[]"),
            "brick_profile",
        ),
        (
            "emptybrick",
            j.replace(r#""name":"moe""#, r#""name":"""#),
            "invalid brick entry",
        ),
        (
            "second_bad_brick",
            j.replace(
                r#"[{"name":"moe","ms_per_tok":6.2}]"#,
                r#"[{"name":"moe","ms_per_tok":6.2},{"name":"","ms_per_tok":1.0}]"#,
            ),
            "invalid brick entry",
        ),
        (
            "negms",
            j.replace(r#""ms_per_tok":6.2"#, r#""ms_per_tok":-0.1"#),
            "invalid brick entry",
        ),
        (
            "infms",
            j.replace(r#""ms_per_tok":6.2"#, r#""ms_per_tok":1e1000"#),
            "invalid hw-matrix-parity-v1 JSON",
        ),
    ];
    for (name, body, want) in cases {
        let p = write_sealed(td.path(), &format!("{name}.json"), &body, "named");
        let err = run_with_writer(&p, None, &mut Vec::new())
            .expect_err(name)
            .to_string();
        if want.starts_with("invalid hw-matrix-parity-v1 JSON") {
            let expected = format!(
                "invalid {SCHEMA_VERSION} JSON: {}",
                serde_json::from_slice::<HwMatrixReceipt>(body.as_bytes())
                    .err()
                    .unwrap()
            );
            assert_eq!(err, expected, "{name}");
        } else {
            assert_eq!(err, want, "{name}");
        }
    }
    let badsha_p = write_sealed(
        td.path(),
        "badsha_exp.json",
        &j.replace(SHA, "deadbeef"),
        "named",
    );
    assert_eq!(
        run_with_writer(&badsha_p, Some(SHA), &mut Vec::new())
            .expect_err("badsha before exp")
            .to_string(),
        "malformed git_sha"
    );
    let empty_p = write_sealed(
        td.path(),
        "empty_exp.json",
        &format!(r#"{{"schema_version":"hw-matrix-parity-v1","git_sha":"{SHA}","cells":[]}}"#),
        "named",
    );
    assert_eq!(
        run_with_writer(&empty_p, Some(&"f".repeat(40)), &mut Vec::new())
            .expect_err("exp before empty")
            .to_string(),
        "git_sha mismatch"
    );
    let schema_v0_p = write_sealed(
        td.path(),
        "schema_before_exp.json",
        &j.replace("hw-matrix-parity-v1", "v0"),
        "named",
    );
    assert_eq!(
        run_with_writer(&schema_v0_p, Some(&"f".repeat(40)), &mut Vec::new())
            .expect_err("schema before exp")
            .to_string(),
        "wrong schema_version"
    );
    let schema_empty_p = write_sealed(
        td.path(),
        "schema_before_empty.json",
        &format!(r#"{{"schema_version":"v0","git_sha":"{SHA}","cells":[]}}"#),
        "named",
    );
    assert_eq!(
        run_with_writer(&schema_empty_p, None, &mut Vec::new())
            .expect_err("schema before empty")
            .to_string(),
        "wrong schema_version"
    );
    let bad_seal_sem = td.path().join("bad_seal_sem.json");
    let sem_body = format!(r#"{{"schema_version":"v0","git_sha":"deadbeef","cells":[]}}"#);
    std::fs::write(&bad_seal_sem, &sem_body).unwrap();
    std::fs::write(
        seal_path_for(&bad_seal_sem),
        format!("{}  bad_seal_sem.json\n", "0".repeat(64)),
    )
    .unwrap();
    assert_eq!(
        run_with_writer(&bad_seal_sem, Some(&"f".repeat(40)), &mut Vec::new())
            .expect_err("sha256 before semantic checks")
            .to_string(),
        format!(
            "sha256 mismatch ({} != {})",
            sha256_hex(sem_body.as_bytes()),
            "0".repeat(64)
        )
    );
    let schema_badcell = write_sealed(
        td.path(),
        "schema_before_cell.json",
        &j.replace("hw-matrix-parity-v1", "v0")
            .replace(r#""mode":"run""#, r#""mode":"bench""#),
        "named",
    );
    assert_eq!(
        run_with_writer(&schema_badcell, None, &mut Vec::new())
            .expect_err("schema before cell loop")
            .to_string(),
        "wrong schema_version"
    );
    let sha_badcell = write_sealed(
        td.path(),
        "sha_before_cell.json",
        &j.replace(SHA, "deadbeef")
            .replace(r#""mode":"run""#, r#""mode":"bench""#),
        "named",
    );
    assert_eq!(
        run_with_writer(&sha_badcell, None, &mut Vec::new())
            .expect_err("git_sha before cell loop")
            .to_string(),
        "malformed git_sha"
    );
    let exp_badcell = write_sealed(
        td.path(),
        "exp_before_cell.json",
        &j.replace(r#""mode":"run""#, r#""mode":"bench""#),
        "named",
    );
    assert_eq!(
        run_with_writer(&exp_badcell, Some(&"f".repeat(40)), &mut Vec::new())
            .expect_err("exp before cell loop")
            .to_string(),
        "git_sha mismatch"
    );
    // S3: cell iteration order (cell 0 fault beats cell 1 fault)
    let cell_order = write_sealed(
        td.path(),
        "cell_iter_order.json",
        &j.replace(r#""device":"cuda""#, r#""device":"tpu""#)
            .replace(r#""mode":"serve""#, r#""mode":"bench""#),
        "named",
    );
    assert_eq!(
        run_with_writer(&cell_order, None, &mut Vec::new())
            .expect_err("cell 0 before cell 1")
            .to_string(),
        "invalid device"
    );

    // Exhaustive i < j two-fault check-order matrix across all 8 validate_cell predicates (28 pairs)
    let faults: [(&str, &str, &str); 8] = [
        (r#""host":"gx10""#, r#""host":"""#, "non-empty host/model"),
        (r#""mode":"run""#, r#""mode":"bench""#, "invalid mode"),
        (r#""device":"cuda""#, r#""device":"tpu""#, "invalid device"),
        (
            r#""correctness":"ok""#,
            r#""correctness":"mismatch""#,
            "correctness or fell back",
        ),
        (r#""apr_tps_100":7000"#, r#""apr_tps_100":0"#, "throughput"),
        (
            r#""status":"STRETCH_PASS""#,
            r#""status":"NOT_MEASURED""#,
            "invalid status or STRETCH_PASS",
        ),
        (r#""derived":false"#, r#""derived":true"#, "brick_profile"),
        (
            r#""ms_per_tok":6.2"#,
            r#""ms_per_tok":-0.1"#,
            "invalid brick entry",
        ),
    ];
    for i in 0..faults.len() {
        for j_idx in (i + 1)..faults.len() {
            let body = j
                .replace(faults[i].0, faults[i].1)
                .replace(faults[j_idx].0, faults[j_idx].1);
            let p = write_sealed(
                td.path(),
                &format!("order_{i}_{j_idx}.json"),
                &body,
                "named",
            );
            let err = run_with_writer(&p, None, &mut Vec::new())
                .expect_err("two-fault pair")
                .to_string();
            assert_eq!(err, faults[i].2, "order_{i}_{j_idx}");
        }
    }
}
