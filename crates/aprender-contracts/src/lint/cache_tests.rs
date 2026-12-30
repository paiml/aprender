use super::*;
use crate::lint::rules::RuleSeverity;

#[test]
fn sha256_hex_matches_known_nist_vector() {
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
fn compute_cache_key_sensitive_to_every_input_and_length_prefixed() {
    let base = CacheKeyInput {
        pv_build_id: "pv@1.0",
        yaml_sha256: "y1",
        artifact_sha256: "a1",
        rule_config: "r1",
        binding_sha256: "b1",
        ontology_sha256: "o1",
    };
    let h_base = compute_cache_key(&base);
    assert_eq!(h_base.len(), 64);
    assert!(h_base.bytes().all(|b| b.is_ascii_hexdigit()));
    assert_eq!(h_base, compute_cache_key(&base));

    assert_ne!(
        h_base,
        compute_cache_key(&CacheKeyInput {
            pv_build_id: "pv@2.0",
            ..base
        })
    );
    assert_ne!(
        h_base,
        compute_cache_key(&CacheKeyInput {
            yaml_sha256: "y2",
            ..base
        })
    );
    assert_ne!(
        h_base,
        compute_cache_key(&CacheKeyInput {
            artifact_sha256: "a2",
            ..base
        })
    );
    assert_ne!(
        h_base,
        compute_cache_key(&CacheKeyInput {
            rule_config: "r2",
            ..base
        })
    );
    assert_ne!(
        h_base,
        compute_cache_key(&CacheKeyInput {
            binding_sha256: "b2",
            ..base
        })
    );
    assert_ne!(
        h_base,
        compute_cache_key(&CacheKeyInput {
            ontology_sha256: "o2",
            ..base
        })
    );

    // Length-prefixing prevents concatenation boundary collisions ("ab"+"c" != "a"+"bc").
    let c1 = compute_cache_key(&CacheKeyInput {
        yaml_sha256: "ab",
        artifact_sha256: "c",
        ..base
    });
    let c2 = compute_cache_key(&CacheKeyInput {
        yaml_sha256: "a",
        artifact_sha256: "bc",
        ..base
    });
    assert_ne!(c1, c2);
}

#[test]
fn content_hash_is_64_hex_sha256_and_binds_pv_build_id() {
    let h1 = content_hash("yaml content", "rules");
    let h2 = content_hash("yaml content", "rules");
    assert_eq!(h1.len(), 64);
    assert_eq!(h1, h2);
    assert_ne!(h1, content_hash("yaml B", "rules"));
    assert_ne!(h1, content_hash("yaml content", "rules B"));
    // Kills replacing PV_BUILD_ID with "".
    let without_build = compute_cache_key(&CacheKeyInput {
        pv_build_id: "",
        yaml_sha256: &sha256_hex(b"yaml content"),
        artifact_sha256: "",
        rule_config: "rules",
        binding_sha256: "",
        ontology_sha256: "",
    });
    assert_ne!(h1, without_build);
}

#[test]
fn cache_roundtrip_atomic_and_leaves_no_tmp_files() {
    let tmp = tempfile::tempdir().unwrap();
    let cache = tmp.path().join("cache");
    let hash = content_hash("yaml", "rules");
    let finding = LintFinding::new("PV-VAL-001", RuleSeverity::Error, "test", "file.yaml");
    cache_put(&cache, &hash, &[finding]).unwrap();

    let entry = cache_get(&cache, &hash).unwrap();
    assert_eq!(entry.content_hash, hash);
    assert_eq!(entry.findings.len(), 1);
    assert_eq!(entry.findings[0].rule_id, "PV-VAL-001");

    let left_tmps: Vec<_> = std::fs::read_dir(&cache)
        .unwrap()
        .flatten()
        .filter(|e| e.path().extension().and_then(|x| x.to_str()) == Some("tmp"))
        .collect();
    assert!(left_tmps.is_empty(), "leftover tmp files: {left_tmps:?}");
}

#[test]
fn cache_rejects_path_traversal_bad_chars_and_tampered_payload() {
    let tmp = tempfile::tempdir().unwrap();
    let cache = tmp.path().join("cache");
    std::fs::create_dir_all(&cache).unwrap();

    // Valid keys with `-` and `_` MUST succeed (kills deleting `-` or `_` branches).
    cache_put(&cache, "k-1_ok", &[]).unwrap();
    assert!(cache_get(&cache, "k-1_ok").is_some());

    // Invalid keys MUST fail even when target dir already exists (kills deleting is_safe_cache_key).
    for bad in ["../escape", "", "a/b", "a.b", "a b"] {
        assert!(cache_put(&cache, bad, &[]).is_err(), "bad key `{bad}`");
    }

    // Plant real `<tmp>/escape.json` with valid payload_sha256 and content_hash="../escape":
    // cache_get(&cache, "../escape") MUST still return None (kills removing guard at cache_get).
    let empty_sha = sha256_hex(b"[]");
    std::fs::write(
        tmp.path().join("escape.json"),
        format!(r#"{{"content_hash":"../escape","payload_sha256":"{empty_sha}","findings":[]}}"#),
    )
    .unwrap();
    assert!(cache_get(&cache, "../escape").is_none());
    assert!(cache_get(&cache, "").is_none());

    // Tampered content_hash MUST miss.
    std::fs::write(
        cache.join("expected_key.json"),
        format!(r#"{{"content_hash":"other","payload_sha256":"{empty_sha}","findings":[]}}"#),
    )
    .unwrap();
    assert!(cache_get(&cache, "expected_key").is_none());

    // One-byte payload tamper (PV-VAL-001 -> PV-VAL-002) MUST miss!
    let f = LintFinding::new("PV-VAL-001", RuleSeverity::Error, "msg", "f.yaml");
    cache_put(&cache, "tamper_test", &[f]).unwrap();
    let p = cache.join("tamper_test.json");
    let orig = std::fs::read_to_string(&p).unwrap();
    let tampered = orig.replace("PV-VAL-001", "PV-VAL-002");
    assert_ne!(orig, tampered);
    std::fs::write(&p, tampered).unwrap();
    assert!(cache_get(&cache, "tamper_test").is_none());
}

#[test]
fn concurrent_cache_puts_never_corrupt_json() {
    let tmp = tempfile::tempdir().unwrap();
    let cache = tmp.path().join("cache");
    let hash = content_hash("concurrent", "rules");
    let mut handles = Vec::new();
    for i in 0..8 {
        let dir = cache.clone();
        let h = hash.clone();
        handles.push(std::thread::spawn(move || {
            let f = LintFinding::new("PV-VAL-001", RuleSeverity::Error, format!("t{i}"), "a.yaml");
            cache_put(&dir, &h, &[f]).unwrap();
        }));
    }
    for jh in handles {
        jh.join().unwrap();
    }
    let entry = cache_get(&cache, &hash).expect("valid JSON after concurrent atomic puts");
    assert_eq!(entry.content_hash, hash);
    assert_eq!(entry.findings.len(), 1);
}

#[test]
fn cache_miss_and_clear() {
    let tmp = tempfile::tempdir().unwrap();
    assert!(cache_get(tmp.path(), "nonexistent").is_none());
    assert_eq!(cache_clear(tmp.path()).unwrap(), 0);

    let cache = tmp.path().join("cache");
    let finding = LintFinding::new("PV-VAL-001", RuleSeverity::Error, "t", "f.yaml");
    cache_put(&cache, "hash1", std::slice::from_ref(&finding)).unwrap();
    cache_put(&cache, "hash2", std::slice::from_ref(&finding)).unwrap();
    assert_eq!(cache_clear(&cache).unwrap(), 2);
    assert!(cache_get(&cache, "hash1").is_none());
}

#[test]
fn cache_stats_hit_rate_and_trust_taint() {
    let empty = CacheStats::default();
    assert_eq!(empty.total, 0);
    assert!(empty.hit_rate().abs() < f64::EPSILON);
    assert_eq!(
        empty.trust(false),
        CacheTrust {
            clean: true,
            cache_hits: 0
        }
    );

    let warm = CacheStats {
        total: 10,
        hits: 7,
        misses: 3,
    };
    assert!((warm.hit_rate() - 0.7).abs() < f64::EPSILON);
    // Any cache hit taints clean = false.
    assert_eq!(
        warm.trust(false),
        CacheTrust {
            clean: false,
            cache_hits: 7
        }
    );
    // Cold recheck (--no-cache) restores clean = true with 0 hits.
    assert_eq!(
        warm.trust(true),
        CacheTrust {
            clean: true,
            cache_hits: 0
        }
    );
}

#[test]
fn cache_dir_path() {
    let base = Path::new("/repo");
    assert_eq!(cache_dir(base), PathBuf::from("/repo/.pv/cache/lint"));
}

#[test]
fn contract_cache_key_invalidates_on_ontology_binding_and_artifact_changes() {
    let ws = tempfile::tempdir().unwrap();
    let cdir = ws.path().join("contracts");
    std::fs::create_dir_all(&cdir).unwrap();
    let ont = cdir.join("ontology.yaml");
    let bind = cdir.join("binding.yaml");
    let art = ws.path().join("Dockerfile");
    std::fs::write(&ont, b"ont: v1").unwrap();
    std::fs::write(&bind, b"bind: v1").unwrap();
    std::fs::write(&art, b"FROM debian@sha256:aaa").unwrap();
    let yaml = "metadata:\n  id: d\nartifact: Dockerfile\n";

    let k0 = contract_cache_key(yaml, "r", &cdir, Some(&bind));
    std::fs::write(&ont, b"ont: v2").unwrap();
    let k_ont = contract_cache_key(yaml, "r", &cdir, Some(&bind));
    assert_ne!(
        k0, k_ont,
        "ontology.yaml mutation must invalidate cache key"
    );

    std::fs::write(&bind, b"bind: v2").unwrap();
    let k_bind = contract_cache_key(yaml, "r", &cdir, Some(&bind));
    assert_ne!(
        k_ont, k_bind,
        "binding.yaml mutation must invalidate cache key"
    );

    std::fs::write(&art, b"FROM debian@sha256:bbb").unwrap();
    let k_art = contract_cache_key(yaml, "r", &cdir, Some(&bind));
    assert_ne!(
        k_bind, k_art,
        "artifact byte mutation must invalidate cache key"
    );
}

#[test]
fn run_lint_populates_cache_trust_clean_false_on_warm_hit_and_true_on_no_cache() {
    let ws = tempfile::tempdir().unwrap();
    let cdir = ws.path().join("contracts");
    std::fs::create_dir_all(&cdir).unwrap();
    std::fs::write(
        cdir.join("demo-v1.yaml"),
        "metadata:\n  version: \"1.0.0\"\n  kind: schema\n  description: demo\n  references:\n    - \"x\"\n",
    )
    .unwrap();

    let cfg_warm = crate::lint::LintConfig::new(&cdir, None, 0.0);
    let r1 = crate::lint::run_lint(&cfg_warm);
    assert_eq!(
        r1.cache_trust,
        CacheTrust {
            clean: true,
            cache_hits: 0
        }
    );
    let r2 = crate::lint::run_lint(&cfg_warm);
    assert_eq!(
        r2.cache_trust,
        CacheTrust {
            clean: false,
            cache_hits: 1
        }
    );
    let mut cfg_cold = crate::lint::LintConfig::new(&cdir, None, 0.0);
    cfg_cold.no_cache = true;
    let r3 = crate::lint::run_lint(&cfg_cold);
    assert_eq!(
        r3.cache_trust,
        CacheTrust {
            clean: true,
            cache_hits: 0
        }
    );
}

/// One [`KeyContext`] for a whole run gives each contract the key the inputs, hashed one by one, give it.
#[test]
fn one_key_context_gives_every_contract_its_own_full_key() {
    let ws = tempfile::tempdir().unwrap();
    let cdir = ws.path().join("contracts");
    std::fs::create_dir_all(&cdir).unwrap();
    let bind = cdir.join("binding.yaml");
    let missing = cdir.join("no-binding.yaml");
    std::fs::write(&bind, b"bind: v1").unwrap();
    std::fs::write(cdir.join("ontology.yaml"), b"ont: v1").unwrap();
    std::fs::write(ws.path().join("Dockerfile"), b"FROM scratch").unwrap();
    let mut framed = Vec::new();
    for part in [b"ontology.yaml".as_slice(), b"ont: v1".as_slice()] {
        framed.extend_from_slice(&(part.len() as u64).to_le_bytes());
        framed.extend_from_slice(part);
    }
    let art = sha256_hex(b"FROM scratch");
    let missing_sha = format!("missing:{}", missing.display());
    for (binding_path, binding_sha256) in [
        (None, "none".to_string()),
        (Some(bind.as_path()), sha256_hex(b"bind: v1")),
        (Some(missing.as_path()), missing_sha),
    ] {
        let shared = KeyContext::new(&cdir, binding_path);
        for (yaml, artifact_sha256) in [
            ("metadata:\n  id: d\n", ""),
            ("artifact: Dockerfile\n", art.as_str()),
            ("\"artif\\u0061ct\": Dockerfile\n", art.as_str()),
            ("artifact: gone\n", ""),
            ("artifact: [Dockerfile]\n", ""),
            ("a: b: c: {{{{\n", ""),
            ("", ""),
        ] {
            let want = compute_cache_key(&CacheKeyInput {
                pv_build_id: PV_BUILD_ID,
                yaml_sha256: &sha256_hex(yaml.as_bytes()),
                artifact_sha256,
                rule_config: "r",
                binding_sha256: &binding_sha256,
                ontology_sha256: &sha256_hex(&framed),
            });
            let doc = serde_yaml::from_str::<serde_yaml::Value>(yaml).ok();
            assert_eq!(shared.key(yaml, doc.as_ref(), "r"), want, "{yaml:?}");
            let alone = contract_cache_key(yaml, "r", &cdir, binding_path);
            assert_eq!(alone, want, "{yaml:?}");
        }
    }
}

#[test]
fn contract_cache_key_invalidates_on_tbox_inputs_ofn_and_report() {
    let ws = tempfile::tempdir().unwrap();
    let cdir = ws.path().join("contracts");
    std::fs::create_dir_all(&cdir).unwrap();
    let ofn = cdir.join("ontology.ofn");
    let tbox = cdir.join("tbox-report.json");
    std::fs::write(&ofn, b"ofn: v1").unwrap();
    std::fs::write(&tbox, b"{\"tbox\":1}").unwrap();
    let yaml = "metadata:\n  id: d\n";
    let k0 = contract_cache_key(yaml, "r", &cdir, None);
    std::fs::write(&ofn, b"ofn: v2").unwrap();
    let k1 = contract_cache_key(yaml, "r", &cdir, None);
    assert_ne!(k0, k1, "ontology.ofn mutation must invalidate cache key");
    std::fs::write(&tbox, b"{\"tbox\":2}").unwrap();
    let k2 = contract_cache_key(yaml, "r", &cdir, None);
    assert_ne!(
        k1, k2,
        "tbox-report.json mutation must invalidate cache key"
    );
}

#[test]
fn run_lint_invalidates_cache_when_crate_dir_changes() {
    let dir = tempfile::tempdir().unwrap();
    let cdir = dir.path().join("contracts");
    let crate_a = dir.path().join("crate_a");
    std::fs::create_dir_all(&cdir).unwrap();
    std::fs::create_dir_all(&crate_a).unwrap();
    std::fs::write(
        cdir.join("k-v1.yaml"),
        "metadata:\n  version: \"1.0.0\"\n  description: \"x\"\n",
    )
    .unwrap();
    let r1 = crate::lint::run_lint(&crate::lint::LintConfig::new(&cdir, None, 0.0));
    assert_eq!(r1.cache_stats.hits, 0);
    let mut cfg_with_crate = crate::lint::LintConfig::new(&cdir, None, 0.0);
    cfg_with_crate.crate_dir = Some(&crate_a);
    let r2 = crate::lint::run_lint(&cfg_with_crate);
    assert_eq!(
        r2.cache_stats.hits, 0,
        "flipping crate_dir must invalidate cache"
    );
}

#[test]
fn cache_key_distinguishes_missing_binding_from_none_and_hashes_crate_dir_sources() {
    let dir = tempfile::tempdir().unwrap();
    let cdir = dir.path().join("contracts");
    let crate_a = dir.path().join("crate_a");
    std::fs::create_dir_all(&cdir).unwrap();
    std::fs::create_dir_all(&crate_a).unwrap();
    let missing_binding = dir.path().join("does-not-exist.yaml");
    let k_none = contract_cache_key("k: 1\n", "cfg", &cdir, None);
    let k_missing = contract_cache_key("k: 1\n", "cfg", &cdir, Some(&missing_binding));
    assert_ne!(
        k_none, k_missing,
        "binding None must not collide with Some(missing)"
    );

    std::fs::write(
        cdir.join("k-v1.yaml"),
        "metadata:\n  version: \"1.0.0\"\n  description: \"x\"\n",
    )
    .unwrap();
    std::fs::write(crate_a.join("lib.rs"), "pub fn a() {}\n").unwrap();
    let mut cfg = crate::lint::LintConfig::new(&cdir, None, 0.0);
    cfg.crate_dir = Some(&crate_a);
    let r1 = crate::lint::run_lint(&cfg);
    assert_eq!(r1.cache_stats.hits, 0);
    let r2 = crate::lint::run_lint(&cfg);
    assert_eq!(r2.cache_stats.hits, 1);
    std::fs::write(crate_a.join("lib.rs"), "pub fn a() { let _ = 1; }\n").unwrap();
    let r3 = crate::lint::run_lint(&cfg);
    assert_eq!(
        r3.cache_stats.hits, 0,
        "editing crate_dir .rs source must invalidate cache"
    );
}

#[cfg(unix)]
#[test]
fn hash_crate_sources_follows_legit_symlinks_and_stops_on_cycles() {
    let ws = tempfile::tempdir().unwrap();
    let crate_dir = ws.path().join("crate_a");
    let common = ws.path().join("common");
    std::fs::create_dir_all(&crate_dir).unwrap();
    std::fs::create_dir_all(&common).unwrap();
    std::fs::write(crate_dir.join("lib.rs"), "pub fn ok() {}\n").unwrap();
    std::fs::write(common.join("x.rs"), "pub fn v1() {}\n").unwrap();
    std::os::unix::fs::symlink(&common, crate_dir.join("shared")).unwrap();
    std::os::unix::fs::symlink(&crate_dir, crate_dir.join("loop_dir")).unwrap();
    let h1 = hash_crate_sources(Some(&crate_dir));
    assert_eq!(h1.len(), 64);
    std::fs::write(common.join("x.rs"), "pub fn v2() {}\n").unwrap();
    let h2 = hash_crate_sources(Some(&crate_dir));
    assert_ne!(
        h1, h2,
        "editing a .rs file behind a legit symlink MUST invalidate hash"
    );
}

#[cfg(unix)]
#[test]
fn hash_crate_sources_dual_symlinks_to_same_dir_is_deterministic() {
    use std::ffi::OsStr;
    use std::os::unix::ffi::OsStrExt;
    let ws = tempfile::tempdir().unwrap();
    let crate_dir = ws.path().join("crate_a");
    let common = ws.path().join("common");
    std::fs::create_dir_all(&crate_dir).unwrap();
    std::fs::create_dir_all(&common).unwrap();
    std::fs::write(common.join("x.rs"), b"pub fn v1() {}\n").unwrap();
    let a = crate_dir.join("a_link");
    let z = crate_dir.join("z_link");
    std::os::unix::fs::symlink(&common, &a).unwrap();
    std::os::unix::fs::symlink(&common, &z).unwrap();

    // Inject deliberately reversed vs sorted directory order (fs-independent; red without ents.sort())
    let h_fwd = hash_crate_sources_with_reader(&crate_dir, &|d| {
        if d == crate_dir {
            vec![a.clone(), z.clone()]
        } else {
            vec![d.join("x.rs")]
        }
    });
    let h_rev = hash_crate_sources_with_reader(&crate_dir, &|d| {
        if d == crate_dir {
            vec![z.clone(), a.clone()]
        } else {
            vec![d.join("x.rs")]
        }
    });
    assert_eq!(
        h_fwd, h_rev,
        "hash must be independent of readdir entry order"
    );

    // Non-UTF-8 filenames must NOT collapse via to_string_lossy()
    let d1 = tempfile::tempdir().unwrap();
    let d2 = tempfile::tempdir().unwrap();
    std::fs::write(
        d1.path().join(OsStr::from_bytes(b"a\xfe.rs")),
        b"pub fn x() {}",
    )
    .unwrap();
    std::fs::write(
        d2.path().join(OsStr::from_bytes(b"a\xff.rs")),
        b"pub fn x() {}",
    )
    .unwrap();
    assert_ne!(
        hash_crate_sources(Some(d1.path())),
        hash_crate_sources(Some(d2.path())),
        "distinct non-UTF-8 filenames must produce distinct hashes"
    );
}
