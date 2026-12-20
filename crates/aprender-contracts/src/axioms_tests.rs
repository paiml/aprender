use super::*;

#[test]
fn detects_ffi_extern_and_dynamic_loads() {
    let src = r#"
        extern "C" {
            fn cudaMalloc(ptr: *mut *mut u8, size: usize) -> i32;
            static CUDA_VERSION: i32;
        }
        mod loader {
            pub fn open_lib() {
                let _ = libloading::Library::new("libcuda.so");
                let _ = dlopen("libcublas.so");
                let _ = std::fs::read_to_string("benign.txt");
            }
        }
    "#;
    let res = AxiomScanner::scan_source("demo", "src/ffi.rs", src).expect("scan");
    assert_eq!(res.files_scanned, 1);
    assert_eq!(res.entries.len(), 4);
    assert!(res.entries.iter().any(|e| {
        e.key.kind == AxiomKind::FfiExtern
            && e.key.symbol == "extern::C::cudaMalloc"
            && e.detail == "C"
            && e.has_safety_comment.is_none()
    }));
    assert!(res.entries.iter().any(|e| {
        e.key.kind == AxiomKind::FfiExtern && e.key.symbol == "extern::C::CUDA_VERSION"
    }));
    assert!(res.entries.iter().any(|e| {
        e.key.kind == AxiomKind::DynamicLoad
            && e.key.symbol == "loader::open_lib"
            && e.detail == "libloading::Library::new"
    }));
    assert!(res.entries.iter().any(|e| {
        e.key.kind == AxiomKind::DynamicLoad
            && e.key.symbol == "loader::open_lib"
            && e.detail == "dlopen"
    }));
}

#[test]
fn detects_unsafe_blocks_fns_impls_and_preceding_safety_comments() {
    let src = r#"
        struct Buf;

        // SAFETY: Buf is thread-safe by immutable invariant.
        unsafe impl Send for Buf {}

        unsafe impl Sync for Buf {}

        // SAFETY: caller guarantees ptr is valid and aligned.
        #[inline]
        pub unsafe fn read_ok(ptr: *const u8) -> u8 {
            // SAFETY: validated by caller contract above.
            unsafe { *ptr }
        }

        pub unsafe fn read_missing_safety(ptr: *const u8) -> u8 {
            let _ unrelated_comment_barrier = 1;
            unsafe { *ptr }
        }
    "#;
    // Fix typo in synthetic source (`_ unrelated` -> `_barrier`)
    let src = src.replace("_ unrelated_comment_barrier", "_barrier");
    let res = AxiomScanner::scan_source("core", "src/mem.rs", &src).expect("scan");

    let find = |sym: &str, kind: AxiomKind| {
        res.entries
            .iter()
            .find(|e| e.key.symbol == sym && e.key.kind == kind)
            .expect("entry present")
    };
    assert_eq!(
        find("read_ok", AxiomKind::UnsafeFn).has_safety_comment,
        Some(true)
    );
    assert_eq!(
        find("read_ok", AxiomKind::UnsafeBlock).has_safety_comment,
        Some(true)
    );
    assert_eq!(
        find("read_missing_safety", AxiomKind::UnsafeFn).has_safety_comment,
        Some(false)
    );
    assert_eq!(
        find("read_missing_safety", AxiomKind::UnsafeBlock).has_safety_comment,
        Some(false)
    );

    // Both unsafe impls for Buf appear (one with SAFETY, one without).
    let impls: Vec<Option<bool>> = res
        .entries
        .iter()
        .filter(|e| e.key.kind == AxiomKind::UnsafeImpl && e.key.symbol == "Buf")
        .map(|e| e.has_safety_comment)
        .collect();
    assert_eq!(impls, vec![Some(false), Some(true)]);
}

#[test]
fn detects_allow_on_contract_items_only() {
    let src = r#"
        #[allow(dead_code)]
        fn plain_fn() {}

        #[contract("rms-norm-v1", equation = "rms_norm")]
        #[allow(clippy::too_many_arguments)]
        fn contracted_fn() {}

        struct S;
        impl S {
            #[provable_contracts_macros::contract("softmax-v1", equation = "softmax")]
            #[allow(unused_variables)]
            fn contracted_method(&self) {}
        }
    "#;
    let res = AxiomScanner::scan_source("serve", "src/ops.rs", src).expect("scan");
    assert_eq!(res.entries.len(), 2);
    assert!(res.entries.iter().any(|e| {
        e.key.kind == AxiomKind::ContractAllow
            && e.key.symbol == "contracted_fn"
            && e.detail == "clippy::too_many_arguments"
    }));
    assert!(res.entries.iter().any(|e| {
        e.key.kind == AxiomKind::ContractAllow
            && e.key.symbol == "S::contracted_method"
            && e.detail == "unused_variables"
    }));
}

#[test]
fn canonical_keys_and_sha256_are_invariant_to_line_number_shifts() {
    let base = r#"
        pub fn f(p: *const u32) -> u32 {
            // SAFETY: p is non-null.
            unsafe { *p }
        }
    "#;
    let shifted = format!("{}{}", "\n".repeat(35), base);
    let r1 = AxiomScanner::scan_source("k", "src/a.rs", base).expect("base");
    let r2 = AxiomScanner::scan_source("k", "src/a.rs", &shifted).expect("shifted");
    assert_eq!(r1.entries, r2.entries);
    assert_eq!(r1.axiom_set_sha256, r2.axiom_set_sha256);
    assert_eq!(r1.axiom_set_sha256.len(), 64);

    // Removing the SAFETY comment MUST change the canonical SHA-256.
    let no_safety = base.replace("// SAFETY: p is non-null.", "// plain note");
    let r3 = AxiomScanner::scan_source("k", "src/a.rs", &no_safety).expect("no safety");
    assert_ne!(r1.axiom_set_sha256, r3.axiom_set_sha256);
}

#[test]
fn scan_crate_dir_skips_target_and_rejects_missing_or_invalid_rust() {
    let dir = tempfile::tempdir().expect("tempdir");
    let src_dir = dir.path().join("src");
    let target_dir = dir.path().join("target").join("debug");
    std::fs::create_dir_all(&src_dir).expect("mkdir src");
    std::fs::create_dir_all(&target_dir).expect("mkdir target");

    std::fs::write(src_dir.join("lib.rs"), "pub fn ok() { unsafe { } }\n").expect("write lib");
    // Must be skipped even though it contains extern "C".
    std::fs::write(
        target_dir.join("gen.rs"),
        "extern \"C\" { fn ignored(); }\n",
    )
    .expect("write gen");

    let res = AxiomScanner::scan_crate_dir("my_crate", dir.path()).expect("scan dir");
    assert_eq!(res.files_scanned, 1);
    assert_eq!(res.entries.len(), 1);
    assert_eq!(res.entries[0].key.rel_path, "src/lib.rs");
    assert_eq!(res.entries[0].key.kind, AxiomKind::UnsafeBlock);

    // Missing directory returns Err.
    assert!(AxiomScanner::scan_crate_dir("x", &dir.path().join("nope")).is_err());

    // Invalid Rust syntax returns Err.
    assert!(AxiomScanner::scan_source("x", "bad.rs", "fn broken( {").is_err());
}

#[test]
fn detects_trait_unsafe_fn_custom_abi_dlsym_block_safety_and_hash_order_invariance() {
    let src = r#"
        extern "system" {
            fn WinApiCall();
        }
        trait LowLevel {
            /* SAFETY: caller upholds ABI invariant */
            unsafe fn raw_call(&self);
        }
        #[contract("mod-v1", equation = "m")]
        #[allow(dead_code)]
        mod inner {
            pub fn load_sym() {
                let _ = dlsym("foo");
                let _ = libloading::Library::open("bar.so");
            }
        }
    "#;
    let res = AxiomScanner::scan_source("c", "src\\sub\\m.rs", src).expect("scan");
    // Path normalization: backslash -> forward slash.
    assert!(res.entries.iter().all(|e| e.key.rel_path == "src/sub/m.rs"));
    assert!(res.entries.iter().any(|e| {
        e.key.kind == AxiomKind::FfiExtern
            && e.key.symbol == "extern::system::WinApiCall"
            && e.detail == "system"
    }));
    assert!(res.entries.iter().any(|e| {
        e.key.kind == AxiomKind::UnsafeFn
            && e.key.symbol == "raw_call"
            && e.has_safety_comment == Some(true)
    }));
    assert!(res.entries.iter().any(|e| {
        e.key.kind == AxiomKind::ContractAllow && e.key.symbol == "inner" && e.detail == "dead_code"
    }));
    assert!(res
        .entries
        .iter()
        .any(|e| { e.key.kind == AxiomKind::DynamicLoad && e.detail == "dlsym" }));
    assert!(res.entries.iter().any(|e| {
        e.key.kind == AxiomKind::DynamicLoad && e.detail == "libloading::Library::open"
    }));

    // Order independence and deduplication of compute_axiom_set_sha256.
    let mut rev = res.entries.clone();
    rev.reverse();
    assert_eq!(
        compute_axiom_set_sha256(&res.entries),
        compute_axiom_set_sha256(&rev)
    );
    let mut dup = res.entries.clone();
    dup.push(res.entries[0].clone());
    assert_eq!(
        compute_axiom_set_sha256(&res.entries),
        compute_axiom_set_sha256(&dup)
    );
}

#[test]
fn rejects_spoofed_safety_in_string_or_across_code_and_catches_macros_cfg_attr_aliases() {
    let src = r#"
use libloading::Library as DynLib;

fn spoofed_safety_string() {
    let _s = "// SAFETY: fake"; unsafe { core::hint::black_box(1); }
}

fn spoofed_safety_across_code() {
    // SAFETY: stale comment
    let _x = 1; /* block */
    unsafe { core::hint::black_box(2); }
}

fn macro_hidden_axioms() {
    my_mac!(unsafe { core::hint::black_box(3); });
    other_mac!(dlopen("libfoo.so"));
}

#[contract("test-v1", equation = "eq1")]
#[cfg_attr(not(test), allow(clippy::all))]
fn cfg_attr_allowed() {}

fn aliased_libloading() {
    let _ = DynLib::new("libcuda.so");
}
"#;
    let res = AxiomScanner::scan_source("c", "src/adv.rs", src).expect("scan");
    assert!(res.entries.iter().any(|e| {
        e.key.kind == AxiomKind::UnsafeBlock
            && e.key.symbol == "spoofed_safety_string"
            && e.has_safety_comment == Some(false)
    }));
    assert!(res.entries.iter().any(|e| {
        e.key.kind == AxiomKind::UnsafeBlock
            && e.key.symbol == "spoofed_safety_across_code"
            && e.has_safety_comment == Some(false)
    }));
    assert!(res.entries.iter().any(|e| {
        e.key.kind == AxiomKind::UnsafeBlock
            && e.key.symbol == "macro_hidden_axioms"
            && e.detail == "macro"
    }));
    assert!(res.entries.iter().any(|e| {
        e.key.kind == AxiomKind::DynamicLoad
            && e.key.symbol == "macro_hidden_axioms"
            && e.detail == "dlopen"
    }));
    assert!(res.entries.iter().any(|e| {
        e.key.kind == AxiomKind::ContractAllow
            && e.key.symbol == "cfg_attr_allowed"
            && e.detail.contains("allow(")
    }));
    assert!(res.entries.iter().any(|e| {
        e.key.kind == AxiomKind::DynamicLoad
            && e.key.symbol == "aliased_libloading"
            && e.detail == "DynLib::new"
    }));
}

#[test]
fn handles_star_code_multiline_block_comment_macro_lib_and_qself() {
    let src = r#"
fn star_prefixed_code(p: *mut i32) {
    // SAFETY: stale
    *p = 0;
    unsafe { core::hint::black_box(p); }
}

fn multiline_block_safety() {
    /*
     * SAFETY: justified across multiline block comment
     */
    unsafe { core::hint::black_box(1); }
}

fn macro_library_new() {
    my_mac!(Library::new("libfoo.so"));
}

fn qualified_library_new() {
    let _ = <Library>::new("libbar.so");
}
"#;
    let res = AxiomScanner::scan_source("c", "src/adv2.rs", src).expect("scan");
    assert!(res.entries.iter().any(|e| {
        e.key.kind == AxiomKind::UnsafeBlock
            && e.key.symbol == "star_prefixed_code"
            && e.has_safety_comment == Some(false)
    }));
    assert!(res.entries.iter().any(|e| {
        e.key.kind == AxiomKind::UnsafeBlock
            && e.key.symbol == "multiline_block_safety"
            && e.has_safety_comment == Some(true)
    }));
    assert!(res.entries.iter().any(|e| {
        e.key.kind == AxiomKind::DynamicLoad
            && e.key.symbol == "macro_library_new"
            && e.detail == "Library::new"
    }));
    assert!(res.entries.iter().any(|e| {
        e.key.kind == AxiomKind::DynamicLoad
            && e.key.symbol == "qualified_library_new"
            && e.detail == "<Library>::new"
    }));
}

#[test]
fn catches_late_use_alias_and_macro_qself_library() {
    let src = r#"
fn calls_before_use() {
    let _ = LateLib::open("liblate.so");
}
use libloading::Library as LateLib;

fn macro_qself() {
    my_mac!(<Library>::new("libq.so"));
}

fn fn_local_alias() {
    use libloading::Library as LocalLib;
    let _ = LocalLib::new("liblocal.so");
}
"#;
    let res = AxiomScanner::scan_source("c", "src/adv3.rs", src).expect("scan");
    assert!(res.entries.iter().any(|e| {
        e.key.kind == AxiomKind::DynamicLoad
            && e.key.symbol == "calls_before_use"
            && e.detail == "LateLib::open"
    }));
    assert!(res.entries.iter().any(|e| {
        e.key.kind == AxiomKind::DynamicLoad
            && e.key.symbol == "macro_qself"
            && e.detail == "Library::new"
    }));
    assert!(res.entries.iter().any(|e| {
        e.key.kind == AxiomKind::DynamicLoad
            && e.key.symbol == "fn_local_alias"
            && e.detail == "LocalLib::new"
    }));
}

#[test]
fn scans_trusted_attribute_in_source_and_live_axioms_rs() {
    assert_eq!(AxiomKind::TrustedAttr.as_str(), "trusted_attr");
    let src = r#"
#[provable_contracts_macros::trusted(reason = "CUDA PTX FFI", audit = "PMAT-4812")]
pub fn ptx_call() {}

#[trusted(reason = "short form", audit = "SEC-7")]
fn short_call() {}

#[trusted]
fn bare_invalid() {}

#[trusted(reason = "only")]
fn reason_only() {}

#[trusted(audit = "PMAT-1")]
fn audit_only() {}

#[trusted(reason = "audit")]
fn spoof_reason_audit() {}

#[cfg_attr(feature = "cuda", trusted(reason = "gpu kernel", audit = "PMAT-7"))]
fn cfg_trusted() {}

#[cfg_attr(feature = "a", cfg_attr(feature = "b", trusted(reason = "nested", audit = "PMAT-12")))]
fn nested_cfg_trusted() {}

#[r#cfg_attr(all(), trusted(reason = "raw cfg", audit = "PMAT-13"))]
fn raw_cfg_trusted() {}

#[trusted(benign)]
#[cfg_attr(all(), trusted(reason = "second attr", audit = "PMAT-14"))]
fn multi_attr_trusted() {}

#[r#trusted(reason = "raw ident", audit = "PMAT-11")]
fn raw_trusted() {}

#[cfg_attr(all(), doc = "trusted (reason = a audit = b)")]
fn forged_doc_attr() {}

fn macro_fragment_attr() {
    with_attr!(trusted(reason = "meta fragment", audit = "PMAT-17"), fn hidden() {});
}

macro_rules! emit_dollar_crate_trusted {
    () => {
        #[$crate::trusted(reason = "dollar crate", audit = "PMAT-18")]
        fn generated() {}
    };
}

macro_rules! emit_fragment_values {
    ($r:literal, $a:literal) => {
        #[trusted(reason = $r, audit = $a)]
        fn frag_val() {}
    };
}

macro_rules! emit_split_ident {
    ($t:ident, $($a:tt)*) => {
        #[$t($($a)*)]
        fn split_id() {}
    };
}

fn macro_wrapper() {
    gen_fn!(#[trusted(reason = "macro generated", audit = "PMAT-99")] fn inner() {});
    gen_fn!(#[trusted{reason = "brace delim", audit = "PMAT-19"}] fn inner_brace() {});
    gen_fn!(#[trusted[reason = "bracket delim", audit = "PMAT-20"]] fn inner_bracket() {});
    gen_fn!(#[cfg_attr(feature = "cuda", trusted(reason = "macro cfg", audit = "PMAT-15"))] fn inner2() {});
    gen_fn!(#![trusted(reason = "inner attr", audit = "PMAT-16")]);
}
"#;
    let res = AxiomScanner::scan_source("demo", "src/lib.rs", src).expect("scan");
    for (sym, needle) in [
        ("ptx_call", "PMAT-4812"),
        ("short_call", "SEC-7"),
        ("cfg_trusted", "PMAT-7"),
        ("nested_cfg_trusted", "PMAT-12"),
        ("raw_cfg_trusted", "PMAT-13"),
        ("multi_attr_trusted", "PMAT-14"),
        ("raw_trusted", "PMAT-11"),
        ("macro_fragment_attr", "PMAT-17"),
        ("file", "PMAT-18"),
        ("file", "$ r"),
        ("file", "$ t"),
        ("macro_wrapper", "PMAT-99"),
        ("macro_wrapper", "PMAT-19"),
        ("macro_wrapper", "PMAT-20"),
        ("macro_wrapper", "PMAT-15"),
        ("macro_wrapper", "PMAT-16"),
    ] {
        assert!(
            res.entries.iter().any(|e| {
                e.key.kind == AxiomKind::TrustedAttr
                    && e.key.symbol == sym
                    && e.detail.contains(needle)
            }),
            "expected TrustedAttr `{sym}` containing `{needle}`: {:?}",
            res.entries
        );
    }
    for bad_sym in [
        "bare_invalid",
        "reason_only",
        "audit_only",
        "spoof_reason_audit",
        "forged_doc_attr",
    ] {
        assert!(
            !res.entries
                .iter()
                .any(|e| e.key.kind == AxiomKind::TrustedAttr && e.key.symbol == bad_sym),
            "invalid #[trusted] form `{bad_sym}` must not be recorded: {:?}",
            res.entries
        );
    }
    assert!(
        res.entries.iter().any(|e| {
            e.key.kind == AxiomKind::TrustedAttr
                && e.key.symbol == "macro_wrapper"
                && e.detail.contains("PMAT-99")
        }),
        "macro-generated #[trusted(...)] must be recorded: {:?}",
        res.entries
    );
    // Live production caller in `axioms.rs` itself is detected by AxiomScanner.
    let self_src = include_str!("axioms.rs");
    let self_res =
        AxiomScanner::scan_source("aprender-contracts", "src/axioms.rs", self_src).expect("scan");
    assert!(
        self_res.entries.iter().any(|e| {
            e.key.kind == AxiomKind::TrustedAttr
                && e.key.symbol == "compute_axiom_set_sha256"
                && e.detail.contains("PMAT-8079")
        }),
        "live production #[trusted] caller in axioms.rs must be scanned: {:?}",
        self_res.entries
    );

    // Nested `src/target/mod.rs` MUST be scanned (only crate-root `target/` is skipped).
    let tmp = tempfile::tempdir().expect("tempdir");
    std::fs::create_dir_all(tmp.path().join("target")).unwrap();
    std::fs::write(
        tmp.path().join("target/gen.rs"),
        "#[trusted(reason = \"root target ignored\", audit = \"PMAT-901\")] fn skip_me() {}\n",
    )
    .unwrap();
    std::fs::create_dir_all(tmp.path().join("src/target")).unwrap();
    std::fs::write(
        tmp.path().join("src/target/mod.rs"),
        "#[trusted(reason = \"nested src/target scanned\", audit = \"PMAT-902\")] fn scan_me() {}\n",
    )
    .unwrap();
    let dir_res = AxiomScanner::scan_crate_dir("nested", tmp.path()).expect("scan dir");
    assert!(
        dir_res.entries.iter().any(|e| {
            e.key.kind == AxiomKind::TrustedAttr
                && e.key.rel_path == "src/target/mod.rs"
                && e.detail.contains("PMAT-902")
        }),
        "src/target/mod.rs must be scanned: {:?}",
        dir_res.entries
    );
    assert!(
        !dir_res
            .entries
            .iter()
            .any(|e| e.key.rel_path.starts_with("target/")),
        "crate-root target/ must still be skipped: {:?}",
        dir_res.entries
    );
}
