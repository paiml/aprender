//! FUJ-14 (#8079): Tests for AMD RDNA1/RDNA3 ROCm vs RADV dispatch-policy route selection.

use super::*;

#[test]
fn rdna1_w5700x_and_rdna3_rx7700s_route_radv_or_rocm_with_wave32() {
    // `intel` dual AMD Radeon Pro W5700X (gfx1010, Mesa RADV Vulkan, no libamdhip64).
    let w5700x = select_amd_dispatch("gfx1010", "AMD Radeon Pro W5700X", None, true, false)
        .expect("RADV Vulkan route for W5700X");
    assert_eq!(
        w5700x,
        AmdDispatchRoute::RadvVulkanQuantized {
            arch: AmdArch::Rdna1Gfx1010,
            device_name: "AMD Radeon Pro W5700X".into(),
            wavefront_size: 32,
        }
    );

    // `framework16` AMD Radeon RX 7700S (gfx1102, RADV Vulkan) and native ROCm when libamdhip64 present.
    let rx7700s_vk =
        select_amd_dispatch("gfx1102:xnack-", "AMD Radeon RX 7700S", None, true, false)
            .expect("RADV Vulkan route for RX 7700S");
    assert_eq!(
        rx7700s_vk,
        AmdDispatchRoute::RadvVulkanQuantized {
            arch: AmdArch::Rdna3Gfx11,
            device_name: "AMD Radeon RX 7700S".into(),
            wavefront_size: 32,
        }
    );

    let rx7700s_hip = select_amd_dispatch(
        "gfx1102",
        "AMD Radeon RX 7700S",
        Some("/opt/rocm/lib/libamdhip64.so.6"),
        true,
        true,
    )
    .expect("native ROCm/HIP route");
    assert_eq!(
        rx7700s_hip,
        AmdDispatchRoute::RocmHipNative {
            arch: AmdArch::Rdna3Gfx11,
            wavefront_size: 32,
            hip_lib_path: "/opt/rocm/lib/libamdhip64.so.6".into(),
        }
    );

    // CDNA MI300X (gfx942) uses Wave64; `+` and `_` charset suffixes also accepted.
    let mi300 = select_amd_dispatch(
        "gfx942:sramecc+",
        "AMD Instinct MI300X",
        Some("libamdhip64.so.6"),
        false,
        true,
    )
    .expect("CDNA Wave64 with + suffix");
    assert_eq!(
        mi300,
        AmdDispatchRoute::RocmHipNative {
            arch: AmdArch::CdnaWave64,
            wavefront_size: 64,
            hip_lib_path: "libamdhip64.so.6".into(),
        }
    );
    assert_eq!(
        AmdArch::from_gcn_arch("gfx1100_0").expect("_ suffix"),
        AmdArch::Rdna3Gfx11
    );
    assert_eq!(
        AmdArch::from_gcn_arch("gfx1012").expect("gfx1012 RDNA1"),
        AmdArch::Rdna1Gfx1010
    );
    assert_eq!(
        AmdArch::from_gcn_arch("gfx908").expect("gfx908 CDNA"),
        AmdArch::CdnaWave64
    );

    // Unforced request with HIP present still prefers native ROCm/HIP over RADV.
    let unforced_hip = select_amd_dispatch(
        "gfx1102",
        "AMD Radeon RX 7700S",
        Some("libamdhip64.so.6"),
        true,
        false,
    )
    .expect("unforced HIP wins over RADV");
    assert!(matches!(
        unforced_hip,
        AmdDispatchRoute::RocmHipNative { .. }
    ));

    // CDNA with RADV ready and no HIP routes to RadvVulkanQuantized with Wave64.
    let cdna_radv =
        select_amd_dispatch("gfx90a", "AMD MI250", None, true, false).expect("CDNA RADV route");
    assert_eq!(
        cdna_radv,
        AmdDispatchRoute::RadvVulkanQuantized {
            arch: AmdArch::CdnaWave64,
            device_name: "AMD MI250".into(),
            wavefront_size: 64,
        }
    );
}

#[test]
fn explicit_rocm_without_hip_and_traversal_arch_fail_closed() {
    // Explicit --backend rocm without libamdhip64 MUST NOT downgrade to RADV Vulkan -> exit 14.
    let err = select_amd_dispatch("gfx1102", "AMD Radeon RX 7700S", None, true, true)
        .expect_err("explicit ROCm must fail closed");
    assert!(
        matches!(err, CliError::BackendUnavailable(_)),
        "got {err:?}"
    );
    assert_eq!(err.exit_code_value(), 14);
    assert_eq!(
        err.to_string(),
        "Backend unavailable: explicit ROCm/HIP requested for AMD Radeon RX 7700S (gfx1102), but libamdhip64.so is not installed"
    );

    // Blank hip_lib_path treated as absent -> fails closed when explicit_rocm=true.
    let blank = select_amd_dispatch("gfx1102", "AMD Radeon RX 7700S", Some("   "), true, true)
        .expect_err("blank hip path");
    assert_eq!(blank.exit_code_value(), 14);

    // Neither HIP nor RADV ready -> exit 14 with exact message.
    let none = select_amd_dispatch("gfx1010", "AMD Radeon Pro W5700X", None, false, false)
        .expect_err("no runtime");
    assert_eq!(none.exit_code_value(), 14);
    assert_eq!(
        none.to_string(),
        "Backend unavailable: no ROCm/HIP or RADV Vulkan runtime available for AMD AMD Radeon Pro W5700X (gfx1010)"
    );

    // Path traversal / slash / dot / space / punctuation / empty -> InvalidInput (exit 4).
    for bad in [
        "gfx1102/../../evil",
        "gfx1102/x",
        "gfx1102..",
        "gfx1102 ",
        "gfx1102!",
        "gfx1102%",
        "gfx1102\\",
        "gfx1102\n",
    ] {
        let e = AmdArch::from_gcn_arch(bad).expect_err("bad charset must fail");
        assert!(matches!(e, CliError::InvalidInput(_)), "{bad:?}: {e:?}");
        assert_eq!(e.exit_code_value(), 4, "{bad:?}");
    }
    let empty_err = AmdArch::from_gcn_arch("").expect_err("empty arch");
    assert_eq!(empty_err.exit_code_value(), 4);
    assert_eq!(
        empty_err.to_string(),
        "Invalid input: invalid AMD gcnArchName \"\""
    );
    // Other valid gfx* targets (RDNA2/RDNA4/CDNA3+) are accepted rather than falsely refused.
    assert_eq!(
        AmdArch::from_gcn_arch("gfx1030").unwrap(),
        AmdArch::OtherRdnaWave32
    );
    assert_eq!(
        AmdArch::from_gcn_arch("gfx1201").unwrap(),
        AmdArch::OtherRdnaWave32
    );
    assert_eq!(AmdArch::OtherRdnaWave32.wavefront_size(), 32);
    assert_eq!(
        AmdArch::from_gcn_arch("gfx950").unwrap(),
        AmdArch::CdnaWave64
    );
    assert_eq!(AmdArch::CdnaWave64.wavefront_size(), 64);
    // Unknown/fabricated gfx targets -> BackendUnavailable (exit 14).
    for unsup in [
        "sm_89",
        "zgfx1102",
        "GFX1102",
        "gfxz",
        "gfx",
        "gfx9999",
        "gfx9Z",
        "gfx101zzz",
        "gfxdead",
    ] {
        let e = AmdArch::from_gcn_arch(unsup).expect_err("non-gfx or unknown arch must fail");
        assert!(
            matches!(e, CliError::BackendUnavailable(_)),
            "{unsup:?}: {e:?}"
        );
        assert_eq!(e.exit_code_value(), 14, "{unsup:?}");
    }
    let unk = AmdArch::from_gcn_arch("sm_89").expect_err("non-gfx arch");
    assert_eq!(unk.exit_code_value(), 14);
    assert_eq!(
        unk.to_string(),
        "Backend unavailable: unsupported AMD gcnArchName \"sm_89\""
    );

    // Build a valid 64-byte ELF64 ET_DYN shared-object header for test fixtures.
    let mut elf_dyn = [0u8; 64];
    elf_dyn[0..4].copy_from_slice(b"\x7fELF");
    elf_dyn[4] = 2; // ELFCLASS64
    elf_dyn[16..18].copy_from_slice(&3u16.to_le_bytes()); // ET_DYN
    let mut elf_exec = elf_dyn;
    elf_exec[16..18].copy_from_slice(&2u16.to_le_bytes()); // ET_EXEC (not shared object)

    // Explicit bogus APR_HIP_LIB_PATH must NOT succeed (returns None -> exit 14).
    assert_eq!(
        resolve_hip_lib_path(Some("/nonexistent/libamdhip64.so.6"), &[]),
        None
    );
    let bogus_err = select_amd_dispatch("gfx1102", "RX 7700S", None, false, true)
        .expect_err("bogus hip path must fail closed with exit 14");
    assert_eq!(bogus_err.exit_code_value(), 14);

    // Reject non-HIP names, .bak/.txt/empty suffixes, truncated 4-byte ELFs, and ET_EXEC binaries.
    let dir = std::env::temp_dir().join(format!("apr-fuj14-hip-dir-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create temp dir");
    for (fname, bytes) in [
        ("hostname", elf_dyn.as_slice()),
        ("libamdhip64.so.7.bak", elf_dyn.as_slice()),
        ("libamdhip64.so.txt", elf_dyn.as_slice()),
        ("libamdhip64.so.", elf_dyn.as_slice()),
        ("libamdhip64.so.6", b"\x7fELF".as_slice()),
        ("libamdhip64.so.5", elf_exec.as_slice()),
    ] {
        let p = dir.join(fname);
        std::fs::write(&p, bytes).expect("write negative fixture");
        assert_eq!(
            resolve_hip_lib_path(Some(&p.to_string_lossy()), &[]),
            None,
            "{fname} must be rejected"
        );
        let _ = std::fs::remove_file(&p);
    }

    // Numeric SONAME version sorting: .so.10 must beat .so.6 (lexicographic sort gets this wrong).
    let so6 = dir.join("libamdhip64.so.6");
    let so10 = dir.join("libamdhip64.so.10");
    std::fs::write(&so6, &elf_dyn).expect("write .so.6");
    std::fs::write(&so10, &elf_dyn).expect("write .so.10");
    let dir_str = dir.to_string_lossy().into_owned();
    let found = resolve_hip_lib_path(None, &["/nonexistent/rocm", dir_str.as_str()]);
    assert_eq!(found.as_deref(), Some(so10.to_string_lossy().as_ref()));
    let route = select_amd_dispatch("gfx1201", "RX 9070", found.as_deref(), false, true)
        .expect("discovered .so.10 hip lib must route to RocmHipNative for gfx1201");
    assert!(matches!(
        route,
        AmdDispatchRoute::RocmHipNative {
            wavefront_size: 32,
            ..
        }
    ));

    // Unversioned libamdhip64.so is also discovered cleanly.
    let unv = dir.join("libamdhip64.so");
    std::fs::write(&unv, &elf_dyn).expect("write elf .so fixture");
    let found_unv = resolve_hip_lib_path(None, &[dir_str.as_str()]);
    assert_eq!(found_unv.as_deref(), Some(unv.to_string_lossy().as_ref()));
    let _ = std::fs::remove_dir_all(&dir);
}
