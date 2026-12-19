//! FUJ-14 (#8079): Tests for AMD RDNA1/RDNA3 ROCm + RADV Vulkan quantized dispatch.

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

    // CDNA MI300X (gfx942) uses Wave64.
    let mi300 = select_amd_dispatch(
        "gfx942",
        "AMD Instinct MI300X",
        Some("libamdhip64.so.6"),
        false,
        true,
    )
    .expect("CDNA Wave64");
    assert_eq!(
        mi300,
        AmdDispatchRoute::RocmHipNative {
            arch: AmdArch::CdnaWave64,
            wavefront_size: 64,
            hip_lib_path: "libamdhip64.so.6".into(),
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

    // Blank hip_lib_path treated as absent -> fails closed when explicit_rocm=true.
    let blank = select_amd_dispatch("gfx1102", "AMD Radeon RX 7700S", Some("   "), true, true)
        .expect_err("blank hip path");
    assert_eq!(blank.exit_code_value(), 14);

    // Neither HIP nor RADV ready -> exit 14.
    let none = select_amd_dispatch("gfx1010", "AMD Radeon Pro W5700X", None, false, false)
        .expect_err("no runtime");
    assert_eq!(none.exit_code_value(), 14);

    // Path traversal / invalid / unsupported gcnArchName rejected.
    assert!(AmdArch::from_gcn_arch("gfx1102/../../evil").is_err());
    assert!(AmdArch::from_gcn_arch("").is_err());
    let unk = AmdArch::from_gcn_arch("gfx803").expect_err("unsupported arch");
    assert_eq!(unk.exit_code_value(), 14);
}
