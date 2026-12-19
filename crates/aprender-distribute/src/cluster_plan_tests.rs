//! MHW-DIST-01 unit tests: asymmetric PP layer split, TCP-TP refusal, and CRC32C wire framing.

use super::{
    crc32c_checksum, ActivationDtype, ActivationFrameHeader, ClusterNode, DistributedClusterPlan,
    Interconnect, ParallelStrategy,
};

const GIB: u64 = 1024 * 1024 * 1024;

#[test]
fn mhw_dist_01_asymmetric_pp_splits_lambda_and_gx10_proportionally() {
    let nodes = vec![
        ClusterNode { host: "lambda-labs".into(), usable_vram_bytes: 24 * GIB },
        ClusterNode { host: "gx10".into(), usable_vram_bytes: 128 * GIB },
    ];
    let plan = DistributedClusterPlan::build(
        &nodes,
        40,
        ParallelStrategy::Pipeline,
        Interconnect::TcpLan,
        false,
    )
    .expect("asymmetric PP over LAN must succeed");
    assert_eq!(plan.stages.len(), 2);
    assert_eq!(plan.stages[0].layer_start, 0);
    // 24 / (24+128) * 40 = 6.31 -> 6 layers on 24 GB RTX 4090, 34 layers on 128 GB GB10
    assert_eq!(plan.stages[0].layer_end, 6);
    assert_eq!(plan.stages[1].layer_start, 6);
    assert_eq!(plan.stages[1].layer_end, 40);
}

#[test]
fn mhw_dist_01_refuses_tcp_tp_unless_explicitly_overridden() {
    let nodes = vec![
        ClusterNode { host: "n0".into(), usable_vram_bytes: 24 * GIB },
        ClusterNode { host: "n1".into(), usable_vram_bytes: 24 * GIB },
    ];
    assert!(DistributedClusterPlan::build(
        &nodes,
        32,
        ParallelStrategy::Tensor,
        Interconnect::TcpLan,
        false,
    )
    .is_err());
    // Explicit override succeeds
    assert!(DistributedClusterPlan::build(
        &nodes,
        32,
        ParallelStrategy::Tensor,
        Interconnect::TcpLan,
        true,
    )
    .is_ok());
    // NVLink TP succeeds without override
    assert!(DistributedClusterPlan::build(
        &nodes,
        32,
        ParallelStrategy::Tensor,
        Interconnect::NvLink,
        false,
    )
    .is_ok());
}

#[test]
fn mhw_dist_01_wire_frame_roundtrip_and_crc32c_tamper_detection() {
    // Standard RFC 3720 / Castagnoli check vector: crc32c("123456789") == 0xE3069283
    assert_eq!(crc32c_checksum(b"123456789"), 0xE306_9283);

    let payload = vec![0x3Cu8, 0x00, 0x40, 0x00, 0x42, 0x00, 0x44, 0x00];
    let hdr = ActivationFrameHeader {
        dtype: ActivationDtype::Bf16,
        stage_id: 1,
        seq_pos: 42,
        payload_len: u32::try_from(payload.len()).expect("payload len fits u32"),
        crc32c: crc32c_checksum(&payload),
    };
    let wire = hdr.encode();
    let decoded = ActivationFrameHeader::decode_and_verify(&wire, &payload)
        .expect("valid activation frame must decode");
    assert_eq!(decoded, hdr);

    // F16 (dtype=2) encode/decode round-trip
    let hdr_f16 = ActivationFrameHeader { dtype: ActivationDtype::F16, ..hdr };
    let wire_f16 = hdr_f16.encode();
    let decoded_f16 = ActivationFrameHeader::decode_and_verify(&wire_f16, &payload)
        .expect("valid F16 activation frame must decode");
    assert_eq!(decoded_f16, hdr_f16);

    // Flip 1 bit in payload -> CRC32C must reject
    let mut tampered = payload.clone();
    tampered[0] ^= 0x01;
    assert!(ActivationFrameHeader::decode_and_verify(&wire, &tampered).is_err());

    // Bad magic, bad version, bad dtype, and length mismatch must all fail closed
    let mut bad_magic = wire;
    bad_magic[0] = b'X';
    assert!(ActivationFrameHeader::decode_and_verify(&bad_magic, &payload).is_err());

    let mut bad_ver = wire;
    bad_ver[4] = 99;
    assert!(ActivationFrameHeader::decode_and_verify(&bad_ver, &payload).is_err());

    let mut bad_dtype = wire;
    bad_dtype[5] = 7;
    assert!(ActivationFrameHeader::decode_and_verify(&bad_dtype, &payload).is_err());

    assert!(ActivationFrameHeader::decode_and_verify(&wire, &payload[..4]).is_err());

    // Valid CRC over 12-byte buffer while header declares payload_len=8 must hit payload-length guard
    let buf12 = vec![0xABu8; 12];
    let hdr_len_mismatch =
        ActivationFrameHeader { payload_len: 8, crc32c: crc32c_checksum(&buf12), ..hdr };
    let wire_len_mismatch = hdr_len_mismatch.encode();
    assert!(ActivationFrameHeader::decode_and_verify(&wire_len_mismatch, &buf12).is_err());

    // Mirror case: 4-byte buffer with header payload_len=8 and matching CRC (kills != -> >)
    let buf4 = vec![0xCDu8; 4];
    let hdr_short_buf =
        ActivationFrameHeader { payload_len: 8, crc32c: crc32c_checksum(&buf4), ..hdr };
    let wire_short_buf = hdr_short_buf.encode();
    assert!(ActivationFrameHeader::decode_and_verify(&wire_short_buf, &buf4).is_err());

    // total_layers < nodes must fail closed (no empty [k, k) stage)
}

#[test]
fn mhw_dist_01_plan_boundary_rounding_and_clamps() {
    let three_nodes = vec![
        ClusterNode { host: "n0".into(), usable_vram_bytes: GIB },
        ClusterNode { host: "n1".into(), usable_vram_bytes: GIB },
        ClusterNode { host: "n2".into(), usable_vram_bytes: GIB },
    ];
    assert!(DistributedClusterPlan::build(
        &three_nodes,
        2,
        ParallelStrategy::Pipeline,
        Interconnect::TcpLan,
        false,
    )
    .is_err());

    // Exact boundary: 2 nodes, 2 layers -> Ok([0..1, 1..2]) (kills `< -> <=`)
    let two_eq = DistributedClusterPlan::build(
        &three_nodes[..2],
        2,
        ParallelStrategy::Pipeline,
        Interconnect::TcpLan,
        false,
    )
    .expect("2 nodes 2 layers must succeed");
    assert_eq!(two_eq.stages[0].layer_end, 1);
    assert_eq!(two_eq.stages[1].layer_start, 1);
    assert_eq!(two_eq.stages[1].layer_end, 2);

    // Zero-VRAM second node must fail closed (kills `any(==0) -> false`)
    let zero_second = vec![
        ClusterNode { host: "n0".into(), usable_vram_bytes: 24 * GIB },
        ClusterNode { host: "n1".into(), usable_vram_bytes: 0 },
    ];
    assert!(DistributedClusterPlan::build(
        &zero_second,
        40,
        ParallelStrategy::Pipeline,
        Interconnect::TcpLan,
        false,
    )
    .is_err());

    // Rounding term: [2, 3] VRAM with 4 layers -> round(4*2/5 = 1.6) = 2 (kills dropped + total_vram/2)
    let round_nodes = vec![
        ClusterNode { host: "n0".into(), usable_vram_bytes: 2 * GIB },
        ClusterNode { host: "n1".into(), usable_vram_bytes: 3 * GIB },
    ];
    let round_plan = DistributedClusterPlan::build(
        &round_nodes,
        4,
        ParallelStrategy::Pipeline,
        Interconnect::TcpLan,
        false,
    )
    .expect("rounding plan");
    assert_eq!(round_plan.stages[0].layer_end, 2);

    // Lower clamp: [1, 1000] VRAM with 10 layers -> node 0 still gets 1 (kills clamp(1,..) -> clamp(0,..))
    let tiny_first = vec![
        ClusterNode { host: "n0".into(), usable_vram_bytes: GIB },
        ClusterNode { host: "n1".into(), usable_vram_bytes: 1000 * GIB },
    ];
    let tiny_plan = DistributedClusterPlan::build(
        &tiny_first,
        10,
        ParallelStrategy::Pipeline,
        Interconnect::TcpLan,
        false,
    )
    .expect("tiny first plan");
    assert_eq!(tiny_plan.stages[0].layer_end, 1);

    // Upper clamp: [100, 1, 1] VRAM with 3 layers -> node 0 capped at 1 so n1/n2 each get 1 (kills saturating_sub -> +)
    let huge_first = vec![
        ClusterNode { host: "n0".into(), usable_vram_bytes: 100 * GIB },
        ClusterNode { host: "n1".into(), usable_vram_bytes: GIB },
        ClusterNode { host: "n2".into(), usable_vram_bytes: GIB },
    ];
    let huge_plan = DistributedClusterPlan::build(
        &huge_first,
        3,
        ParallelStrategy::Pipeline,
        Interconnect::TcpLan,
        false,
    )
    .expect("huge first plan");
    assert_eq!(huge_plan.stages[0].layer_end, 1);
    assert_eq!(huge_plan.stages[1].layer_end, 2);
    assert_eq!(huge_plan.stages[2].layer_end, 3);
}

#[test]
fn mhw_dist_01_upper_clamp_rem_layers_and_rem_nodes() {
    // Kills rem_layers->total_layers: [1, 1000, 1] with 3 layers -> [0..1, 1..2, 2..3]
    let mid_huge = vec![
        ClusterNode { host: "n0".into(), usable_vram_bytes: GIB },
        ClusterNode { host: "n1".into(), usable_vram_bytes: 1000 * GIB },
        ClusterNode { host: "n2".into(), usable_vram_bytes: GIB },
    ];
    let mid_plan = DistributedClusterPlan::build(
        &mid_huge,
        3,
        ParallelStrategy::Pipeline,
        Interconnect::TcpLan,
        false,
    )
    .expect("mid huge plan");
    assert_eq!(mid_plan.stages[0].layer_end, 1);
    assert_eq!(mid_plan.stages[1].layer_end, 2);
    assert_eq!(mid_plan.stages[2].layer_end, 3);

    // Kills rem_nodes->rem_nodes+1: [100, 1] with 3 layers -> [0..2, 2..3]
    let two_skew = vec![
        ClusterNode { host: "n0".into(), usable_vram_bytes: 100 * GIB },
        ClusterNode { host: "n1".into(), usable_vram_bytes: GIB },
    ];
    let skew_plan = DistributedClusterPlan::build(
        &two_skew,
        3,
        ParallelStrategy::Pipeline,
        Interconnect::TcpLan,
        false,
    )
    .expect("two skew plan");
    assert_eq!(skew_plan.stages[0].layer_end, 2);
    assert_eq!(skew_plan.stages[1].layer_start, 2);
    assert_eq!(skew_plan.stages[1].layer_end, 3);

    // Kills total_layers->rem_layers at :97: [1, 1, 1] GiB, 6 layers -> ends [2, 4, 6]
    let eq3 = vec![
        ClusterNode { host: "n0".into(), usable_vram_bytes: GIB },
        ClusterNode { host: "n1".into(), usable_vram_bytes: GIB },
        ClusterNode { host: "n2".into(), usable_vram_bytes: GIB },
    ];
    let eq3_plan = DistributedClusterPlan::build(
        &eq3,
        6,
        ParallelStrategy::Pipeline,
        Interconnect::TcpLan,
        false,
    )
    .expect("3 equal nodes 6 layers");
    assert_eq!(eq3_plan.stages[0].layer_end, 2);
    assert_eq!(eq3_plan.stages[1].layer_end, 4);
    assert_eq!(eq3_plan.stages[2].layer_end, 6);
}
