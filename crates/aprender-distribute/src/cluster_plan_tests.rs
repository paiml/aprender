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
}
