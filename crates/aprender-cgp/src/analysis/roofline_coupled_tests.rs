use super::*;

#[test]
fn gdn_state_bytes_counts_read_and_write_and_guards_overflow() {
    assert_eq!(gdn_recurrent_state_bytes(0, 1024).expect("zero"), 0);
    assert_eq!(
        gdn_recurrent_state_bytes(24, 4_194_304).expect("24 layers"),
        2 * 24 * 4_194_304
    );
    assert!(gdn_recurrent_state_bytes(u64::MAX, 2).is_err());
}

#[test]
fn p2_dram_ceiling_tightens_nominal_bandwidth() {
    let p0_bw = 936.0;
    let p2_bw = 861.5;
    let model_bytes = 4_500_000_000_u64;
    let bw_ceiling = p0_bw / (model_bytes as f64 / 1e9);

    let p2_no_state = p2_dram_ceiling(p2_bw, model_bytes, 0, 0).expect("valid p2");
    assert!(p2_no_state <= bw_ceiling);

    let gdn = gdn_recurrent_state_bytes(16, 2_097_152).expect("gdn");
    let p2_with_state = p2_dram_ceiling(p2_bw, model_bytes, 500_000_000, gdn).expect("with state");
    assert!(p2_with_state < p2_no_state);

    assert!(p2_dram_ceiling(0.0, model_bytes, 0, 0).is_err());
    assert!(p2_dram_ceiling(f64::NAN, model_bytes, 0, 0).is_err());
    assert!(p2_dram_ceiling(p2_bw, 0, 0, 0).is_err());
    assert!(p2_dram_ceiling(p2_bw, u64::MAX, 1, 0).is_err());
}

#[test]
fn graph_host_ceiling_tightens_with_overhead() {
    let pure_dram = graph_host_ceiling(4.0, 0.0, 0.0).expect("zero overhead");
    assert!((pure_dram - 250.0).abs() <= 1e-12);

    let with_launch = graph_host_ceiling(4.0, 0.5, 0.0).expect("launch overhead");
    let with_sync = graph_host_ceiling(4.0, 0.5, 0.5).expect("launch+sync");
    assert!(with_launch < pure_dram);
    assert!(with_sync < with_launch);
    assert!((with_sync - 200.0).abs() <= 1e-12);

    assert!(graph_host_ceiling(0.0, 0.1, 0.1).is_err());
    assert!(graph_host_ceiling(4.0, -0.1, 0.0).is_err());
    assert!(graph_host_ceiling(4.0, 0.0, f64::INFINITY).is_err());
}

#[test]
fn coupled_bound_never_exceeds_component_ceilings() {
    let c = coupled_throughput_bound(208.0, 1500.0, 180.0, 191.0).expect("valid");
    assert_eq!(c.bottleneck, CoupledBottleneck::GraphHost);
    assert!((c.coupled_ceiling - 180.0).abs() <= 1e-12);
    assert!(c.coupled_ceiling <= c.bw_ceiling.min(c.compute_ceiling));

    assert!(coupled_throughput_bound(f64::NAN, 100.0, 100.0, 100.0).is_err());
    assert!(coupled_throughput_bound(100.0, 0.0, 100.0, 100.0).is_err());
}
