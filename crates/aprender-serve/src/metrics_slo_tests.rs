use super::MetricsCollector;
use std::time::Duration;

#[test]
fn prometheus_slo_metrics_initial_record_and_reset() {
    let m = MetricsCollector::new();
    assert_eq!(m.ttft_seconds(), 0.0);
    assert_eq!(m.tpot_seconds(), 0.0);
    assert_eq!(m.mtp_acceptance_rate(), 0.0);
    assert_eq!(m.mtp_accepted_tokens_total(), 0);
    assert_eq!(m.cuda_graph_replays(), 0);

    let p0 = m.to_prometheus();
    assert!(p0.contains("realizar_ttft_seconds 0.000000\n"), "{p0}");
    assert!(p0.contains("realizar_tpot_seconds 0.000000\n"), "{p0}");
    assert!(p0.contains("realizar_mtp_acceptance_rate 0.0000\n"), "{p0}");
    assert!(
        p0.contains("realizar_mtp_accepted_tokens_total 0\n"),
        "{p0}"
    );
    assert!(p0.contains("realizar_cuda_graph_replays 0\n"), "{p0}");

    m.record_ttft(Duration::from_millis(120));
    m.record_ttft(Duration::from_millis(80));
    m.record_tpot(40, Duration::from_millis(800));
    m.record_mtp_step(5, 4);
    m.record_cuda_graph_replay(12);

    assert!((m.ttft_seconds() - 0.1).abs() < 1e-9);
    assert!((m.tpot_seconds() - 0.02).abs() < 1e-9);
    assert!((m.mtp_acceptance_rate() - 0.8).abs() < 1e-9);
    assert_eq!(m.mtp_accepted_tokens_total(), 4);
    assert_eq!(m.cuda_graph_replays(), 12);

    let p1 = m.to_prometheus();
    assert!(p1.contains("realizar_ttft_seconds 0.100000\n"), "{p1}");
    assert!(p1.contains("realizar_tpot_seconds 0.020000\n"), "{p1}");
    assert!(p1.contains("realizar_mtp_acceptance_rate 0.8000\n"), "{p1}");
    assert!(
        p1.contains("realizar_mtp_accepted_tokens_total 4\n"),
        "{p1}"
    );
    assert!(p1.contains("realizar_cuda_graph_replays 12\n"), "{p1}");

    m.reset();
    assert_eq!(m.ttft_seconds(), 0.0);
    assert_eq!(m.tpot_seconds(), 0.0);
    assert_eq!(m.mtp_acceptance_rate(), 0.0);
    assert_eq!(m.mtp_accepted_tokens_total(), 0);
    assert_eq!(m.cuda_graph_replays(), 0);
}
