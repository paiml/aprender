use super::MetricsCollector;
use std::time::Duration;

const ZERO_SLO_PROM: &str = "\
# HELP realizar_ttft_seconds Average time to first token in seconds\n\
# TYPE realizar_ttft_seconds gauge\n\
realizar_ttft_seconds 0.000000\n\
# HELP realizar_tpot_seconds Average time per output token in seconds\n\
# TYPE realizar_tpot_seconds gauge\n\
realizar_tpot_seconds 0.000000\n\
# HELP realizar_mtp_acceptance_rate MTP speculative token acceptance rate (0.0-1.0)\n\
# TYPE realizar_mtp_acceptance_rate gauge\n\
realizar_mtp_acceptance_rate 0.0000\n\
# HELP realizar_mtp_accepted_tokens_total Total accepted MTP speculative tokens\n\
# TYPE realizar_mtp_accepted_tokens_total counter\n\
realizar_mtp_accepted_tokens_total 0\n\
# HELP realizar_cuda_graph_replays Total CUDA Graph replay executions\n\
# TYPE realizar_cuda_graph_replays counter\n\
realizar_cuda_graph_replays 0\n";

const RECORDED_SLO_PROM: &str = "\
# HELP realizar_ttft_seconds Average time to first token in seconds\n\
# TYPE realizar_ttft_seconds gauge\n\
realizar_ttft_seconds 0.100000\n\
# HELP realizar_tpot_seconds Average time per output token in seconds\n\
# TYPE realizar_tpot_seconds gauge\n\
realizar_tpot_seconds 0.020000\n\
# HELP realizar_mtp_acceptance_rate MTP speculative token acceptance rate (0.0-1.0)\n\
# TYPE realizar_mtp_acceptance_rate gauge\n\
realizar_mtp_acceptance_rate 0.8000\n\
# HELP realizar_mtp_accepted_tokens_total Total accepted MTP speculative tokens\n\
# TYPE realizar_mtp_accepted_tokens_total counter\n\
realizar_mtp_accepted_tokens_total 4\n\
# HELP realizar_cuda_graph_replays Total CUDA Graph replay executions\n\
# TYPE realizar_cuda_graph_replays counter\n\
realizar_cuda_graph_replays 12\n";

#[test]
fn prometheus_slo_metrics_initial_record_and_reset() {
    let m = MetricsCollector::new();
    assert_eq!(m.ttft_seconds(), 0.0);
    assert_eq!(m.tpot_seconds(), 0.0);
    assert_eq!(m.mtp_acceptance_rate(), 0.0);
    assert_eq!(m.mtp_accepted_tokens_total(), 0);
    assert_eq!(m.cuda_graph_replays(), 0);
    assert!(m.to_prometheus().ends_with(ZERO_SLO_PROM));

    // Zero-token TPOT observation must NOT pollute subsequent decode TPOT average
    m.record_tpot(0, Duration::from_secs(1));
    assert_eq!(m.tpot_seconds(), 0.0);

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
    assert!(m.to_prometheus().ends_with(RECORDED_SLO_PROM));

    // Reset must clear ALL 7 underlying atomics (re-recording after reset kills any dropped store(0))
    m.reset();
    assert!(m.to_prometheus().ends_with(ZERO_SLO_PROM));

    m.record_ttft(Duration::from_millis(200));
    m.record_tpot(10, Duration::from_millis(500));
    m.record_mtp_step(5, 4);
    m.record_cuda_graph_replay(3);
    assert!((m.ttft_seconds() - 0.2).abs() < 1e-9);
    assert!((m.tpot_seconds() - 0.05).abs() < 1e-9);
    assert!((m.mtp_acceptance_rate() - 0.8).abs() < 1e-9);
    assert_eq!(m.mtp_accepted_tokens_total(), 4);
    assert_eq!(m.cuda_graph_replays(), 3);
}
