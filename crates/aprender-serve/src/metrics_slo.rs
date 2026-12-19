//! FUJ-12 (#8079): Lock-free Prometheus SLO metrics (TTFT, TPOT, MTP acceptance, CUDA graph replays).
use std::sync::{
    atomic::{AtomicU64, Ordering},
    Arc,
};
use std::time::Duration;

/// Atomic SLO counters embedded in [`crate::metrics::MetricsCollector`].
#[derive(Debug, Clone, Default)]
pub(crate) struct SloMetrics {
    ttft_total_us: Arc<AtomicU64>,
    ttft_count: Arc<AtomicU64>,
    tpot_total_us: Arc<AtomicU64>,
    tpot_tokens: Arc<AtomicU64>,
    mtp_drafted_total: Arc<AtomicU64>,
    mtp_accepted_total: Arc<AtomicU64>,
    cuda_graph_replays: Arc<AtomicU64>,
}

impl SloMetrics {
    #[allow(clippy::cast_possible_truncation)]
    pub(crate) fn record_ttft(&self, duration: Duration) {
        self.ttft_total_us
            .fetch_add(duration.as_micros() as u64, Ordering::Relaxed);
        self.ttft_count.fetch_add(1, Ordering::Relaxed);
    }

    #[allow(clippy::cast_possible_truncation)]
    pub(crate) fn record_tpot(&self, decode_tokens: u64, decode_duration: Duration) {
        if decode_tokens == 0 {
            return;
        }
        self.tpot_total_us
            .fetch_add(decode_duration.as_micros() as u64, Ordering::Relaxed);
        self.tpot_tokens.fetch_add(decode_tokens, Ordering::Relaxed);
    }

    pub(crate) fn record_mtp_step(&self, drafted: u64, accepted: u64) {
        self.mtp_drafted_total.fetch_add(drafted, Ordering::Relaxed);
        self.mtp_accepted_total
            .fetch_add(accepted, Ordering::Relaxed);
    }

    pub(crate) fn record_cuda_graph_replay(&self, count: u64) {
        self.cuda_graph_replays.fetch_add(count, Ordering::Relaxed);
    }

    #[must_use]
    #[allow(clippy::cast_precision_loss)]
    pub(crate) fn ttft_seconds(&self) -> f64 {
        let count = self.ttft_count.load(Ordering::Relaxed);
        if count == 0 {
            return 0.0;
        }
        (self.ttft_total_us.load(Ordering::Relaxed) as f64 / 1_000_000.0) / count as f64
    }

    #[must_use]
    #[allow(clippy::cast_precision_loss)]
    pub(crate) fn tpot_seconds(&self) -> f64 {
        let toks = self.tpot_tokens.load(Ordering::Relaxed);
        if toks == 0 {
            return 0.0;
        }
        (self.tpot_total_us.load(Ordering::Relaxed) as f64 / 1_000_000.0) / toks as f64
    }

    #[must_use]
    #[allow(clippy::cast_precision_loss)]
    pub(crate) fn mtp_acceptance_rate(&self) -> f64 {
        let drafted = self.mtp_drafted_total.load(Ordering::Relaxed);
        if drafted == 0 {
            return 0.0;
        }
        self.mtp_accepted_total.load(Ordering::Relaxed) as f64 / drafted as f64
    }

    #[must_use]
    pub(crate) fn mtp_accepted_tokens_total(&self) -> u64 {
        self.mtp_accepted_total.load(Ordering::Relaxed)
    }

    #[must_use]
    pub(crate) fn cuda_graph_replays(&self) -> u64 {
        self.cuda_graph_replays.load(Ordering::Relaxed)
    }

    pub(crate) fn reset(&self) {
        self.ttft_total_us.store(0, Ordering::Relaxed);
        self.ttft_count.store(0, Ordering::Relaxed);
        self.tpot_total_us.store(0, Ordering::Relaxed);
        self.tpot_tokens.store(0, Ordering::Relaxed);
        self.mtp_drafted_total.store(0, Ordering::Relaxed);
        self.mtp_accepted_total.store(0, Ordering::Relaxed);
        self.cuda_graph_replays.store(0, Ordering::Relaxed);
    }

    #[must_use]
    pub(crate) fn to_prometheus(&self) -> String {
        format!(
            "# HELP realizar_ttft_seconds Average time to first token in seconds\n\
             # TYPE realizar_ttft_seconds gauge\n\
             realizar_ttft_seconds {:.6}\n\
             # HELP realizar_tpot_seconds Average time per output token in seconds\n\
             # TYPE realizar_tpot_seconds gauge\n\
             realizar_tpot_seconds {:.6}\n\
             # HELP realizar_mtp_acceptance_rate MTP speculative token acceptance rate (0.0-1.0)\n\
             # TYPE realizar_mtp_acceptance_rate gauge\n\
             realizar_mtp_acceptance_rate {:.4}\n\
             # HELP realizar_mtp_accepted_tokens_total Total accepted MTP speculative tokens\n\
             # TYPE realizar_mtp_accepted_tokens_total counter\n\
             realizar_mtp_accepted_tokens_total {}\n\
             # HELP realizar_cuda_graph_replays Total CUDA Graph replay executions\n\
             # TYPE realizar_cuda_graph_replays counter\n\
             realizar_cuda_graph_replays {}\n",
            self.ttft_seconds(),
            self.tpot_seconds(),
            self.mtp_acceptance_rate(),
            self.mtp_accepted_tokens_total(),
            self.cuda_graph_replays(),
        )
    }
}
