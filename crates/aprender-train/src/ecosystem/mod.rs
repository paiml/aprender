//! Ecosystem Integration (Phase 9)
//!
//! This module provides integrations with other PAIML stack components:
//! - **Batuta**: GPU pricing and queue management
//! - **Realizar**: GGUF model export with quantization
//! - **Ruchy**: Session bridge for preserving training history
//!
//! ## Toyota Way Principles
//!
//! - **Jidoka**: Automatic fallback when services are unavailable
//! - **Just-in-Time**: Queue-aware ETA adjustments
//! - **Kaizen**: Provenance tracking for continuous improvement

pub mod batuta;
pub mod realizar;
pub mod ruchy;

pub use batuta::{adjust_eta, BatutaClient, BatutaError, FallbackPricing, GpuPricing, QueueState};
pub use realizar::{
    ExperimentProvenance, GeneralMetadata, GgufExportError, GgufExportResult, GgufExporter,
    GgufMetadata, QuantizationType,
};
pub use ruchy::{session_to_artifact, EntrenarSession, RuchyBridgeError, SessionMetrics};

#[cfg(test)]
mod default_build_tests {
    use super::ruchy::{session_to_artifact, EntrenarSession, RuchyBridgeError};

    /// FND-20261018-ruchy-sessions-dark: the ruchy bridge was compiled only with
    /// the `ruchy-sessions` feature, which default features do not enable, so a
    /// default `cargo test -p aprender-train --lib` never built or ran it.
    #[test]
    fn ruchy_bridge_is_built_without_feature() {
        let session = EntrenarSession::new("s1", "empty");
        assert!(matches!(session_to_artifact(&session), Err(RuchyBridgeError::NoTrainingHistory)));
    }
}
