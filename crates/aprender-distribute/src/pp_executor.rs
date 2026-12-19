//! MHW-DIST-04: Heterogeneous Pipeline Parallelism stage runner (`#![deny(unsafe_code)]`).
//!
//! Composes [`crate::cluster_plan::DistributedClusterPlan`] (`MHW-DIST-01`) with zero-polling
//! [`crate::activation_transport::ActivationTransport`] (`MHW-DIST-02`) to execute ordered
//! pipeline stages across asymmetric nodes (e.g., `lambda-labs` RTX 4090 + `gx10` GB10).

use crate::activation_transport::{ActivationTransport, TransportFrame};
use crate::cluster_plan::{DistributedClusterPlan, PipelineStage};

/// Executes a single assigned stage of a [`DistributedClusterPlan`].
#[derive(Debug, Clone)]
pub struct PipelineStageRunner {
    stage_idx: usize,
    stage: PipelineStage,
    is_last: bool,
}

impl PipelineStageRunner {
    /// Bind a runner to `stage_idx` within `plan`.
    ///
    /// # Errors
    /// Fails closed if `stage_idx >= plan.stages.len()` or `stage_idx > u16::MAX as usize`.
    pub fn new(plan: &DistributedClusterPlan, stage_idx: usize) -> Result<Self, String> {
        let stage = plan
            .stages
            .get(stage_idx)
            .ok_or_else(|| format!("pp runner: stage_idx {stage_idx} out of bounds"))?
            .clone();
        if u16::try_from(stage_idx).is_err() {
            return Err(format!("pp runner: stage_idx {stage_idx} exceeds u16::MAX"));
        }
        let is_last = stage_idx + 1 == plan.stages.len();
        Ok(Self { stage_idx, stage, is_last })
    }

    /// Return the assigned [`PipelineStage`] (`host`, `layer_start`, `layer_end`).
    #[must_use]
    pub const fn stage(&self) -> &PipelineStage {
        &self.stage
    }

    /// Return whether this stage is the final stage of the pipeline.
    #[must_use]
    pub const fn is_last(&self) -> bool {
        self.is_last
    }

    /// Execute one token step at `seq_pos`:
    /// - Stage `0` consumes `initial_payload` (must be `Some`, non-empty; `upstream` must be `None`).
    /// - Stage `k > 0` receives a frame from `upstream` and verifies `frame.stage_id == k - 1` and
    ///   `frame.seq_pos == seq_pos` (`initial_payload` must be `None`).
    /// - Runs `compute(stage, &input)` across `[layer_start..layer_end)`.
    /// - Non-final stages send the output frame to `downstream` (must be `Some`).
    /// - Final stage requires `downstream` to be `None` and returns the final output payload.
    ///
    /// # Errors
    /// Fails closed on mismatched upstream/downstream wiring, stage/seq mismatch, empty payloads,
    /// transport failure, or compute failure.
    pub fn run_step<F>(
        &self,
        seq_pos: u32,
        upstream: Option<&mut ActivationTransport>,
        downstream: Option<&mut ActivationTransport>,
        initial_payload: Option<Vec<u8>>,
        mut compute: F,
    ) -> Result<Vec<u8>, String>
    where
        F: FnMut(&PipelineStage, &[u8]) -> Result<Vec<u8>, String>,
    {
        let input = self.receive_input(seq_pos, upstream, initial_payload)?;
        let out = compute(&self.stage, &input)?;
        if out.is_empty() {
            return Err("pp runner: stage compute produced empty activation payload".into());
        }
        self.forward_output(seq_pos, downstream, &out)?;
        Ok(out)
    }

    fn receive_input(
        &self,
        seq_pos: u32,
        upstream: Option<&mut ActivationTransport>,
        initial_payload: Option<Vec<u8>>,
    ) -> Result<Vec<u8>, String> {
        if self.stage_idx == 0 {
            if upstream.is_some() {
                return Err("pp runner: stage 0 must not have an upstream transport".into());
            }
            let payload = initial_payload
                .ok_or_else(|| "pp runner: stage 0 requires initial_payload".to_string())?;
            if payload.is_empty() {
                return Err("pp runner: stage 0 initial_payload must be non-empty".into());
            }
            return Ok(payload);
        }
        if initial_payload.is_some() {
            return Err("pp runner: non-zero stage must not receive initial_payload".into());
        }
        let rx =
            upstream.ok_or_else(|| "pp runner: non-zero stage requires upstream".to_string())?;
        let frame = rx.recv_frame()?;
        let expected_prev = u16::try_from(self.stage_idx - 1)
            .map_err(|_| "pp runner: previous stage_id overflow".to_string())?;
        if frame.stage_id != expected_prev {
            return Err(format!(
                "pp runner: expected frame from stage {expected_prev}, got {}",
                frame.stage_id
            ));
        }
        if frame.seq_pos != seq_pos {
            return Err(format!("pp runner: expected seq_pos {seq_pos}, got {}", frame.seq_pos));
        }
        if frame.payload.is_empty() {
            return Err("pp runner: received empty activation payload".into());
        }
        Ok(frame.payload)
    }

    fn forward_output(
        &self,
        seq_pos: u32,
        downstream: Option<&mut ActivationTransport>,
        out: &[u8],
    ) -> Result<(), String> {
        if self.is_last {
            if downstream.is_some() {
                return Err("pp runner: final stage must not have a downstream transport".into());
            }
            return Ok(());
        }
        let tx = downstream.ok_or_else(|| {
            "pp runner: non-final stage requires downstream transport".to_string()
        })?;
        let stage_id = u16::try_from(self.stage_idx)
            .map_err(|_| "pp runner: stage_id overflow".to_string())?;
        tx.send_frame(&TransportFrame { stage_id, seq_pos, payload: out.to_vec() })
    }
}

#[cfg(test)]
#[path = "pp_executor_tests.rs"]
mod pp_executor_tests;
