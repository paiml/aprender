//! Consolidated integration tests for `apr-cli`.

#![allow(clippy::expect_used, clippy::unwrap_used)]

mod falsification_bert_326_embed_parity;
mod falsification_bert_326_hf_parity;
mod falsification_cross_crate_parity;
mod falsification_measurement_freshness;
mod trace_json_payload_schema;
