
#[cfg(test)]
mod tests {
    use super::*;
include!("fails.rs");
include!("run_tests_model_source.rs");
include!("run_tests_format_prediction.rs");
include!("run_tests_parse_token_ids.rs");
include!("run_tests_inference_output.rs");
include!("run_tests_chrome_trace.rs");
include!("run_tests_layer_trace.rs");
include!("run_tests_stream_output.rs");
include!("run_tests_accel_reconcile.rs");
include!("run_tests_backend_verbose_7483.rs");
include!("run_tests_logprobs_surface_4026.rs");
include!("run_tests_usage_3718.rs");
include!("run_tests_oversized_7331.rs");
include!("run_tests_contract_3720.rs");
include!("run_tests_top_k_default_3754.rs");
include!("run_tests_max_tokens_default_7482.rs");
include!("run_tests_hf_safetensors_7478.rs");
}
