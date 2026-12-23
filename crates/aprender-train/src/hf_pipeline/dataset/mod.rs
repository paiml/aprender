//! Distillation Dataset Types, Collator, and Teacher Cache
//!
//! Provides in-memory dataset batching, dynamic padding, and teacher output caching.
//! For downloading HuggingFace datasets or reading local Parquet files, use
//! `alimentar::hf_hub::HfDataset` (`aprender-data`, feature `hf-hub`) or
//! `alimentar::ArrowDataset::from_parquet`; [`HfDatasetFetcher::fetch`] and
//! [`HfDatasetFetcher::load_parquet`] are unimplemented and return errors.

mod batch;
mod cache;
mod collator;
mod dataset_impl;
mod example;
mod fetcher;
mod options;
mod split;

#[cfg(test)]
mod tests;

// Re-export all public types for API compatibility
pub use batch::Batch;
pub use cache::{CacheStats, TeacherCache};
pub use collator::DistillationCollator;
pub use dataset_impl::Dataset;
pub use example::Example;
pub use fetcher::HfDatasetFetcher;
pub use options::DatasetOptions;
pub use split::Split;
