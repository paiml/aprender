//! HuggingFace dataset fetcher (stub — returns errors instead of mock data).

use std::path::PathBuf;

use crate::hf_pipeline::error::{FetchError, Result};

use super::dataset_impl::Dataset;
use super::options::DatasetOptions;

/// HuggingFace dataset fetcher.
///
/// Remote HuggingFace dataset downloads and local Parquet reads are not
/// implemented here. Use `alimentar::hf_hub::HfDataset` (crate `aprender-data`,
/// feature `hf-hub`) for HuggingFace datasets, `alimentar::ArrowDataset::from_parquet`
/// for local Parquet files, or [`Dataset::mock`] explicitly for synthetic tests.
pub struct HfDatasetFetcher {
    /// HuggingFace token
    #[allow(dead_code)]
    token: Option<String>,
    /// Cache directory
    cache_dir: PathBuf,
}

impl HfDatasetFetcher {
    /// Create new fetcher
    pub fn new() -> Result<Self> {
        let cache_dir = dirs::cache_dir()
            .unwrap_or_else(|| PathBuf::from("."))
            .join("huggingface")
            .join("datasets");

        Ok(Self { token: std::env::var("HF_TOKEN").ok(), cache_dir })
    }

    /// Set cache directory
    #[must_use]
    pub fn cache_dir(mut self, path: impl Into<PathBuf>) -> Self {
        self.cache_dir = path.into();
        self
    }

    /// Fetch dataset from HuggingFace (not implemented; always returns an error).
    ///
    /// Use `alimentar::hf_hub::HfDataset` (crate `aprender-data`, feature `hf-hub`)
    /// to download real HuggingFace datasets, or call [`Dataset::mock`] explicitly
    /// for synthetic test data.
    pub fn fetch(&self, dataset_id: &str, _options: DatasetOptions) -> Result<Dataset> {
        if dataset_id.is_empty() {
            return Err(FetchError::InvalidRepoId { repo_id: dataset_id.into() });
        }

        Err(FetchError::NotImplemented {
            message: format!(
                "HfDatasetFetcher::fetch('{dataset_id}') is not implemented and will not \
                 substitute mock data. Use `alimentar::hf_hub::HfDataset` (crate `aprender-data`, \
                 feature `hf-hub`) to download HuggingFace datasets, or call `Dataset::mock(...)` \
                 explicitly for synthetic tests."
            ),
        })
    }

    /// Load dataset from local parquet file (not implemented; always returns an error).
    ///
    /// Use `alimentar::ArrowDataset::from_parquet` (crate `aprender-data`) to load
    /// local Parquet files, or call [`Dataset::mock`] explicitly for synthetic tests.
    pub fn load_parquet(&self, path: &std::path::Path) -> Result<Dataset> {
        if !path.exists() {
            return Err(FetchError::FileNotFound {
                repo: path.parent().unwrap_or(path).display().to_string(),
                file: path.file_name().unwrap_or_default().to_string_lossy().into(),
            });
        }

        Err(FetchError::NotImplemented {
            message: format!(
                "HfDatasetFetcher::load_parquet('{}') is not implemented and will not \
                 substitute mock data. Use `alimentar::ArrowDataset::from_parquet` (crate \
                 `aprender-data`) to read local Parquet files, or call `Dataset::mock(...)` \
                 explicitly for synthetic tests.",
                path.display()
            ),
        })
    }
}

impl Default for HfDatasetFetcher {
    fn default() -> Self {
        Self::new().expect("Failed to create dataset fetcher")
    }
}
