//! Canonical ML dataset loaders
//!
//! Provides offline synthetic smoke-test fixtures and HuggingFace Hub loaders
//! for well-known ML datasets.
//!
//! **Important:** The default offline functions [`mnist`], [`fashion_mnist`],
//! [`cifar10`], and [`cifar100`] return **100 synthetic code-drawn patterns or
//! flat-color images each** (NOT the real datasets). To download the real
//! datasets (70k MNIST / Fashion-MNIST, 60k CIFAR-10 / CIFAR-100), enable the
//! `hf-hub` feature and call `load_full()` on the corresponding dataset type.
//! [`iris`] embeds the real 150-row Iris dataset.
//!
//! # Example
//!
//! ```ignore
//! use alimentar::datasets::{iris, mnist, MnistDataset};
//!
//! // Load real Iris dataset (150 samples, embedded offline)
//! let iris = iris()?;
//! println!("Iris: {} samples", iris.len());
//!
//! // Load 100 synthetic code-drawn MNIST-shaped patterns (offline smoke test)
//! let synthetic = mnist()?;
//! let split = synthetic.split()?;
//!
//! // Load the real 70k MNIST dataset from HuggingFace Hub (requires `hf-hub` feature)
//! // let real_mnist = MnistDataset::load_full()?;
//! ```

mod cifar10;
mod cifar100;
mod fashion_mnist;
mod iris;
mod mnist;

pub use cifar10::{cifar10, Cifar10Dataset, CIFAR10_CLASSES};
pub use cifar100::{cifar100, Cifar100Dataset, CIFAR100_COARSE_CLASSES, CIFAR100_FINE_CLASSES};
pub use fashion_mnist::{fashion_mnist, FashionMnistDataset, FASHION_MNIST_CLASSES};
pub use iris::{iris, IrisDataset};
pub use mnist::{mnist, MnistDataset};

use crate::{ArrowDataset, Dataset};

/// A canonical ML dataset with train/test split support
pub trait CanonicalDataset {
    /// Returns the full dataset
    fn data(&self) -> &ArrowDataset;

    /// Returns the number of samples
    fn len(&self) -> usize {
        self.data().len()
    }

    /// Returns true if the dataset is empty
    fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Returns the number of features (excluding label)
    fn num_features(&self) -> usize;

    /// Returns the number of classes (for classification datasets)
    fn num_classes(&self) -> usize;

    /// Returns the feature column names
    fn feature_names(&self) -> &'static [&'static str];

    /// Returns the label/target column name
    fn target_name(&self) -> &'static str;

    /// Returns a description of the dataset
    fn description(&self) -> &'static str;
}

/// Split information for train/test datasets
#[derive(Debug, Clone)]
pub struct DatasetSplit {
    /// Training dataset
    pub train: ArrowDataset,
    /// Test dataset
    pub test: ArrowDataset,
}

impl DatasetSplit {
    /// Create a new dataset split
    pub fn new(train: ArrowDataset, test: ArrowDataset) -> Self {
        Self { train, test }
    }

    /// Get training data
    pub fn train(&self) -> &ArrowDataset {
        &self.train
    }

    /// Get test data
    pub fn test(&self) -> &ArrowDataset {
        &self.test
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_dataset_split_new() {
        let train = iris::iris()
            .ok()
            .unwrap_or_else(|| panic!("Should load iris"))
            .data()
            .clone();
        let test = train.clone();

        let split = DatasetSplit::new(train.clone(), test.clone());
        assert_eq!(split.train().len(), train.len());
        assert_eq!(split.test().len(), test.len());
    }

    #[test]
    fn test_dataset_split_debug() {
        let train = iris::iris()
            .ok()
            .unwrap_or_else(|| panic!("Should load iris"))
            .data()
            .clone();
        let test = train.clone();

        let split = DatasetSplit::new(train, test);
        let debug = format!("{:?}", split);
        assert!(debug.contains("DatasetSplit"));
    }

    #[test]
    fn test_dataset_split_clone() {
        let train = iris::iris()
            .ok()
            .unwrap_or_else(|| panic!("Should load iris"))
            .data()
            .clone();
        let test = train.clone();

        let split = DatasetSplit::new(train, test);
        let cloned = split.clone();
        assert_eq!(cloned.train().len(), split.train().len());
    }

    #[test]
    fn test_canonical_dataset_is_empty() {
        let iris = iris::iris()
            .ok()
            .unwrap_or_else(|| panic!("Should load iris"));
        assert!(!iris.is_empty());
    }
}
