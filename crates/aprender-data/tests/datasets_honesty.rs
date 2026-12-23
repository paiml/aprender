//! Regression tests for #6532 Find 8 (`DATA-mnist-is-drawn`).
//!
//! Verifies that `mnist()`, `fashion_mnist()`, `cifar10()`, and `cifar100()`
//! honestly describe their embedded data as 100 synthetic drawn samples and
//! point to `load_full()` (`hf-hub`) for the real datasets.

use alimentar::datasets::{cifar10, cifar100, fashion_mnist, mnist, CanonicalDataset};

#[test]
fn find8_embedded_image_datasets_disclose_synthetic_drawn_data_and_true_count() {
    let m = mnist().expect("load mnist");
    let fm = fashion_mnist().expect("load fashion_mnist");
    let c10 = cifar10().expect("load cifar10");
    let c100 = cifar100().expect("load cifar100");
    let datasets: [(&str, usize, &'static str); 4] = [
        ("mnist", m.len(), m.description()),
        ("fashion_mnist", fm.len(), fm.description()),
        ("cifar10", c10.len(), c10.description()),
        ("cifar100", c100.len(), c100.description()),
    ];

    for (name, len, desc) in datasets {
        assert_eq!(len, 100, "{name} embedded fixture must have 100 samples");
        let lower = desc.to_lowercase();
        assert!(
            lower.contains("synthetic") && lower.contains("drawn"),
            "{name} description must plainly state embedded data are synthetic drawn patterns; got: {desc}"
        );
        assert!(
            desc.contains("100"),
            "{name} description must report the true sample count (100); got: {desc}"
        );
        assert!(
            desc.contains("load_full") && desc.contains("hf-hub"),
            "{name} description must direct users to load_full() with feature hf-hub; got: {desc}"
        );
    }
}
