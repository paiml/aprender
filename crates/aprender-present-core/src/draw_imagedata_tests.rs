use super::*;

#[test]
fn image_data_rejects_zero_dimensions_overflow_and_length_mismatch() {
    assert_eq!(
        ImageData::new(0, 1, vec![]),
        Err("image dimensions must be > 0")
    );
    assert_eq!(
        ImageData::new(1, 0, vec![]),
        Err("image dimensions must be > 0")
    );
    assert_eq!(
        ImageData::new(u32::MAX, u32::MAX, vec![]),
        Err("image buffer size overflow")
    );
    assert_eq!(
        ImageData::new(1, 1, vec![0u8; 3]),
        Err("rgba length mismatch")
    );
    assert_eq!(
        ImageData::new(1, 1, vec![0u8; 5]),
        Err("rgba length mismatch")
    );
}

#[test]
fn image_data_accepts_valid_rgba_and_encodes_ppm() {
    let img = ImageData::new(2, 1, vec![10, 20, 30, 255, 40, 50, 60, 128]).expect("valid 2x1");
    assert_eq!(img.to_ppm(), "P3\n2 1\n255\n10 20 30\n40 50 60\n");
}
