use super::*;

#[test]
fn image_data_rejects_invalid_bounds_dimensions_overflow_and_length() {
    let ok_rgba = vec![255u8; 4];
    let bad_bounds = [
        Rect::new(f32::NAN, 0.0, 1.0, 1.0),
        Rect::new(0.0, f32::INFINITY, 1.0, 1.0),
        Rect::new(0.0, 0.0, f32::NAN, 1.0),
        Rect::new(0.0, 0.0, 1.0, f32::NEG_INFINITY),
        Rect::new(0.0, 0.0, 0.0, 1.0),
        Rect::new(0.0, 0.0, -1.0, 1.0),
        Rect::new(0.0, 0.0, 1.0, 0.0),
        Rect::new(0.0, 0.0, 1.0, -1.0),
    ];
    for b in bad_bounds {
        assert_eq!(
            DrawCommand::image_data(b, 1, 1, ok_rgba.clone()),
            Err("invalid image bounds")
        );
    }

    let valid_b = Rect::new(0.0, 0.0, 10.0, 10.0);
    assert_eq!(
        DrawCommand::image_data(valid_b, 0, 1, vec![]),
        Err("image dimensions must be > 0")
    );
    assert_eq!(
        DrawCommand::image_data(valid_b, 1, 0, vec![]),
        Err("image dimensions must be > 0")
    );
    assert_eq!(
        DrawCommand::image_data(valid_b, u32::MAX, u32::MAX, vec![]),
        Err("image buffer size overflow")
    );
    let one_b = Rect::new(0.0, 0.0, 1.0, 1.0);
    assert_eq!(
        DrawCommand::image_data(one_b, 1, 1, vec![0u8; 3]),
        Err("rgba length mismatch")
    );
    assert_eq!(
        DrawCommand::image_data(one_b, 1, 1, vec![0u8; 5]),
        Err("rgba length mismatch")
    );
    assert_eq!(
        DrawCommand::image_data(Rect::new(0.0, 0.0, 10.0, 1.0), 1, 1, ok_rgba.clone()),
        Err("image bounds must match pixel dimensions")
    );
    assert_eq!(
        DrawCommand::image_data(Rect::new(0.0, 0.0, 1.0, 10.0), 1, 1, ok_rgba),
        Err("image bounds must match pixel dimensions")
    );
    // Above 2^24, u32 -> f32 rounds 16_777_217 to 16_777_216.0; f64 comparison catches it.
    assert_eq!(
        DrawCommand::validate_image_data(
            Rect::new(0.0, 0.0, 16_777_216.0, 1.0),
            16_777_217,
            1,
            &[],
        ),
        Err("image bounds must match pixel dimensions")
    );
    assert_eq!(
        DrawCommand::validate_image_data(
            Rect::new(0.0, 0.0, 1.0, 16_777_216.0),
            1,
            16_777_217,
            &[],
        ),
        Err("image bounds must match pixel dimensions")
    );
    // Direct enum construction bypasses image_data(); validate_image_data catches it.
    assert_eq!(
        DrawCommand::validate_image_data(Rect::new(0.0, 0.0, 2.0, 2.0), 2, 2, &[0u8; 4]),
        Err("rgba length mismatch")
    );
}

#[test]
fn image_data_accepts_valid_rgba_and_preserves_fields() {
    let bounds = Rect::new(4.0, 8.0, 2.0, 2.0);
    let rgba: Vec<u8> = (0..16).collect();
    assert_eq!(
        DrawCommand::validate_image_data(bounds, 2, 2, &rgba),
        Ok((4.0, 8.0))
    );
    let cmd = DrawCommand::image_data(bounds, 2, 2, rgba.clone()).expect("valid 2x2");
    assert_eq!(
        cmd,
        DrawCommand::ImageData {
            bounds,
            width: 2,
            height: 2,
            rgba,
        }
    );
}
