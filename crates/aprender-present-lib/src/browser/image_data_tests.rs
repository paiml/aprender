use super::*;

#[derive(Default)]
struct RecordingSink {
    blits: Vec<(f64, f64, u32, u32, Vec<u8>)>,
    errors: Vec<String>,
    fail_blit: Option<String>,
}

impl ImageDataSink for RecordingSink {
    fn blit_rgba(
        &mut self,
        x: f64,
        y: f64,
        width: u32,
        height: u32,
        rgba: &[u8],
    ) -> Result<(), String> {
        if let Some(err) = &self.fail_blit {
            return Err(err.clone());
        }
        self.blits.push((x, y, width, height, rgba.to_vec()));
        Ok(())
    }

    fn report_error(&mut self, msg: &str) {
        self.errors.push(msg.to_string());
    }
}

#[test]
fn render_image_data_blits_valid_payload_with_zero_errors() {
    let mut sink = RecordingSink::default();
    let rgba = vec![10, 20, 30, 255, 40, 50, 60, 255];
    assert_eq!(
        render_image_data(&mut sink, Rect::new(3.0, 5.0, 2.0, 1.0), 2, 1, &rgba),
        Ok(())
    );
    assert_eq!(sink.blits, vec![(3.0, 5.0, 2, 1, rgba)]);
    assert!(sink.errors.is_empty());
}

#[test]
fn render_image_data_surfaces_validation_and_sink_errors_without_swallowing() {
    let mut sink = RecordingSink::default();
    let err = render_image_data(
        &mut sink,
        Rect::new(0.0, 0.0, 16_777_216.0, 1.0),
        16_777_217,
        1,
        &[],
    )
    .expect_err("2^24+1 mismatch must fail");
    assert!(err.contains("image bounds must match pixel dimensions"));
    assert!(sink.blits.is_empty());
    assert_eq!(sink.errors, vec![err]);

    let mut failing_sink = RecordingSink {
        fail_blit: Some("put_image_data failed".to_string()),
        ..RecordingSink::default()
    };
    let err2 = render_image_data(
        &mut failing_sink,
        Rect::new(1.0, 2.0, 1.0, 1.0),
        1,
        1,
        &[0, 0, 0, 255],
    )
    .expect_err("sink error must surface");
    assert_eq!(err2, "put_image_data failed");
    assert_eq!(failing_sink.errors, vec!["put_image_data failed"]);
}
