use super::{AvgPool2d, Conv1d, GlobalAvgPool2d, MaxPool1d, MaxPool2d, Module, Tensor};

#[test]
fn pool_window_kernel_equals_input_length() {
    let y = MaxPool1d::new(3).forward(&Tensor::new(&[1.0, 5.0, 2.0], &[1, 1, 3]));
    assert_eq!((y.shape(), y.data()), (&[1, 1, 1][..], &[5.0][..]));
    let x2 = Tensor::new(&[1.0, 2.0, 6.0, 3.0, 4.0, 5.0], &[1, 1, 2, 3]);
    let y = MaxPool2d::with_options((2, 3), (1, 1)).forward(&x2);
    assert_eq!((y.shape(), y.data()), (&[1, 1, 1, 1][..], &[6.0][..]));
    let y = AvgPool2d::new(2).forward(&Tensor::new(&[1.0, 2.0, 3.0, 4.0], &[1, 1, 2, 2]));
    assert_eq!((y.shape(), y.data()), (&[1, 1, 1, 1][..], &[2.5][..]));
    let y = GlobalAvgPool2d::new().forward(&Tensor::new(&[3.0], &[1, 1, 1, 1]));
    assert_eq!((y.shape(), y.data()), (&[1, 1][..], &[3.0][..]));
}

#[test]
#[should_panic(expected = "MaxPool1d: input length 2 with padding 0, kernel 3")]
fn pool_window_maxpool1d_kernel_too_large() {
    let _ = MaxPool1d::new(3).forward(&Tensor::new(&[1.0, 2.0], &[1, 1, 2]));
}

#[test]
#[should_panic(expected = "MaxPool1d: input length 4 with padding 0, kernel 2 and stride 0")]
fn pool_window_maxpool1d_zero_stride() {
    let _ = MaxPool1d::with_stride(2, 0).forward(&Tensor::new(&[1.0; 4], &[1, 1, 4]));
}

#[test]
#[should_panic(expected = "MaxPool1d: input length 4 with padding 0, kernel 0")]
fn pool_window_maxpool1d_zero_kernel() {
    let _ = MaxPool1d::with_stride(0, 1).forward(&Tensor::new(&[1.0; 4], &[1, 1, 4]));
}

#[test]
#[should_panic(expected = "MaxPool2d height: input length 2 with padding 0, kernel 3")]
fn pool_window_maxpool2d_height_too_small() {
    let _ = MaxPool2d::new(3).forward(&Tensor::new(&[1.0; 6], &[1, 1, 2, 3]));
}

#[test]
#[should_panic(expected = "MaxPool2d width: input length 3 with padding 0, kernel 4")]
fn pool_window_maxpool2d_width_too_small() {
    let _ = MaxPool2d::with_options((2, 4), (1, 1)).forward(&Tensor::new(&[1.0; 6], &[1, 1, 2, 3]));
}

#[test]
#[should_panic(expected = "MaxPool2d width: input length 2 with padding 0, kernel 2 and stride 0")]
fn pool_window_maxpool2d_zero_stride() {
    let _ = MaxPool2d::with_options((2, 2), (1, 0)).forward(&Tensor::new(&[1.0; 4], &[1, 1, 2, 2]));
}

#[test]
#[should_panic(expected = "AvgPool2d height: input length 2 with padding 0, kernel 3")]
fn pool_window_avgpool2d_height_too_small() {
    let _ = AvgPool2d::new(3).forward(&Tensor::new(&[1.0; 6], &[1, 1, 2, 3]));
}

#[test]
#[should_panic(expected = "AvgPool2d width: input length 2 with padding 0, kernel 3")]
fn pool_window_avgpool2d_width_too_small() {
    let _ = AvgPool2d::new(3).forward(&Tensor::new(&[1.0; 6], &[1, 1, 3, 2]));
}

#[test]
#[should_panic(expected = "AvgPool2d height: input length 2 with padding 0, kernel 2 and stride 0")]
fn pool_window_avgpool2d_zero_stride() {
    let _ = AvgPool2d::with_stride(2, 0).forward(&Tensor::new(&[1.0; 4], &[1, 1, 2, 2]));
}

#[test]
#[should_panic(expected = "AvgPool2d height: input length 2 with padding 0, kernel 0")]
fn pool_window_avgpool2d_zero_kernel() {
    let _ = AvgPool2d::with_stride(0, 1).forward(&Tensor::new(&[1.0; 4], &[1, 1, 2, 2]));
}

#[test]
#[should_panic(expected = "GlobalAvgPool2d height: input length 0 with padding 0, kernel 0")]
fn pool_window_global_avgpool2d_empty_height() {
    let _ = GlobalAvgPool2d::new().forward(&Tensor::new(&[], &[1, 1, 0, 2]));
}

#[test]
#[should_panic(expected = "GlobalAvgPool2d width: input length 0 with padding 0, kernel 0")]
fn pool_window_global_avgpool2d_empty_width() {
    let _ = GlobalAvgPool2d::new().forward(&Tensor::new(&[], &[1, 1, 2, 0]));
}

#[test]
#[should_panic(expected = "do not fit")]
fn pool_window_conv1d_padding_overflow() {
    let conv = Conv1d::with_padding(1, 1, 3, 1 << (usize::BITS - 1));
    let _ = conv.forward(&Tensor::new(&[1.0; 3], &[1, 1, 3]));
}
