#[allow(clippy::wildcard_imports)]
use super::*;

impl MaxPool2d {
    /// Create a new `MaxPool2d` layer with square kernel.
    #[must_use]
    pub fn new(kernel_size: usize) -> Self {
        Self {
            kernel_h: kernel_size,
            kernel_w: kernel_size,
            stride_h: kernel_size,
            stride_w: kernel_size,
        }
    }

    /// Create `MaxPool2d` with custom stride.
    #[must_use]
    pub fn with_stride(kernel_size: usize, stride: usize) -> Self {
        Self {
            kernel_h: kernel_size,
            kernel_w: kernel_size,
            stride_h: stride,
            stride_w: stride,
        }
    }

    /// Create `MaxPool2d` with rectangular kernel and stride.
    #[must_use]
    pub fn with_options(kernel_size: (usize, usize), stride: (usize, usize)) -> Self {
        Self {
            kernel_h: kernel_size.0,
            kernel_w: kernel_size.1,
            stride_h: stride.0,
            stride_w: stride.1,
        }
    }
}

impl MaxPool2d {
    /// Compute max value over kernel window at a single output position.
    fn pool_kernel_max(
        &self,
        input_data: &[f32],
        n: usize,
        c: usize,
        oh: usize,
        ow: usize,
        channels: usize,
        in_h: usize,
        in_w: usize,
    ) -> f32 {
        let mut max_val = f32::NEG_INFINITY;
        for kh in 0..self.kernel_h {
            for kw in 0..self.kernel_w {
                let ih = oh * self.stride_h + kh;
                let iw = ow * self.stride_w + kw;
                let idx = n * channels * in_h * in_w + c * in_h * in_w + ih * in_w + iw;
                max_val = max_val.max(input_data[idx]);
            }
        }
        max_val
    }
}

impl Module for MaxPool2d {
    fn forward(&self, input: &Tensor) -> Tensor {
        assert_eq!(input.ndim(), 4, "MaxPool2d expects 4D input [N, C, H, W]");

        let shape = input.shape();
        let (batch_size, channels, in_h, in_w) = (shape[0], shape[1], shape[2], shape[3]);
        check_window("MaxPool2d height", in_h, 0, self.kernel_h, self.stride_h);
        check_window("MaxPool2d width", in_w, 0, self.kernel_w, self.stride_w);

        let out_h = (in_h - self.kernel_h) / self.stride_h + 1;
        let out_w = (in_w - self.kernel_w) / self.stride_w + 1;

        let mut output = vec![f32::NEG_INFINITY; batch_size * channels * out_h * out_w];
        let input_data = input.data();

        for n in 0..batch_size {
            for c in 0..channels {
                for oh in 0..out_h {
                    for ow in 0..out_w {
                        let max_val =
                            self.pool_kernel_max(input_data, n, c, oh, ow, channels, in_h, in_w);
                        let out_idx =
                            n * channels * out_h * out_w + c * out_h * out_w + oh * out_w + ow;
                        output[out_idx] = max_val;
                    }
                }
            }
        }

        let mut result = Tensor::new(&output, &[batch_size, channels, out_h, out_w]);

        // PMAT-913 / OBLIG-MAXPOOL2D-BACKWARD-GRAD-FLOW: route grad to argmax.
        super::record_single_input_backward(
            input,
            &mut result,
            std::sync::Arc::new(crate::autograd::grad_fn::MaxPool2dBackward {
                input: input.clone(),
                kernel_h: self.kernel_h,
                kernel_w: self.kernel_w,
                stride_h: self.stride_h,
                stride_w: self.stride_w,
            }),
        );

        result
    }
}

/// Average Pooling 2D.
///
/// Applies average pooling over a 2D input signal.
#[derive(Debug)]
pub struct AvgPool2d {
    kernel_h: usize,
    kernel_w: usize,
    stride_h: usize,
    stride_w: usize,
}

impl AvgPool2d {
    /// Create a new `AvgPool2d` layer with square kernel.
    #[must_use]
    pub fn new(kernel_size: usize) -> Self {
        Self {
            kernel_h: kernel_size,
            kernel_w: kernel_size,
            stride_h: kernel_size,
            stride_w: kernel_size,
        }
    }

    /// Create `AvgPool2d` with custom stride.
    #[must_use]
    pub fn with_stride(kernel_size: usize, stride: usize) -> Self {
        Self {
            kernel_h: kernel_size,
            kernel_w: kernel_size,
            stride_h: stride,
            stride_w: stride,
        }
    }
}

impl AvgPool2d {
    /// Compute sum over kernel window at a single output position.
    fn pool_kernel_sum(
        &self,
        input_data: &[f32],
        n: usize,
        c: usize,
        oh: usize,
        ow: usize,
        channels: usize,
        in_h: usize,
        in_w: usize,
    ) -> f32 {
        let mut sum = 0.0;
        for kh in 0..self.kernel_h {
            for kw in 0..self.kernel_w {
                let ih = oh * self.stride_h + kh;
                let iw = ow * self.stride_w + kw;
                let idx = n * channels * in_h * in_w + c * in_h * in_w + ih * in_w + iw;
                sum += input_data[idx];
            }
        }
        sum
    }
}

impl Module for AvgPool2d {
    fn forward(&self, input: &Tensor) -> Tensor {
        assert_eq!(input.ndim(), 4, "AvgPool2d expects 4D input [N, C, H, W]");

        let shape = input.shape();
        let (batch_size, channels, in_h, in_w) = (shape[0], shape[1], shape[2], shape[3]);
        check_window("AvgPool2d height", in_h, 0, self.kernel_h, self.stride_h);
        check_window("AvgPool2d width", in_w, 0, self.kernel_w, self.stride_w);

        let out_h = (in_h - self.kernel_h) / self.stride_h + 1;
        let out_w = (in_w - self.kernel_w) / self.stride_w + 1;

        let mut output = vec![0.0; batch_size * channels * out_h * out_w];
        let kernel_area = (self.kernel_h * self.kernel_w) as f32;
        let input_data = input.data();

        for n in 0..batch_size {
            for c in 0..channels {
                for oh in 0..out_h {
                    for ow in 0..out_w {
                        let sum =
                            self.pool_kernel_sum(input_data, n, c, oh, ow, channels, in_h, in_w);
                        let out_idx =
                            n * channels * out_h * out_w + c * out_h * out_w + oh * out_w + ow;
                        output[out_idx] = sum / kernel_area;
                    }
                }
            }
        }

        let mut result = Tensor::new(&output, &[batch_size, channels, out_h, out_w]);

        // PMAT-913 / OBLIG-AVGPOOL2D-BACKWARD-GRAD-FLOW: distribute grad/area.
        super::record_single_input_backward(
            input,
            &mut result,
            std::sync::Arc::new(crate::autograd::grad_fn::AvgPool2dBackward {
                input_shape: input.shape().to_vec(),
                kernel_h: self.kernel_h,
                kernel_w: self.kernel_w,
                stride_h: self.stride_h,
                stride_w: self.stride_w,
            }),
        );

        result
    }
}

/// Global Average Pooling 2D.
///
/// Pools over the entire spatial dimension, outputting one value per channel.
///
/// # Shape
///
/// - Input: `(N, C, H, W)`
/// - Output: `(N, C)`
#[derive(Debug, Default)]
pub struct GlobalAvgPool2d;

impl GlobalAvgPool2d {
    /// Create a new `GlobalAvgPool2d` layer.
    #[must_use]
    pub fn new() -> Self {
        Self
    }
}

impl Module for GlobalAvgPool2d {
    fn forward(&self, input: &Tensor) -> Tensor {
        assert_eq!(
            input.ndim(),
            4,
            "GlobalAvgPool2d expects 4D input [N, C, H, W]"
        );

        let shape = input.shape();
        let (batch_size, channels, h, w) = (shape[0], shape[1], shape[2], shape[3]);
        check_window("GlobalAvgPool2d height", h, 0, h, 1);
        check_window("GlobalAvgPool2d width", w, 0, w, 1);
        let spatial_size = (h * w) as f32;

        let mut output = vec![0.0; batch_size * channels];
        let input_data = input.data();

        for n in 0..batch_size {
            for c in 0..channels {
                let mut sum = 0.0;
                for i in 0..h {
                    for j in 0..w {
                        sum += input_data[n * channels * h * w + c * h * w + i * w + j];
                    }
                }
                output[n * channels + c] = sum / spatial_size;
            }
        }

        let mut result = Tensor::new(&output, &[batch_size, channels]);

        // PMAT-913 / OBLIG-GLOBALAVGPOOL2D-BACKWARD-GRAD-FLOW: spread grad/(H*W).
        super::record_single_input_backward(
            input,
            &mut result,
            std::sync::Arc::new(crate::autograd::grad_fn::GlobalAvgPool2dBackward {
                input_shape: input.shape().to_vec(),
            }),
        );

        result
    }
}

/// Flatten layer.
///
/// Flattens contiguous dimensions of a tensor.
///
/// # Shape
///
/// - Input: `(N, *dims)`
/// - Output: `(N, prod(dims))`
#[derive(Debug, Default)]
pub struct Flatten {
    start_dim: usize,
}

impl Flatten {
    /// Create a new Flatten layer.
    ///
    /// By default, flattens from dimension 1 onwards (preserving batch).
    #[must_use]
    pub fn new() -> Self {
        Self { start_dim: 1 }
    }

    /// Create Flatten with custom start dimension.
    #[must_use]
    pub fn from_dim(start_dim: usize) -> Self {
        Self { start_dim }
    }
}

impl Module for Flatten {
    fn forward(&self, input: &Tensor) -> Tensor {
        let shape = input.shape();

        if shape.len() <= self.start_dim + 1 {
            return input.clone();
        }

        let mut new_shape: Vec<usize> = shape[..self.start_dim].to_vec();
        let flattened_size: usize = shape[self.start_dim..].iter().product();
        new_shape.push(flattened_size);

        let mut result = Tensor::new(input.data(), &new_shape);

        // PMAT-913 / OBLIG-FLATTEN-BACKWARD-GRAD-FLOW: wire the autograd backward
        // (pure reshape) so gradient flows to the upstream tensor.
        super::record_single_input_backward(
            input,
            &mut result,
            std::sync::Arc::new(crate::autograd::grad_fn::FlattenBackward {
                input_shape: shape.to_vec(),
            }),
        );

        result
    }
}

#[cfg(test)]
#[path = "tests.rs"]
mod tests;
