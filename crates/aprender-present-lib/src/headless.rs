//! Headless wgpu renderer with a staging ring (SIM-001 PR 1b, R290g).
//!
//! Renders to an offscreen `Rgba8Unorm` texture with no surface and reads the
//! pixels back through a ring of `MAP_READ` staging buffers, so frame N+1 can
//! be encoded while frame N is still being mapped.
//!
//! The one thing that goes wrong in every readback path is the row stride:
//! `copy_texture_to_buffer` requires `bytes_per_row` to be a multiple of
//! [`COPY_BYTES_PER_ROW_ALIGNMENT`] (256), so any width whose `width * 4` is
//! not a multiple of 256 (1001 px = 4004 B, padded to 4096 B) comes back with
//! padding bytes at the end of every row. [`padded_bytes_per_row`] and
//! [`unpad_rows`] are the pure, GPU-free half of that contract.

use std::fmt;

/// wgpu's required `bytes_per_row` alignment for texture-to-buffer copies.
pub const COPY_BYTES_PER_ROW_ALIGNMENT: u32 = 256;
/// Bytes per pixel of the `Rgba8Unorm` target.
pub const BYTES_PER_PIXEL: u32 = 4;

/// Row stride (bytes) of a readback buffer for a `width`-pixel RGBA8 row.
#[must_use]
pub fn padded_bytes_per_row(width: u32) -> u32 {
    let unpadded = width * BYTES_PER_PIXEL;
    unpadded.div_ceil(COPY_BYTES_PER_ROW_ALIGNMENT) * COPY_BYTES_PER_ROW_ALIGNMENT
}

/// Strip the per-row padding from a mapped readback buffer.
///
/// Returns `None` if `padded` is not exactly `padded_bytes_per_row * height`.
#[must_use]
pub fn unpad_rows(padded: &[u8], width: u32, height: u32) -> Option<Vec<u8>> {
    let stride = padded_bytes_per_row(width) as usize;
    let row = (width * BYTES_PER_PIXEL) as usize;
    if padded.len() != stride * height as usize {
        return None;
    }
    let mut out = Vec::with_capacity(row * height as usize);
    for r in padded.chunks_exact(stride) {
        out.extend_from_slice(&r[..row]);
    }
    Some(out)
}

/// Errors from the headless renderer.
#[derive(Debug)]
pub enum HeadlessError {
    /// No adapter (including fallback/software) was found.
    NoAdapter(String),
    /// Device request failed.
    NoDevice(String),
    /// Buffer mapping failed.
    Map(String),
    /// Zero-sized frame or ring.
    BadSize,
    /// Every staging slot is in flight; collect one first.
    RingFull,
}

impl fmt::Display for HeadlessError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NoAdapter(m) => write!(f, "no wgpu adapter: {m}"),
            Self::NoDevice(m) => write!(f, "no wgpu device: {m}"),
            Self::Map(m) => write!(f, "readback map failed: {m}"),
            Self::BadSize => write!(f, "frame size and ring depth must be non-zero"),
            Self::RingFull => write!(f, "staging ring full: collect a frame first"),
        }
    }
}

impl std::error::Error for HeadlessError {}

/// A headless wgpu device plus an offscreen target and a staging ring.
pub struct HeadlessRenderer {
    /// GPU device.
    pub device: wgpu::Device,
    /// Command queue.
    pub queue: wgpu::Queue,
    /// Adapter description (recorded in provenance: R292e).
    pub adapter_info: wgpu::AdapterInfo,
    /// Offscreen colour target (`Rgba8Unorm`).
    pub target: wgpu::Texture,
    width: u32,
    height: u32,
    ring: Vec<wgpu::Buffer>,
    next: usize,
    inflight: std::collections::VecDeque<(
        usize,
        std::sync::mpsc::Receiver<Result<(), wgpu::BufferAsyncError>>,
    )>,
}

impl HeadlessRenderer {
    /// Target format of every headless frame.
    pub const FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;

    /// Create a renderer. `force_software` selects the fallback adapter
    /// (lavapipe on Linux), the only adapter whose output is bit-exact (R292e).
    ///
    /// # Errors
    /// Fails if no adapter or device is available, or on a zero size.
    pub fn new(
        width: u32,
        height: u32,
        ring_depth: usize,
        force_software: bool,
    ) -> Result<Self, HeadlessError> {
        if width == 0 || height == 0 || ring_depth == 0 {
            return Err(HeadlessError::BadSize);
        }
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor::default());
        let adapter =
            futures::executor::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                force_fallback_adapter: force_software,
                compatible_surface: None,
            }))
            .map_err(|e| HeadlessError::NoAdapter(e.to_string()))?;
        let adapter_info = adapter.get_info();
        let (device, queue) =
            futures::executor::block_on(adapter.request_device(&wgpu::DeviceDescriptor::default()))
                .map_err(|e| HeadlessError::NoDevice(e.to_string()))?;
        let target = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("headless-target"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: Self::FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let size = u64::from(padded_bytes_per_row(width)) * u64::from(height);
        let ring = (0..ring_depth)
            .map(|i| {
                device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some(&format!("staging-{i}")),
                    size,
                    usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                    mapped_at_creation: false,
                })
            })
            .collect();
        Ok(Self {
            device,
            queue,
            adapter_info,
            target,
            width,
            height,
            ring,
            next: 0,
            inflight: std::collections::VecDeque::new(),
        })
    }

    /// Frame width in pixels.
    #[must_use]
    pub fn width(&self) -> u32 {
        self.width
    }

    /// Frame height in pixels.
    #[must_use]
    pub fn height(&self) -> u32 {
        self.height
    }

    /// Ring depth (number of staging buffers).
    #[must_use]
    pub fn ring_depth(&self) -> usize {
        self.ring.len()
    }

    /// Frames submitted and not yet collected.
    #[must_use]
    pub fn in_flight(&self) -> usize {
        self.inflight.len()
    }

    /// Encode `draw`, copy the target into the next free ring slot and start
    /// mapping it. Does not wait: up to `ring_depth` frames may be in flight.
    /// Collect them in order with [`Self::collect_oldest`].
    ///
    /// # Errors
    /// Fails with [`HeadlessError::RingFull`] when every slot is in flight.
    pub fn submit(
        &mut self,
        draw: impl FnOnce(&wgpu::Device, &mut wgpu::CommandEncoder, &wgpu::TextureView),
    ) -> Result<(), HeadlessError> {
        if self.inflight.len() == self.ring.len() {
            return Err(HeadlessError::RingFull);
        }
        let slot = self.next;
        self.next = (self.next + 1) % self.ring.len();
        let view = self
            .target
            .create_view(&wgpu::TextureViewDescriptor::default());
        let mut enc = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("headless"),
            });
        draw(&self.device, &mut enc, &view);
        enc.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &self.target,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &self.ring[slot],
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(padded_bytes_per_row(self.width)),
                    rows_per_image: Some(self.height),
                },
            },
            wgpu::Extent3d {
                width: self.width,
                height: self.height,
                depth_or_array_layers: 1,
            },
        );
        self.queue.submit(Some(enc.finish()));
        let (tx, rx) = std::sync::mpsc::channel();
        self.ring[slot]
            .slice(..)
            .map_async(wgpu::MapMode::Read, move |r| {
                let _ = tx.send(r);
            });
        self.inflight.push_back((slot, rx));
        Ok(())
    }

    /// Wait for the oldest in-flight frame and return tightly packed RGBA8
    /// rows (stride `width * 4`). `Ok(None)` when nothing is in flight.
    ///
    /// # Errors
    /// Fails if the staging buffer cannot be mapped.
    pub fn collect_oldest(&mut self) -> Result<Option<Vec<u8>>, HeadlessError> {
        let Some((slot, rx)) = self.inflight.pop_front() else {
            return Ok(None);
        };
        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .map_err(|e| HeadlessError::Map(e.to_string()))?;
        rx.recv()
            .map_err(|e| HeadlessError::Map(e.to_string()))?
            .map_err(|e| HeadlessError::Map(e.to_string()))?;
        let buf = &self.ring[slot];
        let mapped = buf.slice(..).get_mapped_range();
        let out = unpad_rows(&mapped, self.width, self.height)
            .ok_or_else(|| HeadlessError::Map("readback size mismatch".into()))?;
        drop(mapped);
        buf.unmap();
        Ok(Some(out))
    }

    /// Synchronous convenience: drain nothing, submit one frame and collect it
    /// (frames already in flight are collected first and discarded).
    ///
    /// # Errors
    /// Fails if the staging buffer cannot be mapped.
    pub fn render_readback(
        &mut self,
        draw: impl FnOnce(&wgpu::Device, &mut wgpu::CommandEncoder, &wgpu::TextureView),
    ) -> Result<Vec<u8>, HeadlessError> {
        while self.in_flight() > 0 {
            self.collect_oldest()?;
        }
        self.submit(draw)?;
        self.collect_oldest()?.ok_or(HeadlessError::BadSize)
    }
}

/// WGSL that paints `r = x & 255, g = y & 255, b = (x ^ y) & 255, a = 255`:
/// every pixel is a function of its own coordinates, so a wrong stride shifts
/// rows and the readback no longer matches [`expected_coordinate_pixel`].
pub const COORD_SHADER: &str = r"
@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    var p = array<vec2<f32>, 3>(vec2(-1.0, -1.0), vec2(3.0, -1.0), vec2(-1.0, 3.0));
    return vec4(p[i], 0.0, 1.0);
}
@fragment fn fs(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let x = u32(pos.x);
    let y = u32(pos.y);
    return vec4(f32(x & 255u), f32(y & 255u), f32((x ^ y) & 255u), 255.0) / 255.0;
}
";

/// CPU model of [`COORD_SHADER`] for pixel `(x, y)`.
#[must_use]
pub fn expected_coordinate_pixel(x: u32, y: u32) -> [u8; 4] {
    [(x & 255) as u8, (y & 255) as u8, ((x ^ y) & 255) as u8, 255]
}

/// Draw callback that renders [`COORD_SHADER`] full-screen.
pub fn draw_coordinate_pattern(
    device: &wgpu::Device,
    enc: &mut wgpu::CommandEncoder,
    view: &wgpu::TextureView,
) {
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("coord"),
        source: wgpu::ShaderSource::Wgsl(COORD_SHADER.into()),
    });
    let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("coord"),
        layout: None,
        vertex: wgpu::VertexState {
            module: &module,
            entry_point: Some("vs"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            buffers: &[],
        },
        fragment: Some(wgpu::FragmentState {
            module: &module,
            entry_point: Some("fs"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            targets: &[Some(HeadlessRenderer::FORMAT.into())],
        }),
        primitive: wgpu::PrimitiveState::default(),
        depth_stencil: None,
        multisample: wgpu::MultisampleState::default(),
        multiview: None,
        cache: None,
    });
    let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some("coord"),
        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
            view,
            resolve_target: None,
            depth_slice: None,
            ops: wgpu::Operations {
                load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                store: wgpu::StoreOp::Store,
            },
        })],
        depth_stencil_attachment: None,
        timestamp_writes: None,
        occlusion_query_set: None,
    });
    pass.set_pipeline(&pipeline);
    pass.draw(0..3, 0..1);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stride_1001_is_padded_to_4096() {
        assert_eq!(1001 * 4, 4004);
        assert_eq!(padded_bytes_per_row(1001), 4096);
        assert_eq!(padded_bytes_per_row(64), 256);
        assert_eq!(padded_bytes_per_row(65), 512);
        assert_eq!(padded_bytes_per_row(1920), 7680);
    }

    #[test]
    fn unpad_1001x563_strips_padding_exactly() {
        let (w, h) = (1001u32, 563u32);
        let stride = padded_bytes_per_row(w) as usize;
        let mut padded = vec![0xEEu8; stride * h as usize];
        for y in 0..h {
            for x in 0..w {
                let o = y as usize * stride + x as usize * 4;
                padded[o..o + 4].copy_from_slice(&expected_coordinate_pixel(x, y));
            }
        }
        let tight = unpad_rows(&padded, w, h).expect("sized");
        assert_eq!(tight.len(), (w * h * 4) as usize);
        for y in 0..h {
            for x in 0..w {
                let o = (y * w + x) as usize * 4;
                assert_eq!(tight[o..o + 4], expected_coordinate_pixel(x, y));
            }
        }
        assert!(unpad_rows(&padded[1..], w, h).is_none());
    }

    #[test]
    fn zero_sizes_rejected() {
        assert!(matches!(
            HeadlessRenderer::new(0, 1, 1, false),
            Err(HeadlessError::BadSize)
        ));
        assert!(matches!(
            HeadlessRenderer::new(1, 1, 0, false),
            Err(HeadlessError::BadSize)
        ));
    }

    fn check_gpu(force_software: bool) {
        let (w, h) = (1001u32, 563u32);
        let mut r = match HeadlessRenderer::new(w, h, 3, force_software) {
            Ok(r) => r,
            Err(e) => {
                eprintln!("SKIP gpu(force_software={force_software}): {e}");
                return;
            }
        };
        // More frames than ring slots: every slot is reused after a map/unmap.
        for frame in 0..7 {
            let px = r
                .render_readback(draw_coordinate_pattern)
                .expect("readback");
            assert_eq!(px.len(), (w * h * 4) as usize, "frame {frame}");
            for &(x, y) in &[
                (0, 0),
                (1000, 0),
                (0, 562),
                (1000, 562),
                (500, 281),
                (255, 256),
            ] {
                let o = (y * w + x) as usize * 4;
                assert_eq!(
                    px[o..o + 4],
                    expected_coordinate_pixel(x, y),
                    "frame {frame} pixel ({x},{y}) on {}",
                    r.adapter_info.name
                );
            }
        }
    }

    #[test]
    fn ring_pipelines_in_order_and_reports_full() {
        let Ok(mut r) = HeadlessRenderer::new(1001, 563, 3, false) else {
            eprintln!("SKIP no adapter");
            return;
        };
        for _ in 0..3 {
            r.submit(draw_coordinate_pattern).expect("slot free");
        }
        assert_eq!(r.in_flight(), 3);
        assert!(matches!(
            r.submit(draw_coordinate_pattern),
            Err(HeadlessError::RingFull)
        ));
        for _ in 0..3 {
            let px = r.collect_oldest().expect("map").expect("frame");
            let o = (562 * 1001 + 1000) as usize * 4;
            assert_eq!(px[o..o + 4], expected_coordinate_pixel(1000, 562));
        }
        assert!(r.collect_oldest().expect("empty").is_none());
    }

    #[test]
    fn gpu_1001x563_readback_matches_cpu_model() {
        check_gpu(false);
    }

    #[test]
    fn software_1001x563_readback_matches_cpu_model() {
        check_gpu(true);
    }

    /// SIM-M1 numbers: `cargo test -p aprender-present-lib --features gpu --lib
    /// sim_m1 -- --ignored --nocapture` (env `SIM_M1_SOFTWARE=1` for lavapipe,
    /// `SIM_M1_FRAMES`, `SIM_M1_RING`). Prints one `SIM-M1` line.
    #[test]
    #[ignore = "measurement, run on demand"]
    fn sim_m1_numbers() {
        let env = |k: &str, d: u32| {
            std::env::var(k)
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(d)
        };
        let software = std::env::var("SIM_M1_SOFTWARE").is_ok();
        let (frames, ring) = (env("SIM_M1_FRAMES", 300), env("SIM_M1_RING", 3) as usize);
        let mut r = HeadlessRenderer::new(1001, 563, ring, software).expect("renderer");
        r.render_readback(draw_coordinate_pattern).expect("warmup");
        let t = std::time::Instant::now();
        for _ in 0..frames {
            if r.in_flight() == r.ring_depth() {
                r.collect_oldest().expect("collect");
            }
            r.submit(draw_coordinate_pattern).expect("submit");
        }
        while r.collect_oldest().expect("drain").is_some() {}
        let s = t.elapsed().as_secs_f64();
        let i = &r.adapter_info;
        println!(
            "SIM-M1 adapter=\"{}\" backend={:?} type={:?} 1001x563 ring={ring} frames={frames} profile={} ms_per_frame={:.3} fps={:.1}",
            i.name, i.backend, i.device_type,
            if cfg!(debug_assertions) { "debug" } else { "release" },
            s * 1000.0 / f64::from(frames), f64::from(frames) / s
        );
    }
}
