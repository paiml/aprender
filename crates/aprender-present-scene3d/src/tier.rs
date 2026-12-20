//! Total monotone render-tier fallback FSM (`contracts/present-scene3d-v1.yaml`).

/// Active rendering tier for 3D graph visualization.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RenderTier {
    /// Hardware-accelerated WebGPU instanced SDF spheres + edges.
    WebGpu,
    /// WebGL2 hardware-accelerated instanced SDF spheres + edges.
    WebGl2,
    /// Deterministic 2D Canvas projection fallback.
    Canvas2d,
    /// Zero-JS static SVG poster (absorbing terminal fallback).
    StaticSvg,
}

impl RenderTier {
    /// Canonical lowercase tier identifier for telemetry and DOM attributes.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::WebGpu => "webgpu",
            Self::WebGl2 => "webgl2",
            Self::Canvas2d => "canvas2d",
            Self::StaticSvg => "svg",
        }
    }

    /// Monotone quality rank (higher = richer GPU tier, 0 = absorbing `StaticSvg`).
    #[must_use]
    pub const fn rank(self) -> u8 {
        match self {
            Self::WebGpu => 3,
            Self::WebGl2 => 2,
            Self::Canvas2d => 1,
            Self::StaticSvg => 0,
        }
    }
}

/// Failure category that triggers a deterministic tier downgrade.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TierFailure {
    /// No GPU adapter or context available.
    AdapterUnavailable,
    /// GPU device lost at runtime.
    DeviceLost,
    /// Shader compilation or pipeline creation failed.
    ShaderCompileError,
    /// 2D canvas context unavailable.
    CanvasUnavailable,
}

/// Total, pure, monotone tier transition function: never upgrades and terminates at `StaticSvg`.
#[must_use]
pub const fn next_tier(current: RenderTier, failure: TierFailure) -> (RenderTier, &'static str) {
    match (current, failure) {
        (RenderTier::WebGpu, TierFailure::AdapterUnavailable) => {
            (RenderTier::WebGl2, "webgpu_adapter_unavailable")
        }
        (RenderTier::WebGpu, TierFailure::DeviceLost) => (RenderTier::WebGl2, "webgpu_device_lost"),
        (RenderTier::WebGpu, TierFailure::ShaderCompileError) => {
            (RenderTier::WebGl2, "webgpu_shader_compile_error")
        }
        (RenderTier::WebGpu, TierFailure::CanvasUnavailable) => {
            (RenderTier::StaticSvg, "canvas_unavailable")
        }
        (RenderTier::WebGl2, TierFailure::AdapterUnavailable) => {
            (RenderTier::Canvas2d, "webgl2_context_unavailable")
        }
        (RenderTier::WebGl2, TierFailure::DeviceLost) => {
            (RenderTier::Canvas2d, "webgl2_context_lost")
        }
        (RenderTier::WebGl2, TierFailure::ShaderCompileError) => {
            (RenderTier::Canvas2d, "webgl2_shader_compile_error")
        }
        (RenderTier::WebGl2, TierFailure::CanvasUnavailable) => {
            (RenderTier::StaticSvg, "canvas_unavailable")
        }
        (RenderTier::Canvas2d, _) => (RenderTier::StaticSvg, "canvas2d_unavailable"),
        (RenderTier::StaticSvg, _) => (RenderTier::StaticSvg, "static_svg_terminal"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn render_tier_fallback_monotone_and_absorbing() {
        let tiers = [
            RenderTier::WebGpu,
            RenderTier::WebGl2,
            RenderTier::Canvas2d,
            RenderTier::StaticSvg,
        ];
        let failures = [
            TierFailure::AdapterUnavailable,
            TierFailure::DeviceLost,
            TierFailure::ShaderCompileError,
            TierFailure::CanvasUnavailable,
        ];
        for t in tiers {
            for f in failures {
                let (next, reason) = next_tier(t, f);
                assert!(next.rank() <= t.rank(), "next_tier must never upgrade");
                assert!(!reason.is_empty(), "reason must be non-empty");
            }
        }
        let (t1, r1) = next_tier(RenderTier::WebGpu, TierFailure::DeviceLost);
        assert_eq!(t1, RenderTier::WebGl2);
        assert_eq!(r1, "webgpu_device_lost");
        let (t2, _) = next_tier(t1, TierFailure::DeviceLost);
        assert_eq!(t2, RenderTier::Canvas2d);
        let (t3, _) = next_tier(t2, TierFailure::CanvasUnavailable);
        assert_eq!(t3, RenderTier::StaticSvg);
        let (t4, _) = next_tier(t3, TierFailure::DeviceLost);
        assert_eq!(t4, RenderTier::StaticSvg);
    }
}
