//! Pure `#![no_std]` SHA-256 and canonical `ScenePacketRef` state digest (`state_hash`).

use crate::packet::{PathOp, RgbaLinear, ScenePacketRef, Shape2d};
use core::num::Wrapping as W;

#[rustfmt::skip]
const K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3, 0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

/// Streaming `#![no_std]` SHA-256 hasher.
#[derive(Debug, Clone)]
pub struct Sha256([u32; 8], [u8; 64], usize, u64);

impl Default for Sha256 {
    fn default() -> Self {
        Self::new()
    }
}

impl Sha256 {
    /// Create a fresh SHA-256 state.
    #[rustfmt::skip]    pub const fn new() -> Self { Self([0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19], [0; 64], 0, 0) }
    /// Absorb bytes into the digest.
    pub fn update(&mut self, data: &[u8]) {
        self.3 = self.3.wrapping_add(data.len() as u64);
        for &b in data {
            self.1[self.2] = b;
            self.2 = (self.2 + 1) & 63;
            if self.2 == 0 {
                self.compress();
            }
        }
    }
    /// Pad and return the 32-byte big-endian SHA-256 digest.
    pub fn finalize(mut self) -> [u8; 32] {
        let bits = self.3.wrapping_mul(8).to_be_bytes();
        self.update(&[0x80]);
        while self.2 != 56 {
            self.update(&[0]);
        }
        self.1[56..64].copy_from_slice(&bits);
        self.compress();
        let mut out = [0u8; 32];
        for i in 0..8 {
            out[i * 4..i * 4 + 4].copy_from_slice(&self.0[i].to_be_bytes());
        }
        out
    }
    fn compress(&mut self) {
        let mut w = [W(0u32); 64];
        for (d, b) in w[..16].iter_mut().zip(self.1.chunks_exact(4)) {
            *d = W(u32::from_be_bytes([b[0], b[1], b[2], b[3]]));
        }
        for i in 16..64 {
            let (x, y) = (w[i - 15].0, w[i - 2].0);
            let s0 = W(x.rotate_right(7) ^ x.rotate_right(18) ^ (x >> 3));
            let s1 = W(y.rotate_right(17) ^ y.rotate_right(19) ^ (y >> 10));
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = self.0.map(W);
        for (i, &k) in K.iter().enumerate() {
            let s1 = W(e.0.rotate_right(6) ^ e.0.rotate_right(11) ^ e.0.rotate_right(25));
            let t1 = h + s1 + ((e & f) ^ ((!e) & g)) + W(k) + w[i];
            let s0 = W(a.0.rotate_right(2) ^ a.0.rotate_right(13) ^ a.0.rotate_right(22));
            let t2 = s0 + ((a & b) ^ (a & c) ^ (b & c));
            (a, b, c, d, e, f, g, h) = (t1 + t2, a, b, c, d + t1, e, f, g);
        }
        for (s, v) in self.0.iter_mut().zip([a, b, c, d, e, f, g, h]) {
            *s = s.wrapping_add(v.0);
        }
    }
    #[rustfmt::skip]    fn u(&mut self, xs: &[u32]) { for x in xs { self.update(&x.to_le_bytes()); } }
    #[rustfmt::skip]    fn f(&mut self, xs: &[f32]) { for &v in xs { self.u(&[if v == 0.0 { 0 } else { v.to_bits() }]); } }
    #[rustfmt::skip]    fn c(&mut self, c: RgbaLinear) { self.f(&[c.r, c.g, c.b, c.a]); }
    #[rustfmt::skip]    fn t(&mut self, t: u8, xs: &[f32]) { self.update(&[t]); self.f(xs); }
    #[rustfmt::skip]    fn s<T>(&mut self, xs: &[T], mut f: impl FnMut(&mut Self, &T)) { self.update(&(xs.len() as u64).to_le_bytes()); for x in xs { f(self, x); } }
}

/// Compute the deterministic 32-byte canonical SHA-256 digest of a [`ScenePacketRef`].
pub fn state_hash(p: &ScenePacketRef<'_>) -> [u8; 32] {
    let (mut h, r, c) = (Sha256::new(), &p.header, &p.camera);
    h.update(b"APR-SCENE-STATE-V1");
    h.update(r.scene_ir_version.semver.as_bytes());
    h.update(&r.scene_ir_version.schema_hash);
    h.update(&r.sim_sha);
    h.update(&r.scene_sha);
    for v in [r.frame_index, r.pts_90k, r.fps.num(), r.fps.den(), r.seed] {
        h.update(&v.to_le_bytes());
    }
    h.u(&[r.width, r.height]);
    h.u(&[r.kind as u32, u32::from(p.lighting_rig.0)]);
    h.f(&c.eye);
    h.f(&c.target);
    h.f(&c.up);
    h.f(&[c.fov_y_rad, c.near]);
    h.f(&[c.far, c.zoom]);
    h.s(p.instances_3d, |h, i| {
        h.u(&[i.mesh_id, i.material_id]);
        h.f(&i.transform);
        h.c(i.base_color);
        h.f(&[i.metallic, i.roughness]);
    });
    h.s(p.lights, |h, l| {
        h.t(l.kind as u8, &l.position);
        h.f(&l.direction);
        h.c(l.color);
        h.f(&[l.intensity]);
    });
    h.s(p.instances_2d, |h, i| {
        h.f(&[i.rect.x, i.rect.y, i.rect.w, i.rect.h]);
        match i.shape {
            Shape2d::Rect => h.t(0, &[]),
            Shape2d::RoundedRect { radius } => h.t(1, &[radius]),
            Shape2d::Circle => h.t(2, &[]),
            Shape2d::Line { x2, y2, stroke_px } => h.t(3, &[x2, y2, stroke_px]),
        }
        h.c(i.color);
        h.update(&i.z_order.to_le_bytes());
    });
    h.s(p.path_ops, |h, &op| match op {
        PathOp::MoveTo(x, y) => h.t(0, &[x, y]),
        PathOp::LineTo(x, y) => h.t(1, &[x, y]),
        PathOp::QuadTo(cx, cy, x, y) => h.t(2, &[cx, cy, x, y]),
        PathOp::Close => h.t(3, &[]),
    });
    h.s(p.path_batches, |h, b| {
        h.u(&[b.start_op, b.op_count, u32::from(b.fill_color.is_some())]);
        h.f(&[b.stroke_px]);
        h.c(b.stroke_color);
        h.c(b.fill_color.unwrap_or_default());
    });
    h.update(&(p.text_bytes.len() as u64).to_le_bytes());
    h.update(p.text_bytes);
    h.s(p.text_runs, |h, r| {
        h.f(&[r.x, r.y, r.size_px]);
        h.c(r.color);
        h.u(&[u32::from(r.monospace), r.text_offset, r.text_len]);
    });
    h.s(p.text_boxes, |h, b| h.f(&[b.x, b.y, b.w, b.h]));
    h.s(p.hud_layer, |h, i| {
        h.f(&[i.rect.x, i.rect.y, i.rect.w, i.rect.h, i.border_px]);
        h.c(i.bg_color);
        h.c(i.border_color);
        h.u(&[u32::from(i.label_run.is_some()), i.label_run.unwrap_or(0)]);
    });
    h.s(p.asset_table, |h, a| {
        h.u(&[a.kind as u32, a.id]);
        h.update(&a.glb_sha256);
    });
    h.finalize()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{packet::*, scene::SceneKind, time::Rational};

    #[rustfmt::skip] fn hdr() -> PacketHeader { PacketHeader { frame_index: 7, pts_90k: 21_000, width: 1920, height: 1080, kind: SceneKind::Gfx3d, state_hash: [0; 32], fps: Rational::new(30, 1).expect("30/1 is a valid rational"), seed: 42, sim_sha: [0x11; 32], scene_sha: [0x22; 32], scene_ir_version: crate::version::scene_ir_version() } }

    #[test]
    fn state_hash_is_deterministic_and_sensitive_to_one_ulp() {
        let mut h = Sha256::new();
        h.update(b"abc");
        assert_eq!(h.finalize(), *b"\xba\x78\x16\xbf\x8f\x01\xcf\xea\x41\x41\x40\xde\x5d\xae\x22\x23\xb0\x03\x61\xa3\x96\x17\x7a\x9c\xb4\x10\xff\x61\xf2\x00\x15\xad");
        let (mut a1, mut a2) = (ScenePacketArena::new(), ScenePacketArena::new());
        a1.push_text_box(Rect2d::new(1.0, -0.0, 10.0, 10.0));
        a2.push_text_box(Rect2d::new(1.0, 0.0, 10.0, 10.0));
        let (hdr, mut cam, rig) = (hdr(), CameraRig::default(), LightingRigId::THREE_POINT);
        let d1 = state_hash(&a1.finish(hdr, cam, rig));
        assert_eq!(d1, state_hash(&a2.finish(hdr, cam, rig)));
        cam.eye[0] = f32::from_bits(cam.eye[0].to_bits() + 1);
        assert_ne!(d1, state_hash(&a2.finish(hdr, cam, rig)));
    }

    #[test]
    fn forbid_unsafe_and_no_mul_add_or_arch_intrinsics() {
        const BAD: &str = "#[allow(unsafe_code)]\n.mul_add(\ncore::arch\nstd::arch";
        let scan = |s: &str| {
            let p = &s[..s.find("#[cfg(test)]").unwrap_or(s.len())];
            BAD.lines().find(|n| p.contains(n)).map_or(Ok(()), Err)
        };
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
        let lib = std::fs::read_to_string(dir.join("lib.rs")).expect("read src/lib.rs");
        assert!(lib
            .split("pub mod")
            .next()
            .is_some_and(|t| t.contains("#![forbid(unsafe_code)]")));
        for p in std::fs::read_dir(&dir)
            .expect("read src dir")
            .map(|e| e.expect("src dir entry").path())
        {
            if p.extension() == Some("rs".as_ref()) && p.file_name() != Some("tests.rs".as_ref()) {
                let src = std::fs::read_to_string(&p).expect("read src file");
                scan(&src).expect("no banned pattern in src");
            }
        }
        for b in ["x.mul_add(y, z)", "core::arch::", "#[allow(unsafe_code)]"] {
            assert!(scan(b).is_err());
        }
    }
}
