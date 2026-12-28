//! Binary and ASCII STL parser with strict byte-length validation and deterministic welding.

use crate::cad::math::{v3_cross, v3_normalize, v3_sub, QUAT_ID};
use crate::cad::{CanonicalMesh, CanonicalScene, MeshInstance, PbrMaterial};
use crate::model::{refuse, Refusal};
use std::collections::BTreeMap;

/// Parse a binary or ASCII `.stl` payload into a [`CanonicalScene`].
pub fn parse_stl(name: &str, bytes: &[u8]) -> Result<CanonicalScene, Refusal> {
    if bytes.is_empty() {
        return refuse("CAD-INVALID", "empty STL payload");
    }

    let tris = if is_ascii_stl(bytes) {
        parse_ascii_stl(bytes)?
    } else {
        parse_binary_stl(bytes)?
    };

    if tris.is_empty() {
        return refuse("CAD-INVALID", "STL contains zero triangles");
    }

    let mesh = weld_triangles(name, &tris)?;
    let color = [
        f64::from(mesh.material.base_color[0]),
        f64::from(mesh.material.base_color[1]),
        f64::from(mesh.material.base_color[2]),
        f64::from(mesh.material.base_color[3]),
    ];

    Ok(CanonicalScene {
        name: name.to_string(),
        meshes: vec![mesh],
        instances: vec![MeshInstance {
            id: name.to_string(),
            name: name.to_string(),
            mesh_index: Some(0),
            translation: [0.0, 0.0, 0.0],
            rotation: QUAT_ID,
            scale: [1.0, 1.0, 1.0],
            color,
            parent: None,
        }],
        animations: Vec::new(),
        source_units_m: 0.001, // STL convention: mm, Z-up
        source_up_z: true,
        warnings: Vec::new(),
    })
}

fn is_ascii_stl(bytes: &[u8]) -> bool {
    if matches_exact_binary_stl_len(bytes) {
        return has_ascii_stl_markers(bytes, true);
    }
    has_ascii_stl_markers(bytes, false)
}

fn matches_exact_binary_stl_len(bytes: &[u8]) -> bool {
    if bytes.len() < 84 {
        return false;
    }
    let n_tri = u32::from_le_bytes(bytes[80..84].try_into().expect("4")) as usize;
    n_tri
        .checked_mul(50)
        .and_then(|n| n.checked_add(84))
        .is_some_and(|expected| expected == bytes.len())
}

fn has_ascii_stl_markers(bytes: &[u8], require_endsolid: bool) -> bool {
    let Ok(s) = std::str::from_utf8(bytes) else {
        return false;
    };
    let trimmed = s.trim_start();
    trimmed.starts_with("solid")
        && trimmed.contains("facet")
        && (!require_endsolid || trimmed.contains("endsolid"))
}

struct StlTri {
    normal: [f32; 3],
    verts: [[f32; 3]; 3],
}

fn parse_binary_stl(bytes: &[u8]) -> Result<Vec<StlTri>, Refusal> {
    if bytes.len() < 84 {
        return refuse("CAD-INVALID", "binary STL shorter than 84-byte header");
    }
    let n_tri = u32::from_le_bytes(bytes[80..84].try_into().expect("4")) as usize;
    let expected = n_tri
        .checked_mul(50)
        .and_then(|n| n.checked_add(84))
        .ok_or_else(|| Refusal {
            rule: "CAD-INVALID",
            detail: "binary STL triangle count overflow".into(),
        })?;
    if bytes.len() != expected {
        return refuse(
            "CAD-INVALID",
            format!(
                "binary STL byte length {} != expected 84 + 50*{} ({expected})",
                bytes.len(),
                n_tri
            ),
        );
    }

    let mut tris = Vec::with_capacity(n_tri);
    for i in 0..n_tri {
        let off = 84 + i * 50;
        let normal = read_f32_3(&bytes[off..off + 12])?;
        let v0 = read_f32_3(&bytes[off + 12..off + 24])?;
        let v1 = read_f32_3(&bytes[off + 24..off + 36])?;
        let v2 = read_f32_3(&bytes[off + 36..off + 48])?;
        tris.push(StlTri {
            normal,
            verts: [v0, v1, v2],
        });
    }
    Ok(tris)
}

fn read_f32_3(b: &[u8]) -> Result<[f32; 3], Refusal> {
    let x = f32::from_le_bytes(b[0..4].try_into().expect("4"));
    let y = f32::from_le_bytes(b[4..8].try_into().expect("4"));
    let z = f32::from_le_bytes(b[8..12].try_into().expect("4"));
    if !x.is_finite() || !y.is_finite() || !z.is_finite() {
        return refuse("R-write", "non-finite float in binary STL");
    }
    Ok([x, y, z])
}

struct AsciiStlState {
    tris: Vec<StlTri>,
    cur_normal: [f32; 3],
    cur_verts: Vec<[f32; 3]>,
    seen_endsolid: bool,
}

fn parse_ascii_stl(bytes: &[u8]) -> Result<Vec<StlTri>, Refusal> {
    let text = std::str::from_utf8(bytes).map_err(|_| Refusal {
        rule: "CAD-INVALID",
        detail: "invalid UTF-8 in ASCII STL".into(),
    })?;
    let mut state = AsciiStlState {
        tris: Vec::new(),
        cur_normal: [0.0; 3],
        cur_verts: Vec::with_capacity(3),
        seen_endsolid: false,
    };
    for raw_line in text.lines() {
        handle_ascii_stl_line(raw_line.trim(), &mut state)?;
    }
    if !state.seen_endsolid {
        return refuse("CAD-INVALID", "truncated ASCII STL missing endsolid");
    }
    Ok(state.tris)
}

fn handle_ascii_stl_line(line: &str, state: &mut AsciiStlState) -> Result<(), Refusal> {
    let mut parts = line.split_whitespace();
    let Some(kw) = parts.next() else {
        return Ok(());
    };
    if kw.eq_ignore_ascii_case("facet") {
        let nkw = parts.next().ok_or_else(|| Refusal {
            rule: "CAD-INVALID",
            detail: "truncated facet line in ASCII STL".into(),
        })?;
        if !nkw.eq_ignore_ascii_case("normal") {
            return refuse("CAD-INVALID", "expected 'facet normal' in ASCII STL");
        }
        state.cur_normal = parse_ascii_vec3(&mut parts)?;
        state.cur_verts.clear();
    } else if kw.eq_ignore_ascii_case("vertex") {
        state.cur_verts.push(parse_ascii_vec3(&mut parts)?);
    } else if kw.eq_ignore_ascii_case("endfacet") {
        if state.cur_verts.len() != 3 {
            return refuse("CAD-INVALID", "ASCII STL facet without 3 vertices");
        }
        state.tris.push(StlTri {
            normal: state.cur_normal,
            verts: [state.cur_verts[0], state.cur_verts[1], state.cur_verts[2]],
        });
        state.cur_verts.clear();
    } else if kw.eq_ignore_ascii_case("endsolid") {
        state.seen_endsolid = true;
    }
    Ok(())
}

fn parse_ascii_vec3<'a>(parts: &mut impl Iterator<Item = &'a str>) -> Result<[f32; 3], Refusal> {
    let mut out = [0.0_f32; 3];
    for slot in &mut out {
        let tok = parts.next().ok_or_else(|| Refusal {
            rule: "CAD-INVALID",
            detail: "missing coordinate in ASCII STL".into(),
        })?;
        let v: f32 = tok.parse().map_err(|_| Refusal {
            rule: "CAD-INVALID",
            detail: format!("invalid float '{tok}' in ASCII STL"),
        })?;
        if !v.is_finite() {
            return refuse("R-write", "non-finite float in ASCII STL");
        }
        *slot = v;
    }
    Ok(out)
}

#[inline]
fn f32_canonical_bits(v: f32) -> u32 {
    if v == 0.0 {
        0.0_f32.to_bits()
    } else {
        v.to_bits()
    }
}

fn recover_unit_normal(tri: &StlTri) -> [f32; 3] {
    let p0 = [
        f64::from(tri.verts[0][0]),
        f64::from(tri.verts[0][1]),
        f64::from(tri.verts[0][2]),
    ];
    let p1 = [
        f64::from(tri.verts[1][0]),
        f64::from(tri.verts[1][1]),
        f64::from(tri.verts[1][2]),
    ];
    let p2 = [
        f64::from(tri.verts[2][0]),
        f64::from(tri.verts[2][1]),
        f64::from(tri.verts[2][2]),
    ];
    let geo = v3_cross(v3_sub(p1, p0), v3_sub(p2, p0));
    let geo_len = (geo[0] * geo[0] + geo[1] * geo[1] + geo[2] * geo[2]).sqrt();
    if geo_len > 1e-12 {
        let u = [geo[0] / geo_len, geo[1] / geo_len, geo[2] / geo_len];
        return [u[0] as f32, u[1] as f32, u[2] as f32];
    }
    let fnrm = [
        f64::from(tri.normal[0]),
        f64::from(tri.normal[1]),
        f64::from(tri.normal[2]),
    ];
    let u = v3_normalize(fnrm, [0.0, 0.0, 1.0]);
    [u[0] as f32, u[1] as f32, u[2] as f32]
}

fn weld_triangles(name: &str, tris: &[StlTri]) -> Result<CanonicalMesh, Refusal> {
    let mut map: BTreeMap<[u32; 6], u32> = BTreeMap::new();
    let mut positions = Vec::new();
    let mut normals = Vec::new();
    let mut indices = Vec::with_capacity(tris.len() * 3);

    for tri in tris {
        let n = recover_unit_normal(tri);
        let nb = [
            f32_canonical_bits(n[0]),
            f32_canonical_bits(n[1]),
            f32_canonical_bits(n[2]),
        ];
        for v in tri.verts {
            let key = [
                f32_canonical_bits(v[0]),
                f32_canonical_bits(v[1]),
                f32_canonical_bits(v[2]),
                nb[0],
                nb[1],
                nb[2],
            ];
            let idx = if let Some(&existing) = map.get(&key) {
                existing
            } else {
                let next = u32::try_from(positions.len()).map_err(|_| Refusal {
                    rule: "CAD-INVALID",
                    detail: "STL vertex count exceeds u32".into(),
                })?;
                positions.push(v);
                normals.push(n);
                map.insert(key, next);
                next
            };
            indices.push(idx);
        }
    }

    Ok(CanonicalMesh {
        slug: name.to_string(),
        positions,
        normals,
        texcoords: None,
        indices,
        material: PbrMaterial::default(),
    })
}
