//! Pure-Rust 3D/CAD and glTF 2.0 (`.glb`, `.stl`, `.3mf`, `.step`, `.zip`) ingestion & baking.

pub mod anim;
pub mod archive;
pub mod bake_input;
pub mod glb;
pub(crate) mod math;
pub mod step;
pub mod stl;
pub mod threemf;
pub(crate) mod triangulate;

use crate::blob::sha256_hex;
use crate::cad::glb::{compute_vertex_normals, parse_glb, write_mesh_glb};
use crate::cad::math::{
    mat4_decompose_trs, mat4_from_trs, mat4_mul, quat_from_axis_angle, quat_normalize, v3_norm,
    v3_normalize,
};
use crate::model::{refuse, Refusal};
use std::collections::{BTreeMap, BTreeSet};
use std::f64::consts::FRAC_PI_2;
use std::path::Path;

/// Input CAD/3D format selector.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CadFormat {
    #[default]
    Auto,
    Glb,
    Stl,
    ThreeMf,
    Step,
    Zip,
}

impl CadFormat {
    /// Parse CLI format string (`auto|glb|stl|3mf|step|zip`).
    pub fn parse(s: &str) -> Result<Self, Refusal> {
        match s.to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "glb" => Ok(Self::Glb),
            "stl" => Ok(Self::Stl),
            "3mf" => Ok(Self::ThreeMf),
            "step" | "stp" => Ok(Self::Step),
            "zip" => Ok(Self::Zip),
            other => refuse("CAD-FORMAT", format!("unsupported format '{other}'")),
        }
    }
}

/// Physical unit override for imported CAD geometry.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum UnitsOverride {
    #[default]
    Auto,
    Mm,
    Cm,
    M,
    In,
}

impl UnitsOverride {
    /// Parse CLI unit override (`auto|mm|cm|m|in`).
    pub fn parse(s: &str) -> Result<Self, Refusal> {
        match s.to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "mm" => Ok(Self::Mm),
            "cm" => Ok(Self::Cm),
            "m" => Ok(Self::M),
            "in" => Ok(Self::In),
            other => refuse("CAD-FORMAT", format!("unsupported units '{other}'")),
        }
    }

    fn meters_per_unit(self) -> Option<f64> {
        match self {
            Self::Auto => None,
            Self::Mm => Some(0.001),
            Self::Cm => Some(0.01),
            Self::M => Some(1.0),
            Self::In => Some(0.0254),
        }
    }
}

/// Source up-axis override.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum UpAxis {
    #[default]
    Auto,
    Y,
    Z,
}

impl UpAxis {
    /// Parse CLI up-axis override (`auto|y|z`).
    pub fn parse(s: &str) -> Result<Self, Refusal> {
        match s.to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "y" | "+y" => Ok(Self::Y),
            "z" | "+z" => Ok(Self::Z),
            other => refuse("CAD-FORMAT", format!("unsupported up axis '{other}'")),
        }
    }
}

/// Multi-file `.zip` layout policy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ArchiveLayout {
    #[default]
    Auto,
    Plates,
    Grid,
    Native,
}

impl ArchiveLayout {
    /// Parse CLI archive layout (`auto|plates|grid|native`).
    pub fn parse(s: &str) -> Result<Self, Refusal> {
        match s.to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "plates" => Ok(Self::Plates),
            "grid" => Ok(Self::Grid),
            "native" => Ok(Self::Native),
            other => refuse("CAD-FORMAT", format!("unsupported layout '{other}'")),
        }
    }
}

/// Camera / assembly motion mode for CAD input baking.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum MotionMode {
    #[default]
    Auto,
    Clip,
    Turntable,
    Static,
    Exploded,
    ClipTurntable,
}

impl MotionMode {
    /// Parse CLI motion mode (`auto|clip|turntable|static|exploded|clip+turntable`).
    pub fn parse(s: &str) -> Result<Self, Refusal> {
        match s.to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "clip" => Ok(Self::Clip),
            "turntable" => Ok(Self::Turntable),
            "static" => Ok(Self::Static),
            "exploded" => Ok(Self::Exploded),
            "clip+turntable" => Ok(Self::ClipTurntable),
            other => refuse("CAD-FORMAT", format!("unsupported motion mode '{other}'")),
        }
    }
}

/// Options governing CAD/3D parsing and tessellation.
#[derive(Debug, Clone, PartialEq)]
pub struct ImportOptions {
    pub format: CadFormat,
    pub units: UnitsOverride,
    pub up: UpAxis,
    pub layout: ArchiveLayout,
    pub expand_qty: bool,
    pub chord_tol_mm: f64,
    pub angle_tol_deg: f64,
}

impl Default for ImportOptions {
    fn default() -> Self {
        Self {
            format: CadFormat::Auto,
            units: UnitsOverride::Auto,
            up: UpAxis::Auto,
            layout: ArchiveLayout::Auto,
            expand_qty: false,
            chord_tol_mm: 0.25,
            angle_tol_deg: 15.0,
        }
    }
}

/// Embedded PNG/JPEG texture carried inside a glTF 2.0 material.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EmbeddedTexture {
    pub mime_type: String,
    pub bytes: Vec<u8>,
}

/// PBR metallic-roughness material properties.
#[derive(Debug, Clone, PartialEq)]
pub struct PbrMaterial {
    pub name: String,
    pub base_color: [f32; 4],
    pub metallic: f32,
    pub roughness: f32,
    pub base_color_texture: Option<EmbeddedTexture>,
}

impl Default for PbrMaterial {
    fn default() -> Self {
        Self {
            name: "default".into(),
            base_color: [0.8, 0.8, 0.8, 1.0],
            metallic: 0.0,
            roughness: 0.6,
            base_color_texture: None,
        }
    }
}

/// Canonical triangle mesh ready for content-addressed `.glb` emission.
#[derive(Debug, Clone, PartialEq)]
pub struct CanonicalMesh {
    pub slug: String,
    pub positions: Vec<[f32; 3]>,
    pub normals: Vec<[f32; 3]>,
    pub texcoords: Option<Vec<[f32; 2]>>,
    pub indices: Vec<u32>,
    pub material: PbrMaterial,
}

/// Scene node / mesh instance in a [`CanonicalScene`].
#[derive(Debug, Clone, PartialEq)]
pub struct MeshInstance {
    pub id: String,
    pub name: String,
    pub mesh_index: Option<usize>,
    pub translation: [f64; 3],
    pub rotation: [f64; 4],
    pub scale: [f64; 3],
    pub color: [f64; 4],
    pub parent: Option<usize>,
}

/// glTF 2.0 animation interpolation mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AnimInterpolation {
    Linear,
    Step,
    CubicSpline,
}

impl AnimInterpolation {
    pub(crate) fn as_gltf_str(self) -> &'static str {
        match self {
            Self::Linear => "LINEAR",
            Self::Step => "STEP",
            Self::CubicSpline => "CUBICSPLINE",
        }
    }
}

/// glTF 2.0 animation channel target property.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AnimPath {
    Translation,
    Rotation,
    Scale,
}

impl AnimPath {
    pub(crate) fn as_gltf_str(self) -> &'static str {
        match self {
            Self::Translation => "translation",
            Self::Rotation => "rotation",
            Self::Scale => "scale",
        }
    }
}

/// Single glTF 2.0 animation channel.
#[derive(Debug, Clone, PartialEq)]
pub struct AnimChannel {
    pub target_node: usize,
    pub path: AnimPath,
    pub interpolation: AnimInterpolation,
    pub times: Vec<f32>,
    pub values: Vec<f32>,
}

/// Named animation clip composed of one or more [`AnimChannel`]s.
#[derive(Debug, Clone, PartialEq)]
pub struct AnimationClip {
    pub name: String,
    pub duration_s: f64,
    pub channels: Vec<AnimChannel>,
}

/// Canonical normalized 3D/CAD scene in `+Y`-up right-handed meters.
#[derive(Debug, Clone, PartialEq)]
pub struct CanonicalScene {
    pub name: String,
    pub meshes: Vec<CanonicalMesh>,
    pub instances: Vec<MeshInstance>,
    pub animations: Vec<AnimationClip>,
    pub source_units_m: f64,
    pub source_up_z: bool,
    pub warnings: Vec<String>,
}

/// Deduplicated content-addressed `.glb` asset produced by [`finalize_scene`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeduplicatedGlb {
    pub sha256: String,
    pub slug: String,
    pub rel_path: String,
    pub bytes: Vec<u8>,
}

/// Import a CAD/3D file from disk, detecting format from extension + magic bytes and running
/// the normalization & deduplication post-pass.
pub fn import_cad_path(
    path: &Path,
    opts: &ImportOptions,
) -> Result<(CanonicalScene, Vec<DeduplicatedGlb>), Refusal> {
    let bytes = std::fs::read(path).map_err(|e| Refusal {
        rule: "CAD-INVALID",
        detail: format!("failed to read input: {e}"),
    })?;
    let name = path.file_name().and_then(|s| s.to_str()).unwrap_or("input");
    import_cad_bytes(name, &bytes, opts)
}

/// Import a CAD/3D payload from memory with filename hint `name` (used for extension detection
/// and default slug).
pub fn import_cad_bytes(
    name: &str,
    bytes: &[u8],
    opts: &ImportOptions,
) -> Result<(CanonicalScene, Vec<DeduplicatedGlb>), Refusal> {
    let format = detect_format(name, bytes, opts.format)?;
    let stem = name
        .rsplit('/')
        .next()
        .unwrap_or(name)
        .rsplit_once('.')
        .map_or(name, |(s, _)| s);

    let mut scene = match format {
        CadFormat::Glb => parse_glb(stem, bytes)?,
        CadFormat::Stl => stl::parse_stl(stem, bytes)?,
        CadFormat::ThreeMf => threemf::parse_3mf(stem, bytes)?,
        CadFormat::Step => step::parse_step(stem, bytes, opts)?,
        CadFormat::Zip => archive::parse_zip_archive(stem, bytes, opts)?,
        CadFormat::Auto => unreachable!("detect_format never returns Auto"),
    };

    let glbs = finalize_scene(&mut scene, opts)?;
    Ok((scene, glbs))
}

/// Detect CAD format from extension + magic bytes, refusing extension/magic mismatches loudly.
pub fn detect_format(
    name: &str,
    bytes: &[u8],
    override_fmt: CadFormat,
) -> Result<CadFormat, Refusal> {
    if bytes.is_empty() {
        return refuse("CAD-INVALID", "input file is empty");
    }
    let ext = name
        .rsplit_once('.')
        .map(|(_, e)| e.to_ascii_lowercase())
        .unwrap_or_default();
    let magic_fmt = sniff_magic(bytes, &ext);
    let ext_fmt = ext_to_format(&ext, override_fmt)?;

    if override_fmt != CadFormat::Auto {
        // Mixed-format .zip disambiguation: a ZIP container with --format stl|3mf|step|glb
        // routes to the archive importer, which filters inner entries by opts.format.
        if magic_fmt == Some(CadFormat::Zip) {
            return Ok(CadFormat::Zip);
        }
        return validate_override(override_fmt, magic_fmt);
    }

    match (ext_fmt, magic_fmt) {
        (Some(e), Some(m)) if e == m => Ok(e),
        (Some(CadFormat::Zip), Some(CadFormat::ThreeMf)) => Ok(CadFormat::Zip),
        (Some(CadFormat::ThreeMf), Some(CadFormat::Zip)) => Ok(CadFormat::ThreeMf),
        (Some(e), Some(m)) => refuse(
            "CAD-FORMAT",
            format!("extension '.{ext}' ({e:?}) does not match magic bytes ({m:?})"),
        ),
        (Some(e), None) => Ok(e),
        (None, Some(m)) => Ok(m),
        (None, None) => refuse("CAD-FORMAT", "unable to determine CAD format from input"),
    }
}

fn ext_to_format(ext: &str, override_fmt: CadFormat) -> Result<Option<CadFormat>, Refusal> {
    match ext {
        "glb" => Ok(Some(CadFormat::Glb)),
        "stl" => Ok(Some(CadFormat::Stl)),
        "3mf" => Ok(Some(CadFormat::ThreeMf)),
        "step" | "stp" => Ok(Some(CadFormat::Step)),
        "zip" => Ok(Some(CadFormat::Zip)),
        "" => Ok(None),
        other if override_fmt == CadFormat::Auto => refuse(
            "CAD-FORMAT",
            format!("unsupported file extension '.{other}'"),
        ),
        _ => Ok(None),
    }
}

fn validate_override(
    override_fmt: CadFormat,
    magic_fmt: Option<CadFormat>,
) -> Result<CadFormat, Refusal> {
    let compatible = magic_fmt.is_none_or(|m| {
        m == override_fmt || (override_fmt == CadFormat::Zip && m == CadFormat::ThreeMf)
    });
    if !compatible {
        return refuse(
            "CAD-FORMAT",
            format!("magic bytes ({magic_fmt:?}) do not match --format {override_fmt:?}"),
        );
    }
    Ok(override_fmt)
}

fn sniff_magic(bytes: &[u8], ext: &str) -> Option<CadFormat> {
    if bytes.starts_with(b"glTF") {
        return Some(CadFormat::Glb);
    }
    if bytes.starts_with(b"PK\x03\x04") {
        return Some(if ext == "3mf" {
            CadFormat::ThreeMf
        } else {
            CadFormat::Zip
        });
    }
    let head = std::str::from_utf8(&bytes[..bytes.len().min(256)]).unwrap_or("");
    let trimmed = head.trim_start();
    if trimmed.starts_with("ISO-10303-21") {
        return Some(CadFormat::Step);
    }
    if trimmed.starts_with("solid") && head.contains("facet") {
        return Some(CadFormat::Stl);
    }
    is_exact_binary_stl(bytes).then_some(CadFormat::Stl)
}

fn is_exact_binary_stl(bytes: &[u8]) -> bool {
    if bytes.len() < 84 {
        return false;
    }
    let n_tri = u32::from_le_bytes(bytes[80..84].try_into().expect("4")) as usize;
    n_tri
        .checked_mul(50)
        .and_then(|n| n.checked_add(84))
        .is_some_and(|expected| expected == bytes.len())
}

/// Post-pass: finite check, unit/axis normalization, normal repair, content-hash deduplication,
/// and deterministic `R12`-safe entity ID assignment.
pub fn finalize_scene(
    scene: &mut CanonicalScene,
    opts: &ImportOptions,
) -> Result<Vec<DeduplicatedGlb>, Refusal> {
    validate_scene_finite(scene)?;
    normalize_units_and_axes(scene, opts);
    ensure_unit_normals(scene);
    let glbs = deduplicate_meshes(scene)?;
    assign_unique_entity_ids(scene);
    Ok(glbs)
}

fn validate_scene_finite(scene: &CanonicalScene) -> Result<(), Refusal> {
    for m in &scene.meshes {
        validate_mesh_finite(m)?;
    }
    for inst in &scene.instances {
        let ok = inst.translation.iter().all(|v| v.is_finite())
            && inst.rotation.iter().all(|v| v.is_finite())
            && inst.scale.iter().all(|v| v.is_finite())
            && inst.color.iter().all(|v| v.is_finite());
        if !ok {
            return refuse("R-write", format!("non-finite transform in {}", inst.name));
        }
    }
    Ok(())
}

fn validate_mesh_finite(m: &CanonicalMesh) -> Result<(), Refusal> {
    let mat_ok = m.material.base_color.iter().all(|v| v.is_finite())
        && m.material.metallic.is_finite()
        && m.material.roughness.is_finite();
    let geo_ok = m.positions.iter().flatten().all(|v| v.is_finite())
        && m.normals.iter().flatten().all(|v| v.is_finite())
        && m.texcoords
            .iter()
            .flatten()
            .flatten()
            .all(|v| v.is_finite());
    if !mat_ok || !geo_ok {
        return refuse(
            "R-write",
            format!("non-finite mesh or material data in {}", m.slug),
        );
    }
    Ok(())
}

fn normalize_units_and_axes(scene: &mut CanonicalScene, opts: &ImportOptions) {
    let scale = opts.units.meters_per_unit().unwrap_or(scene.source_units_m);
    let need_z_to_y = match opts.up {
        UpAxis::Auto => scene.source_up_z,
        UpAxis::Z => true,
        UpAxis::Y => false,
    };

    if (scale - 1.0).abs() <= 1e-12 && !need_z_to_y {
        return;
    }

    let rot = if need_z_to_y {
        quat_from_axis_angle([1.0, 0.0, 0.0], -FRAC_PI_2)
    } else {
        [0.0, 0.0, 0.0, 1.0]
    };

    if !scene.animations.is_empty() {
        // Wrap root nodes under a synthetic normalization parent so animated root channels
        // never overwrite the unit/axis transform and existing node indices remain stable.
        let norm_idx = scene.instances.len();
        for inst in &mut scene.instances {
            if inst.parent.is_none() {
                inst.parent = Some(norm_idx);
            }
        }
        scene.instances.push(MeshInstance {
            id: "axis_unit_root".into(),
            name: "axis_unit_root".into(),
            mesh_index: None,
            translation: [0.0, 0.0, 0.0],
            rotation: quat_normalize(rot),
            scale: [scale, scale, scale],
            color: [1.0, 1.0, 1.0, 1.0],
            parent: None,
        });
    } else {
        let norm_mat = mat4_from_trs([0.0, 0.0, 0.0], rot, [scale, scale, scale]);
        for inst in &mut scene.instances {
            if inst.parent.is_none() {
                let local = mat4_from_trs(inst.translation, inst.rotation, inst.scale);
                let combined = mat4_mul(&norm_mat, &local);
                let (t, r, s) = mat4_decompose_trs(&combined);
                inst.translation = t;
                inst.rotation = quat_normalize(r);
                inst.scale = s;
            }
        }
    }
    scene.source_units_m = 1.0;
    scene.source_up_z = false;
}

fn ensure_unit_normals(scene: &mut CanonicalScene) {
    for mesh in &mut scene.meshes {
        if mesh.normals.len() != mesh.positions.len() {
            mesh.normals = compute_vertex_normals(&mesh.positions, &mesh.indices);
            continue;
        }
        for n in &mut mesh.normals {
            let d = [f64::from(n[0]), f64::from(n[1]), f64::from(n[2])];
            let len = v3_norm(d);
            if (len - 1.0).abs() > 1e-3 || !len.is_finite() {
                let u = v3_normalize(d, [0.0, 1.0, 0.0]);
                *n = [u[0] as f32, u[1] as f32, u[2] as f32];
            }
        }
    }
}

fn deduplicate_meshes(scene: &mut CanonicalScene) -> Result<Vec<DeduplicatedGlb>, Refusal> {
    let mut sha_to_new_idx: BTreeMap<String, usize> = BTreeMap::new();
    let mut old_to_new: Vec<usize> = Vec::with_capacity(scene.meshes.len());
    let mut new_meshes: Vec<CanonicalMesh> = Vec::new();
    let mut glbs: Vec<DeduplicatedGlb> = Vec::new();

    for mesh in &scene.meshes {
        let mut canonical = mesh.clone();
        canonical.slug = "mesh".to_string();
        let bytes = write_mesh_glb(&canonical)?;
        let sha = sha256_hex(&bytes);
        let new_idx = if let Some(&existing) = sha_to_new_idx.get(&sha) {
            existing
        } else {
            let idx = new_meshes.len();
            let slug = sanitize_slug(&mesh.slug, idx);
            let rel_path = format!("assets/{}-{slug}.glb", &sha[..12]);
            sha_to_new_idx.insert(sha.clone(), idx);
            new_meshes.push(mesh.clone());
            glbs.push(DeduplicatedGlb {
                sha256: sha,
                slug,
                rel_path,
                bytes,
            });
            idx
        };
        old_to_new.push(new_idx);
    }

    scene.meshes = new_meshes;
    for inst in &mut scene.instances {
        if let Some(old_mi) = inst.mesh_index {
            inst.mesh_index = old_to_new.get(old_mi).copied();
        }
    }
    Ok(glbs)
}

fn assign_unique_entity_ids(scene: &mut CanonicalScene) {
    let mut seen: BTreeSet<String> = BTreeSet::new();
    for (idx, inst) in scene.instances.iter_mut().enumerate() {
        let base = sanitize_entity_id(&inst.id, idx);
        let mut candidate = base.clone();
        let mut suffix = 2usize;
        while !seen.insert(candidate.clone()) {
            candidate = format!("{base}_{suffix}");
            suffix += 1;
        }
        inst.id = candidate;
    }
}

/// Sanitize a mesh slug into a safe filename component (lowercase ASCII alphanumeric + `_` + `-`).
pub(crate) fn sanitize_slug(raw: &str, fallback_idx: usize) -> String {
    let mut out = String::with_capacity(raw.len());
    let mut last_sep = false;
    for ch in raw.chars() {
        if ch.is_ascii_alphanumeric() {
            out.push(ch.to_ascii_lowercase());
            last_sep = false;
        } else if (ch == '_' || ch == '-' || ch.is_ascii_whitespace())
            && !last_sep
            && !out.is_empty()
        {
            out.push('-');
            last_sep = true;
        }
    }
    let trimmed = out.trim_matches('-').to_string();
    if trimmed.is_empty() {
        format!("mesh-{fallback_idx}")
    } else if trimmed.len() > 48 {
        trimmed[..48].trim_end_matches('-').to_string()
    } else {
        trimmed
    }
}

/// Sanitize an entity id so it is non-empty, deterministic, and contains neither `.` nor `,` (R12).
pub(crate) fn sanitize_entity_id(raw: &str, fallback_idx: usize) -> String {
    let mut out = String::with_capacity(raw.len());
    for ch in raw.chars() {
        if ch.is_ascii_alphanumeric() || ch == '_' || ch == '-' {
            out.push(ch.to_ascii_lowercase());
        } else if (ch.is_ascii_whitespace() || ch == '.' || ch == ',' || ch == '/')
            && !out.ends_with('_')
            && !out.is_empty()
        {
            out.push('_');
        }
    }
    let trimmed = out.trim_matches('_').to_string();
    if trimmed.is_empty() {
        format!("part_{fallback_idx}")
    } else {
        trimmed
    }
}
