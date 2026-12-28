//! Fail-closed `.zip` CAD archive importer (multi-STL, multi-3MF plates, STEP/GLB bundles).

use crate::cad::math::{mat4_decompose_trs, mat4_from_trs, mat4_mul, mat4_transform_point, Aabb};
use crate::cad::{
    glb::parse_glb, step::parse_step, stl::parse_stl, threemf::parse_3mf, ArchiveLayout, CadFormat,
    CanonicalScene, ImportOptions,
};
use crate::model::{refuse, Refusal};
use std::collections::BTreeSet;
use std::io::{Cursor, Read};

const MAX_ZIP_ENTRIES: usize = 256;
const MAX_ZIP_UNCOMPRESSED_BYTES: usize = 256 * 1024 * 1024;
const PLATE_GAP_MM: f64 = 20.0;
const GRID_GAP_MM: f64 = 15.0;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum EntryKind {
    Stl,
    ThreeMf,
    Step,
    Glb,
}

struct ZipEntryData {
    name: String,
    kind: EntryKind,
    bytes: Vec<u8>,
}

/// Parse a `.zip` archive of CAD files into a single merged [`CanonicalScene`].
pub fn parse_zip_archive(
    archive_name: &str,
    bytes: &[u8],
    opts: &ImportOptions,
) -> Result<CanonicalScene, Refusal> {
    let entries = extract_validated_entries(bytes, opts.format)?;
    if entries.is_empty() {
        return refuse(
            "CAD-INVALID",
            "ZIP archive contains no supported CAD entries",
        );
    }

    let kinds: BTreeSet<EntryKind> = entries.iter().map(|e| e.kind).collect();
    let active_kind = resolve_active_kind(&kinds, opts.format)?;
    let filtered: Vec<ZipEntryData> = entries
        .into_iter()
        .filter(|e| e.kind == active_kind)
        .collect();

    let mut sub_scenes = Vec::with_capacity(filtered.len());
    for entry in &filtered {
        let stem = entry_stem(&entry.name);
        let mut sc = match entry.kind {
            EntryKind::Stl => parse_stl(&stem, &entry.bytes)?,
            EntryKind::ThreeMf => parse_3mf(&stem, &entry.bytes)?,
            EntryKind::Step => parse_step(&stem, &entry.bytes, opts)?,
            EntryKind::Glb => parse_glb(&stem, &entry.bytes)?,
        };
        if entry.kind == EntryKind::Stl && opts.expand_qty {
            expand_stl_qty(&mut sc, &stem);
        }
        sub_scenes.push(sc);
    }

    let layout = match opts.layout {
        ArchiveLayout::Auto => match active_kind {
            EntryKind::ThreeMf if sub_scenes.len() > 1 => ArchiveLayout::Plates,
            EntryKind::Stl if sub_scenes.len() > 1 || opts.expand_qty => ArchiveLayout::Grid,
            _ => ArchiveLayout::Native,
        },
        explicit => explicit,
    };

    Ok(merge_sub_scenes(archive_name, sub_scenes, layout))
}

fn extract_validated_entries(
    bytes: &[u8],
    format_override: CadFormat,
) -> Result<Vec<ZipEntryData>, Refusal> {
    let mut archive = zip::ZipArchive::new(Cursor::new(bytes)).map_err(|e| Refusal {
        rule: "CAD-INVALID",
        detail: format!("invalid ZIP archive: {e}"),
    })?;

    if archive.len() > MAX_ZIP_ENTRIES {
        return refuse(
            "CAD-INVALID",
            format!("ZIP exceeds {MAX_ZIP_ENTRIES} entries ({})", archive.len()),
        );
    }

    let mut total_bytes: usize = 0;
    let mut out = Vec::new();

    for i in 0..archive.len() {
        let mut file = archive.by_index(i).map_err(|e| Refusal {
            rule: "CAD-INVALID",
            detail: format!("ZIP entry read error: {e}"),
        })?;
        if let Some(entry) = read_zip_entry(&mut file, format_override, &mut total_bytes)? {
            out.push(entry);
        }
    }

    out.sort_by(|a, b| a.name.cmp(&b.name));
    Ok(out)
}

fn read_zip_entry(
    file: &mut zip::read::ZipFile<'_, Cursor<&[u8]>>,
    format_override: CadFormat,
    total_bytes: &mut usize,
) -> Result<Option<ZipEntryData>, Refusal> {
    let name = file
        .name()
        .map_err(|e| Refusal {
            rule: "CAD-INVALID",
            detail: format!("ZIP entry name error: {e}"),
        })?
        .into_owned();
    validate_zip_entry_path(&name)?;
    if file.is_dir() || name.starts_with("__MACOSX/") || name.contains("/__MACOSX/") {
        return Ok(None);
    }
    let lower = name.to_ascii_lowercase();
    if lower.ends_with(".zip") {
        return refuse("CAD-UNSUPPORTED", format!("nested .zip refused: {name}"));
    }
    let Some(kind) = classify_entry_ext(&lower) else {
        return Ok(None);
    };
    if !matches_override(kind, format_override) {
        return Ok(None);
    }
    let bytes = inflate_bounded(file, &name, total_bytes)?;
    Ok(Some(ZipEntryData { name, kind, bytes }))
}

fn inflate_bounded(
    file: &mut zip::read::ZipFile<'_, Cursor<&[u8]>>,
    name: &str,
    total_bytes: &mut usize,
) -> Result<Vec<u8>, Refusal> {
    let remaining = MAX_ZIP_UNCOMPRESSED_BYTES.saturating_sub(*total_bytes);
    let mut buf = Vec::new();
    file.by_ref()
        .take((remaining + 1) as u64)
        .read_to_end(&mut buf)
        .map_err(|e| Refusal {
            rule: "CAD-INVALID",
            detail: format!("ZIP inflate error on {name}: {e}"),
        })?;
    *total_bytes = total_bytes.saturating_add(buf.len());
    if *total_bytes > MAX_ZIP_UNCOMPRESSED_BYTES {
        return refuse(
            "CAD-INVALID",
            "ZIP uncompressed payload exceeds 256 MiB limit",
        );
    }
    Ok(buf)
}

fn validate_zip_entry_path(name: &str) -> Result<(), Refusal> {
    if name.starts_with('/')
        || name.starts_with('\\')
        || name.contains('\\')
        || name.contains(':')
        || name.chars().any(char::is_control)
    {
        return refuse("F-16", format!("zip-slip path refused: {name}"));
    }
    for comp in name.split('/') {
        let trimmed = comp.trim_end_matches([' ', '.']);
        let dot_only = !comp.is_empty() && trimmed.is_empty();
        if comp == ".." || dot_only {
            return refuse("F-16", format!("zip-slip path component refused: {name}"));
        }
    }
    Ok(())
}

fn classify_entry_ext(lower: &str) -> Option<EntryKind> {
    if lower.ends_with(".stl") {
        Some(EntryKind::Stl)
    } else if lower.ends_with(".3mf") {
        Some(EntryKind::ThreeMf)
    } else if lower.ends_with(".step") || lower.ends_with(".stp") {
        Some(EntryKind::Step)
    } else if lower.ends_with(".glb") {
        Some(EntryKind::Glb)
    } else {
        None
    }
}

fn matches_override(kind: EntryKind, override_fmt: CadFormat) -> bool {
    match override_fmt {
        CadFormat::Auto | CadFormat::Zip => true,
        CadFormat::Stl => kind == EntryKind::Stl,
        CadFormat::ThreeMf => kind == EntryKind::ThreeMf,
        CadFormat::Step => kind == EntryKind::Step,
        CadFormat::Glb => kind == EntryKind::Glb,
    }
}

fn resolve_active_kind(
    kinds: &BTreeSet<EntryKind>,
    override_fmt: CadFormat,
) -> Result<EntryKind, Refusal> {
    if kinds.len() == 1 {
        return Ok(*kinds.iter().next().expect("len == 1"));
    }
    match override_fmt {
        CadFormat::Stl if kinds.contains(&EntryKind::Stl) => Ok(EntryKind::Stl),
        CadFormat::ThreeMf if kinds.contains(&EntryKind::ThreeMf) => Ok(EntryKind::ThreeMf),
        CadFormat::Step if kinds.contains(&EntryKind::Step) => Ok(EntryKind::Step),
        CadFormat::Glb if kinds.contains(&EntryKind::Glb) => Ok(EntryKind::Glb),
        _ => refuse(
            "CAD-FORMAT",
            "ZIP contains mixed CAD formats; pass --format to disambiguate",
        ),
    }
}

fn entry_stem(path: &str) -> String {
    let fname = path.rsplit('/').next().unwrap_or(path);
    fname
        .rsplit_once('.')
        .map_or(fname, |(stem, _)| stem)
        .to_string()
}

/// Parse trailing `-xN` quantity suffix (e.g. `3-wheel-x4` -> `4`) and replicate instances.
fn expand_stl_qty(scene: &mut CanonicalScene, stem: &str) {
    let Some(qty) = parse_qty_suffix(stem) else {
        return;
    };
    if qty <= 1 || scene.instances.len() != 1 {
        return;
    }
    let proto = scene.instances[0].clone();
    scene.instances[0].id = format!("{}_1", proto.id);
    for k in 2..=qty {
        let mut dup = proto.clone();
        dup.id = format!("{}_{k}", proto.id);
        dup.name = format!("{}_{k}", proto.name);
        scene.instances.push(dup);
    }
}

fn parse_qty_suffix(stem: &str) -> Option<usize> {
    let lower = stem.to_ascii_lowercase();
    let (_, tail) = lower.rsplit_once("-x")?;
    if tail.is_empty() || !tail.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    tail.parse::<usize>()
        .ok()
        .filter(|&n| (1..=256).contains(&n))
}

fn scene_aabb(sc: &CanonicalScene) -> Aabb {
    let mut aabb = Aabb::empty();
    for inst in &sc.instances {
        let Some(mi) = inst.mesh_index else {
            continue;
        };
        let Some(mesh) = sc.meshes.get(mi) else {
            continue;
        };
        let m = mat4_from_trs(inst.translation, inst.rotation, inst.scale);
        for &p in &mesh.positions {
            let wp = mat4_transform_point(&m, [f64::from(p[0]), f64::from(p[1]), f64::from(p[2])]);
            aabb.include(wp);
        }
    }
    aabb
}

fn normalize_sub_scene_to_meters(sc: &mut CanonicalScene) {
    let s = sc.source_units_m;
    if (s - 1.0).abs() <= 1e-12 {
        return;
    }
    let scale_mat = mat4_from_trs([0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0], [s, s, s]);
    for inst in &mut sc.instances {
        if inst.parent.is_none() {
            let local = mat4_from_trs(inst.translation, inst.rotation, inst.scale);
            let combined = mat4_mul(&scale_mat, &local);
            let (t, r, sc_v) = mat4_decompose_trs(&combined);
            inst.translation = t;
            inst.rotation = r;
            inst.scale = sc_v;
        }
    }
    sc.source_units_m = 1.0;
}

fn merge_sub_scenes(
    archive_name: &str,
    mut sub_scenes: Vec<CanonicalScene>,
    layout: ArchiveLayout,
) -> CanonicalScene {
    let source_up_z = sub_scenes.first().map_or(true, |s| s.source_up_z);
    for sc in &mut sub_scenes {
        normalize_sub_scene_to_meters(sc);
    }
    let mut meshes = Vec::new();
    let mut instances = Vec::new();

    match layout {
        ArchiveLayout::Plates => {
            layout_plates(
                sub_scenes,
                PLATE_GAP_MM * 0.001,
                &mut meshes,
                &mut instances,
            );
        }
        ArchiveLayout::Grid => {
            layout_grid(
                sub_scenes,
                GRID_GAP_MM * 0.001,
                source_up_z,
                &mut meshes,
                &mut instances,
            );
        }
        ArchiveLayout::Native | ArchiveLayout::Auto => {
            for sc in sub_scenes {
                append_scene(sc, [0.0, 0.0, 0.0], &mut meshes, &mut instances);
            }
        }
    }

    CanonicalScene {
        name: archive_name.to_string(),
        meshes,
        instances,
        animations: Vec::new(),
        source_units_m: 1.0,
        source_up_z,
        warnings: Vec::new(),
    }
}

fn layout_plates(
    sub_scenes: Vec<CanonicalScene>,
    gap_plate: f64,
    meshes: &mut Vec<crate::cad::CanonicalMesh>,
    instances: &mut Vec<crate::cad::MeshInstance>,
) {
    let mut cursor_x = 0.0_f64;
    for (pi, sc) in sub_scenes.into_iter().enumerate() {
        let aabb = scene_aabb(&sc);
        let shift_x = if pi == 0 || aabb.is_empty() {
            0.0
        } else {
            cursor_x - aabb.min[0]
        };
        if !aabb.is_empty() {
            cursor_x = (aabb.max[0] + shift_x) + gap_plate;
        }
        append_scene(sc, [shift_x, 0.0, 0.0], meshes, instances);
    }
}

fn layout_grid(
    sub_scenes: Vec<CanonicalScene>,
    gap_grid: f64,
    source_up_z: bool,
    meshes: &mut Vec<crate::cad::CanonicalMesh>,
    instances: &mut Vec<crate::cad::MeshInstance>,
) {
    let mut items = Vec::new();
    for sc in sub_scenes {
        let mesh_base = meshes.len();
        let inst_base = items.len();
        meshes.extend(sc.meshes);
        for mut inst in sc.instances {
            inst.mesh_index = inst.mesh_index.map(|mi| mesh_base + mi);
            inst.parent = inst.parent.map(|p| inst_base + p);
            items.push(inst);
        }
    }
    let root_indices: Vec<usize> = items
        .iter()
        .enumerate()
        .filter_map(|(i, inst)| inst.parent.is_none().then_some(i))
        .collect();
    let cols = (root_indices.len() as f64).sqrt().ceil().max(1.0) as usize;
    let aabbs: Vec<Aabb> = root_indices
        .iter()
        .map(|&ri| instance_world_aabb(&items[ri], meshes))
        .collect();
    let max_w = aabbs.iter().map(|b| b.size()[0]).fold(0.0_f64, f64::max);
    let depth_axis = if source_up_z { 1 } else { 2 };
    let max_d = aabbs
        .iter()
        .map(|b| b.size()[depth_axis])
        .fold(0.0_f64, f64::max);
    let step_x = max_w + gap_grid;
    let step_d = max_d + gap_grid;

    for (slot, (&ri, b)) in root_indices.iter().zip(aabbs).enumerate() {
        let c = b.center();
        items[ri].translation[0] += (slot % cols) as f64 * step_x - c[0];
        items[ri].translation[depth_axis] += (slot / cols) as f64 * step_d - c[depth_axis];
    }
    instances.extend(items);
}

fn instance_world_aabb(
    inst: &crate::cad::MeshInstance,
    meshes: &[crate::cad::CanonicalMesh],
) -> Aabb {
    let mut b = Aabb::empty();
    if let Some(mi) = inst.mesh_index {
        let m = mat4_from_trs(inst.translation, inst.rotation, inst.scale);
        for &p in &meshes[mi].positions {
            let wp = mat4_transform_point(&m, [f64::from(p[0]), f64::from(p[1]), f64::from(p[2])]);
            b.include(wp);
        }
    }
    b
}

fn append_scene(
    sc: CanonicalScene,
    offset: [f64; 3],
    meshes: &mut Vec<crate::cad::CanonicalMesh>,
    instances: &mut Vec<crate::cad::MeshInstance>,
) {
    let mesh_base = meshes.len();
    let inst_base = instances.len();
    meshes.extend(sc.meshes);
    for mut inst in sc.instances {
        if let Some(mi) = inst.mesh_index {
            inst.mesh_index = Some(mesh_base + mi);
        }
        if let Some(p) = inst.parent {
            inst.parent = Some(inst_base + p);
        } else {
            inst.translation[0] += offset[0];
            inst.translation[1] += offset[1];
            inst.translation[2] += offset[2];
        }
        instances.push(inst);
    }
}
