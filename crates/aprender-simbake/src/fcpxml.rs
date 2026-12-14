//! FCPXML carrier for the base layer (SIMBAKE-001 §3).
//!
//! Every base-layer fact is an `<md key value/>` entry under `<sequence><metadata>`,
//! keyed in the closed `org.paiml.project.*` vocabulary. Media references are
//! `<media-rep src="file:///__ROOT__/<root_id>/<rel_path>"/>` (F-16). The reader
//! refuses any key it does not consume (R7/R12) and any project the model refuses.
//!
//! The timeline is not yet written as spine elements; S1 and S1c place it.

use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};

use crate::model::{
    has_absolute_ref, is_sha256_hex, refuse, Asset, BaseProject, Captions, Clip, Lane, LaneKind,
    Marker, ProjectKind, Rational, Refusal, PROFILE_VERSION,
};

const P: &str = "org.paiml.project";
/// Placeholder root for stored media (SIMBAKE-001 §3.2).
pub const ROOT_PREFIX: &str = "file:///__ROOT__/";
/// Why the carrier is FCPXML 1.13 (SIMBAKE-001 §3.1, S0R finding F-8c).
const FCPXML_VERSION_REASON: &str =
    "FCPXML 1.13: newest version Resolve Studio 20.3.2 imports (S0R F-8c)";

fn esc(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
        .replace('\'', "&apos;")
        .replace('\n', "&#10;")
        .replace('\r', "&#13;")
        .replace('\t', "&#9;")
}

/// Writes the FCPXML carrier for `p`.
///
/// # Errors
/// Returns the [`Refusal`] from [`BaseProject::validate`].
pub fn write(p: &BaseProject) -> Result<String, Refusal> {
    write_with(p, "", &[], 1)
}

pub(crate) fn write_with(
    p: &BaseProject,
    sp: &str,
    ex: &[(String, String)],
    n: usize,
) -> Result<String, Refusal> {
    p.validate()?;
    let mut kv: Vec<(String, String)> = Vec::new();
    let mut put = |k: String, v: String| kv.push((k, v));
    put(format!("{P}.profile_version"), PROFILE_VERSION.into());
    put(format!("{P}.kind"), p.kind.as_str().into());
    put(format!("{P}.id"), p.id.clone());
    put(format!("{P}.fps"), format!("{}/{}", p.fps.num, p.fps.den));
    put(format!("{P}.frames"), p.frames.to_string());
    put(
        format!("{P}.fcpxml_version_reason"),
        FCPXML_VERSION_REASON.into(),
    );
    let (mode, sha) = match &p.captions {
        Captions::None => ("none", None),
        Captions::Cited { sha256 } => ("cited", Some(sha256)),
        Captions::Inline { sha256 } => ("inline", Some(sha256)),
    };
    put(format!("{P}.captions"), mode.into());
    if let Some(sha) = sha {
        put(format!("{P}.captions.sha256"), sha.clone());
    }
    put(format!("{P}.asset.count"), p.assets.len().to_string());
    for (i, a) in p.assets.iter().enumerate() {
        put(format!("{P}.asset.{i}.sha256"), a.sha256.clone());
        put(format!("{P}.asset.{i}.bytes"), a.bytes.to_string());
        put(format!("{P}.asset.{i}.root_id"), a.root_id.clone());
        put(format!("{P}.asset.{i}.rel_path"), a.rel_path.clone());
    }
    put(format!("{P}.lane.count"), p.lanes.len().to_string());
    for (n, lane) in p.lanes.iter().enumerate() {
        let kind = match lane.kind {
            LaneKind::Video => "video",
            LaneKind::Audio => "audio",
        };
        put(format!("{P}.lane.{n}.type"), kind.into());
        put(format!("{P}.lane.{n}.role"), lane.role.clone());
        put(
            format!("{P}.lane.{n}.clip.count"),
            lane.clips.len().to_string(),
        );
        for (m, c) in lane.clips.iter().enumerate() {
            let k = format!("{P}.lane.{n}.clip.{m}");
            put(format!("{k}.asset"), c.asset_sha256.clone());
            put(format!("{k}.offset"), c.offset_frames.to_string());
            put(format!("{k}.in"), c.in_frames.to_string());
            put(format!("{k}.duration"), c.duration_frames.to_string());
            put(
                format!("{k}.audio_enabled"),
                u8::from(c.audio_enabled).to_string(),
            );
            put(format!("{k}.fade_in"), c.fade_in_frames.to_string());
            put(format!("{k}.fade_out"), c.fade_out_frames.to_string());
            put(format!("{k}.volume.count"), c.volume_kf.len().to_string());
            for (j, (frame, db)) in c.volume_kf.iter().enumerate() {
                put(format!("{k}.volume.{j}.frame"), frame.to_string());
                put(format!("{k}.volume.{j}.db"), db.to_string());
            }
        }
    }
    put(format!("{P}.marker.count"), p.markers.len().to_string());
    for (i, mk) in p.markers.iter().enumerate() {
        put(format!("{P}.marker.{i}.frame"), mk.frame.to_string());
        put(format!("{P}.marker.{i}.name"), mk.name.clone());
        put(format!("{P}.marker.{i}.note"), mk.note.clone());
    }

    kv.extend_from_slice(ex);
    let mut out = String::from("<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n");
    out.push_str("<fcpxml version=\"1.13\">\n  <resources>\n");
    out.push_str(&format!(
        "    <format id=\"r1\" frameDuration=\"{}/{}s\"/>\n",
        p.fps.den, p.fps.num
    ));
    for (i, a) in p.assets.iter().enumerate() {
        out.push_str(&format!(
            "    <asset id=\"a{i}\"><media-rep kind=\"original-media\" src=\"{}\"/></asset>\n",
            esc(&media_src(a))
        ));
    }
    out.push_str("  </resources>\n  <library>\n");
    out.push_str(&format!(
        "    <event name=\"{}\">\n      <project name=\"{}\">\n",
        esc(&p.id),
        esc(&p.id)
    ));
    out.push_str(&format!(
        "        <sequence format=\"r1\" duration=\"{}/{}s\">\n{sp}          <metadata>\n",
        p.frames * u64::from(p.fps.den),
        p.fps.num
    ));
    for chunk in kv.chunks(n) {
        out.push_str("            ");
        for (k, v) in chunk {
            out.push_str(&format!("<md key=\"{}\" value=\"{}\"/>", esc(k), esc(v)));
        }
        out.push('\n');
    }
    out.push_str("          </metadata>\n        </sequence>\n      </project>\n    </event>\n  </library>\n</fcpxml>\n");
    Ok(out)
}

/// The media-rep `src` of `a`. The metadata keeps `rel_path` raw; in the `src` it is
/// percent-encoded for the four characters a URI would read as something else (`%`,
/// `#`, `?` and space). The reader requires this exact spelling and no other.
fn media_src(a: &Asset) -> String {
    let rel = a
        .rel_path
        .replace('%', "%25")
        .replace('#', "%23")
        .replace('?', "%3F")
        .replace(' ', "%20");
    format!("{ROOT_PREFIX}{}/{rel}", a.root_id)
}

/// Keys not yet consumed by the reader. Whatever is left at the end is refused.
pub(crate) struct Keys(pub(crate) BTreeMap<String, String>);

impl Keys {
    pub(crate) fn take(&mut self, key: &str) -> Result<String, Refusal> {
        self.0.remove(key).ok_or_else(|| Refusal {
            rule: "R12",
            detail: format!("missing key {key}"),
        })
    }

    pub(crate) fn num<T: std::str::FromStr>(&mut self, key: &str) -> Result<T, Refusal> {
        let text = self.take(key)?;
        text.parse::<T>().map_err(|_| Refusal {
            rule: "R12",
            detail: format!("{key} is not a number: {text}"),
        })
    }

    fn flag(&mut self, key: &str) -> Result<bool, Refusal> {
        match self.take(key)?.as_str() {
            "0" => Ok(false),
            "1" => Ok(true),
            other => refuse("R12", format!("{key} must be 0 or 1, got {other}")),
        }
    }
}

/// Reads and validates a base layer written by [`write`] (or hand-edited within the vocabulary).
///
/// # Errors
/// Returns a [`Refusal`] for malformed XML, an unknown or missing key, a media
/// reference outside the root placeholder (F-16), or any model rule (F-19, R14).
pub fn read(xml: &str) -> Result<BaseProject, Refusal> {
    read_with(xml, |_, _, p| Ok(p.clone()))
}

pub(crate) fn read_with<T>(
    xml: &str,
    extra: impl FnOnce(&roxmltree::Document<'_>, &mut Keys, &BaseProject) -> Result<T, Refusal>,
) -> Result<T, Refusal> {
    let doc = roxmltree::Document::parse(xml).map_err(|e| Refusal {
        rule: "R12",
        detail: format!("not well-formed XML: {e}"),
    })?;
    check_document_refs(&doc)?;
    let mut k = Keys(collect_md(&doc)?);
    let (kind, id, fps, frames) = read_header(&mut k)?;
    let captions = read_captions(&mut k)?;
    let assets = read_assets(&mut k, &doc)?;
    let lanes = read_lanes(&mut k)?;
    let markers = read_markers(&mut k)?;
    read_information(&mut k)?;
    read_recipes(&mut k)?;
    let project = BaseProject {
        kind,
        id,
        fps,
        frames,
        assets,
        lanes,
        markers,
        captions,
    };
    let out = extra(&doc, &mut k, &project)?;
    if let Some(key) = k.0.keys().next() {
        return refuse("R7", format!("key outside the closed vocabulary: {key}"));
    }
    project.validate()?;
    Ok(out)
}

fn collect_md(doc: &roxmltree::Document<'_>) -> Result<BTreeMap<String, String>, Refusal> {
    let mut map = BTreeMap::new();
    for md in doc.descendants().filter(|n| n.has_tag_name("md")) {
        let key = md.attribute("key").unwrap_or_default().to_string();
        let value = md.attribute("value").unwrap_or_default().to_string();
        if map.insert(key.clone(), value).is_some() {
            return refuse("R12", format!("duplicate key {key}"));
        }
    }
    Ok(map)
}

fn read_fps(text: &str) -> Result<Rational, Refusal> {
    let bad = || Refusal {
        rule: "R6",
        detail: format!("bad fps {text}"),
    };
    let (num, den) = text.split_once('/').ok_or_else(|| Refusal {
        rule: "R6",
        detail: format!("fps {text} is not num/den"),
    })?;
    Ok(Rational {
        num: num.parse().map_err(|_| bad())?,
        den: den.parse().map_err(|_| bad())?,
    })
}

fn read_header(k: &mut Keys) -> Result<(ProjectKind, String, Rational, u64), Refusal> {
    let profile = k.take(&format!("{P}.profile_version"))?;
    if profile != PROFILE_VERSION {
        return refuse("R13", format!("profile_version {profile} is not readable"));
    }
    let kind = match k.take(&format!("{P}.kind"))?.as_str() {
        "media" => ProjectKind::Media,
        "sim" => ProjectKind::Sim,
        other => return refuse("R12", format!("unknown kind {other}")),
    };
    let id = k.take(&format!("{P}.id"))?;
    let fps = read_fps(&k.take(&format!("{P}.fps"))?)?;
    let frames: u64 = k.num(&format!("{P}.frames"))?;
    // Required by §3.1. Consumed for its presence: the reason is not interpreted.
    k.take(&format!("{P}.fcpxml_version_reason"))?;
    Ok((kind, id, fps, frames))
}

fn read_captions(k: &mut Keys) -> Result<Captions, Refusal> {
    let mode = k.take(&format!("{P}.captions"))?;
    match mode.as_str() {
        "none" => Ok(Captions::None),
        "cited" => Ok(Captions::Cited {
            sha256: k.take(&format!("{P}.captions.sha256"))?,
        }),
        "inline" => Ok(Captions::Inline {
            sha256: k.take(&format!("{P}.captions.sha256"))?,
        }),
        other => refuse("R12", format!("unknown captions mode {other}")),
    }
}

/// F-16: no absolute path or `file:` URI in any text, comment, processing instruction,
/// attribute or namespace URI of the document. Exempt: the unqualified `src` of a
/// media-rep, which [`index_media`] checks exactly, and the unqualified `value` of an
/// asset `root_id` or `rel_path`, which are checked structurally. R7: the writer emits
/// no comment, processing instruction, text or namespace, so each is refused; any of
/// them could otherwise split or hide a path. A DOCTYPE is refused by the parser.
fn check_document_refs(doc: &roxmltree::Document<'_>) -> Result<(), Refusal> {
    doc.descendants().try_for_each(check_node_refs)
}

fn check_node_refs(node: roxmltree::Node<'_, '_>) -> Result<(), Refusal> {
    if node.is_comment() {
        check_text_node(node.text().unwrap_or_default())?;
        return refuse("R7", "comment outside the closed vocabulary");
    }
    if node.is_text() {
        return check_text_node(node.text().unwrap_or_default());
    }
    if let Some(pi) = node.pi() {
        check_text_node(pi.value.unwrap_or_default())?;
        return refuse("R7", "processing instruction outside the closed vocabulary");
    }
    if !node.is_element() {
        return Ok(());
    }
    node.namespaces()
        .try_for_each(|ns| check_namespace(ns.uri()))?;
    let rep = node.has_tag_name("media-rep");
    let structural = node.has_tag_name("md")
        && (is_structural_key(node.attribute("key")) || is_sim_b64_md(node));
    node.attributes()
        .filter(|attr| {
            let exempt = (rep && attr.name() == "src") || (structural && attr.name() == "value");
            !(exempt && attr.namespace().is_none())
        })
        .try_for_each(|attr| check_attr(attr.name(), attr.value()))
}

/// The `xml` prefix is predeclared by XML itself; any other namespace is a declaration
/// the writer never made.
fn check_namespace(uri: &str) -> Result<(), Refusal> {
    if uri == "http://www.w3.org/XML/1998/namespace" {
        return Ok(());
    }
    if has_absolute_ref(uri) {
        return refuse("F-16", "namespace URI holds an absolute path or file: URI");
    }
    refuse("R7", "namespace declaration outside the closed vocabulary")
}

fn is_sim_b64_md(n: roxmltree::Node<'_, '_>) -> bool {
    let k = n.attribute("key").unwrap_or("");
    let v = n.attribute("value").unwrap_or("");
    let (p, q) = (v.strip_prefix("const-f64:"), v.strip_prefix("b64le-f64:"));
    let s = p.or(q).unwrap_or(if k.ends_with(".pts") { v } else { "" });
    let ok = |b: u8| b.is_ascii_alphanumeric() || matches!(b, b'+' | b'/' | b'=');
    k.starts_with("org.paiml.sim.") && !s.is_empty() && s.bytes().all(ok)
}

/// `org.paiml.project.asset.<n>.root_id` or `.rel_path`: a structural name, not free text.
fn is_structural_key(key: Option<&str>) -> bool {
    let Some(rest) = key.and_then(|k| k.strip_prefix(&format!("{P}.asset."))) else {
        return false;
    };
    let Some((index, field)) = rest.split_once('.') else {
        return false;
    };
    !index.is_empty()
        && index.bytes().all(|b| b.is_ascii_digit())
        && matches!(field, "root_id" | "rel_path")
}

fn check_text_node(text: &str) -> Result<(), Refusal> {
    if has_absolute_ref(text) {
        return refuse("F-16", "text holds an absolute path or file: URI");
    }
    // Indentation is the only text the writer emits.
    if !text.chars().all(|c| matches!(c, ' ' | '\t' | '\r' | '\n')) {
        return refuse("R7", "text outside the closed vocabulary");
    }
    Ok(())
}

fn check_attr(name: &str, value: &str) -> Result<(), Refusal> {
    if has_absolute_ref(value) {
        return refuse(
            "F-16",
            format!("attribute {name} holds an absolute path or file: URI"),
        );
    }
    Ok(())
}

/// Indexes every `<asset>` once: the `src` of the single media-rep of each counted
/// asset id `a0`..`a{count-1}`. Refuses assets outside `<resources>`, uncounted or
/// duplicate ids, and any media-rep that is not the one of a counted asset.
fn index_media(
    doc: &roxmltree::Document<'_>,
    count: usize,
) -> Result<HashMap<String, String>, Refusal> {
    let mut srcs = HashMap::new();
    for asset in doc.descendants().filter(|n| n.has_tag_name("asset")) {
        let id = asset.attribute("id").unwrap_or_default();
        check_asset_placement(asset, id, count)?;
        let src = single_media_src(asset, id)?;
        if srcs.insert(id.to_string(), src).is_some() {
            return refuse("F-16", format!("duplicate asset id {id}"));
        }
    }
    let media_reps = doc
        .descendants()
        .filter(|n| n.has_tag_name("media-rep"))
        .count();
    if srcs.len() != count || media_reps != count {
        return refuse(
            "F-16",
            format!(
                "{} asset(s) and {media_reps} media-rep(s), asset.count is {count}",
                srcs.len()
            ),
        );
    }
    Ok(srcs)
}

fn check_asset_placement(
    asset: roxmltree::Node<'_, '_>,
    id: &str,
    count: usize,
) -> Result<(), Refusal> {
    let in_resources = asset.parent_element().is_some_and(|r| {
        r.has_tag_name("resources")
            && r.parent_element()
                .is_some_and(|f| f.has_tag_name("fcpxml") && f.parent_element().is_none())
    });
    if !in_resources {
        return refuse("F-16", format!("asset {id} sits outside <resources>"));
    }
    let counted = id
        .strip_prefix('a')
        .and_then(|n| n.parse::<usize>().ok())
        .filter(|&i| i < count)
        .is_some_and(|i| id == format!("a{i}"));
    if !counted {
        return refuse(
            "F-16",
            format!("asset {id} is not counted by asset.count {count}"),
        );
    }
    Ok(())
}

fn single_media_src(asset: roxmltree::Node<'_, '_>, id: &str) -> Result<String, Refusal> {
    let mut reps = asset.children().filter(|c| c.has_tag_name("media-rep"));
    match (reps.next(), reps.next()) {
        (Some(rep), None) => Ok(rep.attribute("src").unwrap_or_default().to_string()),
        _ => refuse(
            "F-16",
            format!("asset {id} must hold exactly one media-rep"),
        ),
    }
}

fn read_assets(k: &mut Keys, doc: &roxmltree::Document<'_>) -> Result<Vec<Asset>, Refusal> {
    let count: usize = k.num(&format!("{P}.asset.count"))?;
    let srcs = index_media(doc, count)?;
    let mut assets = Vec::new();
    for i in 0..count {
        let asset = Asset {
            sha256: k.take(&format!("{P}.asset.{i}.sha256"))?,
            bytes: k.num(&format!("{P}.asset.{i}.bytes"))?,
            root_id: k.take(&format!("{P}.asset.{i}.root_id"))?,
            rel_path: k.take(&format!("{P}.asset.{i}.rel_path"))?,
        };
        let expected = media_src(&asset);
        if srcs.get(&format!("a{i}")).map(String::as_str) != Some(expected.as_str()) {
            return refuse("F-16", format!("media-rep of asset {i} is not {expected}"));
        }
        assets.push(asset);
    }
    Ok(assets)
}

fn read_lanes(k: &mut Keys) -> Result<Vec<Lane>, Refusal> {
    let count: usize = k.num(&format!("{P}.lane.count"))?;
    let mut lanes = Vec::new();
    for n in 0..count {
        lanes.push(read_lane(k, n)?);
    }
    Ok(lanes)
}

fn read_lane(k: &mut Keys, n: usize) -> Result<Lane, Refusal> {
    let kind = match k.take(&format!("{P}.lane.{n}.type"))?.as_str() {
        "video" => LaneKind::Video,
        "audio" => LaneKind::Audio,
        other => return refuse("R12", format!("unknown lane type {other}")),
    };
    let role = k.take(&format!("{P}.lane.{n}.role"))?;
    let clip_count: usize = k.num(&format!("{P}.lane.{n}.clip.count"))?;
    let mut clips = Vec::new();
    for m in 0..clip_count {
        clips.push(read_clip(k, n, m)?);
    }
    Ok(Lane { kind, role, clips })
}

fn read_clip(k: &mut Keys, n: usize, m: usize) -> Result<Clip, Refusal> {
    let key = format!("{P}.lane.{n}.clip.{m}");
    let asset_sha256 = k.take(&format!("{key}.asset"))?;
    let offset_frames = k.num(&format!("{key}.offset"))?;
    let in_frames = k.num(&format!("{key}.in"))?;
    let duration_frames = k.num(&format!("{key}.duration"))?;
    let audio_enabled = k.flag(&format!("{key}.audio_enabled"))?;
    let fade_in_frames = k.num(&format!("{key}.fade_in"))?;
    let fade_out_frames = k.num(&format!("{key}.fade_out"))?;
    let volume_kf = read_volume(k, &key)?;
    Ok(Clip {
        asset_sha256,
        offset_frames,
        in_frames,
        duration_frames,
        audio_enabled,
        volume_kf,
        fade_in_frames,
        fade_out_frames,
    })
}

fn read_volume(k: &mut Keys, key: &str) -> Result<Vec<(u64, f64)>, Refusal> {
    let count: usize = k.num(&format!("{key}.volume.count"))?;
    let mut volume_kf = Vec::new();
    for j in 0..count {
        let frame = k.num(&format!("{key}.volume.{j}.frame"))?;
        let db: f64 = k.num(&format!("{key}.volume.{j}.db"))?;
        volume_kf.push((frame, db));
    }
    Ok(volume_kf)
}

fn read_markers(k: &mut Keys) -> Result<Vec<Marker>, Refusal> {
    let count: usize = k.num(&format!("{P}.marker.count"))?;
    let mut markers = Vec::new();
    for i in 0..count {
        markers.push(Marker {
            frame: k.num(&format!("{P}.marker.{i}.frame"))?,
            name: k.take(&format!("{P}.marker.{i}.name"))?,
            note: k.take(&format!("{P}.marker.{i}.note"))?,
        });
    }
    Ok(markers)
}

/// §3.1 loudness keys, information only and optional: consumed, and refused unless numeric.
fn read_information(k: &mut Keys) -> Result<(), Refusal> {
    for name in ["loudness_target_lufs", "true_peak_max_dbtp"] {
        if let Some(text) = k.0.remove(&format!("{P}.{name}")) {
            if !text.parse::<f64>().is_ok_and(f64::is_finite) {
                return refuse("R12", format!("{name} is not a finite number: {text}"));
            }
        }
    }
    Ok(())
}

/// §3.5 clip-recipe keys: consumed, not interpreted. A sha-named key must hold a sha256.
fn read_recipes(k: &mut Keys) -> Result<(), Refusal> {
    let recipe_keys: Vec<(String, bool)> =
        k.0.keys()
            .filter_map(|key| recipe_key_is_sha(key).map(|sha| (key.clone(), sha)))
            .collect();
    for (key, sha) in recipe_keys {
        let Some(value) = k.0.remove(&key) else {
            continue;
        };
        if sha && !is_sha256_hex(&value) {
            return refuse("R12", format!("{key} is not a sha256: {value}"));
        }
    }
    Ok(())
}

/// `Some(is_sha)` when `key` is a §3.5 key under `clip.<n>`, else `None`.
fn recipe_key_is_sha(key: &str) -> Option<bool> {
    let rest = key.strip_prefix(&format!("{P}.clip."))?;
    let (index, field) = rest.split_once('.')?;
    if index.is_empty() || !index.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    match field {
        "recipe.renderer" | "recipe.renderer_commit" => Some(false),
        "frame_hashes_sha256" => Some(true),
        _ => {
            let name = field
                .strip_prefix("recipe.input.")?
                .strip_suffix(".sha256")?;
            let shaped = !name.is_empty()
                && name.len() <= 32
                && name
                    .bytes()
                    .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_');
            shaped.then_some(true)
        }
    }
}

type R<T> = Result<T, Refusal>;
fn err(rule: &'static str, d: &str) -> Refusal {
    refuse::<()>(rule, d).expect_err("err")
}
fn req(ok: bool, rule: &'static str, d: &str) -> R<()> {
    ok.then_some(()).ok_or_else(|| err(rule, d))
}
fn f17<T>(r: std::io::Result<T>) -> R<T> {
    r.map_err(|e| err("F-17", &e.to_string()))
}
fn encode_uri(s: &str) -> String {
    let s = s.replace('%', "%25").replace('#', "%23");
    s.replace('?', "%3F").replace(' ', "%20")
}
fn validate_roots(roots: &BTreeMap<String, PathBuf>) -> R<()> {
    for (id, d) in roots {
        crate::model::check_root_id(id)?;
        req(d.is_absolute(), "F-16", "root not absolute")?;
    }
    Ok(())
}

/// Resolves `file:///__ROOT__/<root_id>/<rel_path>` via `roots` after verifying SHA-256 (F-17).
pub fn materialize(xml: &str, roots: &BTreeMap<String, PathBuf>) -> Result<String, Refusal> {
    use std::io::Read;
    validate_roots(roots)?;
    let mut uris = HashMap::new();
    for a in &read(xml)?.assets {
        let r = roots.get(&a.root_id).ok_or_else(|| err("F-17", "root"))?;
        let p = r.join(&a.rel_path);
        let (cp, cr) = (f17(p.canonicalize())?, f17(r.canonicalize())?);
        req(cp.starts_with(&cr), "F-16", "symlink escape")?;
        let (f, mut buf) = (f17(std::fs::File::open(&cp))?, Vec::new());
        let m = f17(f.metadata())?;
        req(m.is_file() && m.len() == a.bytes, "F-17", "size mismatch")?;
        f17(f.take(a.bytes.saturating_add(1)).read_to_end(&mut buf))?;
        let ok = buf.len() as u64 == a.bytes && crate::blob::sha256_hex(&buf) == a.sha256;
        req(ok, "F-17", "asset mismatch")?;
        let abs = p.to_str().ok_or_else(|| err("R12", "non-UTF-8"))?;
        uris.insert(media_src(a), format!("file://{}", encode_uri(abs)));
    }
    map_media_srcs(xml, |s| Ok(uris[s].clone()))
}
/// Maps local `file://` media URLs back to `file:///__ROOT__/<root_id>/<rel_path>` and enforces F-16.
pub fn dematerialize(xml: &str, roots: &BTreeMap<String, PathBuf>) -> Result<String, Refusal> {
    validate_roots(roots)?;
    verify_dematerialized(map_media_srcs(xml, |s| dematerialize_src(s, roots))?)
}
fn map_media_srcs(xml: &str, mut f: impl FnMut(&str) -> R<String>) -> R<String> {
    let doc = roxmltree::Document::parse(xml).map_err(|e| err("R12", &e.to_string()))?;
    let mut edits = Vec::new();
    for rep in doc.descendants().filter(|n| n.has_tag_name("media-rep")) {
        let src = rep
            .attribute_node("src")
            .ok_or_else(|| err("F-16", "no src"))?;
        let (a, r, b) = (src.range(), src.range_value(), xml.as_bytes());
        let ok = r.start > a.start && r.end < a.end && xml.get(r.clone()).is_some();
        let q = ok.then(|| b[r.start - 1]);
        let ok = matches!(q, Some(b'"' | b'\'')) && b.get(r.end) == q.as_ref();
        req(ok, "R12", "bad src span")?;
        edits.push((r, esc(&f(src.value())?)));
    }
    let mut out = xml.to_string();
    for (r, v) in edits.into_iter().rev() {
        out.replace_range(r, &v);
    }
    Ok(out)
}
fn decode_uri(s: &str) -> Result<String, Refusal> {
    let mut parts = s.split('%');
    let mut out = parts.next().unwrap_or_default().as_bytes().to_vec();
    for p in parts {
        let h = p
            .get(..2)
            .filter(|x| x.bytes().all(|b| b.is_ascii_hexdigit()));
        out.push(u8::from_str_radix(h.ok_or_else(|| err("F-16", "bad %"))?, 16).expect("hex"));
        out.extend_from_slice(&p.as_bytes()[2..]);
    }
    String::from_utf8(out).map_err(|_| err("F-16", "non-UTF-8 URI"))
}
fn dematerialize_src(src: &str, roots: &BTreeMap<String, PathBuf>) -> Result<String, Refusal> {
    if let Some(rest) = src.strip_prefix(ROOT_PREFIX) {
        let (id, enc) = rest.split_once('/').ok_or_else(|| err("F-16", "bad URI"))?;
        let rel = decode_uri(enc)?;
        crate::model::check_root_id(id)?;
        crate::model::check_rel_path(&rel)?;
        let ok = roots.contains_key(id) && enc == encode_uri(&rel);
        req(ok, "F-16", "bad root URI")?;
        return Ok(src.into());
    }
    let pfx: &[u8] = src.as_bytes().get(..8).unwrap_or(&[]);
    let bad = |c: &u8| matches!(c, b'?' | b'#') || c.is_ascii_whitespace();
    let ok = pfx.eq_ignore_ascii_case(b"file:///") && !src.as_bytes()[7..].iter().any(bad);
    req(ok, "F-16", "bad media URI")?;
    let decoded = decode_uri(&src[7..])?;
    let mut hit = None;
    for (id, dir) in roots {
        if let Ok(rel) = Path::new(&decoded).strip_prefix(dir) {
            let s = rel.to_str().ok_or_else(|| err("F-16", "non-UTF-8"))?;
            crate::model::check_rel_path(s)?;
            req(hit.is_none(), "F-16", "ambiguous root")?;
            hit = Some(format!("{ROOT_PREFIX}{id}/{}", encode_uri(s)));
        }
    }
    hit.ok_or_else(|| err("F-16", "outside roots"))
}
fn verify_dematerialized(xml: String) -> Result<String, Refusal> {
    use crate::model::has_absolute_ref as abs;
    let doc = roxmltree::Document::parse(&xml).map_err(|e| err("R12", &e.to_string()))?;
    let k = "org.paiml.project.profile_version";
    if doc.descendants().any(|n| n.attribute("key") == Some(k)) {
        return read(&xml).map(|_| xml);
    }
    let xml_ns = "http://www.w3.org/XML/1998/namespace";
    for n in doc.descendants() {
        let t: String = n
            .children()
            .filter(|&c| c.is_text())
            .map(|c| c.text().unwrap_or(""))
            .collect();
        let u = n.pi().and_then(|p| p.value).or(n.text()).unwrap_or("");
        let rep = n.has_tag_name("media-rep");
        let ns = n.namespaces().any(|x| x.uri() != xml_ns && abs(x.uri()));
        let at = n
            .attributes()
            .any(|a| !(rep && a.name() == "src" && a.namespace().is_none()) && abs(a.value()));
        req(!(abs(&t) || abs(u) || ns || at), "F-16", "absolute path")?;
    }
    Ok(xml)
}
