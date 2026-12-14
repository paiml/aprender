//! SIMBAKE S1a falsifiers F-16 and F-19 (SIMBAKE-001 §6), through the public API only.
//!
//! F-16: a stored file, after dematerialize, containing any absolute path must fail.
//! F-19: a `kind = sim` file with an audio lane must fail, on write and on read.
//! Each falsifier has a control beside it, so a refusal cannot be an artefact of the call.

use std::collections::BTreeMap;
use std::path::PathBuf;

use aprender_simbake::model::{Captions, LaneKind, ProjectKind};
use aprender_simbake::{dematerialize, fcpxml};

/// The committed media-blob project: placeholder media references, two audio lanes.
const FIXTURE: &str = include_str!("fixtures/media-blob/project.fcpxml");

fn roots() -> BTreeMap<String, PathBuf> {
    BTreeMap::from([("r0".to_string(), PathBuf::from("/srv/simbake-s1a"))])
}

#[test]
fn f16_control_clean_placeholder_file_dematerializes_unchanged() {
    let out = dematerialize(FIXTURE, &roots()).expect("clean file dematerializes");
    assert_eq!(out, FIXTURE);
}

/// F-16 on the stored file: an absolute path planted in any place is refused by dematerialize.
#[test]
fn f16_planted_absolute_path_is_refused_by_dematerialize() {
    let cases = [
        (
            "media-rep outside every root",
            FIXTURE.replace(
                "file:///__ROOT__/r0/media/video-a.mov",
                "file:///home/example/.ssh/id_rsa",
            ),
        ),
        (
            "format attribute",
            FIXTURE.replace(
                "<format id=\"r1\" frameDuration=",
                "<format id=\"r1\" src=\"/home/example/x\" frameDuration=",
            ),
        ),
        (
            "metadata value",
            FIXTURE.replace(
                "<metadata>\n",
                "<metadata>\n            <md key=\"org.paiml.project.bogus\" value=\"/home/example/x\"/>\n",
            ),
        ),
        (
            "comment",
            FIXTURE.replace(
                "<fcpxml version=\"1.13\">",
                "<!--/home/example/x-->\n<fcpxml version=\"1.13\">",
            ),
        ),
    ];
    for (place, planted) in cases {
        assert_ne!(planted, FIXTURE, "{place}: the edit must change the file");
        let refusal = dematerialize(&planted, &roots()).expect_err(place);
        assert_eq!(refusal.rule, "F-16", "{place}: {refusal}");
    }
}

/// F-16 on read: the same kind of planted path is refused before the file is accepted.
#[test]
fn f16_planted_absolute_path_is_refused_by_read() {
    let cases = [
        (
            "format attribute",
            FIXTURE.replace(
                "<format id=\"r1\" frameDuration=",
                "<format id=\"r1\" src=\"/home/example/x\" frameDuration=",
            ),
        ),
        (
            "metadata value",
            FIXTURE.replace(
                "<metadata>\n",
                "<metadata>\n            <md key=\"org.paiml.project.bogus\" value=\"file:///home/example/x\"/>\n",
            ),
        ),
    ];
    for (place, planted) in cases {
        assert_ne!(planted, FIXTURE, "{place}: the edit must change the file");
        let refusal = fcpxml::read(&planted).expect_err(place);
        assert_eq!(refusal.rule, "F-16", "{place}: {refusal}");
    }
}

#[test]
fn f19_control_media_project_with_audio_lanes_is_accepted() {
    let p = fcpxml::read(FIXTURE).expect("media fixture reads");
    assert_eq!(p.kind, ProjectKind::Media);
    assert!(p.lanes.iter().any(|l| l.kind == LaneKind::Audio));
    fcpxml::write(&p).expect("media project with audio writes");
}

#[test]
fn f19_control_sim_without_audio_lanes_is_accepted() {
    let mut p = fcpxml::read(FIXTURE).expect("media fixture reads");
    p.kind = ProjectKind::Sim;
    p.lanes.retain(|l| l.kind == LaneKind::Video);
    p.captions = Captions::None;
    let xml = fcpxml::write(&p).expect("sim with video lanes only writes");
    assert_eq!(fcpxml::read(&xml).expect("reads back"), p);
}

#[test]
fn f19_writer_refuses_a_sim_with_an_audio_lane() {
    let mut p = fcpxml::read(FIXTURE).expect("media fixture reads");
    p.kind = ProjectKind::Sim;
    let refusal = fcpxml::write(&p).expect_err("sim with an audio lane");
    assert_eq!(refusal.rule, "F-19", "{refusal}");
}

#[test]
fn f19_reader_refuses_a_sim_with_an_audio_lane() {
    let edited = FIXTURE.replace(
        "key=\"org.paiml.project.kind\" value=\"media\"",
        "key=\"org.paiml.project.kind\" value=\"sim\"",
    );
    assert_ne!(edited, FIXTURE, "the edit must change the file");
    let refusal = fcpxml::read(&edited).expect_err("sim with an audio lane");
    assert_eq!(refusal.rule, "F-19", "{refusal}");
    let refusal = dematerialize(&edited, &roots()).expect_err("dematerialize refuses too");
    assert_eq!(refusal.rule, "F-19", "{refusal}");
}
