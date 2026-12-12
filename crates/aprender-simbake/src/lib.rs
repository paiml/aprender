//! SIMBAKE S1a: the base layer `org.paiml.project` (SIMBAKE-001 rev 6 §3, §8.1-8.3).
//!
//! * [`model`]: the base layer model, its validation rules and the OPBD1 base digest (§8.2).
//! * [`fcpxml`]: the FCPXML carrier writer and the reader that refuses what the model refuses.
//! * [`blob`]: the §8.3 blob generator for public fixtures.
//!
//! Not in this slice: `apr project digest`, the sim extension and OPSD1 (§8.4),
//! materialize/dematerialize (S1c) and the wasm-safe reader split (S7).

pub mod blob;
pub mod fcpxml;
pub mod model;

pub use model::{
    Asset, BaseProject, Captions, Clip, Lane, LaneKind, Marker, ProjectKind, Rational, Refusal,
};

#[cfg(test)]
mod fixture_tests {
    use crate::blob::{blob, sha256_hex};
    use crate::fcpxml;
    use crate::model::{
        Asset, BaseProject, Captions, Clip, Lane, LaneKind, Marker, ProjectKind, Rational,
    };

    const BLOBS: &str = include_str!("../tests/fixtures/media-blob/blobs.txt");
    const FIXTURE: &str = include_str!("../tests/fixtures/media-blob/project.fcpxml");
    const EXPECTED: &str = include_str!("../tests/fixtures/media-blob/expected-base-digest.txt");

    /// Assets from the public `(label, n)` list. The shas come from the §8.3 generator.
    fn assets() -> Vec<Asset> {
        BLOBS
            .lines()
            .map(|line| {
                let mut it = line.split_whitespace();
                let label = it.next().expect("label");
                let n: usize = it.next().expect("n").parse().expect("n is a count");
                let media = match label {
                    "video-a" => ("r0", "media/video-a.mov"),
                    "video-b" => ("r0", "media/video-b.mov"),
                    "dialogue" => ("r0", "media/dialogue.wav"),
                    "music" => ("r0", "media/music.wav"),
                    _ => ("r0", "captions/caption.srt"),
                };
                Asset {
                    sha256: sha256_hex(&blob(label, n)),
                    bytes: n as u64,
                    root_id: media.0.into(),
                    rel_path: media.1.into(),
                }
            })
            .collect()
    }

    pub(crate) fn media_fixture() -> BaseProject {
        let a = assets();
        let sha = |i: usize| a[i].sha256.clone();
        let clip =
            |asset: String, offset, in_f, dur, audio, volume: Vec<(u64, f64)>, fi, fo| Clip {
                asset_sha256: asset,
                offset_frames: offset,
                in_frames: in_f,
                duration_frames: dur,
                audio_enabled: audio,
                volume_kf: volume,
                fade_in_frames: fi,
                fade_out_frames: fo,
            };
        BaseProject {
            kind: ProjectKind::Media,
            id: "media-blob".into(),
            fps: Rational { num: 24, den: 1 },
            frames: 240,
            lanes: vec![
                Lane {
                    kind: LaneKind::Video,
                    role: String::new(),
                    clips: vec![
                        clip(sha(0), 0, 0, 120, false, vec![], 0, 0),
                        // The ripple trim: second clip starts 12 frames into its source.
                        clip(sha(1), 120, 12, 100, false, vec![], 0, 0),
                    ],
                },
                Lane {
                    kind: LaneKind::Audio,
                    role: "dialogue".into(),
                    clips: vec![clip(
                        sha(2),
                        0,
                        0,
                        240,
                        true,
                        vec![(0, 0.0), (120, -6.5)],
                        24,
                        24,
                    )],
                },
                Lane {
                    kind: LaneKind::Audio,
                    role: "music".into(),
                    clips: vec![clip(sha(3), 0, 0, 240, true, vec![], 0, 0)],
                },
            ],
            markers: vec![Marker {
                frame: 60,
                name: "beat".into(),
                note: String::new(),
            }],
            captions: Captions::Cited { sha256: sha(4) },
            assets: a,
        }
    }

    #[test]
    fn writer_output_is_the_committed_fixture_bytes() {
        let written = fcpxml::write(&media_fixture()).expect("fixture is valid");
        assert_eq!(written, FIXTURE);
    }

    #[test]
    fn committed_fixture_reads_back_to_the_model() {
        let read = fcpxml::read(FIXTURE).expect("fixture reads");
        assert_eq!(read, media_fixture());
    }

    /// The expected digest was built in the shell (printf + sha256sum over the
    /// §8.2 byte layout), not by this encoder.
    #[test]
    fn base_digest_matches_the_shell_built_expectation() {
        assert_eq!(media_fixture().base_digest(), EXPECTED.trim());
    }

    #[test]
    fn digest_ignores_asset_list_order() {
        let mut p = media_fixture();
        p.assets.reverse();
        assert_eq!(p.base_digest(), EXPECTED.trim());
    }

    #[test]
    fn digest_ignores_provenance_fields() {
        let mut p = media_fixture();
        p.assets[0].root_id = "other-root".into();
        p.assets[0].rel_path = "elsewhere/video-a.mov".into();
        p.id = "renamed".into();
        assert_eq!(p.base_digest(), EXPECTED.trim());
    }

    #[test]
    fn digest_changes_when_a_volume_keyframe_changes() {
        let mut p = media_fixture();
        p.lanes[1].clips[0].volume_kf[1].1 = -6.25;
        assert_ne!(p.base_digest(), EXPECTED.trim());
    }

    /// F-19 (writer side): a sim project may not carry an audio lane (R14).
    #[test]
    fn writer_refuses_a_sim_with_an_audio_lane() {
        let mut p = media_fixture();
        p.kind = ProjectKind::Sim;
        let refusal = fcpxml::write(&p).expect_err("sim with audio is refused");
        assert_eq!(refusal.rule, "F-19");
    }

    /// F-19 (reader side): the same breach, hand-edited into the file, is refused on read.
    #[test]
    fn reader_refuses_a_sim_with_an_audio_lane() {
        let edited = FIXTURE.replace(
            "key=\"org.paiml.project.kind\" value=\"media\"",
            "key=\"org.paiml.project.kind\" value=\"sim\"",
        );
        assert_ne!(edited, FIXTURE, "the edit must change the file");
        let refusal = fcpxml::read(&edited).expect_err("sim with audio is refused");
        assert_eq!(refusal.rule, "F-19");
    }

    /// F-16 (scaffolding): a stored media reference must sit under the root placeholder.
    #[test]
    fn reader_refuses_an_absolute_media_reference() {
        let edited = FIXTURE.replace("file:///__ROOT__/", "file:///home/noah/");
        let refusal = fcpxml::read(&edited).expect_err("absolute path is refused");
        assert_eq!(refusal.rule, "F-16");
    }

    #[test]
    fn writer_refuses_an_absolute_relative_path() {
        let mut p = media_fixture();
        p.assets[0].rel_path = "/home/noah/video-a.mov".into();
        assert_eq!(fcpxml::write(&p).expect_err("refused").rule, "F-16");
    }

    #[test]
    fn reader_refuses_a_key_outside_the_vocabulary() {
        let edited = FIXTURE.replace(
            "<metadata>\n",
            "<metadata>\n            <md key=\"org.paiml.project.bogus\" value=\"1\"/>\n",
        );
        assert_eq!(fcpxml::read(&edited).expect_err("refused").rule, "R7");
    }

    #[test]
    fn reader_refuses_an_unreadable_profile() {
        let edited = FIXTURE.replace("value=\"1-draft\"", "value=\"2\"");
        assert_eq!(fcpxml::read(&edited).expect_err("refused").rule, "R13");
    }

    /// Volume dB is written with shortest round-trip formatting and read back bit-exact.
    #[test]
    fn volume_db_round_trips_bit_exact() {
        let mut p = media_fixture();
        p.lanes[1].clips[0].volume_kf = vec![(0, 0.1 + 0.2), (120, -0.0)];
        let back = fcpxml::read(&fcpxml::write(&p).expect("valid")).expect("reads");
        let kf = &back.lanes[1].clips[0].volume_kf;
        assert_eq!(kf[0].1.to_bits(), (0.1_f64 + 0.2).to_bits());
        assert_eq!(kf[1].1.to_bits(), (-0.0_f64).to_bits());
    }

    #[test]
    fn sim_without_audio_round_trips_with_the_same_digest() {
        let mut p = media_fixture();
        p.kind = ProjectKind::Sim;
        p.lanes.retain(|l| l.kind == LaneKind::Video);
        p.captions = Captions::None;
        let back = fcpxml::read(&fcpxml::write(&p).expect("valid")).expect("reads");
        assert_eq!(back, p);
        assert_eq!(back.base_digest(), p.base_digest());
    }

    /// §8.2 hashes fps as one `u32le`. A non-integer rate has no ratified encoding,
    /// so it is refused (R12) rather than hashed with a guessed layout.
    #[test]
    fn writer_refuses_a_non_integer_fps() {
        let mut p = media_fixture();
        p.fps = Rational {
            num: 24000,
            den: 1001,
        };
        let refusal = fcpxml::write(&p).expect_err("non-integer fps is refused");
        assert_eq!(refusal.rule, "R12");
    }

    /// Reverses the order of the `<md>` elements in the file, keeping everything else.
    fn with_reversed_md(xml: &str) -> String {
        let md: Vec<&str> = xml.lines().filter(|l| l.contains("<md key=")).collect();
        let mut out = String::new();
        let mut emitted = false;
        for line in xml.lines() {
            if line.contains("<md key=") {
                if !emitted {
                    for m in md.iter().rev() {
                        out.push_str(m);
                        out.push('\n');
                    }
                    emitted = true;
                }
            } else {
                out.push_str(line);
                out.push('\n');
            }
        }
        out
    }

    /// Lanes are read by their lane number, not by where the `<md>` sits in the file.
    #[test]
    fn reader_orders_lanes_by_number_not_document_order() {
        let reversed = with_reversed_md(FIXTURE);
        assert_ne!(reversed, FIXTURE, "the edit must change the file");
        let read = fcpxml::read(&reversed).expect("reads");
        assert_eq!(read, media_fixture());
        assert_eq!(read.base_digest(), EXPECTED.trim());
    }

    /// An audio lane numbered before a video lane is written and read back in that
    /// order, and the digest still lists video lanes before audio lanes (§8.2).
    #[test]
    fn digest_lists_video_lanes_before_audio_whatever_their_numbers() {
        let mut p = media_fixture();
        let video = p.lanes.remove(0);
        p.lanes.push(video);
        let back = fcpxml::read(&fcpxml::write(&p).expect("valid")).expect("reads");
        assert_eq!(back, p);
        assert_eq!(back.lanes[0].kind, LaneKind::Audio);
        assert_eq!(back.base_digest(), EXPECTED.trim());
    }
}
