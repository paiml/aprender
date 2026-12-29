//! SIMBAKE S1a: the base layer `org.paiml.project` (SIMBAKE-001 rev 6 §3, §8.1-8.3).
//!
//! * [`model`]: the base layer model, its validation rules and the OPBD1 base digest (§8.2).
//! * [`fcpxml`]: the FCPXML carrier writer and the reader that refuses what the model refuses.
//! * [`blob`]: the §8.3 blob generator for public fixtures.
//!
//! Not in this slice: `apr project digest`, the sim extension and OPSD1 (§8.4),
//! and the wasm-safe reader split (S7).

pub mod bake;
pub mod blob;
#[cfg(feature = "cad")]
pub mod cad;
pub mod digest;
pub mod fcpxml;
pub mod freeze;
pub mod glb;
pub mod model;
pub mod repro;
pub mod runner;
pub mod sim;

pub use bake::{bake_sim, Bakeable, Body};
pub use digest::bake_digest;
pub use fcpxml::{dematerialize, materialize};
pub use freeze::{
    evaluate_freeze_proposal, verify_f15_cross_arch, ArchDigestRecord, FreezeProposal,
};
pub use model::{
    Asset, BaseProject, Captions, Clip, Lane, LaneKind, Marker, ProjectKind, Rational, Refusal,
};
pub use repro::{canonical_bake_digest, verify_repro, BakeCliRequest};
pub use sim::{
    parse_sim_fcpxml, parse_sim_fcpxml_with_max_bytes, verify_s3_facts, write_with_options,
    S3Facts, SimEntity, SimProject, StateTrack, WriteOptions, DEFAULT_MAX_BYTES,
};

#[cfg(test)]
mod fixture_tests {
    use crate::blob::{blob, sha256_hex};
    use crate::fcpxml;
    use crate::model::{
        Asset, BaseProject, Captions, Clip, Lane, LaneKind, Marker, ProjectKind, Rational,
    };
    use crate::{dematerialize as dm, materialize as mt};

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
        let edited = FIXTURE.replace("file:///__ROOT__/", "file:///home/example/");
        let refusal = fcpxml::read(&edited).expect_err("absolute path is refused");
        assert_eq!(refusal.rule, "F-16");
    }

    #[test]
    fn writer_refuses_an_absolute_relative_path() {
        let mut p = media_fixture();
        p.assets[0].rel_path = "/home/example/video-a.mov".into();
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

    fn refusal_rule(xml: &str) -> &'static str {
        fcpxml::read(xml).expect_err("refused").rule
    }

    /// F-16: an asset outside `asset.count`, with an absolute source, is refused.
    #[test]
    fn reader_refuses_an_uncounted_asset_with_an_absolute_source() {
        let edited = FIXTURE.replace(
            "  </resources>",
            "    <asset id=\"a9\"><media-rep kind=\"original-media\" src=\"file:///home/example/.ssh/id_rsa\"/></asset>\n  </resources>",
        );
        assert_ne!(edited, FIXTURE, "the edit must change the file");
        assert_eq!(refusal_rule(&edited), "F-16");
    }

    /// F-16: a fake `a0` placed before the real one must not shadow it.
    #[test]
    fn reader_refuses_a_fake_asset_shadowing_a_counted_id() {
        let edited = FIXTURE.replace(
            "<resources>\n",
            "<resources>\n    <asset id=\"a0\"><media-rep kind=\"original-media\" src=\"file:///__ROOT__/r0/media/video-a.mov\"/></asset>\n",
        );
        assert_ne!(edited, FIXTURE, "the edit must change the file");
        assert_eq!(refusal_rule(&edited), "F-16");
    }

    /// F-16: an asset holds exactly one media-rep; a second one is refused even when valid.
    #[test]
    fn reader_refuses_a_second_media_rep_in_one_asset() {
        let edited = FIXTURE.replacen(
            "</asset>",
            "<media-rep kind=\"proxy-media\" src=\"file:///__ROOT__/r0/media/video-a.mov\"/></asset>",
            1,
        );
        assert_ne!(edited, FIXTURE, "the edit must change the file");
        assert_eq!(refusal_rule(&edited), "F-16");
    }

    /// F-16: no absolute path or `file:` URI may appear anywhere, outside the placeholder.
    #[test]
    fn reader_refuses_an_absolute_path_in_any_element() {
        let edited = FIXTURE.replace(
            "<format id=\"r1\" frameDuration=",
            "<format id=\"r1\" src=\"/home/example/x\" frameDuration=",
        );
        assert_ne!(edited, FIXTURE, "the edit must change the file");
        assert_eq!(refusal_rule(&edited), "F-16");
    }

    /// F-16: a `root_id` that climbs out of the root is refused on read.
    #[test]
    fn reader_refuses_a_root_id_that_escapes_the_root() {
        let edited = FIXTURE
            .replace(
                "asset.0.root_id\" value=\"r0\"",
                "asset.0.root_id\" value=\"../../etc\"",
            )
            .replace(
                "file:///__ROOT__/r0/media/video-a.mov",
                "file:///__ROOT__/../../etc/media/video-a.mov",
            );
        assert_ne!(edited, FIXTURE, "the edit must change the file");
        assert_eq!(refusal_rule(&edited), "F-16");
    }

    /// F-16: a `root_id` or `rel_path` that escapes the root is refused by the writer
    /// (and, through the same `validate`, by the reader).
    #[test]
    fn writer_refuses_a_root_or_path_that_escapes_the_root() {
        let cases = [
            ("../../etc", "media/a.mov"),
            ("r0/x", "media/a.mov"),
            ("r\\x", "media/a.mov"),
            ("r0\0", "media/a.mov"),
            ("..", "a.mov"),
            ("r0", "../a.mov"),
            ("r0", "media/../../a.mov"),
            ("r0", "media\\..\\a.mov"),
            ("r0", "%2e%2e/a.mov"),
            ("r0", "media/a\0.mov"),
        ];
        for (root, rel) in cases {
            let mut p = media_fixture();
            p.assets[0].root_id = root.into();
            p.assets[0].rel_path = rel.into();
            assert_eq!(
                fcpxml::write(&p).expect_err("refused").rule,
                "F-16",
                "root {root:?} rel {rel:?}"
            );
        }
    }

    /// R12: the writer refuses every character XML 1.0 forbids, so an accepted
    /// project always reads back.
    #[test]
    fn writer_refuses_a_forbidden_xml_character_and_accepts_the_allowed_ones() {
        for c in ['\u{1}', '\u{8}', '\u{B}', '\u{FFFE}', '\u{FFFF}', '\0'] {
            let mut p = media_fixture();
            p.id = format!("bad{c}id");
            assert_eq!(fcpxml::write(&p).expect_err("refused").rule, "R12", "{c:?}");
        }
        for c in [
            '\t',
            '\n',
            '\r',
            '\u{20}',
            '\u{D7FF}',
            '\u{E000}',
            '\u{FFFD}',
            '\u{10000}',
            '\u{10FFFF}',
        ] {
            let mut p = media_fixture();
            p.id = format!("ok{c}id");
            let xml = fcpxml::write(&p).expect("allowed character");
            let back = fcpxml::read(&xml).expect("reads back");
            assert_eq!(back.id, p.id, "{c:?}");
        }
    }

    /// R12: a key written twice is refused, not resolved by whichever value comes last.
    #[test]
    fn reader_refuses_a_duplicate_key() {
        let edited = FIXTURE.replace(
            "<metadata>\n",
            "<metadata>\n            <md key=\"org.paiml.project.frames\" value=\"999\"/>\n",
        );
        assert_ne!(edited, FIXTURE, "the edit must change the file");
        assert_eq!(refusal_rule(&edited), "R12");
    }

    /// F-16: `root_id` is one plain component. `%`, `#` and `?` are refused, because
    /// an encoded separator or a fragment or query changes where the URI points.
    #[test]
    fn root_id_refuses_percent_hash_and_question_mark() {
        for root in ["..%2F..%2Fetc", "r%0", "r#0", "r?0"] {
            let mut p = media_fixture();
            p.assets[0].root_id = root.into();
            assert_eq!(
                fcpxml::write(&p).expect_err("refused").rule,
                "F-16",
                "root {root:?}"
            );
        }
    }

    /// `rel_path` may hold real file names. The writer percent-encodes `%`, `#`, `?`
    /// and space in the media-rep `src`; the metadata keeps the raw name. A `..%2F`
    /// name is one literal file name, so its `src` carries `%252F`.
    #[test]
    fn rel_path_round_trips_as_a_literal_name() {
        let cases = [
            ("media/Interview #2.mov", "media/Interview%20%232.mov"),
            ("50%.mov", "50%25.mov"),
            ("What?.mov", "What%3F.mov"),
            ("media/Sunset 50%.mov", "media/Sunset%2050%25.mov"),
            ("..%2F..%2Fetc", "..%252F..%252Fetc"),
            ("Day 1 /2.mov", "Day%201%20/2.mov"),
            ("Footage (1)/a.mov", "Footage%20(1)/a.mov"),
            ("x)/y", "x)/y"),
            ("50%/etc", "50%25/etc"),
            ("~/x", "~/x"),
        ];
        for (rel, encoded) in cases {
            let mut p = media_fixture();
            p.assets[0].rel_path = rel.into();
            let xml = fcpxml::write(&p).expect("accepted");
            assert!(
                xml.contains(&format!("src=\"file:///__ROOT__/r0/{encoded}\"")),
                "{rel:?} is written as {encoded:?}"
            );
            assert_eq!(fcpxml::read(&xml).expect("reads back"), p, "{rel:?}");
        }
    }

    /// The reader takes a media `src` only in the writer's encoding. The raw spelling
    /// of a name with `#` is refused as F-16.
    #[test]
    fn reader_accepts_only_the_encoded_src() {
        let mut p = media_fixture();
        p.assets[0].rel_path = "media/Interview #2.mov".into();
        let xml = fcpxml::write(&p).expect("accepted");
        let raw = xml.replace("Interview%20%232.mov", "Interview #2.mov");
        assert_ne!(raw, xml, "the edit must change the file");
        assert_eq!(refusal_rule(&raw), "F-16");
    }

    /// F-16: a reference starts after any character that does not continue a word,
    /// so non-ASCII whitespace before a path or a `file:` URI is refused too.
    #[test]
    fn reference_after_non_ascii_whitespace_is_refused() {
        for note in [
            "x\u{a0}/home/example/.ssh/id_rsa",
            "see\u{2028}/home/example/x",
            "see\u{3000}/home/example/x",
            "see\u{a0}file:///home/example/x",
        ] {
            let mut p = media_fixture();
            p.markers[0].note = note.into();
            assert_eq!(
                fcpxml::write(&p).expect_err("refused").rule,
                "F-16",
                "{note:?}"
            );
        }
        let edited = FIXTURE.replace(
            "  </resources>",
            "    <note>x\u{a0}/home/example/x</note>\n  </resources>",
        );
        assert_eq!(refusal_rule(&edited), "F-16");
    }

    /// Free-text F-16 as a table of `(value, refused)`. A `/` or `\` starts an absolute
    /// path unless the char before it is a Unicode alphanumeric, `.`, `_` or `-`, or the
    /// slash belongs to `://`, or it is followed by whitespace or the end, or by a lone
    /// `-`. A run of slashes is judged by its first. Drive letters and `file:` + slash
    /// are refused at a word start.
    #[test]
    fn free_text_word_rule_table() {
        use crate::model::has_absolute_ref;
        let table: &[(&str, bool)] = &[
            // refused
            ("x)/home/x", true),
            ("x)/home/example/.ssh/id_rsa", true),
            ("50%/etc", true),
            ("~/x", true),
            (" //etc/x", true),
            ("/home/x", true),
            ("see /home/x", true),
            ("x\u{a0}/home/x", true),
            ("see\u{2028}/home/x", true),
            ("path:/home/x", true),
            ("https:///home/x", true),
            ("file:///home/x", true),
            ("FILE:\\x", true),
            ("file:/home/x", true),
            ("C:/x", true),
            ("a \\\\server\\share", true),
            // a URL parser drops tab, CR and LF
            ("see /\thome/example/.ssh/id_rsa", true),
            ("see /\n/home/x", true),
            ("fi\tle://etc/passwd", true),
            ("fi\r\nle:/home/x", true),
            ("C:\t/x", true),
            ("x\n/home/x", true),
            // without a base, a URL parser reads `file:etc` as `file:///etc`
            ("file:etc/passwd", true),
            ("FILE:home/x", true),
            ("fi\tle:etc/passwd", true),
            // passes
            ("File: take 2", false),
            ("file: see log", false),
            ("line one\nline two", false),
            ("and/\nor", false),
            ("and/or", false),
            ("a / b", false),
            ("a /", false),
            ("24/1", false),
            ("+/-", false),
            ("a-/y", false),
            ("https://example.com/a", false),
            ("https://", false),
            ("café/x", false),
            ("café/thé", false),
            ("漢/x", false),
            ("profile:", false),
            ("File: take 2", false),
            ("file: see log", false),
        ];
        for (value, refused) in table {
            assert_eq!(has_absolute_ref(value), *refused, "{value:?}");
        }
    }

    /// Structural checks on `rel_path` and `root_id` replace the free-text scan. A
    /// relative name with a space-slash, a parenthesis-slash or a `~` is valid; an
    /// absolute path, a drive letter, a `file:` URI or a `..` component is refused.
    #[test]
    fn structural_rel_path_and_root_id_refusals() {
        for rel in [
            "/home/x",
            "C:/x",
            "C:x",
            "file:///x",
            "FILE:x",
            "a/../b",
            "..",
            "a\\b",
            // Win32 drops trailing spaces and dots from a component
            ".. /.. /x",
            "a/.. ",
            "...",
            ". ./x",
        ] {
            let mut p = media_fixture();
            p.assets[0].rel_path = rel.into();
            assert_eq!(
                fcpxml::write(&p).expect_err("refused").rule,
                "F-16",
                "rel_path {rel:?}"
            );
        }
        for root in ["C:x", "file:x", "..", "r/0", ".. ", ".. ."] {
            let mut p = media_fixture();
            p.assets[0].root_id = root.into();
            assert_eq!(
                fcpxml::write(&p).expect_err("refused").rule,
                "F-16",
                "root_id {root:?}"
            );
        }
    }

    /// F-16: the reader scans comments, processing instructions and CDATA too.
    #[test]
    fn reader_refuses_a_path_in_comment_pi_or_cdata() {
        let comment = FIXTURE.replace(
            "  </resources>",
            "    <!-- /home/example/.ssh/id_rsa -->\n  </resources>",
        );
        assert_ne!(comment, FIXTURE, "the edit must change the file");
        assert_eq!(refusal_rule(&comment), "F-16");

        let pi = FIXTURE.replace(
            "  </resources>",
            "    <?leak /home/example/.ssh/id_rsa?>\n  </resources>",
        );
        assert_eq!(refusal_rule(&pi), "F-16");

        let cdata = FIXTURE.replace(
            "  </resources>",
            "    <note><![CDATA[file:///home/example/x]]></note>\n  </resources>",
        );
        assert_eq!(refusal_rule(&cdata), "F-16");
    }

    /// F-16: a URL parser drops tab, CR and LF, so `<tab>..` is `..` once a `src` is
    /// resolved. A control character is refused in `rel_path` and `root_id`, by the
    /// writer and by the reader.
    #[test]
    fn control_characters_are_refused_in_rel_path_and_root_id() {
        for rel in [
            "\t../\t../etc/passwd",
            ".\n./x",
            "a/.\r./x",
            "a\u{7f}b",
            "a\u{85}b",
        ] {
            let mut p = media_fixture();
            p.assets[0].rel_path = rel.into();
            assert_eq!(
                fcpxml::write(&p).expect_err("refused").rule,
                "F-16",
                "rel_path {rel:?}"
            );
        }
        for root in ["\t..\t", "r\n0"] {
            let mut p = media_fixture();
            p.assets[0].root_id = root.into();
            assert_eq!(
                fcpxml::write(&p).expect_err("refused").rule,
                "F-16",
                "root_id {root:?}"
            );
        }

        let mut p = media_fixture();
        p.assets[0].rel_path = "ZZ../ZZ../etc/passwd".into();
        let xml = fcpxml::write(&p).expect("accepted");
        assert_eq!(refusal_rule(&xml.replace("ZZ", "&#9;")), "F-16");

        let mut p = media_fixture();
        p.assets[0].root_id = "ZZ..ZZ".into();
        let xml = fcpxml::write(&p).expect("accepted");
        assert_eq!(refusal_rule(&xml.replace("ZZ", "&#9;")), "F-16");
    }

    /// Returns the fixture with `node` added at the end of `<resources>`.
    fn fixture_with(node: &str) -> String {
        let edited = FIXTURE.replace("  </resources>", &format!("    {node}\n  </resources>"));
        assert_ne!(edited, FIXTURE, "the edit must change the file");
        edited
    }

    /// The writer emits no comment, processing instruction or text, so the reader
    /// refuses all three (R7). Each could otherwise split a path into harmless pieces.
    #[test]
    fn reader_refuses_comments_pis_and_text() {
        for node in [
            "<!-- a note -->",
            "<?tool setting?>",
            "<note>hello</note>",
            "<note>x <!--c-->/<!--c-->home/example/.ssh/id_rsa</note>",
            "<note>/<b/>home/example/.ssh/id_rsa</note>",
            "<note>/<?p?>home/example/.ssh/id_rsa</note>",
        ] {
            assert_eq!(refusal_rule(&fixture_with(node)), "R7", "{node:?}");
        }
    }

    /// A namespace URI is not an attribute. A path in one is F-16, and any other
    /// declaration is outside the closed vocabulary (R7).
    #[test]
    fn reader_refuses_namespace_declarations() {
        for (node, rule) in [
            ("<b xmlns:x=\"file:///home/example/.ssh/id_rsa\"/>", "F-16"),
            ("<b xmlns=\"/home/example/.ssh/id_rsa\"/>", "F-16"),
            ("<b xmlns:x=\"urn:x\"/>", "R7"),
        ] {
            assert_eq!(refusal_rule(&fixture_with(node)), rule, "{node:?}");
        }
    }

    /// `xml:src` and `xml:value` share a local name with the two exempt attributes.
    /// Only the unqualified ones are exempt from the F-16 scan.
    #[test]
    fn a_qualified_attribute_is_not_exempt_from_the_scan() {
        for (after, added) in [
            (
                "src=\"file:///__ROOT__/r0/media/video-a.mov\"",
                " xml:src=\"/home/example/x\"",
            ),
            (
                "value=\"media/video-a.mov\"",
                " xml:value=\"/home/example/x\"",
            ),
        ] {
            let edited = FIXTURE.replacen(after, &format!("{after}{added}"), 1);
            assert_ne!(edited, FIXTURE, "the edit must change the file");
            assert_eq!(refusal_rule(&edited), "F-16", "{added:?}");
        }
    }

    /// A DOCTYPE cannot hide a path: an unused entity that holds one, or a comment in
    /// the internal subset, is refused before any text is read. The parser refuses it
    /// as R12, so no DOCTYPE text reaches the reader.
    #[test]
    fn doctype_cannot_hide_a_path() {
        for subset in [
            "<!ENTITY leak \"/home/example/.ssh/id_rsa\">",
            "<!-- /home/example/.ssh/id_rsa -->",
        ] {
            let edited = FIXTURE.replace(
                "<fcpxml version",
                &format!("<!DOCTYPE fcpxml [{subset}]>\n<fcpxml version"),
            );
            assert_ne!(edited, FIXTURE, "the edit must change the file");
            assert_eq!(refusal_rule(&edited), "R12", "{subset:?}");
        }
    }

    /// F-16 is not over-broad: a `File:` label without a slash is ordinary text.
    #[test]
    fn file_label_without_a_slash_is_not_refused() {
        let mut p = media_fixture();
        p.markers[0].name = "File: take 2".into();
        p.markers[0].note = "file: see log".into();
        let xml = fcpxml::write(&p).expect("accepted");
        assert_eq!(fcpxml::read(&xml).expect("reads"), p);
    }

    /// F-16: an absolute path is refused anywhere in a value, not only at its start:
    /// in an id, a marker note, an attribute and element text.
    #[test]
    fn absolute_path_is_refused_anywhere_in_a_value() {
        for id in ["see /home/example/.ssh/id_rsa", "x C:\\Users\\example"] {
            let mut p = media_fixture();
            p.id = id.into();
            assert_eq!(
                fcpxml::write(&p).expect_err("refused").rule,
                "F-16",
                "{id:?}"
            );
        }
        let mut p = media_fixture();
        p.markers[0].note = "see /home/example/.ssh/id_rsa".into();
        assert_eq!(fcpxml::write(&p).expect_err("refused").rule, "F-16");

        let attr = FIXTURE.replace(
            "<format id=\"r1\" frameDuration=",
            "<format id=\"r1\" note=\"see /home/example/.ssh/id_rsa\" frameDuration=",
        );
        assert_eq!(refusal_rule(&attr), "F-16");
        let text = FIXTURE.replace(
            "  </resources>",
            "    <note>see /home/example/.ssh/id_rsa</note>\n  </resources>",
        );
        assert_eq!(refusal_rule(&text), "F-16");
    }

    /// F-16: a `file:` URI is refused anywhere in a value. Removing that refusal makes
    /// this test fail, because no other rule names `file:` mid-value.
    #[test]
    fn file_uri_is_refused_anywhere_in_a_value() {
        let mut p = media_fixture();
        p.id = "open file:///home/example/.ssh/id_rsa now".into();
        assert_eq!(fcpxml::write(&p).expect_err("refused").rule, "F-16");

        let mut p = media_fixture();
        p.markers[0].note = "copied from file:/home/example/x".into();
        assert_eq!(fcpxml::write(&p).expect_err("refused").rule, "F-16");
    }

    /// F-16 is not over-broad: ordinary slashes, a `profile:` word and an http URL pass.
    #[test]
    fn ordinary_slashes_and_urls_are_not_refused() {
        for note in [
            "and/or 1 / 2",
            "see http://example.com/clip",
            "profile: fine",
            "a / b and 24/1",
        ] {
            let mut p = media_fixture();
            p.markers[0].note = note.into();
            let xml = fcpxml::write(&p).expect("accepted");
            assert_eq!(fcpxml::read(&xml).expect("reads"), p, "{note:?}");
        }
    }

    /// §3.1 and §3.5 register these keys. The reader accepts them, and the digest
    /// ignores them as provenance.
    #[test]
    fn reader_accepts_every_key_registered_by_3_1_and_3_5() {
        let sha = "a".repeat(64);
        let registered = [
            ("org.paiml.project.loudness_target_lufs", "-23"),
            ("org.paiml.project.true_peak_max_dbtp", "-1"),
            (
                "org.paiml.project.clip.0.recipe.renderer",
                "aprender-simbake",
            ),
            (
                "org.paiml.project.clip.0.recipe.renderer_commit",
                "e9ac91930",
            ),
            (
                "org.paiml.project.clip.0.recipe.input.dialogue_1.sha256",
                sha.as_str(),
            ),
            ("org.paiml.project.clip.0.frame_hashes_sha256", sha.as_str()),
        ];
        let lines: String = registered
            .iter()
            .map(|(k, v)| format!("            <md key=\"{k}\" value=\"{v}\"/>\n"))
            .collect();
        let edited = FIXTURE.replace("<metadata>\n", &format!("<metadata>\n{lines}"));
        assert_ne!(edited, FIXTURE, "the edit must change the file");
        let read = fcpxml::read(&edited).expect("registered keys are accepted");
        assert_eq!(read, media_fixture());
        assert_eq!(read.base_digest(), EXPECTED.trim());
    }

    /// A recipe input name outside `^[a-z0-9_]{1,32}$` is not a registered key (R7),
    /// and a sha-named recipe value must be a sha256 (R12).
    #[test]
    fn reader_refuses_a_malformed_recipe_key_or_sha() {
        let bad_name = FIXTURE.replace(
            "<metadata>\n",
            &format!(
                "<metadata>\n            <md key=\"org.paiml.project.clip.0.recipe.input.Bad-Name.sha256\" value=\"{}\"/>\n",
                "b".repeat(64)
            ),
        );
        assert_eq!(refusal_rule(&bad_name), "R7");
        let bad_sha = FIXTURE.replace(
            "<metadata>\n",
            "<metadata>\n            <md key=\"org.paiml.project.clip.0.frame_hashes_sha256\" value=\"not-a-sha\"/>\n",
        );
        assert_eq!(refusal_rule(&bad_sha), "R12");
    }

    /// §3.1 requires `fcpxml_version_reason`: the writer emits it and the reader needs it.
    #[test]
    fn writer_emits_fcpxml_version_reason_and_reader_requires_it() {
        let xml = fcpxml::write(&media_fixture()).expect("valid");
        assert!(xml.contains("key=\"org.paiml.project.fcpxml_version_reason\""));
        let edited: String = FIXTURE
            .lines()
            .filter(|l| !l.contains("fcpxml_version_reason"))
            .map(|l| format!("{l}\n"))
            .collect();
        assert_ne!(edited, FIXTURE, "the edit must change the file");
        assert_eq!(refusal_rule(&edited), "R12");
    }

    /// §3.3: an audio lane's role is `dialogue`, `music` or `effects`, nothing else.
    #[test]
    fn audio_role_is_limited_to_dialogue_music_effects() {
        for role in ["dialogue", "music", "effects"] {
            let mut p = media_fixture();
            p.lanes[1].role = role.into();
            fcpxml::write(&p).expect("registered role is accepted");
        }
        for role in ["banana", "", "Dialogue"] {
            let mut p = media_fixture();
            p.lanes[1].role = role.into();
            assert_eq!(
                fcpxml::write(&p).expect_err("refused").rule,
                "R12",
                "{role:?}"
            );
        }
        let edited = FIXTURE.replace(
            "lane.1.role\" value=\"dialogue\"",
            "lane.1.role\" value=\"banana\"",
        );
        assert_ne!(edited, FIXTURE, "the edit must change the file");
        assert_eq!(refusal_rule(&edited), "R12");
    }

    #[test]
    fn materialize_dematerialize_and_planted_faults() {
        type R = std::collections::BTreeMap<String, std::path::PathBuf>;
        let dir = std::env::temp_dir().join(format!("simbake-s1c-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        for (line, a) in BLOBS.lines().zip(assets()) {
            let p = dir.join(&a.rel_path);
            std::fs::create_dir_all(p.parent().expect("p")).expect("d");
            let (l, _) = line.split_once(' ').expect("blob");
            std::fs::write(p, blob(l, a.bytes as usize)).expect("w");
        }
        let roots = R::from([("r0".into(), dir.clone())]);
        let mat = mt(FIXTURE, &roots).expect("mat");
        assert!(!mat.contains("file:///__ROOT__/") && dm(&mat, &roots).expect("dm") == FIXTURE);
        let m = format!("file://{}/media/", dir.display());
        let ed = format!("<fcpxml><media-rep src='{m}video-b.mov'/></fcpxml>");
        let r0 = "<fcpxml><media-rep src='file:///__ROOT__/r0/media/video-b.mov'/></fcpxml>";
        assert_eq!(dm(&ed, &roots).expect("ed"), r0);
        std::fs::write(dir.join("media/it's #2 50%.mov"), blob("video-a", 4096)).expect("w");
        let sq = FIXTURE.replace("\"media/video-a.mov\"", "\"media/it&apos;s #2 50%.mov\"");
        let sq = sq.replace("video-a.mov", "it&apos;s%20%232%2050%25.mov");
        let sq = sq.replace('"', "'");
        let m2 = mt(&sq, &roots).expect("m2");
        assert!(m2.contains("it&apos;s%20%232%2050%25.mov") && dm(&m2, &roots).expect("d2") == sq);
        let f16 = |x: &str| assert_eq!(dm(x, &roots).expect_err(x).rule, "F-16");
        let bad = "file:///etc/passwd|ééé|file:///__ROOT__/r9/media/video-b.mov|\
        file:///__ROOT__/r0/media/video-b.mov?q=1|file:///__ROOT__/r0/media/video b.mov|\
        @..%2f..%2fetc/passwd|@video-b.mov?q=/etc/passwd|@video%+5.mov";
        for u in bad.split('|') {
            let x = format!("<fcpxml><media-rep src='{}'/></fcpxml>", u.replace('@', &m));
            f16(&x);
        }
        f16(&ed.replace("<fcpxml>", "<fcpxml><note>/<!--c-->etc/passwd</note>"));
        f16(&ed.replace("<fcpxml>", "<fcpxml><b xmlns:x='/etc/1998/namespace'/>"));
        let sat = ed.replace("src=", &format!("src={}=", " ".repeat(260)));
        assert_eq!(dm(&sat, &roots).expect_err("R12").rule, "R12");
        let rel = R::from([("r0".into(), "rel".into())]);
        let bad_id = R::from([("r/0".into(), dir.clone())]);
        assert_eq!(dm(&ed, &rel).expect_err("r").rule, "F-16");
        assert_eq!(mt(FIXTURE, &bad_id).expect_err("r").rule, "F-16");
        let v = dir.join("media/video-a.mov");
        let mut fl = blob("video-a", 4096);
        fl[0] ^= 1;
        for d in [blob("video-a", 10), fl] {
            std::fs::write(&v, d).expect("w");
            assert_eq!(mt(FIXTURE, &roots).expect_err("F-17").rule, "F-17");
        }
        std::fs::remove_file(&v).expect("rm");
        #[cfg(unix)]
        {
            std::os::unix::fs::symlink("/etc/passwd", &v).expect("sym");
            assert_eq!(mt(FIXTURE, &roots).expect_err("sym").rule, "F-16");
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
}
