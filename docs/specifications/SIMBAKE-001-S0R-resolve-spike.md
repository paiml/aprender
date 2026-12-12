# SIMBAKE-001 S0R: Resolve Studio spike findings

Spec: SIMBAKE-001 rev 6, section 7 (resolve spike S0R). Issues: #8431 (SIMBAKE), #8436 (S0R).
Scripts: `docs/specifications/simbake-s0r/` (`gen.sh`, `s0r.lua`).

This file records the first S0R run (2026-12-10); its limits are listed below. Each row is one trial of one encoding. Cells with no recorded value say **not recorded**.

## Environment

- DaVinci Resolve Studio 20.3.2.0009 on Linux x86_64, started headless (`-nogui`) on a private virtual display.
- Driven by `fuscript -l lua s0r.lua <s0r-dir>`.
- Import: `MediaPool:ImportTimelineFromFile`. Export: `Timeline:Export(path, EXPORT_FCPXML_1_10, EXPORT_NONE)`.

## Provenance and limits

- `gen.sh` writes the input files to `fcpxml/` next to itself and expects the media inputs in `media/` next to itself: `clipA.mp4`, `clipB.mp4`, `dialogue.wav`, `music.wav`. `s0r.lua` takes that directory as `<s0r-dir>` and writes to `<s0r-dir>/export/`, which neither script creates. The media files are not committed, so the run cannot be repeated from this directory alone.
- The script was run more than once. The retained run log records the last attempt. In that attempt the media timelines report `EXPORT 1.10 -> false`; the cause was not investigated. The media export files read for the table were written by an earlier attempt, which the retained log does not record. The run notes list four scratch projects, all deleted after the run.

## Findings (one row per SIMBAKE-001 rev 6 section 7 item)

| # | Item (section 7) | Imported | Survived the round trip | Did not survive | Not recorded |
|---|---|---|---|---|---|
| 1a | Media timeline: 2 video clips | yes (1.13, 1.12, 1.11) | Both clips on the spine. Cut at 5 s. | Clip and asset names rewritten to the file name. Asset paths come back absolute. | — |
| 1b | 2 audio lanes with roles | yes | Both lanes come back as separate audio tracks (dialogue, music). | Lane numbers renumbered: input `-1` and `-2` become `2` and `3`. Audio roles dropped (no role attribute in the export). | Role fallback (no fallback was tried). |
| 1c | 1 caption, inline | yes (no import error) | Nothing. Subtitle tracks = 0 after import. | Inline caption not in the export. | Sidecar `.srt` captions (not tried). |
| 1d | 1 marker | yes | Nothing in the export. | Marker not in the export. | Whether the marker exists in Resolve after import. The input marker is on a clip and `s0r.lua` reads timeline markers only. |
| 1e | 1 volume keyframe pair | yes | Both keyframes: `0` at 0 s and `-12` at 2 s. | Unit suffix `dB` dropped from the values. | — |
| 1f | 1 fade | yes | Nothing. | Fade-in (`fadeIn="1s"`) not in the export. | — |
| 1g | 1 ripple trim | yes | Trim kept: clip B start 1 s, duration 4 s (`start="1/1s" duration="4/1s"`). | None. | — |
| 2 | 1 title, 120 linear position keyframes, scale and opacity tracks | yes (one `Text` item on video track 2) | 1 position keyframe (the first value, `-60.05 -20.25`) and 1 scale keyframe (`1 1`), both at `time="-1073741824/15s"`, which is not one of the input times. | 120 position keyframes became 1; 120 scale keyframes became 1. | Opacity track: not in the generated file, so not measured. Whether keyframes were lost on import or on export. |
| 3 | `md` keys: small (at asset, clip, sequence, gap), and 64 KB, 512 KB, 2 MB, 5 MB on a title | yes, at every size tested (import not refused) | Nothing. No `metadata` element in any export. | Small keys at asset, clip, sequence and gap placement: dropped. Large values on a title (64 KB, 512 KB, 2 MB, 5 MB): dropped. | 10 small keys (the generator wrote 5: asset 1, clip 2, sequence 1, gap 1). Large values at sequence and gap placement (only title placement was tested). Small keys on a title. |
| 4 | Same file declared 1.13, 1.12, 1.11 | all three import; the imported timelines are identical | n/a | n/a | Export version other than 1.10 (every export was requested as 1.10). |
| uid | Generator and title `uid`s | title imported | The title effect is written back under the name `Basic Title`. | — | Title `uid` value in the export (not recorded). Generator `uid` (no generator was tried). |

## What SIMBAKE-001 rev 6 takes from this run

The values are the spec's (sections 3, 7 and 14). The basis column separates what this run measured from what is the spec's own rule.

| Decision | Value | Basis |
|---|---|---|
| FCPXML version (F-8c) | **1.13** | Measured: all three declared versions import with identical results. |
| Captions mode | **`captions = "cited"`** | Measured: import raised no error, and the inline caption gave no subtitle track. Spec rule (section 3.4): captions are written inline only if S0R shows Resolve imports them, otherwise `cited`. Not measured: whether Resolve reads a sidecar `.srt`. |
| Exact tier storage | Keep the original file; `dematerialize` any export that is stored. | Measured: no `md` key tested came back in an export (row 3). The `dematerialize` requirement is the spec's rule; this run did not measure it. Not measured: small `md` on a title. |
| `md` placement | No placement survived, so this run does not select one. | Row 3. |
| Chunk size | Section 7: import does not constrain the chunk size, and the RK-5 sidecar is not needed for import. | Measured on title placement only: import was not refused at 64 KB, 512 KB, 2 MB or 5 MB, and no export carried the values. Not measured: large values at sequence or gap placement, and whether Resolve kept the values after import. RK-5 also names a Resolve that strips large values; section 7 reads the trigger as import. |
| Role fallback | Not decided. Roles do not survive, and no fallback was tested. | Row 1b. |
| Portable-look `uid`s | Not decided. Neither the exported title `uid` nor a generator `uid` is recorded. | uid row. |
| Portable tier | Keyframes did not survive in this shape. The portable tier is deferred to slice S3p (D52, SIMBAKE-001 rev 6 section 14). | Row 2. |

## Not recorded in this run (owed before the portable tier is decided)

1. Whether keyframes are lost on import or on export. Read the item's properties inside Resolve after import.
2. Transform keyframes on a video clip (`asset-clip > adjust-transform`). Volume keyframes on a clip did survive.
3. Other spellings of the keyframe attributes. The run used `interp="linear" curve="linear"` and frame-step times (`n/30s`).
4. Opacity keyframes. The generator has a branch for them, but no file used it.
5. A stock shape generator and its `uid`, and the `uid` of the exported title. Only a title was tried.
6. Captions imported from a sidecar `.srt` rather than inline.
7. Sequence and gap `md` at large sizes, and small `md` at title placement.
