#!/usr/bin/env bash
# S0R spike: generate hand-written FCPXML test files (no Python).
set -euo pipefail
D="$(cd "$(dirname "$0")" && pwd)"
M="$D/media"
OUT="$D/fcpxml"
mkdir -p "$OUT"

hdr() { # $1 version
cat <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE fcpxml>
<fcpxml version="$1">
EOF
}

fmt='<format id="r1" name="FFVideoFormat1080p30" frameDuration="1/30s" width="1920" height="1080" colorSpace="1-1-1 (Rec. 709)"/>'
title_fx='<effect id="r9" name="Basic Title" uid=".../Titles.localized/Bumper:Opener.localized/Basic Title.localized/Basic Title.moti"/>'

media_file() { # $1 version
hdr "$1"
cat <<EOF
  <resources>
    $fmt
    <asset id="r2" name="clipA" start="0s" duration="5s" hasVideo="1" format="r1" hasAudio="1" audioSources="1" audioChannels="2" audioRate="48000">
      <media-rep kind="original-media" src="file://$M/clipA.mp4"/>
      <metadata><md key="org.paiml.project.asset.0.sha256" value="asset-level-md"/></metadata>
    </asset>
    <asset id="r3" name="clipB" start="0s" duration="5s" hasVideo="1" format="r1" hasAudio="1" audioSources="1" audioChannels="2" audioRate="48000">
      <media-rep kind="original-media" src="file://$M/clipB.mp4"/>
    </asset>
    <asset id="r4" name="dialogue" start="0s" duration="10s" hasAudio="1" audioSources="1" audioChannels="2" audioRate="48000">
      <media-rep kind="original-media" src="file://$M/dialogue.wav"/>
    </asset>
    <asset id="r5" name="music" start="0s" duration="10s" hasAudio="1" audioSources="1" audioChannels="2" audioRate="48000">
      <media-rep kind="original-media" src="file://$M/music.wav"/>
    </asset>
  </resources>
  <library>
    <event name="S0R">
      <project name="S0R-media-$1">
        <sequence format="r1" duration="9s" tcStart="0s" tcFormat="NDF" audioLayout="stereo" audioRate="48k">
          <spine>
            <asset-clip ref="r2" offset="0s" name="clipA" duration="5s" format="r1" tcFormat="NDF" audioRole="effects">
              <asset-clip ref="r4" lane="-1" offset="0s" name="dialogue" duration="9s" audioRole="dialogue">
                <adjust-volume>
                  <param name="amount">
                    <keyframeAnimation>
                      <keyframe time="0s" value="0dB"/>
                      <keyframe time="2s" value="-12dB"/>
                    </keyframeAnimation>
                  </param>
                </adjust-volume>
              </asset-clip>
              <asset-clip ref="r5" lane="-2" offset="0s" name="music" duration="9s" audioRole="music">
                <audio-channel-source srcCh="1, 2" role="music" fadeIn="1s"/>
              </asset-clip>
              <caption lane="1" offset="15/30s" name="cap1" start="15/30s" duration="75/30s" role="SRT?captionFormat=SRT.en">
                <text placement="bottom"><text-style ref="ts1">Hello caption one</text-style></text>
                <text-style-def id="ts1"><text-style font=".AppleSystemUIFont" fontSize="13" fontFace="Regular" fontColor="1 1 1 1" backgroundColor="0 0 0 1" tabStops="28.0L 56.0L"/></text-style-def>
              </caption>
              <marker start="1s" duration="1/30s" value="M1-marker"/>
              <metadata><md key="org.paiml.project.kind" value="media"/><md key="org.paiml.project.id" value="s0r-media"/></metadata>
            </asset-clip>
            <asset-clip ref="r3" offset="5s" name="clipB-trimmed" start="1s" duration="4s" format="r1" tcFormat="NDF" audioRole="effects"/>
          </spine>
          <metadata><md key="org.paiml.project.seqlevel" value="sequence-level-md"/></metadata>
        </sequence>
      </project>
    </event>
  </library>
</fcpxml>
EOF
}

kf_track() { # $1 n frames, $2 kind (pos|scale|opacity)
  local i v
  for ((i = 0; i < $1; i++)); do
    case "$2" in
      pos) v="$((i - 60)).$((i % 10))5 $(( (i * 3) % 40 - 20 )).25" ;;
      scale) v="1.$((i % 9))0 1.$((i % 9))0" ;;
      opacity) v="0.$(( (i % 9) + 1 ))" ;;
    esac
    printf '              <keyframe time="%d/30s" value="%s" interp="linear" curve="linear"/>\n' "$i" "$v"
  done
}

title_file() { # $1 version $2 md-size-bytes (0 = none)
hdr "$1"
cat <<EOF
  <resources>
    $fmt
    $title_fx
  </resources>
  <library>
    <event name="S0R">
      <project name="S0R-title-$1-$2">
        <sequence format="r1" duration="120/30s" tcStart="0s" tcFormat="NDF" audioLayout="stereo" audioRate="48k">
          <spine>
            <gap name="Gap" offset="0s" start="0s" duration="120/30s">
              <title ref="r9" lane="1" offset="0s" name="T1" start="0s" duration="120/30s">
                <text><text-style ref="tt1">S0R</text-style></text>
                <text-style-def id="tt1"><text-style font="Helvetica" fontSize="63" fontColor="1 1 1 1"/></text-style-def>
                <adjust-transform position="0 0" scale="1 1">
                  <param name="position">
                    <keyframeAnimation>
EOF
kf_track 120 pos
cat <<EOF
                    </keyframeAnimation>
                  </param>
                  <param name="scale">
                    <keyframeAnimation>
EOF
kf_track 120 scale
cat <<EOF
                    </keyframeAnimation>
                  </param>
                </adjust-transform>
EOF
if [ "$2" -gt 0 ]; then
  printf '                <metadata><md key="org.paiml.sim.e.t1.pos.x" value="b64le-f64:'
  head -c "$2" /dev/zero | tr '\0' 'A'
  printf '"/></metadata>\n'
fi
cat <<EOF
              </title>
              <metadata><md key="org.paiml.sim.gaplevel" value="gap-level-md"/></metadata>
            </gap>
          </spine>
        </sequence>
      </project>
    </event>
  </library>
</fcpxml>
EOF
}

for v in 1.13 1.12 1.11; do
  media_file "$v" > "$OUT/media-$v.fcpxml"
  title_file "$v" 0 > "$OUT/title-$v.fcpxml"
done
for sz in 65536 524288 2097152 5242880; do
  title_file 1.13 "$sz" > "$OUT/title-md$sz.fcpxml"
done
ls -la "$OUT"
