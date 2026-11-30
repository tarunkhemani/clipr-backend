# Synthetic and original-source fixtures

Run `python tools/generate_fixtures.py` from backend (or use the root-relative
command in SETUP.md). The ignored `generated/` directory contains:

- `landscape_audio.mp4`: 1.2 s, 320x180, 25 fps H.264/AAC test pattern and tone.
- `narrow_silent.mp4`: 1 s, 180x400, 25 fps H.264, no audio stream.
- `audio_only.wav`: 1 s, 16 kHz mono PCM tone.
- `corrupt.mp4` and `provider_html.jpg`: intentionally invalid media.
- `manifest.json`: generated hashes, measured streams/durations and decode results.

These are deterministic inputs to correctness checks, not examples of editorial
quality. Encoded bytes may vary across FFmpeg versions; retain the manifest with
each run. Fixtures never need paid APIs, cookies, external sources or ShortGPT.

P03/P04 will extend this set with rotation/SAR/VFR and timed speech/captions.
P07/P09 require original, permitted dialogue and cricket videos with source hashes,
thought/play boundaries and subject/action annotations. Two Creative Commons club
cricket recordings supply a development wicket and between-ball controls. The
[cricket annotations](../../../review/p09/CRICKET-ORIGINALS.md) identify the
original downloads and checksums. Independent dialogue and cricket holdouts, a
scored/replayed cricket example and any provider use for that corpus remain open.

Phase 8 creates its media in isolated pytest data directories with
`tools/generate_shot_fixture.py`. `reaction_source` supplies the short cutaway and
flash, `screen_source` supplies a cited screen change, and `two_face_source`
supplies two distant required rectangles with simultaneous reactions at 2.00 s.
Its optional hard cut occurs at 2.40 s. These fixtures use FFmpeg-generated
pictures, one generated audio track and offline speech/selection responses.
Supplied marker boxes isolate composition from detector accuracy.

The paired fit and panel exports, source hashes, source intervals, caption
exclusions and decoded frame records are archived under
[`review/p08/two-faces`](../../../review/p08/two-faces/summary.json). P08.1 also
has 28 labelled source frames from one development recording, with Haar and YuNet
results at the same picture size. A second recording has 47 labelled worker-proxy
frames, three reappearances and eight source-frame camera cuts. Its replay uses
both archived detector streams and hand-marked boxes. P08.5 still needs independent
phone judgments on fixed cuts. [First detector comparison](../../../review/p08/detectors/README.md) ·
[Crossing, occlusion, camera cuts and reproduction](../../../review/p08/tracking/README.md)

The whole NASA Johnson *Surface Tension* recording is reserved for P08.5's
hand demonstration. Its 9,824 frames, original audio and 76 published caption
cues passed verification. Independent beat and region marks are outstanding.
[Recording, rights and setup](../../../review/p08/phone/README.md) ·
[Source-only editor sheet](../../../review/p08/phone/EDITOR.md)

The F75 performance fixture replays the captured three-cut debate selection in an
isolated store. Its cold worker render, reopened proxy and shot map, and decoded
portrait exports use the original job budget. [Timings, commands and files](../../../review/p08/ranked-timing/README.md)

P08.4 reuses the two-face source for a creator correction on one shot of one
of two captured clips. It adds a moving protected-region case, an older opaque
crop with unavailable observations, and a real ranked-route transcript check.
All source pictures, tone audio, word records and marker boxes remain synthetic
or offline fixtures. The corrected download, unchanged sibling, source hashes,
decoded frames and 360 px keyboard/restart checks are archived in
[`review/p08/manual`](../../../review/p08/manual/summary.json) and
[the manual framing report](../../../review/p08/MANUAL-FRAMING.md).
