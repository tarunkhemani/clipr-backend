# Gameplay footage

For each new job, select **GTA** or **Subway Surfers**. The selected recording is center-cropped to 1080 × 768 H.264 at 30 fps. The game is silent and has no added text. Clipr keeps the source clip’s audio. The identities and frame counts are in [arcade_split.py](../arcade_split.py).

- [GTA 5 Gameplay No Copyright 1 HOUR (Mega Ramp)](https://www.youtube.com/watch?v=74voi0vlxHE) by [OrbitalNCG +](https://www.youtube.com/channel/UC0KcdakmljclXQINg5QJ6jQ), Creative Commons Attribution on YouTube. Only 0:00–2:15 was fetched and adapted from format 399. The creator requests credit in the description. The picker links to the credit and Clipr leaves approved posting text intact.
- [Subway Surfers (2026) gameplay](https://www.youtube.com/watch?v=i0M4ARe9v0Y) by [Subway Surfers](https://www.youtube.com/channel/UCvyN-kMH-IrXzWNeZaQ_XaQ), described by the uploader as free to use. All 5:11 of format 399 is stored at source speed. Clipr applies 1.5× to the lower panel on initial render and stores the playback rate for previews and edits.

## Previously saved GTA clips

Older saved recipes use **GTA 5 Epic Mega Ramp Gameplay** by **Dope Gameplays**, YouTube video `ZUtPoZeoQ1Y`. YouTube lists the license as Creative Commons Attribution (reuse allowed), and the creator asks for channel credit. The stock picture carries “Gameplay by @DopeGameplays.” MP4s that include this footage also carry the creator, source URL, license and adaptation in their comment metadata. [Original video](https://www.youtube.com/watch?v=ZUtPoZeoQ1Y) · [Creator](https://www.youtube.com/@DopeGameplays) · [Bundled footage](gta-mega-ramp.mp4)

The downloaded video-only track was YouTube format 399, 1920 × 1080 at 60 fps. Its SHA-256 was `753976565f39e4aa812f359c6e8b8b518762d738374f271a3d0d5bc2029eb5f4`. The bundled track starts 0.75 s into the recording, after its opening fade. It plays at the original speed, center-cropped to 1080 × 768 at 30 fps. The upper video supplies the audio.

The bundled H.264 MP4 has 13,670 frames, runs for 455.666667 s and occupies 94,282,633 bytes. Its SHA-256 is `551fd4ab965f9779b8a239d9125508063ab4a37c8d9703246af445ebd1ef2066`. Clipr uses the cut’s source start in whole seconds to choose a reproducible section of the reel that fits its duration. The same saved cut gets the same stock pictures in previews and exports. A cut longer than the reel starts the game at zero and loops it.

## Previously saved Tidal Run clips

Saved `tidal-run-v1` recipes refer to the original top-down speedboat slalom. Its generator draws the boat, course, shoreline, flags, rocks, water and pickups from geometric primitives. [Source generator](generate.py) · [Legacy footage](tidal-run.mp4)

The release file contains 360 H.264 frames at 30 fps, giving a 12-second loop. It uses a 1080 × 768 square-pixel frame and BT.709 YUV 4:2:0 colour. The file is 655,755 bytes. Its SHA-256 is `957b5f736bd1a4b401a8d6833b42fa79410b2feb73b0d5711ea2d11f6ccf1162`.

To regenerate from the backend directory, use the project Python environment and an FFmpeg build with libx264. The generator reads `CLIPR_FFMPEG` or finds `ffmpeg` on PATH.

```sh
python app/media/arcade/generate.py
ffprobe -v error -count_frames -show_streams -show_format app/media/arcade/tidal-run.mp4
ffmpeg -v error -xerror -stream_loop 1 -i app/media/arcade/tidal-run.mp4 -f null -
```

FFmpeg decoded two complete circuits. At phone width, decoded frames 0, 23, 147 and 267 show the boat's approach, the gate and turns in both directions. The generator returns to exactly the first picture at frame 360. Measured on 270 × 192 decoded grayscale frames, the mean absolute pixel change across the wrap was 4.2208 on a 0–255 scale. The other adjacent frames ranged from 3.7975 to 5.1158. Encoder versions can change the MP4 checksum.
