"""Generate tiny, provider-free fixtures. No external original videos needed."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.core.settings import BACKEND_ROOT, media_binary


def generate(output: Path) -> dict:
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    ffmpeg, ffprobe = media_binary("ffmpeg"), media_binary("ffprobe")
    specifications = {
        "landscape_audio.mp4": ["-f", "lavfi", "-i", "testsrc2=size=320x180:rate=25:duration=1.2", "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=16000:duration=1.2", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest"],
        "narrow_silent.mp4": ["-f", "lavfi", "-i", "testsrc2=size=180x400:rate=25:duration=1", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-an"],
        "audio_only.wav": ["-f", "lavfi", "-i", "sine=frequency=660:sample_rate=16000:duration=1", "-c:a", "pcm_s16le"],
    }
    manifest = {"generator_version": 1, "provenance": "Locally generated FFmpeg test patterns and tones; no speech, people or provider use", "fixtures": {}}
    for name, arguments in specifications.items():
        path = output / name
        subprocess.run([ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin", "-y", *arguments, "-threads", "1", str(path)], check=True, capture_output=True, timeout=30)
        probe = subprocess.run([ffprobe, "-v", "error", "-show_format", "-show_streams", "-of", "json", str(path)], check=True, capture_output=True, text=True, timeout=10)
        metadata = json.loads(probe.stdout)
        # Verify full decoding, not merely container existence.
        subprocess.run([ffmpeg, "-v", "error", "-xerror", "-nostdin", "-i", str(path), "-f", "null", "-"], check=True, capture_output=True, timeout=30)
        manifest["fixtures"][name] = {"sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "bytes": path.stat().st_size, "duration": metadata["format"]["duration"], "streams": [{key: s[key] for key in ("codec_type", "codec_name", "width", "height", "r_frame_rate", "sample_rate") if key in s} for s in metadata["streams"]], "decode_passed": True}
    for name, payload in {"corrupt.mp4": b"not a video", "provider_html.jpg": b"<!doctype html><title>Provider error</title>"}.items():
        path = output / name
        path.write_bytes(payload)
        manifest["fixtures"][name] = {"sha256": hashlib.sha256(payload).hexdigest(), "bytes": len(payload), "expected": "reject_as_invalid_media"}
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=BACKEND_ROOT / "tests" / "fixtures" / "generated")
    args = parser.parse_args()
    manifest = generate(args.output)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
