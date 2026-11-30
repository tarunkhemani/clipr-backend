"""Small deterministic sources for geometry and frame/audio mapping verification."""
from pathlib import Path
from PIL import Image, ImageDraw
from app.media.probe import binary
from app.media.process import run_process


def generate(folder: Path):
    folder.mkdir(parents=True, exist_ok=True)
    image = Image.new("RGB", (160, 100))
    draw = ImageDraw.Draw(image)
    for box, color in [((0, 0, 79, 49), "red"), ((80, 0, 159, 49), "lime"),
                       ((0, 50, 79, 99), "blue"), ((80, 50, 159, 99), "yellow")]:
        draw.rectangle(box, fill=color)
    image.save(folder / "quadrants.png")
    def encode(name, args):
        run_process([binary("ffmpeg"), "-v", "error", "-nostdin", *map(str, args), "-threads", "1", str(folder / name)], timeout=30)
    encode("source.mp4", ["-loop", "1", "-framerate", "25", "-i", folder / "quadrants.png", "-t", "1",
                          "-c:v", "libx264", "-pix_fmt", "yuv420p", "-bf", "0"])
    for rotation in (90, 180, 270):
        encode(f"rotated{rotation}.mp4", ["-display_rotation:v:0", str(rotation), "-i", folder / "source.mp4", "-c", "copy"])
    encode("sar.mp4", ["-i", folder / "source.mp4", "-vf", "setsar=2/1", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-bf", "0"])
    encode("rotated_sar.mp4", ["-display_rotation:v:0", "90", "-i", folder / "sar.mp4", "-c", "copy"])
    encode("narrow.mp4", ["-i", folder / "source.mp4", "-vf", "scale=90:200,setsar=1", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-bf", "0"])
    encode("offset.mp4", ["-copyts", "-itsoffset", "5", "-i", folder / "source.mp4", "-c", "copy"])
    encode("tone.wav", ["-f", "lavfi", "-i", "sine=frequency=880:sample_rate=48000:duration=0.5", "-c:a", "pcm_s16le"])
    encode("delayed_audio.mp4", ["-i", folder / "source.mp4", "-itsoffset", "0.3", "-i", folder / "tone.wav",
                                  "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy", "-c:a", "aac"])
    encode("audio_tail.mp4", ["-i", folder / "source.mp4", "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=1.4",
                               "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy", "-c:a", "aac"])
    encode("video_delay.mp4", ["-itsoffset", "0.2", "-i", folder / "source.mp4", "-i", folder / "tone.wav",
                                "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy", "-c:a", "aac"])
    for index, color in enumerate(("red", "lime", "blue", "yellow", "magenta", "cyan")):
        Image.new("RGB", (96, 64), color).save(folder / f"color{index}.png")
    expression = "if(eq(N,0),0,if(eq(N,1),2,if(eq(N,2),7,if(eq(N,3),10,if(eq(N,4),16,19)))))"
    encode("vfr.mp4", ["-framerate", "20", "-i", folder / "color%d.png", "-vf", "setpts='" + expression + "'",
                        "-fps_mode", "vfr", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-bf", "0"])
    encode("ntsc.mp4", ["-framerate", "30000/1001", "-i", folder / "color%d.png", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-bf", "0"])
    return folder
