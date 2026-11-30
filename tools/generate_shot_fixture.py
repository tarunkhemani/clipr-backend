"""Generate mapped shot, screen and multiple-region framing fixtures."""
from app.media.probe import binary
from app.media.process import run_process


def reaction_source(path):
    reaction = "between(n,56,65)"
    picture = ",".join([
        "drawbox=x=26:y=32:w=64:h=118:color=red:t=fill",
        f"drawbox=x=0:y=0:w=iw:h=ih:color=0x9c6430:t=fill:enable='{reaction}'",
        f"drawbox=x=230:y=32:w=64:h=118:color=lime:t=fill:enable='{reaction}'",
        "drawbox=x=0:y=0:w=iw:h=ih:color=white:t=fill:enable='eq(n,100)'",
    ])
    run_process([binary("ffmpeg"), "-v", "error", "-f", "lavfi", "-i", "color=0x203060:s=320x180:r=25:d=6",
        "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=16000:duration=6", "-vf", picture,
        "-c:v", "libx264", "-threads", "2", "-pix_fmt", "yuv420p", "-c:a", "aac", str(path)], timeout=30)


def screen_source(path, mode, *, digit_offset=0, cutaway=False):
    """A presenter next to a display whose right-edge digit changes from 1 to 8."""
    changed = "eq(n,50)" if mode == "flash" else "gte(n,50)"
    layers = ["drawbox=x=24:y=42:w=45:h=96:color=red:t=fill"]
    if mode != "gesture":
        panel_height = 156 if digit_offset else 144
        layers.extend([f"drawbox=x=130:y=18:w=176:h={panel_height}:color=0x182029:t=fill",
                       f"drawbox=x=130:y=18:w=176:h={panel_height}:color=white:t=3"])
    segments = [(259, 64, 25, 5), (259, 86, 25, 5), (259, 108, 25, 5),
                (259, 69, 5, 17), (259, 91, 5, 17), (279, 69, 5, 17), (279, 91, 5, 17)]
    for index, (x, y, width, height) in enumerate(segments):
        enable = f":enable='{changed}'" if index < 5 else ""
        layers.append(f"drawbox=x={x}:y={y + digit_offset}:w={width}:h={height}:color=lime:t=fill{enable}")
    if mode == "ambiguous":
        layers.append(f"drawbox=x=144:y=48:w=24:h=22:color=yellow:t=fill:enable='{changed}'")
    if cutaway:
        layers.extend(["drawbox=x=0:y=0:w=iw:h=ih:color=0x9c6430:t=fill:enable='gte(n,60)'",
                       "drawbox=x=24:y=42:w=45:h=96:color=red:t=fill:enable='gte(n,60)'"])
    run_process([binary("ffmpeg"), "-v", "error", "-f", "lavfi", "-i", "color=0x203060:s=320x180:r=25:d=4",
        "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=16000:duration=4", "-vf", ",".join(layers),
        "-c:v", "libx264", "-threads", "2", "-pix_fmt", "yuv420p", "-c:a", "aac", str(path)], timeout=30)


def two_face_source(path, *, cutaway=False):
    """Distant marked faces with simultaneous, source-frame-timed reactions.

    Red and green rectangles are the required face regions. Their small yellow
    and cyan squares change on frame 50; a viewer must see both changes together.
    The patterned audio changes at that same source time and is encoded once.
    """
    layers = (["drawbox=x=0:y=0:w=iw:h=ih:color=0x9c6430:t=fill:enable='gte(n,60)'"] if cutaway else []) + [
        "drawbox=x=40:y=130:w=50:h=64:color=red:t=fill",
        "drawbox=x=550:y=130:w=50:h=64:color=lime:t=fill",
        "drawbox=x=52:y=148:w=12:h=12:color=yellow:t=fill:enable='gte(n,50)'",
        "drawbox=x=574:y=148:w=12:h=12:color=cyan:t=fill:enable='gte(n,50)'",
    ]
    run_process([binary("ffmpeg"), "-v", "error", "-f", "lavfi", "-i", "color=0x203060:s=640x360:r=25:d=4",
        "-f", "lavfi", "-i", "aevalsrc=exprs='0.2*sin(2*PI*if(lt(t,2),440,660)*t)':s=16000:d=4",
        "-vf", ",".join(layers), "-c:v", "libx264", "-threads", "2", "-pix_fmt", "yuv420p", "-c:a", "aac",
        str(path)], timeout=30)
