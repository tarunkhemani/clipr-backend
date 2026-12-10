"""Draw the original Tidal Run slalom and encode one complete circuit."""
import argparse
import math
import os
from pathlib import Path
import random
import subprocess
import tempfile

from PIL import Image, ImageDraw


WIDTH, HEIGHT = 540, 384
CIRCUIT, FRAMES, FPS = 1152, 360, 30
PILOT_Y = 231
TAU = math.tau
ART_DIR = Path(__file__).resolve().parent


def lane(distance):
    angle = TAU * distance / CIRCUIT
    return WIDTH / 2 + 79 * math.sin(2 * angle + 0.6) + 23 * math.sin(angle - 0.8)


def bank(y, side):
    angle = TAU * y / CIRCUIT + side * 2.4
    return round(43 + 19 * math.sin(3 * angle) + 13 * math.cos(5 * angle)
                 + 9 * math.sin(13 * angle) + 4 * math.cos(24 * angle))


def rock(draw, x, y, size):
    """A sunlit, faceted sea stack with shallow water at its foot."""
    def face(points, fill):
        draw.polygon([(round(x + dx * size), round(y + dy * size)) for dx, dy in points], fill)

    draw.ellipse((x - size - 4, y + size // 3 - 4, x + size + 6, y + size // 3 + 7), "#99cfb8")
    draw.ellipse((x - size, y + size // 3, x + size + 11, y + size // 3 + 5), "#33797a")
    face([(-1, .27), (-.78, -.56), (-.34, -1.05), (.35, -1.15), (.87, -.58), (1, .33), (.35, .51), (-.55, .48)], "#a9634d")
    face([(-1, .27), (-.78, -.56), (-.34, -1.05), (.35, -1.15), (.15, -.56), (-.5, -.29)], "#edbb83")
    face([(-.5, -.29), (.15, -.56), (.35, -1.15), (.87, -.58), (.45, -.24), (.21, .45), (-.53, .46)], "#d68b64")
    face([(.45, -.24), (.87, -.58), (1, .33), (.51, .48), (.18, .46)], "#91584a")
    face([(-.77, -.56), (-.33, -1.04), (.32, -1.13), (.04, -.92)], "#f6d9a4")


def make_world():
    water = Image.new("RGB", (WIDTH, CIRCUIT), "#236876")
    draw = ImageDraw.Draw(water)
    for y in range(CIRCUIT):
        for side in (0, 1):
            reach = bank(y, side)
            start, end = (0, 1) if side == 0 else (WIDTH - 1, -1)
            for width, ink in ((35, "#297780"), (20, "#438e8c"), (8, "#71aaa0"),
                               (3, "#c8ddbc"), (0, "#a46952"), (-4, "#c88c65"),
                               (-10, "#e3ac78"), (-16, "#edc68c")):
                draw.line((start, y, start + max(0, reach + width) * end, y), ink)

    rng = random.Random(8251)
    for _ in range(930):
        x, y = rng.randrange(WIDTH), rng.randrange(CIRCUIT)
        on_land = x < bank(y, 0) - 11 or x > WIDTH - bank(y, 1) + 11
        if on_land:
            ink = rng.choice(("#dba574", "#f5d59a", "#c99569"))
            draw.line((x, y, x + rng.randint(1, 4), y), ink)
        elif bank(y, 0) + 20 < x < WIDTH - bank(y, 1) - 20:
            width = rng.randrange(4, 18)
            ink = rng.choice(("#377986", "#2c7180", "#2c7180", "#357b85"))
            for wrapped_y in (y, y - CIRCUIT):
                draw.line([(x, wrapped_y + 1), (x + 3, wrapped_y),
                           (x + width, wrapped_y), (x + width + 2, wrapped_y - 1)], ink)
    for side in (0, 1):
        for index in range(31):
            y = (index * 37 + rng.randrange(16) + side * 14) % CIRCUIT
            edge = bank(y, side) - 20
            if edge < 8:
                continue
            x = rng.randrange(max(1, edge - 20), edge)
            x = x if side == 0 else WIDTH - 1 - x
            # Low succulents on the high banks, in two planes of light.
            for cy in (y - CIRCUIT, y, y + CIRCUIT):
                for dx, dy, size in ((-3, 1, 4), (2, 2, 4), (0, -2, 4), (5, -1, 3)):
                    draw.ellipse((x + dx - size, cy + dy - size, x + dx + size, cy + dy + size), "#728966")
                    draw.ellipse((x + dx - size, cy + dy - size, x + dx + 1, cy + dy), "#9aaa75")

    for i in range(6):
        distance = 76 + i * CIRCUIT // 6
        centre = lane(distance)
        side = 1 if centre < WIDTH / 2 else -1
        for offset, along, size in ((86, 4, 21), (111, 32, 9), (-142, -59, 12)):
            x, y = round(centre + side * offset), (-distance + along) % CIRCUIT
            for wrapped_y in (y - CIRCUIT, y, y + CIRCUIT):
                rock(draw, x, wrapped_y, size)
    tiled = Image.new("RGB", (WIDTH, CIRCUIT * 2))
    tiled.paste(water, (0, 0))
    tiled.paste(water, (0, CIRCUIT))
    return tiled


def draw_gate(draw, x, y, distance_ahead, phase):
    for side in (-1, 1):
        anchor = x + side * 30
        draw.ellipse((anchor - 6, y + 2, anchor + 9, y + 8), "#164c5b")
        draw.ellipse((anchor - 6, y - 4, anchor + 6, y + 4), "#e8dfb9")
        draw.ellipse((anchor - 4, y - 4, anchor + 4, y + 1), "#b35143")
        draw.line((anchor, y - 3, anchor, y - 17), "#263f4c", 2)
        draw.polygon([(anchor + side, y - 17), (anchor + side * 10, y - 15),
                      (anchor + side, y - 11)], "#f8b274")
    if distance_ahead > 0:
        radius = 4 + abs(math.sin(phase)) * 3
        draw.polygon([(x, y - 9), (x + radius, y), (x, y + 6), (x - radius, y)], "#ffd879")
        draw.polygon([(x, y - 9), (x + radius, y), (x, y + 6)], "#d48e4f")
    elif distance_ahead > -30:
        radius = 8 - distance_ahead * .7
        for i in range(5):
            dx, dy = math.cos(TAU * i / 5) * radius, math.sin(TAU * i / 5) * radius
            draw.line((x + dx * .82, y + dy * .82, x + dx, y + dy), "#f9de99", 2)


def draw_boat(draw, distance):
    for side in (-1, 1):
        for depth in range(9, 91):
            age = depth / 91
            end = depth + 1
            def wake(at):
                width = 6 + .25 * at + 2 * math.sin((distance - at) * TAU / 48)
                return round(lane(distance - at) + side * width), PILOT_Y + at
            gap = (depth - distance) % 18
            if age < .32 or gap < 17 - 9 * age:
                ink = "#c2ded0" if age < .28 else "#76b4af" if age < .55 else "#438a92"
                draw.line([wake(depth), wake(end)], ink, 3 if age < .45 else 2)

    angle = math.atan((lane(distance + 1) - lane(distance - 1)) / 2)
    sine, cosine = math.sin(angle), math.cos(angle)
    def boat_face(points, ink, shadow=0):
        coords = [(round(lane(distance) + u * cosine - v * sine + shadow),
                   round(PILOT_Y + u * sine + v * cosine + shadow)) for u, v in points]
        draw.polygon(coords, ink)

    hull = [(0, -24), (5, -18), (10, -5), (16, 9), (14, 16), (8, 14),
            (5, 19), (-5, 19), (-8, 14), (-14, 16), (-16, 9), (-10, -5), (-5, -18)]
    boat_face(hull, "#174c5a", 4)
    boat_face(hull, "#263f4a")
    boat_face([(0, -22), (6, -13), (10, 3), (5, 16), (-5, 16), (-10, 3), (-6, -13)], "#f8ddad")
    boat_face([(-9, -3), (-6, 8), (-11, 13), (-14, 13), (-13, 7)], "#f29455")
    boat_face([(9, -3), (6, 8), (11, 13), (14, 13), (13, 7)], "#e1774b")
    boat_face([(0, -20), (3, -14), (2, -8), (-2, -8), (-3, -14)], "#eb8651")
    boat_face([(0, -10), (6, -2), (5, 6), (0, 8), (-5, 6), (-6, -2)], "#254851")
    boat_face([(-1, -8), (2, -5), (-3, 2), (-4, -1)], "#94d4c7")
    boat_face([(-4, 11), (4, 11), (4, 14), (-4, 14)], "#cf704c")


def frame(index, world):
    distance = (index % FRAMES) * CIRCUIT / FRAMES
    top = (round(-distance) - PILOT_Y) % CIRCUIT
    picture = world.crop((0, top, WIDTH, top + HEIGHT))
    draw = ImageDraw.Draw(picture)
    for i in range(6):
        gate = 76 + i * CIRCUIT // 6
        ahead = (gate - distance + CIRCUIT / 2) % CIRCUIT - CIRCUIT / 2
        y = round(PILOT_Y - ahead)
        if -35 < y < HEIGHT + 35:
            draw_gate(draw, round(lane(gate)), y, ahead, TAU * distance / 96)
    draw_boat(draw, distance)
    return picture


def encode(ffmpeg, output):
    world = make_world()
    with tempfile.TemporaryDirectory(dir=output.parent) as scratch:
        candidate = Path(scratch) / output.name
        command = [ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin", "-f", "rawvideo",
                   "-pix_fmt", "rgb24", "-video_size", f"{WIDTH}x{HEIGHT}", "-framerate", str(FPS),
                   "-i", "pipe:0", "-an", "-vf", "scale=1080:768:flags=neighbor:out_color_matrix=bt709,setsar=1",
                   "-c:v", "libx264", "-preset", "medium", "-crf", "22", "-g", "60", "-pix_fmt", "yuv420p",
                   "-color_primaries", "bt709", "-colorspace", "bt709", "-color_trc", "bt709",
                   "-movflags", "+faststart", str(candidate)]
        with subprocess.Popen(command, stdin=subprocess.PIPE) as process:
            for index in range(FRAMES):
                process.stdin.write(frame(index, world).tobytes())
            process.stdin.close()
            if process.wait():
                raise RuntimeError("FFmpeg could not encode the arcade loop.")
        candidate.replace(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ffmpeg", default=os.environ.get("CLIPR_FFMPEG", "ffmpeg"))
    parser.add_argument("--output", type=Path, default=ART_DIR / "tidal-run.mp4")
    args = parser.parse_args()
    encode(args.ffmpeg, args.output)
