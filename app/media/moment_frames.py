"""Put a few still pictures of one moment on a single sheet, for a model that can see but cannot play video."""
from io import BytesIO
from pathlib import Path

from PIL import Image, ImageChops, ImageDraw, ImageFont, ImageStat

from app.domain.export import seconds_text
from app.media.errors import MediaError
from app.media.frames import iter_source_frames
from app.media.probe import binary
from app.media.process import run_process

MOMENT_FRAMES_VERSION = "moment-frames-v1"
FRAMES = 6
COLUMNS = 3
TILE_SIDE = 480
LABEL_HEIGHT = 30
CHOSEN_FRAMES = 9
EVEN_FRAMES = 4  # The other stills go where the picture changes most.
LOOKS_A_SECOND = 4
ENDING_US = 600_000  # The last still is this long before the end, where a reaction usually is.


def frame_times(start_us, end_us, count=FRAMES):
    """Spread the pictures over the moment, each in the middle of its share."""
    return [start_us + (end_us - start_us) * (2 * index + 1) // (2 * count) for index in range(count)]


def small_frames(source_path, media, start_us, end_us, scratch):
    """Decode the moment once and return a small picture for every quarter of a second."""
    video = media.video
    run_process([binary("ffmpeg"), "-y", "-hide_banner", "-loglevel", "error", "-nostdin", "-threads", "2",
        "-ss", seconds_text(start_us), "-t", seconds_text(end_us - start_us), "-i", str(source_path),
        "-map", f"0:{video.index}", "-an", "-vf",
        f"fps={LOOKS_A_SECOND},scale=iw*sar:ih,scale='if(gt(a,1),{TILE_SIDE},-2)':'if(gt(a,1),-2,{TILE_SIDE})',setsar=1",
        "-threads", "2", "-q:v", "3", "-c:v", "mjpeg", "-f", "mjpeg", str(scratch)], timeout=60)
    return list(_jpegs(scratch.read_bytes()))


def _jpegs(data):
    start = 0
    while (start := data.find(b"\xff\xd8", start)) >= 0:
        end = data.find(b"\xff\xd9", start)
        if end < 0:
            return
        yield data[start:end + 2]
        start = end + 2


def chosen_frames(thumbnails, count=CHOSEN_FRAMES, even=EVEN_FRAMES):
    """Pick stills spread over the moment, one at its end, and then those that differ most from every still picked so far.

    A quick reaction in another shot looks unlike the rest, so it gets a still, however short it is.
    """
    total = len(thumbnails)
    if total <= count:
        return list(range(total))
    picked = list(dict.fromkeys([*((2 * index + 1) * total // (2 * even) for index in range(even)),
                                 max(0, total - 1 - ENDING_US * LOOKS_A_SECOND // 1_000_000)]))

    def difference(left, right):
        return sum(ImageStat.Stat(ImageChops.difference(thumbnails[left], thumbnails[right])).mean)

    nearest = [min(difference(index, other) for other in picked) for index in range(total)]
    while len(picked) < count:
        # Blends between two shots differ from both, but a neighbour of the same shot shows more.
        best = max((index for index in range(total) if index not in picked), key=lambda index: nearest[index])
        picked.append(best)
        nearest = [min(old, difference(index, best)) for index, old in enumerate(nearest)]
    return sorted(picked)


def chosen_tiles(source_path, media, start_us, end_us, scratch):
    frames = small_frames(source_path, media, start_us, end_us, scratch)
    thumbnails = []
    for data in frames:
        with Image.open(BytesIO(data)) as frame:
            thumbnails.append(frame.convert("RGB").resize((32, 18), Image.Resampling.BOX))
    tiles = []
    for index in chosen_frames(thumbnails):
        with Image.open(BytesIO(frames[index])) as frame:
            tiles.append((start_us + index * 1_000_000 // LOOKS_A_SECOND, frame.convert("RGB")))
    return tiles


def even_tiles(source_path, media, start_us, end_us):
    tiles = []
    times = frame_times(start_us, end_us)
    for time_us, path in zip(times, iter_source_frames(source_path, times, metadata=media, max_side=TILE_SIDE), strict=True):
        if path is not None:
            with Image.open(path) as frame:
                tiles.append((time_us, frame.convert("RGB")))
    return tiles


def moment_sheet(source_path, media, start_us, end_us, number, output_path, *, reactions=False):
    """Write one JPEG with the picture number and the seconds since the start above each frame. Return the frames used."""
    tiles = []
    if reactions:
        scratch = Path(output_path).with_suffix(".mjpeg")
        try:
            tiles = chosen_tiles(source_path, media, start_us, end_us, scratch)
        except (MediaError, OSError) as error:
            if getattr(error, "code", None) == "process_cancelled":
                raise
        finally:
            scratch.unlink(missing_ok=True)
    tiles = tiles or even_tiles(source_path, media, start_us, end_us)
    if not tiles:
        return 0
    width, height = max(tile.width for _, tile in tiles), max(tile.height for _, tile in tiles) + LABEL_HEIGHT
    rows = -(-len(tiles) // COLUMNS)
    sheet = Image.new("RGB", (width * min(COLUMNS, len(tiles)), height * rows), "white")
    pen, font = ImageDraw.Draw(sheet), ImageFont.load_default(size=22)
    for index, (time_us, tile) in enumerate(tiles):
        x, y = width * (index % COLUMNS), height * (index // COLUMNS)
        pen.text((x + 6, y + 2), f"Picture {number}   {(time_us - start_us) / 1e6:.1f} s", fill="black", font=font)
        sheet.paste(tile, (x, y + LABEL_HEIGHT))
    sheet.save(output_path, format="JPEG", quality=82)
    return len(tiles)
