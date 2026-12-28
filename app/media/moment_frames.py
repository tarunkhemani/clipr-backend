"""Put a few still pictures of one moment on a single sheet, for a model that can see but cannot play video."""
from PIL import Image, ImageDraw, ImageFont

from app.media.frames import iter_source_frames

MOMENT_FRAMES_VERSION = "moment-frames-v1"
FRAMES = 6
COLUMNS = 3
TILE_SIDE = 480
LABEL_HEIGHT = 30


def frame_times(start_us, end_us, count=FRAMES):
    """Spread the pictures over the moment, each in the middle of its share."""
    return [start_us + (end_us - start_us) * (2 * index + 1) // (2 * count) for index in range(count)]


def moment_sheet(source_path, media, start_us, end_us, number, output_path):
    """Write one JPEG with the picture number and the seconds since the start above each frame. Return the frames used."""
    tiles = []
    times = frame_times(start_us, end_us)
    for time_us, path in zip(times, iter_source_frames(source_path, times, metadata=media, max_side=TILE_SIDE), strict=True):
        if path is not None:
            with Image.open(path) as frame:
                tiles.append((time_us, frame.convert("RGB")))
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
