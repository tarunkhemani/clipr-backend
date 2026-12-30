"""Find subtitles that are already part of a video's picture, so that a portrait crop can leave them out.

A crop cuts such lines off at both sides, and Clipr draws its own captions. Only what subtitles have in common counts:
short lines of outlined or bright letters, each centred, always at the same height, with a text that keeps changing.
"""
import cv2
import numpy as np

LOWEST_PART = .7     # Subtitles are looked for below this part of the height. Cutting off more would cost too much picture.
CENTRED = .02        # How far the middle of a line may lie from the middle of the picture, as part of the width.
LINE_HEIGHT = .018, .075
SAME_ROW = .012      # Lines of one video share their height in the picture this closely.
OFTEN = .25          # The part of the pictures that has to show a line.
TEXTS = 4            # How many different lines have to be seen.
MOSTLY_ONE = .5      # A line of one length in more than this part of them is a logo, which is sometimes read only in part.
EDGE = .99           # Subtitles keep some distance from the edge of the picture.
ROOM = .008          # Left above the letters.


def text_lines(image):
    """Centred lines that look like text in the lower part of a picture, as (left, top, right, bottom) parts of it."""
    height, width = image.shape[:2]
    first = int(height * LOWEST_PART)
    bright = image[first:].max(axis=2)  # Coloured letters are as bright as white ones in their strongest channel.
    stroke = max(5, round(height * .022)) | 1
    thin = cv2.morphologyEx(bright, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (stroke, stroke)))
    letters = ((thin > 70) & (bright > 150)).astype(np.uint8)
    joined = cv2.morphologyEx(letters, cv2.MORPH_CLOSE, np.ones((3, round(height * .035)), np.uint8))
    count, _, boxes, _ = cv2.connectedComponentsWithStats(joined)
    found = []
    for x, y, w, h, _ in boxes[1:count]:
        if not LINE_HEIGHT[0] <= h / height <= LINE_HEIGHT[1] or w < 1.2 * h or abs((x + w / 2) / width - .5) > CENTRED:
            continue
        part = letters[y:y + h, x:x + w]
        # Letters fill part of their line, and going along it one crosses many strokes.
        strokes = np.abs(np.diff(part.astype(np.int8), axis=1)).sum() / 2 / h
        if .12 <= part.mean() <= .75 and strokes >= .7 * w / h:
            found.append((x / width, (first + y) / height, (x + w) / width, (first + y + h) / height))
    return found


def subtitle_rows(pictures):
    """The rows that a clip's own subtitles cover, as (top, bottom) parts of the height, or None.

    `pictures` holds the text lines of each picture.
    """
    lines = [(number, line) for number, found in enumerate(pictures) for line in found]
    if not lines:
        return None
    middles = np.array([(line[1] + line[3]) / 2 for _, line in lines])
    near = np.abs(middles[:, None] - middles[None, :]) <= SAME_ROW
    row = near[near.sum(axis=0).argmax()]
    same = [entry for entry, belongs in zip(lines, row) if belongs]
    if len({number for number, _ in same}) < OFTEN * len(pictures):
        return None
    widths = np.array([line[2] - line[0] for _, line in same])
    texts = 1 + sum(abs(new - old) > .01 for old, new in zip(widths, widths[1:]))
    alike = (np.abs(widths[:, None] - widths[None, :]) <= .01).mean(axis=0).max()
    if np.mean([line[3] >= EDGE for _, line in same]) > .2:
        return None  # A badge on the edge of the picture.
    if texts < TEXTS or np.std(widths) < .015 or alike > MOSTLY_ONE:
        return None  # A sign, a logo or a name that stays.
    top, bottom = (float(np.percentile([line[edge] for _, line in same], part)) for edge, part in ((1, 5), (3, 95)))
    return max(0., top - ROOM), min(1., bottom + ROOM)
