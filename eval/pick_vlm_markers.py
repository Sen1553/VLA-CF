"""Draw an offline, two-instance reference beside an unmodified motion sequence."""

import base64
import io
import math
from numbers import Real


_JPEG = "data:image/jpeg;base64,"
_INK = (10, 31, 56)
_ACCENT = (255, 235, 94)
# Draw at twice the final resolution so strokes are legible in smaller previews.
_SIZE = 1344
_RADIUS = 52
_MARGIN = _RADIUS + 10


class MarkerError(ValueError):
    """A projected point cannot be marked reliably. The caller should skip the pair."""

    def __init__(self, code):
        super().__init__(code)
        self.code = code


def _point(point, size):
    try:
        x, y = point
    except (ValueError, TypeError):
        raise MarkerError("invalid_point") from None
    for v, bound in zip((x, y), size):
        if isinstance(v, bool) or not isinstance(v, Real) or not math.isfinite(v):
            raise MarkerError("invalid_point")
        if not 0 <= v < bound:
            raise MarkerError("outside_frame")
    return float(x), float(y)


def _badge(image, point, other):
    """Choose a low-contrast patch away from both targets for the digit."""
    from PIL import ImageStat

    x, y = point
    dx, dy = x - other[0], y - other[1]
    distance = math.hypot(dx, dy)
    options = []
    for i in range(16):
        a = math.pi * i / 8
        ux, uy = math.cos(a), math.sin(a)
        alignment = (ux * dx + uy * dy) / distance
        if alignment < .4:
            continue  # Opposing outward directions keep leaders and badges disjoint.
        bx, by = round(x + 176 * ux), round(y + 176 * uy)
        r = _MARGIN
        overflow = max(0, r - bx, r - by, bx + r - image.width, by + r - image.height)
        patch = image.crop((bx - r, by - r, bx + r, by + r))
        cost = sum(ImageStat.Stat(patch).stddev) / 3 - 12 * alignment
        options.append((overflow, cost, (bx, by)))
    return min(options)[-1]


def _draw(draw, point, badge, digit, ring):
    """Use the same palette and vector numerals on hosts without installed fonts."""
    x, y = point
    bx, by = badge
    k = ring / math.hypot(bx - x, by - y)
    start = x + k * (bx - x), y + k * (by - y)
    for color, width in ((_INK, 12), (_ACCENT, 6)):
        draw.line((start, badge), fill=color, width=width)
    bounds = x - ring, y - ring, x + ring, y + ring
    stroke = min(7, ring // 2)
    draw.ellipse(bounds, outline=_INK, width=stroke)
    r = ring - stroke // 3
    draw.ellipse((x - r, y - r, x + r, y + r), outline=_ACCENT, width=stroke // 2 + 1)
    r = _RADIUS
    draw.ellipse((bx - r, by - r, bx + r, by + r), fill=_INK, outline=_ACCENT, width=6)
    if digit == 1:
        draw.line([(bx - 16, by - 12), (bx, by - 24), (bx, by + 24)], fill="white", width=12, joint="curve")
        draw.line([(bx - 16, by + 24), (bx + 16, by + 24)], fill="white", width=10)
    else:
        draw.arc((bx - 20, by - 28, bx + 20, by + 12), 180, 405, fill="white", width=12)
        draw.line([(bx + 12, by), (bx - 18, by + 24), (bx + 20, by + 24)], fill="white", width=10, joint="curve")


def render_reference(image_url, point_1, point_2):
    """Return a JPEG data URL, given one main JPEG and two (x, y) pixel centers.

    Coordinates are in the stored RGB frame with the origin at the top left.
    The caller controls the assignment of numbers. No trajectory information
    is used. A small neutral border protects labels at the image edges.
    """
    from PIL import Image, ImageDraw, ImageOps

    if not isinstance(image_url, str) or not image_url.startswith(_JPEG):
        raise ValueError("Expected an embedded JPEG for the reference")
    data = base64.b64decode(image_url[len(_JPEG):], validate=True)
    with Image.open(io.BytesIO(data), formats=["JPEG"]) as frame:
        points = [_point(p, frame.size) for p in (point_1, point_2)]
        scale = _SIZE / max(frame.size)
        if math.dist(*points) < 4 or math.dist(*points) * scale < 24:
            raise MarkerError("indistinguishable")
        size = tuple(2 * max(1, round(s * scale / 2)) for s in frame.size)
        filters = getattr(Image, "Resampling", Image)
        image = frame.convert("RGB").resize(size, filters.BICUBIC)
        points = [tuple(min(s - 1, round((v + .5) * s / old - .5)) for v, s, old in zip(p, size, frame.size))
                  for p in points]
    badges = [_badge(image, points[i], points[1 - i]) for i in range(2)]
    ring = min(24, int((math.dist(*points) - 3) / 2))
    border = max([26] + [_MARGIN - min(x, y, image.width - x, image.height - y) for x, y in badges])
    image = ImageOps.expand(image, border=border, fill=(235, 240, 246))
    draw = ImageDraw.Draw(image)
    for digit, ((x, y), (bx, by)) in enumerate(zip(points, badges), 1):
        _draw(draw, (x + border, y + border), (bx + border, by + border), digit, ring)
    image = image.resize((image.width // 2, image.height // 2), filters.LANCZOS)
    output = io.BytesIO()
    image.save(output, format="JPEG", quality=94, subsampling=0)
    return _JPEG + base64.b64encode(output.getvalue()).decode("ascii")
