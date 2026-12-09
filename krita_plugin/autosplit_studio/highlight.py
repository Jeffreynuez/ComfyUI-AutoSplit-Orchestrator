"""
What a line of the part list found, shown on the canvas.

The part list check says in words what each label found; this draws it: the
whole picture under a dark veil, a hole in the veil where the part is, and a
ring round the hole in the verdict's colour. Laid over the document as one
layer, a small find is as easy to see as a large one.

Qt only (no Krita, no numpy), so it runs in Krita's Python and can be tested
without Krita.
"""
from PyQt5.QtGui import QColor, QImage, QPainter

# the verdicts' colours, the same as on the split's check sheet
COLOURS = {"ok": (70, 200, 110), "low": (240, 170, 40), "same": (240, 170, 40),
           "none": (225, 70, 70), "nobody": (230, 60, 200)}
VEIL = 150      # how dark the veil is, 0 to 255
RING = 400      # the ring is the picture's longer side over this, at least 3 px
_AROUND = ((1, 0), (-1, 0), (0, 1), (0, -1), (0.7, 0.7), (-0.7, 0.7), (0.7, -0.7), (-0.7, -0.7),
           (0.92, 0.38), (-0.92, 0.38), (0.92, -0.38), (-0.92, -0.38),
           (0.38, 0.92), (-0.38, 0.92), (0.38, -0.92), (-0.38, -0.92))


def overlay(width, height, part, x, y, colour, veil=VEIL, ring=None):
    """The highlight for one find, as a width x height ARGB32 QImage.
    part: the find as a QImage whose alpha is its shape; (x, y): where its
    top-left corner sits in the picture; colour: (r, g, b) of the ring."""
    ring = ring or max(3, int(round(max(width, height) / float(RING))))
    out = QImage(width, height, QImage.Format_ARGB32_Premultiplied)
    out.fill(QColor(0, 0, 0, veil))
    part = part.convertToFormat(QImage.Format_ARGB32_Premultiplied)

    shape = silhouette(part, colour)        # the find's shape in the ring colour

    p = QPainter(out)
    for dx, dy in _AROUND:                      # the shape grown by the ring's width
        p.drawImage(int(round(x + dx * ring)), int(round(y + dy * ring)), shape)
    p.setCompositionMode(QPainter.CompositionMode_DestinationOut)
    p.drawImage(int(x), int(y), part)           # and the find itself cut out of it
    p.end()
    return out.convertToFormat(QImage.Format_ARGB32)


def silhouette(part, colour):
    """The find's shape in one flat colour (r, g, b): what a line's shape
    layer starts out as. Same size as `part`; its alpha is the part's."""
    part = part.convertToFormat(QImage.Format_ARGB32_Premultiplied)
    shape = QImage(part.size(), QImage.Format_ARGB32_Premultiplied)
    shape.fill(QColor(*colour))
    p = QPainter(shape)
    p.setCompositionMode(QPainter.CompositionMode_DestinationIn)
    p.drawImage(0, 0, part)
    p.end()
    return shape.convertToFormat(QImage.Format_ARGB32)


def pixels(img):
    """A QImage's pixels as bytes in the order Krita's 8-bit RGBA layers keep
    them (blue, green, red, alpha)."""
    img = img.convertToFormat(QImage.Format_ARGB32)
    ptr = img.bits()
    try:
        ptr.setsize(img.sizeInBytes())
    except AttributeError:      # an older Qt
        ptr.setsize(img.byteCount())
    return bytes(ptr)
