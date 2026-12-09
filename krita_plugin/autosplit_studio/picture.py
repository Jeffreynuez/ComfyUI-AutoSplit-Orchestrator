"""
The picture that goes to ComfyUI, looked at before it is sent.

Two things can be wrong with a document's export that nobody sees until the
split comes back with nothing:

  * Nothing of the character is showing (its layer is hidden, say), so the
    export is empty. An empty picture is not sent.
  * The document has no background layer, so the export has see-through
    pixels. ComfyUI drops the alpha and shows whatever colour lies under it.
    Such a picture is put on a plain page first, so that what the split sees
    does not hang on how the file happened to be saved.

The page is black unless the character is itself dark. Black, because on the
characters tried the same part list finds more on black than on light grey
(Jorra 16 of 16 lines against 13, Shiloh 25 of 29 against 22, the loot goblin
17 of 25 against 15).

Qt only (no Krita, no numpy), so it runs in Krita's Python and can be tested
without Krita.
"""
from PyQt5.QtCore import Qt
from PyQt5.QtGui import QColor, QImage, QPainter

DARK = (0, 0, 0)                # the page a see-through picture is put on
LIGHT = (222, 224, 228)         # ... when the character is too dark for a black page
NEAR = 28                       # a pixel this close to a page's colour, in every channel, would be lost on it
DARK_SHARE = 0.02               # the share of near-black pixels in the character above which black is not used
THUMB = 200                     # the page is chosen on a copy scaled to this many pixels on its longer side


def _bytes(img):
    """A QImage's pixels as bytes: blue, green, red, alpha."""
    img = img.convertToFormat(QImage.Format_ARGB32)
    ptr = img.bits()
    try:
        ptr.setsize(img.sizeInBytes())
    except AttributeError:      # an older Qt
        ptr.setsize(img.byteCount())
    return bytes(ptr)


def look(img):
    """What a picture holds: {"shown": how many pixels show at all,
    "see_through": True when some pixel is not fully opaque, "flat": True
    when every pixel is the same}."""
    raw = _bytes(img)
    n = len(raw) // 4
    planes = [raw[c::4] for c in range(4)]
    alpha = planes[3]
    return {"shown": n - alpha.count(b"\x00"), "see_through": alpha.count(b"\xff") != n,
            "flat": all(p.count(p[:1]) == n for p in planes)}


def empty(seen):
    """True when a picture (as `look` saw it) has nothing in it: no pixel
    shows, or it is one flat colour."""
    return seen["shown"] == 0 or seen["flat"]


def page_colour(img):
    """The plain page for a see-through picture: black, or light grey when
    more than DARK_SHARE of the character is near black (ink outlines, black
    clothes) and less of it is near light grey."""
    if max(img.width(), img.height()) > THUMB:
        img = img.scaled(THUMB, THUMB, Qt.KeepAspectRatio, Qt.FastTransformation)
    raw = _bytes(img)
    n = dark = light = 0
    for i in range(0, len(raw), 4):
        if raw[i + 3] < 128:
            continue
        b, g, r = raw[i], raw[i + 1], raw[i + 2]
        n += 1
        if b < NEAR and g < NEAR and r < NEAR:
            dark += 1
        elif abs(r - LIGHT[0]) < NEAR and abs(g - LIGHT[1]) < NEAR and abs(b - LIGHT[2]) < NEAR:
            light += 1
    return LIGHT if n and dark > DARK_SHARE * n and light < dark else DARK


def on_page(img, colour):
    """The picture laid on a plain page of `colour` (r, g, b): an opaque
    QImage of the same size."""
    out = QImage(img.width(), img.height(), QImage.Format_RGB32)
    out.fill(QColor(*colour))
    p = QPainter(out)
    p.drawImage(0, 0, img)
    p.end()
    return out
