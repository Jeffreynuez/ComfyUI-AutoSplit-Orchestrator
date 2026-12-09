"""
What a part list found: one sheet to read before anything is filled.

Writing the part list is the one thing the tool cannot do for the user, and a
wrong label is where a split goes wrong: "loincloth" finds nothing on one
character, "knee wrap" finds the whole shin on another. This module turns a
split into an answer the user can read at a glance:

  rows()    a verdict per line of the part list:
              ok    found (or painted by the user: a hand-painted shape is
                    taken as it is)
              low   found only on the second try at low confidence: look at it
              same  found, but it is the same pixels as another part (an eye,
                    its white and its iris may share theirs: a face rig's do)
              none  nothing found: the label needs another word
  sheet()   one tile per line, in list order: the picture with what the label
            found lit up and outlined in the verdict's colour, the score, and
            how much of the character it is. Tiles take the figure's shape. A last tile lights up what no
            label found: the things the list still has no line for.
  report()  the same as text.
  record()  the same as plain data, with the mask of what no label found: the
            split saves it as <pass>/check/part_list_check.json so that a
            program (the Krita plugin) can show a line's find on the canvas.

Pure Python + numpy + OpenCV + Pillow, so it can be tested without ComfyUI.
"""
import numpy as np
from PIL import Image, ImageDraw, ImageFont

try:
    import cv2
except ImportError:  # pragma: no cover
    cv2 = None

SAME_IOU = 0.6          # two parts that share this much are one thing found under two names
LEFT_OVER = 0.005       # what no label found is shown when it is at least this share of the character
NESTED = (("eye", "eyeball"), ("eye", "iris"), ("eyeball", "iris"))   # a face rig's parts lie in one another by design
COLOURS = {"ok": (70, 200, 110), "low": (240, 170, 40), "same": (240, 170, 40), "none": (225, 70, 70),
           "nobody": (230, 60, 200)}


def _nested(a, b):
    """True for two parts of one eye that are meant to share their pixels."""
    for side in ("left ", "right "):
        if a.startswith(side) and b.startswith(side):
            pair = (a[len(side):], b[len(side):])
            return pair in NESTED or pair[::-1] in NESTED
    return False


def rows(items, character_px):
    """A verdict per part. items: the split's parts, dicts with name, mask
    (HxW bool or None), score, flags and, for a grouped part, "group".
    Returns [{"label", "status", "score", "share", "mask", "note"}]."""
    found = [it for it in items if it.get("mask") is not None]
    small = {}
    for it in found:
        m = np.asarray(it["mask"], bool)
        s = 512.0 / max(m.shape)
        small[it["name"]] = cv2.resize(m.astype(np.uint8), None, fx=s, fy=s, interpolation=cv2.INTER_AREA).astype(bool) \
            if s < 1 else m
    out = []
    for it in items:
        name, flags = it["name"], it.get("flags") or []
        pieces = ""
        if it.get("group"):
            pieces = "; ".join("%s%s %s" % ("minus " if g.get("cut") else "", g["label"],
                                            ("%.2f" % g["score"]) if g["found"] else "not found") for g in it["group"])
        if it.get("mask") is None:
            note = "nothing found: try another word for it"
            if "retry_duplicate" in flags:
                note = "nothing of its own found: what it found is a part already in the list"
            out.append({"label": name, "status": "none", "score": 0.0, "share": 0.0, "mask": None,
                        "note": (pieces + ". " if pieces else "") + note})
            continue
        m = np.asarray(it["mask"], bool)
        status, note = "ok", ""
        twin = None
        for other, mo in small.items():
            if other == name or _nested(name, other):
                continue
            a = small[name]
            inter = (a & mo).sum()
            if inter and inter >= SAME_IOU * (a | mo).sum():
                twin = other
                break
        if twin is not None:
            status, note = "same", "the same pixels as '%s': one of the two labels is wrong" % twin
        elif "user_shape" in flags:
            status, note = "ok", "your shape, painted by hand"
        elif "low_confidence" in flags:
            status, note = "low", "found only at low confidence: check that this is it"
        elif "group_piece_missing" in flags:
            status, note = "low", "a piece of it was not found"
        if pieces:
            note = pieces + (". " + note if note else "")
        out.append({"label": name, "status": status, "score": float(it.get("score") or 0.0),
                    "share": float(m.sum()) / max(1, character_px), "mask": m, "note": note})
    return out


def report(rws, left_over_share):
    """The verdicts as text, worst first."""
    order = {"none": 0, "same": 1, "low": 2, "ok": 3}
    lines = ["PART LIST CHECK"]
    for r in sorted(rws, key=lambda r: order[r["status"]]):
        head = "  %-4s %s" % (r["status"], r["label"])
        if r["mask"] is not None:
            head += " (%.2f, %.1f%% of the character)" % (r["score"], 100.0 * r["share"])
        lines.append(head + (": " + r["note"] if r["note"] else ""))
    if left_over_share >= LEFT_OVER:
        lines.append("  %.1f%% of the character is in no part: the list has no line for it yet (last tile of the sheet)"
                     % (100.0 * left_over_share))
    bad = sum(1 for r in rws if r["status"] != "ok")
    lines.append("  %d of %d lines need a look" % (bad, len(rws)) if bad else "  every line found its part")
    return lines


def unfound(rws, character):
    """What no label found: (HxW bool mask, its share of the character)."""
    owned = np.zeros(character.shape, bool)
    for r in rws:
        if r["mask"] is not None:
            owned |= r["mask"]
    nobody = character & ~owned
    return nobody, float(nobody.sum()) / max(1, int(character.sum()))


def record(rws, nobody=None, share=0.0, files=None):
    """The check as plain data, for a program to read (the Krita plugin lights
    up what a line found): the verdict rows without their masks, each with the
    part file the split saved for it (files: {label: {"file", "xyxy_full"}}),
    and where the left-over mask was written.
    Returns (dict, left-over crop as an RGBA uint8 array or None)."""
    files = files or {}
    out = {"schema_version": 1, "rows": [], "left_over": None}
    for r in rws:
        row = {"label": r["label"], "status": r["status"], "score": round(float(r["score"]), 4),
               "share": round(float(r["share"]), 5), "note": r["note"], "file": None, "xyxy_full": None}
        row.update(files.get(r["label"]) or {})
        out["rows"].append(row)
    crop = None
    if nobody is not None and share >= LEFT_OVER and nobody.any():
        ys, xs = np.nonzero(nobody)
        x0, y0, x1, y1 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
        m = nobody[y0:y1, x0:x1]
        crop = np.zeros(m.shape + (4,), np.uint8)
        crop[m] = 255
        out["left_over"] = {"share": round(float(share), 5), "file": "check/no_label.png",
                            "xyxy_full": [x0, y0, x1, y1]}
    return out, crop


def _font(size):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # an older Pillow
        return ImageFont.load_default()


def sheet(rgb, rws, character, cols=None, tile=420, left_over=True):
    """The check sheet. rgb: HxWx3 uint8; character: HxW bool (the figure);
    rws: from rows(). tile: a tile's height; its width follows the figure, so
    a standing character gets narrow tiles and more of them in a row. cols:
    tiles in a row (None: as many as fit a sheet about 1900 px wide).
    left_over: also show what no label found (not on a facial pass, where
    that is the rest of the head).
    Returns (PIL RGB image, share of the character no label found)."""
    H, W = character.shape
    ys, xs = np.nonzero(character)
    if len(xs):
        pad = int(0.03 * max(H, W))
        x0, y0, x1, y1 = max(0, xs.min() - pad), max(0, ys.min() - pad), min(W, xs.max() + pad), min(H, ys.max() + pad)
    else:
        x0, y0, x1, y1 = 0, 0, W, H
    wide = int(min(tile, max(0.5 * tile, tile * float(x1 - x0) / float(y1 - y0))))     # a tile's width
    s = min(wide / float(x1 - x0), tile / float(y1 - y0))
    tw, th = max(1, int((x1 - x0) * s)), max(1, int((y1 - y0) * s))
    if cols is None:
        cols = max(3, min(len(rws) + 1, 1900 // (wide + 6)))
    base = cv2.resize(rgb[y0:y1, x0:x1], (tw, th), interpolation=cv2.INTER_AREA).astype(np.float32)
    dim = base * 0.3 + 45.0

    def lit(mask, colour):
        if mask is None:
            return dim.astype(np.uint8)
        m = cv2.resize(mask[y0:y1, x0:x1].astype(np.uint8), (tw, th), interpolation=cv2.INTER_AREA) > 0
        img = np.where(m[..., None], base, dim).astype(np.uint8)
        cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(img, cs, -1, colour, 2)
        return img

    nobody, share = unfound(rws, character) if left_over else (None, 0.0)
    cells = [(r["label"], r["status"], "%.2f  %.1f%%" % (r["score"], 100 * r["share"]) if r["mask"] is not None
              else "not found", lit(r["mask"], COLOURS[r["status"]])) for r in rws]
    if share >= LEFT_OVER:
        cells.append(("no label found this", "nobody", "%.1f%% of the character" % (100 * share),
                      lit(nobody, COLOURS["nobody"])))
    head = 38
    n_rows = (len(cells) + cols - 1) // cols
    out = Image.new("RGB", (cols * (wide + 6) + 6, n_rows * (tile + head + 6) + 6), (28, 28, 28))
    d = ImageDraw.Draw(out)
    f1, f2 = _font(15), _font(12)
    for i, (label, status, sub, img) in enumerate(cells):
        x, y = 6 + (i % cols) * (wide + 6), 6 + (i // cols) * (tile + head + 6)
        d.rectangle([x, y, x + wide - 1, y + head - 1], fill=(44, 44, 44))
        d.rectangle([x, y, x + 5, y + head - 1], fill=COLOURS[status])
        d.text((x + 10, y + 2), label[:max(6, (wide - 14) // 8)], fill=(240, 240, 240), font=f1)
        d.text((x + 10, y + 21), sub, fill=COLOURS[status], font=f2)
        out.paste(Image.fromarray(img), (x + (wide - tw) // 2, y + head + (tile - th) // 2))
    return out, share
