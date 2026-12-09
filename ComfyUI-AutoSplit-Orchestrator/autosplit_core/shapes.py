"""
Shapes the user painted by hand, in place of what a label found.

A text label does not always find its part: it takes too much, too little, or
nothing. Rather than hunt for a better word, the user can paint the part's
shape (in Krita: on a layer named after the line, with any brush). This module
reads those shapes and puts them into a split:

  load()   the shapes named in a small JSON text:
             {"folder": "autosplit_shapes/<run>",
              "shapes": [{"label": "left arm", "file": "left_arm.png"}, ...]}
           Each file is a picture the size of the character's picture whose
           alpha (or, without alpha, whose brightness) is the shape. A folder
           that is not absolute is looked for under `base_dir` (ComfyUI's
           input folder).
  apply()  a shape replaces the find of the part with its name; a shape whose
           name is no part yet becomes a part of its own. Either way the part
           is flagged "user_shape" and is taken as painted: it is not cleaned,
           cut or second-guessed.

Pure Python + numpy + Pillow, so it can be tested without ComfyUI.
"""
import json
import os

import numpy as np
from PIL import Image

FLAG = "user_shape"
ALPHA = 128             # a painted pixel counts from this alpha (or brightness) up
# what a find may have been flagged with that no longer holds once the user painted the part
_STALE = ("not_detected", "low_confidence", "retry_duplicate", "lr_overlap", "pair_partner_missing",
          "group_piece_missing", "empty_after_clean")


def read_mask(path, size):
    """One shape file as an HxW bool array. size: (H, W) of the picture; a
    file of another size is resized to it."""
    im = Image.open(path)
    if im.mode in ("RGBA", "LA") or "transparency" in im.info:
        a = np.asarray(im.convert("RGBA"))[..., 3]
        if a.min() == 255:      # alpha says nothing: the shape is in the brightness
            a = np.asarray(im.convert("L"))
    else:
        a = np.asarray(im.convert("L"))
    m = a >= ALPHA
    H, W = size
    if m.shape != (H, W):
        m = np.asarray(Image.fromarray(m.astype(np.uint8) * 255).resize((W, H), Image.NEAREST)) > 0
    return m


def load(spec, base_dir, size):
    """The shapes a spec names. spec: the JSON text above (or the dict).
    Returns ({label: HxW bool}, notes): notes say what could not be read; an
    empty shape is left out (the label is then found the usual way)."""
    if not spec:
        return {}, []
    if not isinstance(spec, dict):
        try:
            spec = json.loads(spec)
        except ValueError as e:
            return {}, ["user shapes: the text is not JSON (%s): none used" % e]
    folder = str(spec.get("folder") or "")
    if not os.path.isabs(folder):
        folder = os.path.join(base_dir or "", folder)
    out, notes = {}, []
    for s in spec.get("shapes") or []:
        label, fn = str(s.get("label") or "").strip(), str(s.get("file") or "")
        if not label or not fn:
            continue
        try:
            m = read_mask(os.path.join(folder, fn), size)
        except Exception as e:
            notes.append("user shape '%s': could not read %s (%s)" % (label, fn, e))
            continue
        if not m.any():
            notes.append("user shape '%s' is empty: left to its label" % label)
            continue
        out[label] = m
    return out, notes


def apply(items, shapes):
    """Put the user's shapes into a split's parts. items: the split's parts
    (dicts with name, mask, score, flags, ...); shapes: {label: HxW bool}.
    Returns (items, notes). A part that gets a shape keeps its name and its
    place in the list."""
    if not shapes:
        return items, []
    by = {it["name"].strip().lower(): it for it in items}
    notes = []
    for label, m in shapes.items():
        it = by.get(label.strip().lower())
        if it is None:
            it = {"name": label.strip(), "mask": None, "source": label.strip(), "score": 0.0, "prompt": None,
                  "n_inst": 0, "lr_source": None, "flags": []}
            items.append(it)
            by[label.strip().lower()] = it
            notes.append("user shape '%s': a part of its own (no line of the list has this name)" % label)
        else:
            had = int(it["mask"].sum()) if it.get("mask") is not None else 0
            notes.append("user shape '%s': %d px painted, in place of %s" % (
                label, int(m.sum()), ("the %d px its label found" % had) if had else "a label that found nothing"))
        it["mask"] = m.copy()
        it["score"] = 1.0
        it["flags"] = [f for f in (it.get("flags") or []) if f not in _STALE] + [FLAG]
        it.pop("cut_mask", None)        # a cut was made on the label's find, not on this
    return items, notes
