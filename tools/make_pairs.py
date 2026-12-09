"""
Training pairs for an edit LoRA, cut from a hand-made rig.

A rig's layers are painted whole, so the rig can show any edit the fill node
asks an edit model for: leave the jacket's layers out and the picture shows
what the rigger painted under it. This turns one view of a rig (a folder made
by gt_from_psd.py or gt_from_spine.py) into before/after pairs, each with the
instruction the fill node would give for that edit, in the layout hosted
trainers take:

    <out>/<rig>__<pair>_start.png   the character
    <out>/<rig>__<pair>_end.png     the same picture after the edit
    <out>/<rig>__<pair>.txt         the instruction
    <out>/<rig>__pairs.json         what each pair leaves out and how much it uncovers
    <out>/<rig>__sheet.jpg          every pair side by side: look it over before anything is uploaded

Two steps:

    python tools/make_pairs.py sheet <rig folder> --out layers.jpg
        every layer, numbered and named, lit up on the dimmed character.
        A map is written from this: layer names alone are not to be trusted
        (a face can be called "Torso copy").

    python tools/make_pairs.py pairs <rig folder> --map tools/pair_maps/<rig>.json --out <folder>

The map says which layers make a part, what kind of part it is and how to
name it in an instruction:

    {"rig": "wildrick_34",
     "base_wears": "plain brown breeches",      what the base body keeps on; "" for a creature
     "base_body": true,                         false for a rig with no body painted under its clothes
     "arms_show": "tunic",                      the upper garment behind the arms, for the no_arms pair
     "within": [0.5, 1.0],                      a file with two views side by side: the one between these shares of its width
     "leave_out": ["Right Arm copy"],           layers that are not part of this picture (a spare arm laid beside the body)
     "max_hole": 0.012,                         the largest gap a pair may open, as a share of the character (see below)
     "skip": ["off_skirt"],                     pairs not to write: ones a look at the sheet showed to be wrong
     "parts": {
       "head":     {"kind": "body", "layers": ["Head", "Head copy"]},
       "hood":     {"kind": "garment", "layers": ["Hood", "Hood copy", "#6"], "say": "the grey fox-fur hood"},
       "left arm": {"kind": "body", "arm": true, "layers": ["Left Arm", "Left Arm copy 2", "Left Hand"]},
       "hair":     {"kind": "hair", "layers": ["#30"]},
       "staff":    {"kind": "prop", "layers": ["Staff*"], "say": "the wooden staff"}},
     "extra": [{"name": "no_tail", "hide": ["tail"], "text": "Remove the tail."}]}

A layer is named as the PSD names it (wildcards allowed) or by its number on
the sheet ("#6"). Kinds: body, hair, garment (worn: taken off for the base
body), prop (carried: stays on the base body). "arm": true marks what goes
with the arms (the arm, its hand, a sleeve, a bracer, a thing held).
"alone": false keeps a part out of the alone_ pairs: one the rigger did not
paint whole (a bomb with the fingers that hold it cut out). Many rigs paint the
clothes into the limbs (a leg is the trouser leg and the boot); such a piece
is "body", and "say" names it as it looks ("the brown tunic top").

The pairs it writes, and the words for each, are the fill node's own edits
(autosplit_core/peel.py), so the LoRA is trained on the instructions it will
be given:

    base_body     everything worn left out
    off_<part>    one garment or prop left out, when that uncovers something. In the fill's
                  words ("Remove X that lies over Y, so that Y is fully visible and
                  complete") when the picture then shows Y whole; when something else
                  still covers Y, only "Remove X from this picture."
    only_<part>   every other garment left out: the garment whole on the base body
    no_hair       the hair left out
    no_arms       the arms and what goes with them left out
    alone_<part>  one part by itself, whole: split and fill in one edit

A rig only has what its rigger painted. Leaving a part out can open a hole
where nothing was painted behind it (a tunic with no chest under it), or leave
the character in pieces; such a pair is not written, and the run says which
ones were dropped and why. A hole can also be a gap the picture should have:
take a blouse off and the page shows between the arm and the waist. The tool
cannot tell the two apart, so it drops anything over 0.4% of the character;
after a look at what was dropped, "max_hole" in the map lets the real gaps in.

Keep the output out of git: it is the artist's artwork.
"""
import argparse
import fnmatch
import json
import os
import re
import sys
import textwrap

import numpy as np
from PIL import Image, ImageDraw

try:
    import cv2
except ImportError:  # pragma: no cover
    cv2 = None

_NODE_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                         "ComfyUI-AutoSplit-Orchestrator")
if _NODE_DIR not in sys.path:
    sys.path.insert(0, _NODE_DIR)
from autosplit_core import peel  # noqa: E402

PAGES = {"black": (0, 0, 0), "light": (222, 224, 228), "grey": (83, 83, 83), "white": (255, 255, 255)}
KINDS = ("body", "hair", "garment", "prop")
MIN_UNCOVER = 0.004     # a pair must uncover at least this share of the character
MIN_COVERED = 0.05      # a garment gets an only_ pair when at least this much of it is under other garments
MIN_ALONE = 0.003       # a part gets an alone_ pair when it is at least this share of the character
MAX_HOLE = 0.004        # a pair is dropped when leaving its parts out opens a hole larger than this share
WHOLE = 0.98            # a part counts as fully visible when this share of what is painted of it shows
MARGIN = 0.06           # page left round the character, as a share of its longer side
DARK_PART = 70          # a part alone whose median brightness (0 to 255) is under this goes on the light page
DARK_SHARE = 0.02       # so does a character with more than this share of near-black pixels
NEAR_BLACK = 28


def slug(text):
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_") or "x"


class Rig:
    """One view of a rig as gt_from_psd.py / gt_from_spine.py wrote it."""

    def __init__(self, folder):
        self.folder = folder
        with open(os.path.join(folder, "gt.json"), encoding="utf-8") as f:
            self.meta = json.load(f)
        self.layers = sorted(self.meta["layers"], key=lambda l: l["index"])
        self.W, self.H = [int(v) for v in self.meta["canvas"]]
        self._crops = {}

    def crop(self, layer):
        """(HxWx4 uint8, x0, y0) of a layer, clipped to the canvas."""
        i = layer["index"]
        if i not in self._crops:
            im = Image.open(os.path.join(self.folder, layer["file"])).convert("RGBA")
            x0, y0 = (0, 0) if im.size == (self.W, self.H) else [int(v) for v in layer["bbox"][:2]]
            a = np.asarray(im)
            cx, cy = max(0, -x0), max(0, -y0)
            a = a[cy:max(cy, min(a.shape[0], self.H - y0)), cx:max(cx, min(a.shape[1], self.W - x0))]
            self._crops[i] = (a, x0 + cx, y0 + cy)
        return self._crops[i]

    def render(self, hidden=()):
        """The picture with the layers whose index is in `hidden` left out (RGBA)."""
        canvas = Image.new("RGBA", (self.W, self.H), (0, 0, 0, 0))
        for l in self.layers:
            if l["index"] in hidden:
                continue
            a, x0, y0 = self.crop(l)
            if a.size:
                canvas.alpha_composite(Image.fromarray(a), (x0, y0))
        return canvas

    def owner(self, hidden=()):
        """For every pixel, the index of the layer that shows there (-1: none)."""
        own = np.full((self.H, self.W), -1, np.int32)
        for l in self.layers:
            if l["index"] in hidden:
                continue
            a, x0, y0 = self.crop(l)
            if a.size:
                own[y0:y0 + a.shape[0], x0:x0 + a.shape[1]][a[..., 3] >= 128] = l["index"]
        return own

    def find(self, ref):
        """Layer indexes for a map reference: '#12', a name, or a name with wildcards."""
        ref = ref.strip()
        if ref.startswith("#"):
            n = int(ref[1:])
            return [l["index"] for l in self.layers if l["index"] == n]
        want = ref.lower()
        return [l["index"] for l in self.layers if fnmatch.fnmatch(l["name"].strip().lower(), want)]

    def keep(self, within=None, leave_out=()):
        """Narrow the rig to one picture, before anything is planned.
        within: (x0, x1) as shares of the canvas width; a layer stays when the
        middle of what it paints lies between them (a file with two views side
        by side). leave_out: layers that are not part of this picture (a spare
        arm laid beside the body). Layer numbers do not change. Returns the
        names of the layers dropped."""
        gone = set()
        for ref in leave_out or ():
            hits = self.find(ref)
            if not hits:
                raise SystemExit("map: leave_out names a layer the rig does not have: %r" % ref)
            gone.update(hits)
        if within:
            lo, hi = sorted(float(v) * self.W for v in within)
            for l in self.layers:
                a, x0, _ = self.crop(l)
                cols = (a[..., 3] >= 128).sum(axis=0) if a.size else np.zeros(0, np.int64)
                if not cols.sum():
                    continue
                mid = x0 + int(np.searchsorted(np.cumsum(cols), cols.sum() / 2.0))    # median: specks do not move it
                if not lo <= mid <= hi:
                    gone.add(l["index"])
        dropped = [l["name"] for l in self.layers if l["index"] in gone]
        self.layers = [l for l in self.layers if l["index"] not in gone]
        return dropped


def resolve(rig, mp):
    """The map's parts with their layers looked up: {name: {kind, layers, say, plural, arm}}."""
    parts, taken = {}, {}
    for name, spec in mp["parts"].items():
        kind = spec.get("kind", "garment")
        if kind not in KINDS:
            raise SystemExit("map: part %r has kind %r; use one of %s" % (name, kind, ", ".join(KINDS)))
        idx = []
        for ref in spec.get("layers", []):
            hits = rig.find(ref)
            if not hits:
                raise SystemExit("map: part %r names a layer the rig does not have: %r" % (name, ref))
            idx += hits
        idx = sorted(set(idx))
        for i in idx:
            if i in taken:
                raise SystemExit("map: layer #%d is in two parts, %r and %r" % (i, taken[i], name))
            taken[i] = name
        parts[name] = {"kind": kind, "layers": idx, "say": spec.get("say") or "the " + name,
                       "plural": bool(spec.get("plural")), "arm": bool(spec.get("arm")),
                       "alone": spec.get("alone", True) is not False}
    return parts


def hole(before, after):
    """How many pixels of the character become an enclosed hole when the
    picture goes from `before` to `after` (masks of what shows): pixels that
    showed, show nothing now, and are not joined to the page round the
    character. What a part leaves behind where it stuck out is not a hole."""
    lost = before & ~after
    if not lost.any() or cv2 is None:
        return 0
    empty = np.pad((~after).astype(np.uint8), 1, constant_values=1)
    _, labels = cv2.connectedComponents(empty, connectivity=4)
    outside = labels[1:-1, 1:-1] == labels[0, 0]
    return int((lost & ~outside).sum())


def pieces(mask, least):
    """How many separate pieces of at least `least` pixels a mask is in."""
    if cv2 is None or not mask.any():
        return 1
    n, _, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    return int(sum(1 for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= least))


def plan(rig, parts, mp, alone=True):
    """The pairs for a rig: [{name, kind, hide (part names), hidden (layer indexes), text, uncovers, share, mostly}].
    Also returns what was dropped and why."""
    of = {i: n for n, p in parts.items() for i in p["layers"]}
    top = max([l["index"] for l in rig.layers] + [0]) + 2

    def seen(own):
        cnt = np.bincount(own[own >= 0], minlength=top)
        out = {}
        for i, n in of.items():
            out[n] = out.get(n, 0) + int(cnt[i])
        return out

    own0 = rig.owner()
    character = max(1, int((own0 >= 0).sum()))
    seen0 = seen(own0)

    holes, apart, shows = {}, {}, {}
    area = {}                                   # how much of each part is painted, shown or not
    for n, p in parts.items():
        whole = np.zeros((rig.H, rig.W), bool)
        for l in rig.layers:
            if l["index"] in p["layers"]:
                a, x0, y0 = rig.crop(l)
                if a.size:
                    whole[y0:y0 + a.shape[0], x0:x0 + a.shape[1]] |= a[..., 3] >= 128
        area[n] = int(whole.sum())
    least = max(1, int(0.01 * character))
    pieces0 = pieces(own0 >= 0, least)

    def uncovered(hide):
        hidden = sorted(i for n in hide for i in parts[n]["layers"])
        own = rig.owner(set(hidden))
        after = seen(own)
        holes[tuple(hidden)] = hole(own0 >= 0, own >= 0)
        apart[tuple(hidden)] = pieces(own >= 0, least)
        shows[tuple(hidden)] = after
        gain = {n: after.get(n, 0) - seen0.get(n, 0) for n in parts if n not in hide}
        return hidden, {n: g for n, g in gain.items() if g > 0}

    def say(n):
        return parts[n]["say"]

    pairs, dropped = [], []
    most = float(mp.get("max_hole", MAX_HOLE))

    def add(name, kind, hide, text, hidden, gain):
        total = sum(gain.values())
        gap = holes.get(tuple(hidden), 0)
        if gap > most * character:
            dropped.append({"name": name, "why": "leaves a hole of %.1f%% of the character where nothing is painted "
                                                 "behind %s" % (100.0 * gap / character, ", ".join(hide))})
            return
        if apart.get(tuple(hidden), pieces0) > pieces0:
            dropped.append({"name": name, "why": "leaves the character in %d pieces: nothing is painted behind %s to "
                                                 "hold it together" % (apart[tuple(hidden)], ", ".join(hide))})
            return
        pairs.append({"name": name, "kind": kind, "hide": list(hide), "hidden": hidden, "text": text,
                      "uncovers": int(total), "share": round(total / float(character), 4),
                      "mostly": max(gain, key=gain.get) if gain else None})

    garments = [n for n, p in parts.items() if p["kind"] == "garment"]
    worn = [n for n, p in parts.items() if p["kind"] in ("garment", "prop")]
    wears = (mp.get("base_wears") or "").strip()

    if garments and mp.get("base_body", True):
        hidden, gain = uncovered(garments)
        add("base_body", "base body", garments, peel.base_body_prompt([say(n) for n in garments], wears), hidden, gain)

    for n in worn:
        hidden, gain = uncovered([n])
        if sum(gain.values()) < MIN_UNCOVER * character:
            continue
        now = shows[tuple(hidden)]              # the fill's words promise the part under it whole: say so only when it is
        clear = [t for t in sorted(gain, key=gain.get, reverse=True)
                 if gain[t] >= MIN_UNCOVER * character and now.get(t, 0) >= WHOLE * area[t]]
        add("off_" + slug(n), "garment", [n],
            peel.garment_prompt(say(clear[0]), [say(n)], [], False, plural=parts[clear[0]]["plural"]) if clear
            else "Remove %s from this picture." % say(n) + peel.KEEP, hidden, gain)

    if len(garments) >= 2 and mp.get("base_body", True):       # "only X over the base body" needs a base body
        for g in garments:
            others = [n for n in garments if n != g]
            hidden, gain = uncovered(others)
            whole = max(1, seen0.get(g, 0) + gain.get(g, 0))
            if gain.get(g, 0) < MIN_COVERED * whole or gain.get(g, 0) < MIN_UNCOVER * character:
                continue
            add("only_" + slug(g), "garment alone", others,
                peel.alone_prompt(say(g), [say(n) for n in others], wears or "nothing else", plural=parts[g]["plural"]),
                hidden, gain)

    hair = [n for n, p in parts.items() if p["kind"] == "hair"]
    if hair:
        hidden, gain = uncovered(hair)
        if sum(gain.values()) >= MIN_UNCOVER * character:
            add("no_hair", "head", hair, peel.NO_HAIR + peel.KEEP, hidden, gain)

    arms = [n for n, p in parts.items() if p["arm"]]
    if arms:
        hidden, gain = uncovered(arms)
        if sum(gain.values()) >= MIN_UNCOVER * character:
            show = mp.get("arms_show")      # the upper garment the arms lie over, shown as a sleeveless vest
            if show and show not in parts:
                raise SystemExit("map: arms_show names a part the map does not have: %r" % show)
            add("no_arms", "arms off", arms,
                peel.garment_prompt(say(show), [], [], True, plural=parts[show]["plural"]) if show
                else peel.NO_ARMS + peel.KEEP, hidden, gain)

    for e in mp.get("extra", []):
        missing = [n for n in e["hide"] if n not in parts]
        if missing:
            raise SystemExit("map: extra pair %r hides parts the map does not have: %s" % (e["name"], ", ".join(missing)))
        hidden, gain = uncovered(e["hide"])
        add(slug(e["name"]), "written by hand", e["hide"], e["text"], hidden, gain)

    if alone:
        every = [l["index"] for l in rig.layers]
        for n, p in parts.items():
            if not p.get("alone", True):
                continue
            mine = set(p["layers"])
            if area[n] < MIN_ALONE * character:
                continue
            behind = area[n] - seen0.get(n, 0)      # what of it does not show in the picture
            pairs.append({"name": "alone_" + slug(n), "kind": "part alone", "hide": ["everything but " + n],
                          "hidden": [i for i in every if i not in mine],
                          "text": peel.isolate_prompt(say(n), plural=p["plural"]),
                          "uncovers": int(behind), "share": round(behind / float(character), 4), "mostly": n})

    skip = [slug(s) for s in mp.get("skip", [])]
    unknown = [s for s in skip if s not in [p["name"] for p in pairs] + [q["name"] for q in dropped]]
    if unknown:
        raise SystemExit("map: skip names a pair this rig does not make: %s" % ", ".join(unknown))
    dropped += [{"name": p["name"], "why": "left out by the map"} for p in pairs if p["name"] in skip]
    pairs = [p for p in pairs if p["name"] not in skip]
    return pairs, {"character_px": character, "dropped": dropped,
                   "loose_layers": [l["name"] for l in rig.layers if l["index"] not in of]}


def _frame(rig, margin=MARGIN):
    """The box the pictures are cut to: the character plus a margin. Stray
    specks far from the character (a PSD often has a few) do not widen it."""
    full = rig.render()
    box = full.getbbox() or (0, 0, rig.W, rig.H)
    if cv2 is not None:
        on = (np.asarray(full)[..., 3] >= 128).astype(np.uint8)
        n, _, stats, _ = cv2.connectedComponentsWithStats(on, connectivity=8)
        least = max(30, int(0.0005 * on.sum()))
        keep = [stats[i] for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= least]
        if keep:
            box = (min(int(k[cv2.CC_STAT_LEFT]) for k in keep), min(int(k[cv2.CC_STAT_TOP]) for k in keep),
                   max(int(k[cv2.CC_STAT_LEFT] + k[cv2.CC_STAT_WIDTH]) for k in keep),
                   max(int(k[cv2.CC_STAT_TOP] + k[cv2.CC_STAT_HEIGHT]) for k in keep))
    m = int(round(margin * max(box[2] - box[0], box[3] - box[1])))
    return (max(0, box[0] - m), max(0, box[1] - m), min(rig.W, box[2] + m), min(rig.H, box[3] + m))


def _flat(img, page, box, side):
    """An RGBA picture on a plain page, cut to `box`, its longer side at most `side`."""
    out = Image.new("RGBA", img.size, tuple(page) + (255,))
    out.alpha_composite(img)
    out = out.convert("RGB").crop(box)
    s = float(side) / max(out.size)
    if s < 1:
        out = out.resize((max(1, int(round(out.width * s))), max(1, int(round(out.height * s)))), Image.LANCZOS)
    return out


def page_for(img, part=False):
    """The plain page for a picture when none is asked for: black, or light
    grey when what is in the picture would be lost on black. A whole
    character goes by its share of near-black pixels (the Krita plugin's
    rule); a part alone by its median brightness. img: RGBA."""
    a = np.asarray(img)
    px = a[a[..., 3] >= 128][:, :3].astype(np.float32)
    if not len(px):
        return PAGES["black"]
    if part:
        bright = px @ np.array([0.299, 0.587, 0.114], np.float32)
        return PAGES["light"] if float(np.median(bright)) < DARK_PART else PAGES["black"]
    return PAGES["light"] if float((px.max(axis=1) < NEAR_BLACK).mean()) > DARK_SHARE else PAGES["black"]


def write(rig, pairs, out, name, page=None, side=1536):
    """Write the pairs, their manifest and the sheet. Returns the manifest.
    page: (r, g, b) for every pair, or None to choose one for the character
    and one for each part alone (see page_for). A pair's before and after are
    always on the same page."""
    os.makedirs(out, exist_ok=True)
    box = _frame(rig)
    full = rig.render()
    whole = tuple(page) if page else page_for(full)
    starts, rows, listed = {}, [], []
    for p in pairs:
        root = "%s__%s" % (slug(name), p["name"])
        after = rig.render(set(p["hidden"]))
        pg = tuple(page) if page else (page_for(after, part=True) if p["kind"] == "part alone" else whole)
        if pg not in starts:
            starts[pg] = _flat(full, pg, box, side)
        end = _flat(after, pg, box, side)
        starts[pg].save(os.path.join(out, root + "_start.png"))
        end.save(os.path.join(out, root + "_end.png"))
        with open(os.path.join(out, root + ".txt"), "w", encoding="utf-8") as f:
            f.write(p["text"] + "\n")
        rows.append((p, starts[pg], end))
        listed.append(dict({k: v for k, v in p.items() if k != "hidden"}, page=list(pg)))
    size = list(next(iter(starts.values())).size) if starts else [0, 0]
    manifest = {"rig": name, "source": os.path.basename(rig.folder.rstrip("/\\")),
                "page": list(page) if page else "chosen per pair", "size": size, "pairs": listed}
    with open(os.path.join(out, slug(name) + "__pairs.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=1)
    if rows:
        pair_sheet(rows).save(os.path.join(out, slug(name) + "__sheet.jpg"), quality=88)
    return manifest


def pair_sheet(rows, height=520, text_w=560):
    """Every pair on one sheet: before, after, and the instruction. rows: [(pair, start, end)]."""
    first = rows[0][1]
    s = float(height) / first.height
    w = max(1, int(round(first.width * s)))
    pad, line = 10, 16
    sheet = Image.new("RGB", (pad * 4 + w * 2 + text_w, max(1, len(rows)) * (height + pad) + pad), (30, 30, 30))
    d = ImageDraw.Draw(sheet)
    for i, (p, start, end) in enumerate(rows):
        y = pad + i * (height + pad)
        sheet.paste(start.resize((w, height), Image.LANCZOS), (pad, y))
        sheet.paste(end.resize((w, height), Image.LANCZOS), (pad * 2 + w, y))
        x = pad * 3 + w * 2
        d.text((x, y), "%s   (%s; uncovers %.1f%% of the character%s)" % (
            p["name"], p["kind"], 100 * p["share"], (", mostly " + p["mostly"]) if p["mostly"] else ""), fill=(255, 220, 120))
        for k, ln in enumerate(textwrap.wrap(p["text"], 88)):
            d.text((x, y + 26 + k * line), ln, fill=(235, 235, 235))
        d.text((x, y + height - line), "left out: " + ", ".join(p["hide"])[:86], fill=(150, 200, 255))
    return sheet


def layer_sheet(rig, cols=8, height=420):
    """Every layer lit up on the dimmed character, with its number and name."""
    box = _frame(rig, 0.03)
    full = rig.render()
    s = float(height) / (box[3] - box[1])
    w = max(1, int(round((box[2] - box[0]) * s)))
    dim = Image.new("RGBA", full.size, (60, 62, 66, 255))
    ghost = full.copy()
    ghost.putalpha(ghost.getchannel("A").point(lambda v: v // 4))
    dim.alpha_composite(ghost)
    n = len(rig.layers)
    rows = (n + cols - 1) // cols
    sheet = Image.new("RGB", (cols * (w + 6) + 6, rows * (height + 24) + 6), (30, 30, 30))
    d = ImageDraw.Draw(sheet)
    for k, l in enumerate(rig.layers):
        a, x0, y0 = rig.crop(l)
        tile = dim.copy()
        if a.size:
            tile.alpha_composite(Image.fromarray(a), (x0, y0))
        tile = tile.convert("RGB").crop(box).resize((w, height), Image.LANCZOS)
        x, y = 6 + (k % cols) * (w + 6), 6 + (k // cols) * (height + 24)
        sheet.paste(tile, (x, y + 18))
        d.text((x + 2, y + 2), ("#%d %s" % (l["index"], l["name"]))[:max(8, w // 6)], fill=(240, 240, 240))
    return sheet


def check_rebuild(rig):
    """How far the layers put back together are from the rig's own composite
    (mean colour difference on the character, 0 to 255): blend modes and
    layer effects are not reproduced, so a large value means the pairs would
    not look like the picture."""
    path = os.path.join(rig.folder, "composite.png")
    if not os.path.exists(path):
        return None
    a = np.asarray(Image.open(path).convert("RGBA")).astype(np.int32)
    b = np.asarray(rig.render()).astype(np.int32)
    on = (a[..., 3] > 128) & (b[..., 3] > 128)      # where both show: a rig narrowed to one view has less than its file
    return float(np.abs(a[..., :3] - b[..., :3])[on].mean()) if on.any() else 0.0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sheet", help="every layer, numbered and named")
    s.add_argument("rig")
    s.add_argument("--out", required=True)
    s.add_argument("--cols", type=int, default=8)
    s.add_argument("--within", type=float, nargs=2, metavar=("X0", "X1"),
                   help="only the layers between these shares of the width (a file with two views side by side)")
    p = sub.add_parser("pairs", help="write the pairs")
    p.add_argument("rig")
    p.add_argument("--map", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--page", default="auto",
                   help="auto (default: black, or light grey for a dark character or a dark part alone), "
                        "black, light, grey, white or #RRGGBB")
    p.add_argument("--side", type=int, default=1536, help="longer side of the written pictures")
    p.add_argument("--no-alone", action="store_true", help="leave out the alone_ pairs (one part by itself)")
    args = ap.parse_args()

    rig = Rig(args.rig)
    if args.cmd == "sheet":
        rig.keep(within=args.within)
        sh = layer_sheet(rig, cols=args.cols)
        sh.save(args.out, quality=88)
        print("%d layers -> %s (%dx%d)" % (len(rig.layers), args.out, sh.width, sh.height))
        return
    with open(args.map, encoding="utf-8") as f:
        mp = json.load(f)
    page = None if args.page == "auto" else (
        PAGES.get(args.page) or tuple(int(args.page.lstrip("#")[i:i + 2], 16) for i in (0, 2, 4)))
    left = rig.keep(mp.get("within"), mp.get("leave_out"))
    parts = resolve(rig, mp)
    pairs, info = plan(rig, parts, mp, alone=not args.no_alone)
    name = mp.get("rig") or os.path.basename(args.rig.rstrip("/\\"))
    manifest = write(rig, pairs, args.out, name, page, args.side)
    diff = check_rebuild(rig)
    print("%s: %d pairs, %dx%d, in %s" % (name, len(pairs), manifest["size"][0], manifest["size"][1], args.out))
    for q in pairs:
        print("  %-22s uncovers %5.1f%%%s" % (q["name"], 100 * q["share"], ("  (mostly %s)" % q["mostly"]) if q["mostly"] else ""))
    for q in info["dropped"]:
        print("  dropped %-14s %s" % (q["name"], q["why"]))
    if left:
        print("  not part of this picture (%d layers): %s" % (len(left), ", ".join(left[:12])))
    if info["loose_layers"]:
        print("  layers in no part (always shown): " + ", ".join(info["loose_layers"][:20]))
    if diff is not None and diff > 2.0:
        print("  WARNING: the layers put back together differ from the rig's composite by %.1f on average "
              "(blend modes or effects?); look at the sheet before using these pairs" % diff)


if __name__ == "__main__":
    main()
