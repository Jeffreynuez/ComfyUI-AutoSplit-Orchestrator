"""
Plan the "peels" that fill hidden areas, from the split alone.

A peel is an image edit of the flat picture that takes some front layers away
in the same pose, so the parts behind them can be cut whole from the edited
picture (see tools/peel_merge.py). This module decides which peels to make
and writes their instructions from the part labels, the draw order and the
pixels, with nothing written for a particular character:

  base body   bare body parts (visible pixels look like skin) covered by
              clothes: one edit removes what the character wears below the
              head and leaves the body in a plain bandeau and high-waisted
              briefs in the outfit's accent colour (a rig convention for a
              base body; set it with base_layer)
  torso       a split of a clothed character often has no torso at all (no
              label finds one under a tunic). The base-body edit shows it, so
              the same job builds it as a new part: the visible neck and
              chest, continued under the clothes
  bare limbs  the base-body edit shows the whole body without its clothes,
              and a split of it cuts a bare limb cleanly at its joints. So
              the hands and feet of a bare limb are filled from it too (the
              wrist under a bracer, the hand under a glove), a forearm no
              label could find under its bracer is built from it as a new
              part, and the pieces of one limb each get a round end past the
              joint they share (`joints`, see rigfill.joint_ends). Where a
              limb joins the trunk (`roots`: hip, shoulder) it runs on under
              the trunk with the same round end, when the trunk is drawn in
              front of it
  garment     a garment covered by other parts: remove what covers it
  head        a face/head covered by hair: remove the hair
  hair rule   back hair is filled by rule, not by an edit (generated back
              hair came out far too long): inside the outline of all the
              hair, below the top of the head, in deep shadow
  underlap    limbs continue under the part they join (thigh under the
              briefs, sleeve under the jacket, neck behind the head)
  back panel  open / wrap-around garments get a separate back layer behind
              the body ("jacket back"), as riggers cut them

Each part gets a readable name with a colour word from its own pixels
("the brown jacket"), which helps the edit model find it; when a part and what
covers it share a colour, the lighter or darker one says so ("the light green
sash that lies over the green skirt"). Arms whose visible pixels are a sleeve
are left alone: in a rig the sleeve is the arm part.

What the edit models taught us (Salena FA, Oct 2026):
  - "plain underwear" alone gives a topless body, so the base layer names a
    top and briefs;
  - left/right confuses them (anatomical vs viewer), so limbs are always
    removed in pairs ("both of the character's hands"). FLUX 3 Klein reads
    "the right boot" as the boot on the viewer's right, so a left and a right
    garment that both need a peel share one edit ("both brown boots ...
    both cream socks");
  - removing arms from in front of a jacket needs the "as if the character
    had no arms ... sleeveless vest" wording (Klein 4B ignores it, FLUX 3
    Klein follows it);
  - an edit may draw a garment the split then knows by another name (an
    "under shirt" comes back as a "tank top"), so each peel is also split
    with a few plain names for that kind of garment, and the part is found
    among the shapes by where it lies (autosplit_core/peelcheck.py);
  - removing a skirt from under a cropped jacket makes the jacket grow, so an
    upper garment is never peeled from under a lower one.

Pure numpy + OpenCV.
"""
import re

import numpy as np

try:
    import cv2
except ImportError:  # pragma: no cover
    cv2 = None

from . import ownership

FACIAL_WORDS = ("eye", "iris", "pupil", "brow", "lash", "nose", "mouth", "lip", "teeth",
                "tooth", "tongue", "eyelid")
HAIR_WORDS = ("hair", "bang", "fringe", "ponytail", "braid", "pigtail")
GARMENT_WORDS = ("brace", "warmer", "sleeve", "glove", "boot", "shoe", "sock", "sash", "belt",
                 "skirt", "shirt", "top", "jacket", "coat", "vest", "dress", "pant", "trouser",
                 "short", "hat", "cap", "hood", "scarf", "cape", "cloak", "armor", "armour",
                 "strap", "bag", "collar", "cuff", "apron", "bra", "underwear", "necklace",
                 "earring", "bracelet", "glasses", "mask", "helmet", "tie", "ribbon", "bow",
                 "pouch", "holster", "sheath", "legging", "stocking", "tight", "robe", "tunic",
                 "sweater", "hoodie", "blouse", "corset", "kilt", "wrap", "band",
                 # gear named after the limb it is worn on ("arm guard", "shin
                 # pad") is still gear
                 "guard", "greave", "vambrace", "gauntlet", "pauldron", "pad")
BODY_WORDS = ("torso", "chest", "body", "waist", "hip", "neck", "shoulder", "arm", "forearm", "hand",
              "finger", "leg", "thigh", "shin", "calf", "knee", "foot", "feet", "toe", "face",
              "head", "ear")
HEAD_WORDS = ("face", "head")
LIMB_WORDS = ("arm", "hand", "finger", "leg", "foot", "feet")
BIG_LIMB_WORDS = ("arm", "leg")          # removing these is the hard kind of edit
LIMB_PLURAL = {"arm": "arms", "hand": "hands", "finger": "hands", "leg": "legs", "foot": "feet",
               "feet": "feet"}
# stiff gear a forearm or a lower leg is inside of, and the limb it is worn on
# (by its own name, or by the limb its label names: "arm guard", "leg armor").
# The limb fills it: an edit left to itself draws a thin stick under a bracer.
SHELL_WORDS = {"greave": "leg", "vambrace": "arm", "gauntlet": "arm", "bracer": "arm",
               "guard": None, "armor": None, "armour": None}
SHELL_LIMB = {"arm": "arm", "forearm": "arm", "wrist": "arm", "elbow": "arm",
              "leg": "leg", "shin": "leg", "calf": "leg", "knee": "leg", "ankle": "leg"}
LIMB_ALSO = {"forearm": "arm", "thigh": "leg", "shin": "leg", "calf": "leg"}   # pieces of a limb by their own name
UPPER_WORDS = ("jacket", "coat", "shirt", "top", "vest", "hoodie", "sweater", "blouse", "cardigan",
               "tunic", "robe", "bra", "corset", "cape", "cloak")
LOWER_WORDS = ("skirt", "pant", "trouser", "short", "kilt", "legging")
WRAP_WORDS = ("jacket", "coat", "cardigan", "vest", "hoodie", "cape", "cloak", "robe", "dress",
              "skirt", "kilt")
TORSO_WORDS = ("torso", "chest", "body", "hip", "pelvis", "waist")
NEW_TORSO = "torso"       # the part built from the base-body edit when the split has none
# the pieces of a limb, from the body outwards, by the words a label may use.
# A bare limb whose middle piece no label found (a forearm under a bracer) gets
# it from the base-body edit, under the first name, split with all of them.
LIMB_CHAINS = {
    "arm": ((("upper arm",), None), (("lower arm", "forearm"), "lower arm"), (("hand",), None)),
    "leg": ((("upper leg", "thigh"), None), (("lower leg", "shin", "calf"), "lower leg"),
            (("foot", "feet"), None)),
}
# plain names an edit's garment may come back under, by kind: the peel is
# split with these too, and the part is picked among the shapes by position
ALSO_CALLED = (
    (UPPER_WORDS, ("shirt", "top", "tank top", "crop top", "vest", "jacket")),
    (LOWER_WORDS, ("skirt", "shorts", "pants")),
    (("sock", "stocking", "legging", "tight", "warmer"), ("sock", "stocking")),
    (("boot", "shoe"), ("boot", "shoe")),
    (("glove",), ("glove",)),
    (("scarf", "collar", "tie", "necklace"), ("scarf", "collar")),
    (("belt", "sash", "band", "strap"), ("belt", "strap", "sash")),
    (("hat", "cap", "hood", "helmet"), ("hat",)),
)
# how far a part continues under the part it joins, as a share of its own
# thickness (read off the Salena FA rig; see autosplit_core/rigfill.py)
UNDERLAP = {"leg": 0.6, "arm": 0.35, "neck": 0.5, "gear": 0.5, "hung": 0.5}
# a garment gets an edit of its own when the parts in front hide at least
# `min_hidden` of it (plan), or lie across it for this share of the picture's
# height (a belt over the straps of a harness)
MIN_ACROSS = 0.05
# a garment this much covered is asked for by itself on the base body first
# (alone_prompt); less covered ones only when the plain instruction failed
ALONE_FROM = 0.3
# how far a limb runs on under the trunk from the nearest point of the line
# where the base-body edit shows them meet (rigfill.root_run), as a share of
# its thickness. Read off both rigs: from the crotch, Salena's thighs go up
# 0.75 to 0.9 of their thickness and Jorra's 0.6 to 0.8.
ROOT_RUN = {"leg": 0.65, "arm": 0.35}

_ALL_COLOUR_WORDS = {
    "black", "grey", "gray", "white", "brown", "tan", "beige", "cream", "red", "pink", "orange",
    "yellow", "olive", "green", "teal", "cyan", "blue", "navy", "purple", "magenta", "light", "dark",
    "golden", "gold", "silver", "violet", "maroon", "khaki", "ivory", "mint"}
_SHADES = ("light", "dark")


def _words(tag):
    return re.findall(r"[a-z]+", tag.lower().replace("_", " "))


def category(tag):
    """facial | hair | garment | body for a part label."""
    ws = _words(tag)
    text = " ".join(ws)

    def has(words):
        return any(any(w.startswith(k) for w in ws) for k in words)
    if has(FACIAL_WORDS) and not has(("face", "head")):
        return "facial"
    if has(HAIR_WORDS) or "hair" in text:
        return "hair"
    if has(GARMENT_WORDS):
        return "garment"
    if has(BODY_WORDS):
        return "body"
    return "garment"  # an unknown label is most likely clothing or an accessory


def readable(tag):
    """'hair_front' -> 'front hair', 'left shin brace' stays."""
    t = tag.replace("_", " ").strip().lower()
    m = re.match(r"^(.*) (front|back|left|right)$", t)
    if m:
        t = "%s %s" % (m.group(2), m.group(1))
    return t


def _lab(rgb_pixels):
    """CIE Lab (L 0-100, a/b signed) of an (N, 3) uint8 array."""
    lab = cv2.cvtColor(rgb_pixels.reshape(-1, 1, 3).astype(np.uint8), cv2.COLOR_RGB2LAB)
    lab = lab.reshape(-1, 3).astype(float)
    return np.column_stack([lab[:, 0] * 100.0 / 255.0, lab[:, 1] - 128.0, lab[:, 2] - 128.0])


def colour_name(lab):
    """A plain colour word for one Lab colour, from lightness, chroma and hue
    (so a muted dark brown is 'brown', not the nearest grey)."""
    L, a, b = (float(v) for v in lab)
    C = float(np.hypot(a, b))
    h = float(np.degrees(np.arctan2(b, a)) % 360)
    if C < 9:
        return ("black" if L < 18 else "dark grey" if L < 40 else "grey" if L < 65
                else "light grey" if L < 88 else "white")
    if 35 <= h < 105 and C < 38:             # warm and muted: browns and creams
        return ("dark brown" if L < 30 else "brown" if L < 55 else "tan" if L < 68
                else "beige" if L < 82 else "cream")
    if h < 50 or h >= 345:
        return "dark red" if L < 32 else "pink" if L > 70 else "red"
    if h < 80:
        return "brown" if L < 45 else "orange"
    if h < 100:
        return "olive" if L < 60 else "yellow"
    if h < 170:
        base = "green"
    elif h < 225:
        base = "teal" if L < 65 else "cyan"
    elif h < 305:
        if L < 25:
            return "navy"
        base = "blue"
    elif h < 335:
        base = "purple"
    else:
        return "pink" if L > 60 else "magenta"
    return ("dark " + base if L < 35 else "light " + base if L > 75 else base)


def accent_colour(rgb_pixels, min_chroma=40.0, min_share=0.02):
    """The accent colour of an outfit: the most common strong colour among
    its pixels (the red of a sash on an outfit of leather, fur and cloth), as
    a colour word, or None when nothing in it is strongly coloured. Browns
    and creams are too muted to count: they are what the accent stands out
    from."""
    if rgb_pixels is None or len(rgb_pixels) < 200:
        return None
    lab = _lab(np.asarray(rgb_pixels).reshape(-1, 3))
    C = np.hypot(lab[:, 1], lab[:, 2])
    strong = lab[C >= min_chroma]
    if len(strong) < max(200, min_share * len(lab)):
        return None
    hue = np.degrees(np.arctan2(strong[:, 2], strong[:, 1])) % 360
    hist = np.bincount((hue // 15).astype(int) % 24, minlength=24).astype(float)
    wide = hist + np.roll(hist, 1) + np.roll(hist, -1)          # a colour spreads over neighbouring hues
    k = int(np.argmax(wide))
    d = np.abs((hue - (15 * k + 7.5) + 180) % 360 - 180)
    return colour_name(np.median(strong[d <= 22.5], axis=0))


def base_layer_text(base_layer, colour=None):
    """The base layer wording with {colour} filled in (or dropped)."""
    return " ".join((base_layer or BASE_LAYER).replace("{colour}", colour or "").split())


def colour_word(rgb_pixels, min_uniform=0.45):
    """The colour word for a part's pixels (their median), or None when the
    part is too many colours for one word to be right."""
    if rgb_pixels is None or len(rgb_pixels) == 0 or cv2 is None:
        return None
    px = rgb_pixels.reshape(-1, 3)
    lab_px = _lab(px)
    lab_med = _lab(np.median(px, axis=0).astype(np.uint8)[None])[0]
    if (np.linalg.norm(lab_px - lab_med, axis=1) < 30).mean() < min_uniform:
        return None
    return colour_name(lab_med)


def lightness(rgb_pixels):
    """Median Lab lightness (0-100) of a part's pixels."""
    if rgb_pixels is None or len(rgb_pixels) == 0 or cv2 is None:
        return None
    return float(np.median(_lab(rgb_pixels.reshape(-1, 3))[:, 0]))


def describe(tag, rgb_pixels=None):
    """'the brown jacket' (colour added unless the label already has one)."""
    name = readable(tag)
    if rgb_pixels is not None and not (set(_words(name)) & _ALL_COLOUR_WORDS):
        c = colour_word(rgb_pixels)
        if c:
            name = "%s %s" % (c, name)
    return "the " + name


def _hue_words(desc):
    return set(_words(desc)) & (_ALL_COLOUR_WORDS - set(_SHADES))


def shade_apart(desc, ref_desc, L, ref_L, min_dl=6.0):
    """When `desc` and `ref_desc` name the same colour, say which is lighter
    or darker: ('the green sash', 'the green skirt', 66, 58) -> 'the light
    green sash'. Only `desc` changes, and only if it has no shade yet."""
    if L is None or ref_L is None or set(_words(desc)) & set(_SHADES):
        return desc
    common = _hue_words(desc) & _hue_words(ref_desc)
    if not common or abs(L - ref_L) < min_dl:
        return desc
    shade = "light" if L > ref_L else "dark"
    word = next(w for w in _words(desc) if w in common)
    return re.sub(r"\b%s\b" % word, "%s %s" % (shade, word), desc, count=1)


def limb_word(tag):
    """'right hand' -> 'hand' (the limb a body label names), else None."""
    for w in _words(tag):
        for k in LIMB_WORDS:
            if w.startswith(k):
                return k
        for k, limb in LIMB_ALSO.items():
            if w.startswith(k):
                return limb
    return None


def limb_slot(tag):
    """Which piece of which limb a body label names: ('arm', 0) the upper arm
    or the whole arm, ('arm', 1) the forearm, ('arm', 2) the hand; likewise
    ('leg', 0..2) down to the foot. None when it names no limb."""
    lw = limb_word(tag)
    if lw is None:
        return None
    if lw in ("hand", "finger"):
        return "arm", 2
    if lw in ("foot", "feet"):
        return "leg", 2
    text = " ".join(_words(tag))
    return lw, (1 if any(w in text for w in LIMB_CHAINS[lw][1][0]) else 0)


def limbs_phrase(tags):
    """Limbs are always named in pairs, without left/right (the edit models
    mix up anatomical and viewer sides): "both of the character's hands"."""
    plural = list(dict.fromkeys(LIMB_PLURAL[limb_word(t)] for t in tags if limb_word(t)))
    if not plural:
        return ""
    return "both of the character's " + " and ".join(plural)


def _has(tag, words):
    """A label word is one of `words`: short keys must match whole (plurals
    allowed), so 'bra' is not 'brace' and 'top' is not 'topknot'."""
    def hit(w, k):
        return w == k or w in (k + "s", k + "es") or (len(k) >= 4 and w.startswith(k))
    return any(hit(w, k) for w in _words(tag) for k in words)


def also_called(tag, given=()):
    """Plain names for the kind of garment `tag` is, without the ones in `given`."""
    out = []
    for words, names in ALSO_CALLED:
        if _has(tag, words):
            out += [n for n in names if n not in given and n not in out]
    return out


def shell_limbs(tags):
    """The limbs ('arm', 'leg') that wear stiff gear among `tags` (bracers,
    greaves, an "arm guard"), in that order."""
    found = set()
    for t in tags:
        ws = _words(t)
        for k, limb in SHELL_WORDS.items():
            if not _has(t, (k,)):
                continue
            limb = limb or next((SHELL_LIMB[w] for w in ws if w in SHELL_LIMB), None)
            if limb:
                found.add(limb)
    return [x for x in ("arm", "leg") if x in found]


def shell_text(tags):
    """A sentence for the base-body edit about the limbs under stiff gear it
    takes off ('' when there is none): as thick as the gear was."""
    limbs = shell_limbs(tags)
    if not limbs:
        return ""
    who = {("arm",): "arms", ("leg",): "legs"}.get(tuple(limbs), "arms and legs")
    how = [h for k, h in (("arm", "strong forearms that taper to the wrist"),
                          ("leg", "full, rounded calves")) if k in limbs]
    return (" The %s under the armour are as thick as the armour that covered them: %s."
            % (who, ", and ".join(how)))


def line_pieces(line):
    """What a group line joins: 'dress = loincloth + braided border - tan
    skirt' -> ['loincloth', 'braided border'] (not what it cuts away). [] for
    a plain label."""
    if not line or "=" not in line:
        return []
    toks = re.split(r"\s+([+-])\s+", line.split("=", 1)[1].strip())
    out = [toks[0].strip()] if toks and toks[0].strip() else []
    for op, name in zip(toks[1::2], toks[2::2]):
        if op == "+" and name.strip():
            out.append(name.strip())
    return out


def join_names(names):
    """Merge left/right pairs into a plural and join with commas + 'and'."""
    names = list(dict.fromkeys(names))
    out, used = [], set()
    for n in names:
        if n in used:
            continue
        m = re.match(r"^the (.*?)(left|right) (.*)$", n)
        if m:
            other = "the %s%s %s" % (m.group(1), "right" if m.group(2) == "left" else "left", m.group(3))
            if other in names:
                used |= {n, other}
                out.append("both %s%ss" % (m.group(1), m.group(3).rstrip("s")))
                continue
        used.add(n)
        out.append(n)
    if len(out) <= 1:
        return "".join(out)
    return ", ".join(out[:-1]) + " and " + out[-1]


def is_bare(rgb, mask, skin_lab, max_de=38.0, min_share=0.4):
    """A body part whose visible pixels look like skin (median, or a good
    share of them, near the face's skin colour)."""
    if not mask.any() or skin_lab is None or cv2 is None:
        return False
    px = rgb[mask].reshape(-1, 1, 3).astype(np.uint8)
    lab = cv2.cvtColor(px, cv2.COLOR_RGB2LAB).reshape(-1, 3).astype(float)
    de = np.linalg.norm(lab - skin_lab, axis=1)
    return bool(np.median(de) < max_de or (de < 25).mean() >= min_share)


def skin_tones(rgb, masks, min_share=0.01, min_l=60.0):
    """The colours bare skin has in this picture, lit and in shadow: the main
    colours of the bare body parts (each one's colours holding at least
    `min_share` of it), without the dark ones (outlines). Returns an (N, 3)
    array in OpenCV Lab, empty when there is nothing to read them from."""
    out = []
    for m in masks:
        px = rgb[m]
        if len(px) < 200:
            continue
        q = (px >> 4).astype(np.int32)
        key = (q[:, 0] << 8) | (q[:, 1] << 4) | q[:, 2]
        ids, cnt = np.unique(key, return_counts=True)
        for i in np.argsort(-cnt)[:12]:
            if cnt[i] < min_share * len(px):
                break
            col = np.median(px[key == ids[i]], axis=0).astype(np.uint8)
            lab = cv2.cvtColor(col.reshape(1, 1, 3), cv2.COLOR_RGB2LAB).reshape(3).astype(np.float32)
            if lab[0] >= min_l:
                out.append(lab)
    return np.array(out, np.float32).reshape(-1, 3)


def skin_like(rgb_pixels, tones, max_de=18.0, min_chroma=0.5):
    """Per pixel of an (N, 3) array: within `max_de` (Lab) of one of the skin
    tones, and at least `min_chroma` as strongly coloured as the tones are
    (their median). Skin in deep shadow keeps its colour; a grey-brown glove
    or a dark braid lying on it is as dark as that shadow, but dull."""
    if len(tones) == 0 or len(rgb_pixels) == 0:
        return np.zeros(len(rgb_pixels), bool)
    lab = cv2.cvtColor(rgb_pixels.reshape(-1, 1, 3).astype(np.uint8), cv2.COLOR_RGB2LAB).reshape(-1, 3).astype(np.float32)
    best = np.full(len(lab), np.inf, np.float32)
    for t in tones:                       # a few dozen tones: a loop keeps the memory flat
        np.minimum(best, np.linalg.norm(lab - t, axis=1), out=best)
    floor = min_chroma * float(np.median(np.hypot(tones[:, 1] - 128.0, tones[:, 2] - 128.0)))
    return (best < max_de) & (np.hypot(lab[:, 1] - 128.0, lab[:, 2] - 128.0) >= floor)


def cover_zone(btf, owner, vis, i, expand=0.25, touch_frac=0.02):
    """(zone, r): where parts drawn in front of part i cover what it could
    continue into, within r px of what is visible of it (None, r when there
    is no such place)."""
    name, m = btf[i]
    region, _ = ownership.hidden_candidates(btf, name, expand=expand, owner=owner)
    own = vis[name]
    b = ownership.bbox(m) if m.any() else (0, 0, 0, 0)
    r = max(9, int(touch_frac * np.hypot(b[2] - b[0], b[3] - b[1])))
    if not own.any() or not region.any():
        return None, r
    near = cv2.dilate(own.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))).astype(bool)
    return region & near, r


def coverers(btf, owner, vis, i, expand=0.25, touch_frac=0.02, min_px=300):
    """Parts drawn in front of part i that cover where it could continue and
    touch what is visible of it."""
    zone, _ = cover_zone(btf, owner, vis, i, expand, touch_frac)
    if zone is None:
        return {}
    out = {}
    for k in np.unique(owner[zone]):
        if k > i:
            n = int((owner[zone] == k).sum())
            if n >= min_px:
                out[btf[k][0]] = n
    return out


KEEP = (" Keep everything else exactly the same: the same pose, position, size, proportions,"
        " colours, line style and flat cartoon shading, and the same plain background.")
# what the base body wears. {colour} is filled in from the picture: the
# outfit's accent colour (see accent_colour), or nothing when it has none
BASE_LAYER = ("a plain {colour} bandeau top and plain {colour} high-waisted boyshort briefs with a"
              " straight waistband at the natural waist that covers the navel and a low, straight leg"
              " line that covers the hips")
NO_ARMS = ("Remove both of the character's arms completely, from the shoulders down, together with"
           " the sleeves, cuffs and hands, as if the character had no arms.")
NO_HAIR = ("Remove all of the character's hair, so that the whole head is visible: the face, the"
           " forehead up to the top of the skull, both ears and the neck.")


def isolate_prompt(target, plural=False):
    """The instruction that shows one part by itself, whole: split and fill
    in one edit. Not used by the planner yet; tools/make_pairs.py writes it
    into training pairs ("alone_" pairs)."""
    return ("Edit this 2D character illustration. Show only %s: remove everything else, so that %s"
            " %s alone on the plain background, whole and complete, with the areas that were"
            " hidden behind other parts painted in. Keep %s in exactly the same place, at the same"
            " size and angle, with the same colours, art style and brushwork."
            % (target, target, "are" if plural else "is", "them" if plural else "it"))


def base_body_prompt(clothes, wears, shell=""):
    """The instruction for the base-body edit.

    clothes  what the character wears, described ('the tan skirt')
    wears    what is left on (the base layer); '' for a body that wears
             nothing of its own, such as a creature's
    shell    the sentence about limbs under stiff gear (shell_text)

    tools/make_pairs.py writes the same words into training pairs, so an edit
    LoRA is trained on the instruction it will be given."""
    body = ("wearing only %s" % wears) if wears else "with nothing worn on it"
    return ("Edit this 2D character illustration. Remove %s, so that the character's"
            " plain base body is visible, %s. Keep exactly the same pose,"
            " position, size, proportions, body build, face, hair, skin tone, art style"
            " and brushwork, and the same plain background.%s Paint the uncovered skin"
            " smooth, with the same soft, simple shading as the skin that already shows."
            % (join_names(clothes), body, shell))


def garment_prompt(target, front, limbs, arms_off, plural=False):
    """The edit instruction for a garment peel.

    target    'the green skirt' ('both cream socks' with plural=True)
    front     garments / hair in front of it (already described)
    limbs     body limb tags in front of it
    arms_off  the target is an upper garment behind the arms: use the
              'no arms, sleeveless vest' wording (FLUX 3 Klein follows it)"""
    if arms_off:
        head = ("Remove %s from this picture. " % join_names(front)) if front else ""
        return (head + NO_ARMS + " Show %s as a sleeveless vest, so its whole front and both sides"
                " are visible and complete." % target) + KEEP
    parts = []
    if front:
        removed = join_names(front)
        one = len(front) == 1 or " and " not in removed and not removed.startswith("both ")
        parts.append("Remove %s that %s over %s" % (removed, "lies" if one else "lie", target))
    if limbs:
        parts.append(("remove " if parts else "Remove ") + limbs_phrase(limbs))
    return (" and ".join(parts) + ", so that %s %s fully visible and complete." % (
        target, "are" if plural else "is")) + KEEP


def alone_prompt(target, others, wears, plural=False):
    """The instruction that shows a garment by itself on the base body: the
    base-body edit with that garment kept on. An edit model asked to take
    three things off a skirt takes off two; asked for the character in
    nothing but the skirt it draws the skirt whole (FLUX 3 Klein, Jorra).

    target  'the tan skirt';  others: everything else the character wears,
    described;  wears: the base layer (see BASE_LAYER)"""
    return ("Edit this 2D character illustration. Remove %s, so that the character wears only %s over"
            " the character's plain base body, with %s. %s %s whole and complete%s. Keep exactly the same pose,"
            " position, size, proportions, body build, face, hair, skin tone, art style and"
            " brushwork, and the same plain background."
            % (join_names(others), target, wears, target[0].upper() + target[1:],
               "are" if plural else "is", "" if plural else ", in one piece"))


def _side(tag):
    """'left' or 'right' when the label names a side, else None."""
    return next((w for w in _words(tag) if w in ("left", "right")), None)


def _unsided(tag):
    """The label without its side: 'right sock' -> 'sock'."""
    return " ".join(w for w in _words(readable(tag)) if w not in ("left", "right"))


def plan(btf, rgb, facial=(), base_layer=BASE_LAYER, min_hidden=0.05, garment_peels=True,
         build_torso=True, lines=None, build_limbs=None, back_panels="auto"):
    """Peel jobs for a split.

    btf     [(tag, mask)] back to front, full-picture masks
    rgb     the picture (HxWx3 uint8)
    facial  tags of the facial pass (never peel targets)
    build_torso  when the split has no torso, build one from the base-body
            edit (a new part, see NEW_TORSO)
    build_limbs  when a bare limb has no middle piece in the split (a forearm
            under a bracer), build it from the base-body edit (default: as
            build_torso)
    back_panels  which garments get a back panel behind the body: "auto"
            (every one that wraps round it: a skirt, a jacket), "none", or
            the names of the parts that do, one per line or comma. A rig has
            one where the garment's inside shows or would show when it
            swings; a short skirt often has none.
    lines   {tag: group line} for parts the split joined from several labels
            ("waist wrap = red sash + belt"): an edit is split with the same
            line, so the part comes back under its own name whatever prompts
            it is made of
    Returns a list of jobs: {name, kind, prompt, sam_labels, parts, targets,
    removes, anchors?, colour?, new_parts?, joints?, hard?} plus rule entries
    ({"hull": ...}) in tools/peel_merge.py plan format (paths are added by
    the caller). `sam_labels` is what the edit is split with; `parts` says
    which of those labels are each target's own (the others only count when
    they lie on the part)."""
    owner, names = ownership.owner_map(btf)
    vis = {n: owner == i for i, n in enumerate(names)}
    cats = {n: ("facial" if n in facial else category(n)) for n in names}
    lines = lines or {}
    build_limbs = build_torso if build_limbs is None else build_limbs

    def ask(labels):
        """What an edit is split with: a grouped part by its group line."""
        return [lines.get(s_, s_) for s_ in labels]
    # colour words only for clothing and hair: "the brown right hand" misleads
    desc = {n: describe(n, rgb[vis[n]] if vis[n].any() and cats[n] in ("garment", "hair") else None)
            for n in names}
    light = {n: lightness(rgb[vis[n]]) if vis[n].any() else None for n in names}

    heads = [n for n in names if cats[n] == "body" and any(w in _words(n) for w in HEAD_WORDS)]
    skin_lab = None
    if heads and vis[heads[0]].any() and cv2 is not None:
        px = rgb[vis[heads[0]]].reshape(-1, 1, 3).astype(np.uint8)
        skin_lab = np.median(cv2.cvtColor(px, cv2.COLOR_RGB2LAB).reshape(-1, 3).astype(float), axis=0)

    cov, hidden = {}, {}
    for i, n in enumerate(names):
        if cats[n] in ("facial",):
            continue
        cov[n] = coverers(btf, owner, vis, i)
        hidden[n] = sum(cov[n].values()) / max(1, int(btf[i][1].sum()))

    jobs = []

    # 1. base body: bare body parts under clothes
    bare = [n for n in names if cats[n] == "body" and n not in heads
            and is_bare(rgb, vis[n], skin_lab) and cov.get(n)]
    clothes = []
    for n in bare:
        clothes += [c for c in cov[n] if cats[c] == "garment"]
    clothes = list(dict.fromkeys(clothes))
    if clothes:
        # a belt or a strap over a garment that goes has to go with it (and
        # whatever lies over that)...
        for g in clothes:                   # grows while it is walked
            clothes += [c for c in cov.get(g, {}) if cats[c] == "garment" and c not in clothes]
        # ...and so does the rest of what the character wears below the
        # head: a base body is the body without its clothes, and an edit
        # asked to keep a belt on a bare waist does odd things. (Only labels
        # known to be clothing: an unknown one may be a tail.)
        chin = max([ownership.bbox(vis[h])[3] for h in heads if vis[h].any()], default=0)
        for n in names:
            if cats[n] == "garment" and n not in clothes and _has(n, GARMENT_WORDS) and vis[n].any():
                if np.nonzero(vis[n])[0].mean() > chin:
                    clothes.append(n)
    bare = [n for n in bare if any(cats[c] == "garment" for c in cov[n])]
    # the base layer in the outfit's accent colour, as a rigger paints it
    worn = [rgb[vis[c]] for c in clothes if vis[c].any()]
    accent = accent_colour(np.concatenate(worn)) if worn and "{colour}" in (base_layer or BASE_LAYER) else None
    wears = base_layer_text(base_layer, accent)
    new_parts = {}
    if bare and clothes:
        # the hand or the foot of a bare limb goes with it: its wrist or ankle
        # lies under what the limb wears, even where nothing touches the skin
        # it shows (a glove no label named, between the hand and the bracer)
        # (a hand hanging in the body's shadow is far from the face's colour:
        # it is bare when it has the tones the bare parts have, lit or shaded)
        tones = skin_tones(rgb, [vis[n] for n in bare])

        def shows_skin(n):
            return is_bare(rgb, vis[n], skin_lab) or (
                vis[n].sum() >= 200 and len(tones) and skin_like(rgb[vis[n]], tones).mean() >= 0.6)
        for n in names:
            sl = limb_slot(n) if cats[n] == "body" and n not in bare else None
            if sl and sl[1] == 2 and shows_skin(n) and any(
                    (limb_slot(m) or ("", 0))[0] == sl[0] and _side(m) == _side(n) for m in bare):
                bare.append(n)
        parts = {n: [n] for n in bare}
        sam = list(bare)
        torso = [n for n in bare if any(w in _words(n) for w in ("torso", "chest", "body"))]
        under = ["underwear", "bandeau", "sports top", "bra", "briefs", "bikini bottom", "shorts"]
        has_neck = any(cats[n] == "body" and "neck" in _words(n) for n in names)
        if torso:
            extra = under + ([] if has_neck else ["neck"])
            parts[torso[0]] = [torso[0]] + extra
            sam += extra
        elif build_torso and not any(cats[n] == "body" and _has(n, TORSO_WORDS) for n in names):
            # no torso in the split: the edit shows one, so it becomes a part
            labels = ["torso", "chest"] + ([] if has_neck else ["neck"]) + under
            parts[NEW_TORSO] = labels
            sam += labels
            new_parts[NEW_TORSO] = {"category": "body"}
        # the pieces of each limb, from the body outwards. A bare upper arm
        # with a hand and nothing between them: the forearm is under a bracer
        # no label could see through, and the edit shows it
        joints, roots = [], []
        trunk = torso[0] if torso else (NEW_TORSO if NEW_TORSO in new_parts else None)
        for fam, chain in LIMB_CHAINS.items():
            for side in ("left", "right", None):
                slots = [None, None, None]
                for n in names:
                    sl = limb_slot(n) if cats[n] == "body" else None
                    if sl and sl[0] == fam and _side(n) == side and slots[sl[1]] is None:
                        slots[sl[1]] = n
                up = slots[0]
                if (build_limbs and side and up in bare and slots[1] is None
                        and any(w in " ".join(_words(up)) for w in chain[0][0])):
                    words, name = chain[1]
                    tag = "%s %s" % (side, name)
                    parts[tag] = ["%s %s" % (side, w) for w in words]
                    sam += parts[tag]
                    # in the draw order it goes directly behind the piece it
                    # hangs from, under everything the limb wears
                    new_parts[tag] = {"category": "body", "under": "most", "behind": up}
                    slots[1] = tag
                pieces = [t for t in slots if t in parts]
                joints += [[a_, b_] for a_, b_ in zip(pieces, pieces[1:])]
                if trunk and slots[0] in parts:
                    roots.append([slots[0], trunk, ROOT_RUN[fam]])   # the piece that joins the trunk
        # a limb is not filled into its own hand / foot (same side)
        exclude = {}
        for n in bare + [t for t in new_parts if t != NEW_TORSO]:
            lw = limb_word(n)
            if lw in ("leg", "arm"):
                end = "foot" if lw == "leg" else "hand"
                sd = [w for w in _words(n) if w in ("left", "right")]
                ends = [m for m in names if limb_word(m) == end and sd and sd[0] in _words(m)]
                if ends:
                    exclude[n] = ends
        jobs.append({
            "name": "base_body", "kind": "base body", "exclude": exclude, "base_layer": wears,
            "prompt": base_body_prompt([desc[c] for c in clothes], wears, shell_text(clothes)),
"sam_labels": ask(sam), "parts": parts, "claim_unowned": True,
            "anchors": [n for n in names if cats[n] == "body" and (n in heads or is_bare(rgb, vis[n], skin_lab))],
            "colour": "global",
            "targets": bare + list(new_parts), "removes": clothes, "new_parts": new_parts,
            # the edit shows the body without its clothes: its split says which
            # body part a patch of bare skin is, and where a limb's joints are
            "skin_by_edit": True, "joints": joints, "roots": roots,
        })

    # 2. garments covered by other parts
    def named(n, ref=None):
        """How a garment edit names a part: one made of several labels by
        what its group line joins, in the words the split found them under
        ("the loincloth", "the braided border": 'the dark red dress' names
        nothing in the picture); any other by colour and label."""
        ps = line_pieces(lines.get(n))
        if ps:
            return ["the " + q for q in ps]
        return [desc[n] if ref is None else shade_apart(desc[n], desc[ref], light[n], light[ref])]

    def cut_across(n):
        """A part in front lies across it for a good stretch: by its area
        hardly any of it is hidden, and still something of it is missing.
        Returns None, "ends" (it stops under that part: the straps of a
        harness under the belt they hang from) or "through" (it shows on
        both sides of that part: a belt under a pouch)."""
        zone, r = cover_zone(btf, owner, vis, names.index(n))
        if zone is None or zone.sum() / float(r) < MIN_ACROSS * rgb.shape[0]:
            return None
        pts = cv2.findNonZero(vis[n].astype(np.uint8))
        hull = np.zeros(zone.shape, np.uint8)
        cv2.fillConvexPoly(hull, cv2.convexHull(pts), 1)
        return "through" if (zone & hull.astype(bool)).sum() >= 0.5 * zone.sum() else "ends"

    limb_rules = []
    if garment_peels:
        specs = []
        for n in names:
            if cats[n] != "garment" or not cov.get(n):
                continue
            across = None if hidden.get(n, 0) >= min_hidden else cut_across(n)
            if hidden.get(n, 0) < min_hidden and across is None:
                continue
            if across == "ends":
                # what hangs from a belt runs on under it and stops there: a
                # rule draws that (an edit asked to show it invents a second
                # belt for it to hang from)
                into = [c for c in cov[n] if cats[c] == "garment"]
                if into:
                    limb_rules.append({"underlap": {"tag": n, "into": into, "length": UNDERLAP["hung"],
                                                    "strands": True}})
                continue
            # gear on a limb that runs in under other gear on the same limb
            # (an elbow wrap under a bracer) ends a little way in: nobody can
            # know how far, and an edit asked to show it draws a wrap down
            # the whole forearm
            on = worn_on(n)
            under = [c for c in cov[n] if cats[c] == "garment" and on and worn_on(c) == on]
            if under and sum(cov[n][c] for c in under) >= 0.6 * sum(cov[n].values()):
                limb_rules.append({"underlap": {"tag": n, "into": under, "length": UNDERLAP["gear"]}})
                continue
            upper = _has(n, UPPER_WORDS)
            front = [c for c in cov[n] if cats[c] != "facial"
                     # a cropped top tucked behind a skirt: removing the skirt makes it grow
                     and not (upper and cats[c] == "garment" and _has(c, LOWER_WORDS))]
            if not front:
                continue
            limbs = [c for c in front if cats[c] == "body" and limb_word(c)]
            cloth = [q for c in front if c not in limbs and cats[c] in ("garment", "hair") for q in named(c, n)]
            if not cloth and not limbs:
                # covered only by parts an instruction cannot name (a torso,
                # a face: usually a label that found the wrong thing)
                continue
            arms_off = upper and any(limb_word(c) == "arm" for c in limbs)
            labels = list(dict.fromkeys([n, readable(n), desc[n][4:]] + (["vest"] if arms_off else [])))
            specs.append({"tags": [n], "front": front, "limbs": limbs, "cloth": cloth, "arms_off": arms_off,
                          "parts": {n: labels}, "sam": labels + also_called(n, labels)})
        # a left and a right garment of the same kind share one edit: an edit
        # model reads "the right boot" as the one on the viewer's right
        for a_ in list(specs):
            for b_ in specs:
                if (a_ is not b_ and a_ in specs and len(a_["tags"]) == len(b_["tags"]) == 1
                        and not a_["arms_off"] and not b_["arms_off"]
                        and {_side(a_["tags"][0]), _side(b_["tags"][0])} == {"left", "right"}
                        and _unsided(a_["tags"][0]) == _unsided(b_["tags"][0])):
                    for k in ("tags", "front", "limbs", "cloth", "sam"):
                        a_[k] = list(dict.fromkeys(a_[k] + b_[k]))
                    a_["parts"].update(b_["parts"])
                    specs.remove(b_)
                    break
        for sp in specs:
            n = sp["tags"][0]
            pair = len(sp["tags"]) > 1
            said = [q for t in sp["tags"] for q in named(t)]
            target = join_names(said)
            word = re.sub(r"\W+", "_", (("both " + _unsided(n)) if pair else n).strip().lower())
            many = pair or len(said) > 1
            first = {"prompt": garment_prompt(target, sp["cloth"], sp["limbs"], sp["arms_off"], plural=many),
                     "removes": sp["front"]}
            # the other way to ask: the character in nothing but this garment
            # (everything else she wears goes, so that is what it removes)
            rest = [c for c in dict.fromkeys(clothes + sp["front"])
                    if cats[c] == "garment" and c not in sp["tags"]]
            again = {"prompt": alone_prompt(target, [desc[c] for c in rest], wears, plural=many),
                     "removes": rest} if rest else None
            if again and not sp["arms_off"] and (
                    max(hidden.get(t, 0) for t in sp["tags"]) >= ALONE_FROM
                    or len([c for c in sp["front"] if cats[c] == "garment"]) >= 3):
                # much of it is covered, or by many things: that way first
                first, again = again, first
            jobs.append({
                "name": "garment_" + word, "kind": "garment",
                "prompt": first["prompt"], "retry": again,
                "hard": any(limb_word(c) in BIG_LIMB_WORDS for c in sp["limbs"]),
                "sam_labels": ask(sp["sam"]), "parts": sp["parts"],
                "targets": sp["tags"], "removes": first["removes"],
                # a piece of the garment no label found (the bead at the end
                # of a strap) is its own where the edit shows the garment
                # whole and left that piece as the picture has it
                "claim_unowned": True,
            })

    # 3. head under hair
    for h in heads:
        hair_front = [c for c in cov.get(h, {}) if cats[c] == "hair"]
        if hair_front and hidden.get(h, 0) >= min_hidden:
            jobs.append({
                "name": "head", "kind": "head",
                "prompt": NO_HAIR + KEEP,
"sam_labels": ["head", "face", "left ear", "right ear"],
                "parts": {h: ["head", "face", "left ear", "right ear"]}, "claim_unowned": True,
                "targets": [h], "removes": hair_front,
            })

    # 4. back hair by rule
    hair = [n for n in names if cats[n] == "hair"]
    backs = [n for n in hair if "back" in _words(n) or n.lower().startswith("back")]
    for n in backs:
        hull = {"tag": n, "group": hair, "mode": "convex", "colour": "interior"}
        if heads:
            hull["below"] = heads[0]
        jobs.append({"hull": hull})
    if hair and not backs:
        # the split saw no hair behind the head: build the back hair as a new
        # part at the very back, inside the outline of all the hair
        panel = {"of": hair, "tag": "hair_back", "hair": True}
        if heads:
            panel["below"] = heads[0]
        jobs.append({"back_panel": panel})

    # 5. rigging conventions: plain skin under the facial features, underlaps
    #    at the joints, back panels
    feats = [n for n in names if cats[n] == "facial"]
    for h in heads:
        if feats:
            jobs.append({"skin_under": {"tag": h, "features": feats}})
    if new_parts:
        # the rules as they are with the new part in place (they do nothing
        # when the merge could not build it)
        names = names + list(new_parts)
        cats = dict(cats, **{t: v["category"] for t, v in new_parts.items()})
    jobs += limb_rules + rig_rules(names, cats, heads, lines, back_panels)
    return jobs


def worn_on(tag):
    """('arm', 'left') for gear a label places on a limb ('left elbow wrap',
    'left arm guard'); None when it names no limb or no side."""
    side = _side(tag)
    limb = next((SHELL_LIMB[w] for w in _words(tag) if w in SHELL_LIMB), None)
    return (limb, side) if limb and side else None


def rig_rules(names, cats, heads=(), lines=None, back_panels="auto"):
    """Underlap and back-panel steps (tools/peel_merge.py plan format).
    `lines`: {tag: group line}; `back_panels`: see plan."""
    lines = lines or {}
    wanted = (back_panels or "none").strip().lower()
    listed = [t.strip() for t in re.split(r"[,\n]", wanted) if t.strip()] if wanted not in ("auto", "none") else []

    def wraps(n):
        # a part made of several labels is what those labels say it is: a
        # "dress" that is a loincloth and a braided border hangs in front of
        # the body and has no back
        ps = line_pieces(lines.get(n))
        return any(_has(q, WRAP_WORDS) for q in ps) if ps else _has(n, WRAP_WORDS)
    torso = [n for n in names if cats.get(n) == "body" and _has(n, TORSO_WORDS)]
    upper = [n for n in names if cats.get(n) == "garment" and _has(n, UPPER_WORDS)]
    out = []
    for n in names:
        if cats.get(n) != "body":
            continue
        sl = limb_slot(n)
        if sl is None or sl[1] != 0:
            continue                        # only the piece that joins the trunk
        if sl[0] == "leg" and torso:
            out.append({"underlap": {"tag": n, "into": torso, "length": UNDERLAP["leg"]}})
        elif sl[0] == "arm" and (torso or upper):
            out.append({"underlap": {"tag": n, "into": torso + upper, "length": UNDERLAP["arm"]}})
    for t in torso:
        if heads:
            out.append({"underlap": {"tag": t, "into": list(heads), "length": UNDERLAP["neck"]}})
    # a neck that is a part of its own ends round behind the head (Jorra rig)
    for n in names:
        if heads and cats.get(n) == "body" and "neck" in _words(n) and n not in torso:
            out.append({"underlap": {"tag": n, "into": list(heads), "length": UNDERLAP["neck"], "round": True}})
    for n in names:
        if cats.get(n) != "garment" or "back" in _words(n) or wanted == "none":
            continue
        if (n.lower() in listed) if listed else wraps(n):
            out.append({"back_panel": {"of": n, "tag": readable(n) + " back"}})
    return out


RULE_KEYS = ("hull", "underlap", "back_panel", "skin_under")
STEP_KEYS = ("anchors", "colour", "exclude", "claim_unowned", "new_parts", "skin_by_edit", "joints", "roots")


def is_rule(job):
    """A rule step (no picture edit): hull, underlap, back panel, skin under."""
    return any(k in job for k in RULE_KEYS)


def variants(job):
    """The ways a job can be asked for: [the job itself, the job in its other
    words] ("retry": another instruction with its own list of what it
    removes), or just [the job]. An edit that left a layer on is made again
    in the other words: an edit model does that again with another seed more
    often than with another instruction. One that redrew the part is made
    again in the same words with the next seed."""
    return [job, dict(job, **job["retry"])] if job.get("retry") else [job]


def peel_step(job, image, run, parts=None, kept=None):
    """The merge step (autosplit_core.fillmerge plan format) for a peel job
    whose edited picture is `image` and whose split is the folder `run`.
    `parts` ({tag: [labels]}) replaces the job's own when the edit was
    checked (autosplit_core.peelcheck): only the targets that passed, with
    the labels their shapes were found under. `kept` ({tag: [parts]}): the
    parts the edit was asked to remove and left on over that target; the
    merge takes nothing from under them."""
    step = {"image": image, "run": run, "parts": job["parts"] if parts is None else parts,
            "job": job["name"]}
    if kept:
        step["kept"] = {t: list(v) for t, v in kept.items() if t in step["parts"] and v}
    for k in STEP_KEYS:
        if job.get(k):
            step[k] = job[k]
    new = {t: v for t, v in step.pop("new_parts", {}).items() if t in step["parts"]}
    if new:
        step["new_parts"] = new
    return step


def plan_runs(runs, rgb, base_layer=BASE_LAYER, build_torso=True, back_panels="auto"):
    """plan() for split folders: [body pass, facial pass] and the picture."""
    from .parts import back_to_front, load_pass
    H, W = rgb.shape[:2]
    parts = []
    for f in runs:
        parts += load_pass(f)
    btf = [(p.tag, p.full_mask(W, H)) for p in back_to_front(parts)]
    from . import labels
    lines = {p.tag: labels.line(p.tag, [g["label"] for g in p.meta["group"] if not g.get("cut")],
                                [g["label"] for g in p.meta["group"] if g.get("cut")])
             for p in parts if p.meta.get("group")}
    return plan(btf, rgb, facial={p.tag for p in parts if p.facial}, base_layer=base_layer,
                build_torso=build_torso, lines=lines, back_panels=back_panels)
