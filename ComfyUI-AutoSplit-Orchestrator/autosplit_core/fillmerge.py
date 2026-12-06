"""
Pixel ownership + hidden-area fill from "peeled" pictures.

A peeled picture is the same character with some front layers taken away,
made by an image-edit model in the same pose (the base body without its
clothes, the skirt without its sash, the head without its hair...). Splitting
the peeled picture gives a part's shape and paint where the original picture
hides it. This module merges that back into a split, under one rule:

    the parts, drawn back to front where the split found them, give the
    picture back. An edit never repaints a pixel the picture shows.

  ownership   every visible pixel goes to one part: the front-most part
              (draw order) whose mask covers it. The thin strips the split
              leaves between parts are handed out too (gaps.py): each part
              takes back its own rim, a peel claims what it shows as its
              part, and the line drawn between two parts goes to the one in
              front.
  edges       a split mask is loose. What a part shows of the part in front
              of it (strands of hair on a face, a jacket's outline and the
              shadow it casts on a shirt) goes to that front part, which
              keeps it only as see-through as it takes to give the picture's
              pixel over the paint underneath (front_marks, unmix); what a
              front part holds of the part behind comes back (back_marks).
              The character's outer edge gets the soft alpha of the picture.
  extras      a piece of the character no label asked for (a belt pouch, a
              neck) becomes a part of its own, named after the part it
              touches most and placed in the draw order by depth (extras.py).
  fill        for each part named in the plan
                hidden = peeled mask AND pixels owned by parts in front
              painted from the peel, brought onto the picture's colours and
              eased onto the visible pixels where the two meet (ease_join).
              Slits a peeled shape leaves next to the visible part are
              closed where a part in front covers them.

Writes a copy of the body pass (schema 2) for evaluate.py and wiggle.py, and
logs the rest-pose check (checks.py): how much of the character differs from
the picture when the parts are put back together, and how much is missing.
The facial pass is not rewritten.

Plan file (JSON list, one entry per peeled picture):
  [{"image": "<peeled picture, same size as the original>",
    "run":   "<split of the peeled picture>",
    "parts": {"torso": ["torso", "sports bra", "briefs"], "left leg": ["left leg"]}}]
A part's peeled shape is the union of the listed tags from that run. An
optional "anchors": [tags] names parts the edit should have left alone; their
pixels fit the colour map that undoes the edit's colour drift (default: the
whole silhouette, keeping the best-agreeing 60%). "colour" forces one of raw,
global, part, hist, or "interior": one flat deep-shadow colour from the visible
pixels of "interior_of" (default the part), for parts behind the head or body.
"claim_unowned": true lets the step's parts take the wider regions of the
character no part owns inside their peeled shape (a neck no label asked for),
as the picture shows them; "exclude": {part: [parts]} names parts a part does
not continue behind (a leg behind its own foot).

A step may instead be a rule-based fill with no peeled picture:
  {"hull": {"tag": "hair_back", "group": ["hair_back", "hair_front"],
            "close": 0.08, "colour": "interior" | "shadow" | "median",
            "mode": "close" | "convex", "below": "face"}}
fills the part inside the closed (or convex) outline of the group, behind the parts in
front of it, no higher than the top of `below`, with one flat colour: "interior" is
the group's deep shadow (what the Salena rig paints behind the head), "shadow" the
part's own darkest visible pixels.

A peel step may also carry "new_parts": {"torso": {...}}: a target the split
does not have. It is added to the draw order as an empty part (directly behind
the rear-most garment or hair its peeled shape lies under; with "under": "most",
behind the one that covers most of it, as a forearm sits under its bracer) and
then filled like any other: it claims the visible pixels no part owns inside
its shape (a neck, the chest in a V neck) and continues under the parts in
front of it. A split of a clothed character has no torso, and no forearm under
a bracer; the base-body peel builds them.

The base-body step also carries
  "skin_by_edit": true   bare skin the picture shows goes to the body part the
                         edit's split says it is (the edit shows the body
                         without its clothes, so its split cuts the shoulder
                         line and the joints cleanly; a split of the clothed
                         picture gives an arm a strip of the chest);
  "joints": [[a, b]..]   pieces of one limb that meet at a joint, from the
                         body outwards: each runs on past the joint with a
                         round end (rigfill.joint_ends), painted from the edit;
  "roots": [[limb, trunk, length]..]  where a limb joins the trunk (hip,
                         shoulder): a limb drawn behind the trunk runs on under
                         it (rigfill.root_run, by `length` of its thickness; an
                         arm hanging along the body: root_end + full_width), in
                         the colours of its own nearest pixels (the edit shows
                         the briefs there, not skin). An underlap rule for
                         that limb then leaves the trunk out.

Rigging-convention steps (autosplit_core/rigfill.py), applied after the fills:
  {"underlap": {"tag": "left leg", "into": ["torso"], "length": 0.6}}
      the part continues under the parts it joins, toward them, by a share of
      its thickness, coloured from its nearest own pixels ("round": true
      rounds the far end, as for a neck behind the head);
  {"back_panel": {"of": "jacket", "tag": "jacket back"}}
      a new part behind the body (in front of the back hair): inside the
      garment's convex outline (from its peeled shape when it has one), in
      the garment's deep interior shadow. With "of": [hair parts],
      "hair": true and "below": "face" it builds the back hair at the very
      back when the split found none;
  {"skin_under": {"tag": "face", "features": ["left eye", "nose", ...]}}
      the head under the facial features is plain skin (inpainted from the
      face around them), as the rigger paints the head layer.

Used by the fill node (nodes_fill.py) and by tools/peel_merge.py (CLI).
"""
import json
import os
import re
import shutil

import numpy as np
from PIL import Image

try:
    import cv2
except ImportError:  # pragma: no cover
    cv2 = None

from . import checks, extras, ordering, ownership, peel, rigfill
from . import gaps as gapfill
from . import masks as M
from .parts import Part, back_to_front, load_pass


# lower-body garments and what sits on them at the waist
LOWER_PARTS = peel.LOWER_WORDS + ("sash", "belt")
# a part claims a visible pixel no part owns only where the peel shows the
# same thing there as the picture (Lab distance below this)
CLAIM_DE = 20.0
CLAIM_SHARE = 0.25     # a region is the part's when this share of it fits
ISLAND_GAP = 12        # hidden islands this close are one, for a part joined from several shapes (px on a 3200 px picture)
CLAIM_GRAIN = 13       # ... over areas at least this wide (px on a 3200 px picture; 0 = pixel by pixel)
ROOT_FADE = 60           # what a limb has under the trunk turns into its shade tone over this distance (px at 3200)
EDGE_SMOOTH = 12         # a body part's out-of-sight outline is smoothed by a ball of this radius (px at 3200)
LIMB_BITE = 0.9          # ... a limb's has no bite a ball of this share of its thickness cannot enter
LIMB_EVEN = 0.07         # ... and no wobble: it is evened out over this share of its thickness
HAND_BITE = 0.6          # a garment shown whole by an edit has no bite, under a hand, a ball of this share of its thickness cannot enter
JOIN_SHARE = 0.08        # an unlabelled piece joins a garment it touches when it is at most this share of it,
JOIN_LIKE = 0.6          # ... this share of it is in that garment's colours,
JOIN_LEAD = 0.2          # ... and no other neighbour explains it nearly as well
SEAM_SMOOTH = 14         # the line two body parts are cut along is evened out over this distance (px at 3200)
TRACE = None             # a list here collects (tag, source, mask) of what the rules paint (for debugging)
ROOT_MIN_HIDDEN = 0.4    # a limb's end under the trunk is painted when this share of it is out of sight
ROOT_END = (0.45, 0.62)  # the round end of a limb under the trunk: (how far in from the limb's end its centre
                         # sits, its radius), in limb thicknesses
WIDE_TO_FRONT = False  # True: strips wider than a drawn line that look like neither neighbour go to the part in front


def rgb_to_lab(rgb):
    return cv2.cvtColor(rgb.reshape(-1, 1, 3).astype(np.uint8), cv2.COLOR_RGB2LAB).reshape(-1, 3).astype(np.float32)


def lab_to_rgb(lab):
    lab = np.clip(lab, 0, 255).astype(np.uint8).reshape(-1, 1, 3)
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB).reshape(-1, 3)


def fit_colour_map(peel_rgb, orig_rgb, mask, n=200000, rounds=4, keep=0.6, seed=0):
    """Lab map (4x3, per channel gain + offset) taking the peeled picture's
    colours onto the original's, fitted on pixels the edit left alone. Edits shift colours
    globally (lighter skin, brighter greens), so pixels inside the silhouette
    are sampled and the best-agreeing `keep` share is refitted a few times,
    which drops the pixels the edit really changed. Returns (map, rmse)."""
    idx = np.flatnonzero(mask)
    if len(idx) < 1000:
        return None, None
    rng = np.random.default_rng(seed)
    if len(idx) > n:
        idx = rng.choice(idx, n, replace=False)
    a = rgb_to_lab(peel_rgb.reshape(-1, 3)[idx])
    b = rgb_to_lab(orig_rgb.reshape(-1, 3)[idx])
    # per-channel gain + offset only: a full 3x3 fit lets lightness borrow
    # from hue and wrecks colours the anchors never showed (a green bra fitted
    # on skin turns pink)
    X = np.hstack([a, np.ones((len(a), 1), np.float32)])
    sel = np.ones(len(a), bool)
    M = np.zeros((4, 3), np.float32)
    for _ in range(rounds):
        for c in range(3):
            A_ = np.stack([a[sel, c], np.ones(sel.sum(), np.float32)], axis=1)
            (gain, off), *_ = np.linalg.lstsq(A_, b[sel, c], rcond=None)
            gain = float(np.clip(gain, 0.6, 1.6))
            off = float(np.mean(b[sel, c] - gain * a[sel, c]))
            M[:, c] = 0
            M[c, c] = gain
            M[3, c] = off
        r = np.linalg.norm(X @ M - b, axis=1)
        sel = r <= np.quantile(r, keep)
    rmse = float(np.sqrt(np.mean(np.sum((X[sel] @ M - b[sel]) ** 2, axis=1))))
    return M, rmse


def apply_colour_map(px, M):
    if M is None or len(px) == 0:
        return px
    a = rgb_to_lab(px)
    return lab_to_rgb(np.hstack([a, np.ones((len(a), 1), np.float32)]) @ M)


def lab_err(px, ref):
    if len(px) == 0:
        return None
    return float(np.mean(np.linalg.norm(rgb_to_lab(px) - rgb_to_lab(ref), axis=1)))


def _hist_via(q, gen_part, own_px):
    """Histogram-match q using the mapping that takes the peeled part's
    colours (gen_part) onto the original part's visible colours (own_px)."""
    if len(q) == 0:
        return q
    a, g, r = rgb_to_lab(q), rgb_to_lab(gen_part), rgb_to_lab(own_px)
    out = np.empty_like(a)
    qs = np.linspace(0, 1, 257)
    for c in range(3):
        out[:, c] = np.interp(a[:, c], np.quantile(g[:, c], qs), np.quantile(r[:, c], qs))
    return lab_to_rgb(out)


def keep_islands(add, P, A_area, min_share, reach=2, gap=0):
    """Keep added islands that touch the part's own pixels (within `reach`
    pixels), or that are a large share of its peeled shape. A hidden area
    continues what is visible; a detached island is usually something the
    edit invented (a cuff left floating at the jacket's hem).

    gap  two islands up to `gap` pixels apart count as one: the edit's torso
         and its briefs come back as two shapes with a seam between them, and
         the lower one touches nothing the part owns."""
    whole = add
    if gap:
        k = 2 * int(gap) + 1
        whole = cv2.morphologyEx(add.astype(np.uint8), cv2.MORPH_CLOSE,
                                 cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))).astype(bool) | add
    n, labels, stats, _ = cv2.connectedComponentsWithStats(whole.astype(np.uint8), connectivity=8)
    k = 2 * reach + 1
    near = cv2.dilate(P.astype(np.uint8), np.ones((k, k), np.uint8)).astype(bool)
    touching = set(np.unique(labels[near & add]).tolist())
    thr = min_share * A_area
    ok = [i for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= thr or i in touching]
    return np.isin(labels, ok) & add


def local_cast(src, paint, both, share=0.2, agree_de=15.0, keep_de=13.0):
    """The peel's paint with the picture's local colour cast carried into it.

    An edit drifts in colour differently across the picture (a little warmer
    at the shoulder, a little darker at the hem), so one colour map per part
    still leaves a step where its hidden paint meets its visible pixels. The
    difference picture - peel is averaged over a wide neighbourhood, only
    over pixels where the two already agree (so an outline or a cast shadow
    is not spread into the fill), and added to the peel.

    src, paint  the picture and the colour-mapped peel (crops of one box)
    both        where both show the part: its visible pixels inside its
                peeled shape
    Returns (paint with the cast, colour difference to the picture per pixel,
    fidelity: the share of `both` where the peel then agrees with the picture)."""
    h, w = both.shape
    lab_src = cv2.cvtColor(src, cv2.COLOR_RGB2LAB).astype(np.float32)
    lab_pm = cv2.cvtColor(paint, cv2.COLOR_RGB2LAB).astype(np.float32)
    d = lab_src - lab_pm
    agree = (both & (np.linalg.norm(d, axis=2) < agree_de)).astype(np.float32)
    if agree.sum() >= 50:
        sig = max(2.0, share * max(h, w))
        f = max(1, int(sig // 6))        # the cast is smooth: average it at a reduced size
        small = (max(1, w // f), max(1, h // f))
        wgt = cv2.GaussianBlur(cv2.resize(agree, small, interpolation=cv2.INTER_AREA), (0, 0), sig / f)
        off = cv2.GaussianBlur(cv2.resize(d * agree[..., None], small, interpolation=cv2.INTER_AREA),
                               (0, 0), sig / f)
        off *= (np.clip(wgt / 0.05, 0, 1) / np.maximum(wgt, 1e-3))[..., None]
        lab_pm = lab_pm + cv2.resize(off, (w, h), interpolation=cv2.INTER_LINEAR)
        paint = cv2.cvtColor(np.clip(lab_pm, 0, 255).astype(np.uint8), cv2.COLOR_LAB2RGB)
    de = np.linalg.norm(lab_src - lab_pm, axis=2)
    fidelity = float((de[both] < keep_de).mean()) if both.any() else 1.0
    return paint, de, fidelity


def front_marks(src, paint, de, own, A, owner, index, takers=None, min_de=18.0, soft_de=8.0,
                closer=0.6, max_front_de=30.0, max_share=0.2, band=3, shadow_reach=40, grow=40,
                inside=8):
    """Visible pixels of a part that show the part in FRONT of it, not itself.

    A split mask is loose at its edges: the face keeps strands of the hair
    that hangs over it, the shirt keeps the jacket's outline and the soft
    edge where the two colours mix. The front part also casts a shadow along
    its edge. The peel shows the part without any of that, so where the
    picture and the peel disagree next to a part in front:

      marks    pixels that look like the front part and not like the peel
               (strands, a trim), followed along the stroke; and whatever the
               peel does not explain in the few pixels right at the edge;
      shadows  islands that are the peel's colour made darker and touch the
               front part (its outline, the shadow it casts), up to
               `shadow_reach` pixels from it.

    Both go to the front part. It keeps them only as see-through as it takes
    to give the picture's pixel over the paint underneath (see unmix): a
    strand comes out solid, a shadow dark and faint, and it travels with the
    part that casts it while the part underneath is clean.

    All arrays are crops of one box; `owner` is the owner map there, `index`
    the part's own index, `de` the colour difference picture - peel, and
    `takers` (bool per part index) the parts that can be given pixels (the
    facial pass is not rewritten, so its parts cannot).
    Returns (mask, to): the pixels given away and, per pixel, the index of
    the front part each goes to; or None. Nothing is given when it would be
    more than `max_share` of the visible part (then the peel is what is
    wrong, not the split)."""
    front = owner > index
    if takers is not None:
        front &= takers[np.clip(owner, 0, None)]
    soft = own & A & (de > soft_de)
    if not soft.any() or not front.any():
        return None
    lab = cv2.cvtColor(src, cv2.COLOR_RGB2LAB).astype(np.float32)
    lab_p = cv2.cvtColor(paint, cv2.COLOR_RGB2LAB).astype(np.float32)
    # how unlike the parts in front a pixel is: against their nearest pixel,
    # and against the nearest one `inside` pixels in (past an outline)
    near = rigfill.nearest_source(front, soft, inset=1)
    deep = rigfill.nearest_source(front, soft, inset=inside)
    ys, xs = np.nonzero(soft)
    d_front = np.full(own.shape, np.inf, np.float32)
    d_front[ys, xs] = np.minimum(np.linalg.norm(lab[ys, xs] - lab[near[0], near[1]], axis=1),
                                 np.linalg.norm(lab[ys, xs] - lab[deep[0], deep[1]], axis=1))
    to = np.full(own.shape, -1, np.int32)
    to[ys, xs] = owner[near[0], near[1]]
    # a darker pixel of about the peel's hue is a shadow, unless it is the
    # front part's very colour (a brown strand over a beige shirt)
    shadowy = _shadowy(lab, lab_p) & (d_front >= 10)
    strong = soft & (de > min_de) & ~shadowy
    k3 = np.ones((3, 3), np.uint8)

    def touching(mask, of, reach=1):
        """(the islands of `mask` that come within `reach` pixels of `of`,
        the island labels, which labels they are)."""
        n, labels = cv2.connectedComponents(mask.astype(np.uint8), connectivity=8)
        k = 2 * reach + 1
        by = cv2.dilate(of.astype(np.uint8), np.ones((k, k), np.uint8)).astype(bool)
        hit = np.zeros(n, bool)
        hit[np.unique(labels[mask & by])] = True
        hit[0] = False
        return hit[labels] & mask, labels, hit

    # strands and trims: look like the front part, not like the peel, and
    # reach it (if only through its outline, which the peel disagrees with too)
    marks = strong & (d_front < closer * de) & (d_front < max_front_de) & touching(soft, front, 2)[0]
    if marks.any():
        # ...followed along the stroke while its colour carries on
        for _ in range(grow):
            ring = cv2.dilate(marks.astype(np.uint8), k3).astype(bool) & strong & ~marks
            if not ring.any():
                break
            m32 = marks.astype(np.float32)
            cnt = cv2.boxFilter(m32, -1, (5, 5), normalize=False)
            mean = cv2.boxFilter(lab * m32[..., None], -1, (5, 5), normalize=False) / np.maximum(cnt, 1)[..., None]
            ok = ring & (np.linalg.norm(lab - mean, axis=2) < 12)
            if not ok.any():
                break
            marks |= ok
    # right at the edge the two parts' colours mix: whatever the peel does
    # not explain there is the front part's soft edge
    kb = 2 * band + 1
    marks |= soft & cv2.dilate((front | marks).astype(np.uint8), np.ones((kb, kb), np.uint8)).astype(bool)
    # outlines and cast shadows: darker islands that touch the front part,
    # as far as `shadow_reach` from it (the rest of a deep shadow stays, and
    # the paint under the part given away is eased onto it: see ease_join)
    dark = soft & shadowy & ~marks
    if dark.any():
        edge = front | marks
        isl, _, _ = touching(dark, edge, 1)
        if isl.any():
            dist = cv2.distanceTransform((~edge).astype(np.uint8), cv2.DIST_L2, 3)
            shadows, _, _ = touching(isl & (dist <= shadow_reach), edge, 1)
            if marks.sum() + shadows.sum() <= max_share * own.sum():
                marks |= shadows
    if not marks.any() or marks.sum() > max_share * own.sum():
        return None
    return marks, to


def _shadowy(lab, lab_p):
    """Where the picture is the peel's colour made darker: lightness down,
    hue about the same (Lab arrays)."""
    dL = lab[..., 0] - lab_p[..., 0]
    return (dL < -8) & (np.linalg.norm(lab[..., 1:] - lab_p[..., 1:], axis=-1) <= 0.6 * np.abs(dL) + 8)


def back_marks(src, paint, de, own, A, owner, index, takers=None, agree_de=8.0, unlike_de=20.0,
               reach=10, max_share=0.05):
    """Pixels the parts in FRONT hold that show THIS part: the other half of
    a loose mask (the hair's mask reaching a little onto the forehead).

    Next to the part's visible pixels, a front part's pixel shows this part
    when it does not look like the inside of the parts in front and the
    peel, which shows this part with them taken away, either
      agrees with the picture there (`de` under `agree_de`): the pixel is
               this part's, and comes back to it; or
      is the same colour, lighter: the pixel is this part in the front
               part's shadow. The front part keeps it, as shadow.
    Same crops as front_marks. Returns (mine, veiled) masks, or None."""
    front = owner > index
    if takers is not None:
        front &= takers[np.clip(owner, 0, None)]
    k = 2 * reach + 1
    lab = cv2.cvtColor(src, cv2.COLOR_RGB2LAB).astype(np.float32)
    lab_p = cv2.cvtColor(paint, cv2.COLOR_RGB2LAB).astype(np.float32)
    by = cv2.dilate(own.astype(np.uint8), np.ones((k, k), np.uint8)).astype(bool)
    cand = front & A & by & ((de < agree_de) | _shadowy(lab, lab_p))
    if not cand.any():
        return None
    near = rigfill.nearest_source(front, cand, inset=3 * reach)     # well inside: past the loose edge
    ys, xs = np.nonzero(cand)
    unlike = np.linalg.norm(lab[ys, xs] - lab[near[0], near[1]], axis=1) > unlike_de
    both = np.zeros_like(cand)
    both[ys[unlike], xs[unlike]] = True
    if not both.any():
        return None
    # only what reaches the part's visible pixels
    n, labels = cv2.connectedComponents(both.astype(np.uint8), connectivity=8)
    hit = np.zeros(n, bool)
    hit[np.unique(labels[both & cv2.dilate(own.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)])] = True
    hit[0] = False
    both = hit[labels] & both
    if not both.any() or both.sum() > max_share * max(1, own.sum()):
        return None
    mine = both & (de < agree_de)
    return mine, both & ~mine


def ease_join(src, paint, own, hidden, reach, band=3, limit=45.0):
    """Hidden paint eased onto the visible pixels where the two meet.

    Even colour-matched, a peel is a repaint: where the part's hidden paint
    starts there is a small step in tone. The difference picture - peel
    along the join is carried into the hidden paint and fades out over
    `reach` pixels, so the join itself is continuous (the visible pixels are
    not touched). Crops of one box; returns the paint."""
    k = 2 * band + 1
    edge = own & cv2.dilate(hidden.astype(np.uint8), np.ones((k, k), np.uint8)).astype(bool)
    if edge.sum() < 20:
        return paint
    lab_s = cv2.cvtColor(src, cv2.COLOR_RGB2LAB).astype(np.float32)
    lab_p = cv2.cvtColor(paint, cv2.COLOR_RGB2LAB).astype(np.float32)
    e32 = edge.astype(np.float32)
    d = np.clip(lab_s - lab_p, -limit, limit) * e32[..., None]
    # averaged along the join, so one odd pixel does not draw a streak
    d = cv2.GaussianBlur(d, (0, 0), band) / np.maximum(cv2.GaussianBlur(e32, (0, 0), band), 1e-3)[..., None]
    dist = cv2.distanceTransform((~edge).astype(np.uint8), cv2.DIST_L2, 3)
    target = hidden & (dist < reach)
    near = rigfill.nearest_source(edge, target, inset=0)
    if near is None:
        return paint
    corr = np.zeros_like(lab_p)
    corr[target] = d[near[0], near[1]] * ((1 - dist[target] / reach) ** 2)[:, None]
    t32 = target.astype(np.float32)
    corr = cv2.GaussianBlur(corr, (0, 0), band) / np.maximum(cv2.GaussianBlur(t32, (0, 0), band), 1e-3)[..., None]
    lab_p[target] += corr[target]
    out = paint.copy()
    out[target] = cv2.cvtColor(np.clip(lab_p, 0, 255).astype(np.uint8), cv2.COLOR_LAB2RGB)[target]
    return out


def unmix(c, p, at_least=None):
    """A see-through pixel (colour k, alpha a) that shows colour `c` when it
    lies over colour `p`: a*k + (1 - a)*p = c.

    Without `at_least` the alpha is the smallest that keeps k a real colour
    (a little more, so k is not pushed to pure black or white): a shadow
    comes out dark and faint, an outline solid. With `at_least` (0..1 per
    pixel) the alpha is that, raised where k would not be a real colour.
    c, p: (N, 3) uint8. Returns (k (N, 3) uint8, a (N,) uint8)."""
    c = c.astype(np.float32)
    p = p.astype(np.float32)
    need = np.where(c < p, (p - c) / np.maximum(p, 1), (c - p) / np.maximum(255 - p, 1)).max(axis=1)
    if at_least is None:
        a = np.clip(np.ceil(np.clip(need * 1.15 + 0.02, 0, 1) * 255), 1, 255)
        a[need >= 0.85] = 255
    else:
        a = np.clip(np.ceil(np.maximum(need, at_least) * 255 - 1e-4), 0, 255)
    k = p + (c - p) * (255.0 / np.maximum(a, 1))[:, None]
    return np.clip(np.round(k), 0, 255).astype(np.uint8), a.astype(np.uint8)


def even_seam(owner, ia, ib, zone, r, rounds=2):
    """Even out the line between two parts in an owner map (in place): within
    `r` px of `zone` (where the line was moved), each pixel of the two goes
    to the one that has most of the disc of radius `r` around it. A straight
    line stays where it is; teeth and steps of about that size are levelled.
    Returns the number of pixels that changed hands."""
    if r < 2 or not zone.any():
        return 0
    H, W = owner.shape
    x0, y0, x1, y1 = ownership.expand_box(ownership.bbox(zone), 0.0, (H, W), min_px=3 * r)
    c = (slice(y0, y1), slice(x0, x1))
    disc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    near = cv2.dilate(zone[c].astype(np.uint8), disc).astype(bool)
    k = disc.astype(np.float32)
    n = 0
    for _ in range(rounds):
        a, b = owner[c] == ia, owner[c] == ib
        na = cv2.filter2D(a.astype(np.float32), -1, k, borderType=cv2.BORDER_CONSTANT)
        nb = cv2.filter2D(b.astype(np.float32), -1, k, borderType=cv2.BORDER_CONSTANT)
        to_b, to_a = near & a & (nb > na), near & b & (na > nb)
        owner[c][to_b] = ib
        owner[c][to_a] = ia
        n += int(to_b.sum() + to_a.sum())
    return n


def _new_rec(H, W):
    return {"mask": np.zeros((H, W), bool), "rgb": np.zeros((H, W, 3), np.uint8),
            "behind": set(), "sources": []}


def merge(runs, source, plan, out, no_own=False, raw_colour=False, min_island=0.3,
          max_map_rmse=8.0, plan_name=None, log=print, gaps=True, hand_over=True,
          min_fidelity=0.85, check=True, depth=None, extra_min=0.002):
    """Merge the peels and rules of `plan` into a copy of the body pass.

    runs        [body pass folder, facial pass folder]
    source      the picture that was split (path, or HxWx3 uint8 array)
    plan        plan steps (list) or a plan.json path
    out         folder for the filled body pass
    no_own      keep each part's full SAM 3 mask and its own pixels instead of
                the pixels it owns (no gap or edge handling)
    raw_colour  keep the peeled pictures' colours as they are
    min_island  keep an added island that does not touch the part when it is
                at least this share of the part's peeled shape
    max_map_rmse ignore a fitted colour map whose fit error (Lab) is above this
    gaps        hand the thin unowned strips between parts to the parts
    hand_over   move what a loose mask left on the wrong part: a part's
                visible pixels that show the part in front of it (strands,
                outlines, its shadow) go to that part, and what that part
                holds of this one comes back
    min_fidelity a peel that agrees with the picture on less than this share
                of the visible part redrew it; it is then not trusted to say
                which pixels belong to the parts in front
    check       log how the parts, put back together, compare with the picture
    depth       the depth map the split used (HxW or an IMAGE-like array, read
                with the body pass's depth_near convention): places the extra
                parts in the draw order
    extra_min   a region of the character no part owns becomes a part of its
                own (extras.py) when it is at least this share of the
                character; a smaller one joins the part round it. None: no
                extra parts, such regions stay missing
    Returns [(part, owned-away px, filled px, parts it is behind)]."""
    if isinstance(plan, str):
        plan_name = os.path.basename(plan)
        with open(plan, encoding="utf-8") as f:
            plan = json.load(f)
    else:
        plan_name = plan_name or "plan"
    parts = []
    for f in runs:
        parts += load_pass(f)
    order = back_to_front(parts)
    if isinstance(source, str):
        src_rgb = np.asarray(Image.open(source).convert("RGB"))
    else:
        src_rgb = np.ascontiguousarray(source[..., :3]).astype(np.uint8)
    H, W = src_rgb.shape[:2]

    def px(n, least=1):
        """A length tuned on a 3200 px picture, at this picture's size."""
        return max(least, int(round(n * max(H, W) / 3200.0)))

    btf = [(p.tag, p.full_mask(W, H)) for p in order]
    owner, _ = ownership.owner_map(btf)
    names_idx = {n: i for i, (n, _) in enumerate(btf)}
    part_of = {p.tag: p for p in order}
    # only the body pass is rewritten: its parts can be given pixels
    body_idx = [i for i, p in enumerate(order) if not p.facial]

    def is_body():
        return np.array([not p.facial for p in order], bool)

    silhouette = np.zeros((H, W), bool)
    for _, m in btf:
        silhouette |= m
    sil = rigfill.picture_silhouette(src_rgb)
    bg = rigfill.background_colour(src_rgb)
    # the character's outer edge: within a few pixels of the background
    k_ = 2 * px(3, 2) + 1
    by_bg = cv2.dilate((~sil).astype(np.uint8), np.ones((k_, k_), np.uint8)).astype(bool)

    def own_of(tag):
        """The part's visible pixels: the ones it is the front-most part for."""
        return btf[names_idx[tag]][1] if no_own else owner == names_idx[tag]

    def unowned(c=None):
        """Visible character pixels no part owns (in the box c, or everywhere)."""
        return (sil & (owner < 0)) if c is None else (sil[c] & (owner[c] < 0))

    body_dir = runs[0]
    os.makedirs(out, exist_ok=True)
    for fn in os.listdir(body_dir):
        if fn.lower().endswith(".png") or fn == "parts_metadata.json":
            shutil.copy2(os.path.join(body_dir, fn), os.path.join(out, fn))
    with open(os.path.join(out, "parts_metadata.json"), encoding="utf-8") as f:
        meta = json.load(f)
    entries = {e["tag"]: e for e in meta["parts"]}

    owned0 = {n: int((owner == i).sum()) for n, i in names_idx.items()}
    prefix = meta.get("character") or "part"
    seq = [q for q in order if not q.facial]
    if any(q.draw_index is None for q in seq):
        # an old pass without a draw index: number the body parts as they are drawn
        for k, q in enumerate(seq):
            q.draw_index = q.meta["draw_index"] = k
            if q.tag in entries:
                entries[q.tag]["draw_index"] = k

    def insert_part(tag, mask, di, entry):
        """A new body part with the visible pixels `mask` at draw index `di`:
        everything from there on moves up one, and the draw order, the owner
        map and the lookups follow. Returns the lookup table old index + 1 ->
        new index (for anything else that holds part indices)."""
        for q in order:
            if not q.facial and q.draw_index is not None and q.draw_index >= di:
                q.draw_index += 1
                q.meta["draw_index"] = q.draw_index
        for e in meta["parts"]:
            if e.get("draw_index") is not None and e["draw_index"] >= di:
                e["draw_index"] += 1
        b = ownership.bbox(mask) or (0, 0, 1, 1)
        x0, y0, x1, y1 = b
        rgba = np.zeros((y1 - y0, x1 - x0, 4), np.uint8)
        m = mask[y0:y1, x0:x1]
        rgba[m, :3] = src_rgb[y0:y1, x0:x1][m]
        rgba[m, 3] = 255
        entry = dict({"tag": tag, "source_part": None, "file": "%s_%s.png" % (prefix, "_".join(tag.lower().split())),
                      "mask_file": None, "mask_type": None, "xyxy": [x0, y0, x1, y1],
                      "xyxy_full": [x0, y0, x1, y1], "draw_index": di, "passthrough": False,
                      "area_px": int(mask.sum()), "flags": [], "in_front_of": []}, **entry)
        meta["parts"].append(entry)
        entries[tag] = entry
        part = Part(tag, rgba, x0, y0, 0, False, dict(entry, _schema=2))
        old = [q.tag for q in order]
        order[:] = back_to_front(order + [part])
        new_i = {q.tag: i for i, q in enumerate(order)}
        lut = np.array([-1] + [new_i[t] for t in old], np.int32)
        owner[...] = lut[owner + 1]
        masks = dict(btf)
        masks[tag] = mask
        btf[:] = [(q.tag, masks[q.tag]) for q in order]
        names_idx.clear()
        names_idx.update(new_i)
        part_of[tag] = part
        body_idx[:] = [i for i, q in enumerate(order) if not q.facial]
        owner[mask] = new_i[tag]
        owned0[tag] = int(mask.sum())
        return lut

    def move_part(tag, di):
        """Give the body part `tag` the draw index `di`: the parts between
        its old place and the new one move by one, and the draw order and the
        lookups follow. Who shows where (the owner map) stays as it is, so
        this is only safe before any hidden paint is made. Returns the lookup
        table old index + 1 -> new index."""
        q0 = part_of[tag]
        old_di = q0.draw_index
        if old_di is None or old_di == di:
            return np.arange(-1, len(order), dtype=np.int32)
        lo, hi, step_ = (old_di + 1, di, -1) if di > old_di else (di, old_di - 1, 1)

        def shift(v):
            return v + step_ if v is not None and lo <= v <= hi else v
        for q in order:
            if not q.facial and q is not q0:
                q.draw_index = shift(q.draw_index)
                q.meta["draw_index"] = q.draw_index
        for e in meta["parts"]:
            if e.get("tag") != tag and e.get("draw_index") is not None:
                e["draw_index"] = shift(e["draw_index"])
        q0.draw_index = q0.meta["draw_index"] = di
        entries[tag]["draw_index"] = di
        old = [q.tag for q in order]
        order[:] = back_to_front(order)
        new_i = {q.tag: i for i, q in enumerate(order)}
        lut = np.array([-1] + [new_i[t] for t in old], np.int32)
        owner[...] = lut[owner + 1]
        masks = dict(btf)
        btf[:] = [(q.tag, masks[q.tag]) for q in order]
        names_idx.clear()
        names_idx.update(new_i)
        body_idx[:] = [i for i, q in enumerate(order) if not q.facial]
        return lut

    def peel_shapes(step):
        """{label: mask} of a peel step's split; {} when it found nothing."""
        found = {}
        if os.path.isfile(os.path.join(step["run"], "parts_metadata.json")):
            for p in load_pass(step["run"], facial=False):
                found.setdefault(p.tag, np.zeros((H, W), bool))
                found[p.tag] |= p.full_mask(W, H)
        return found

    def built_trunk(tag, A, img, peeled, step):
        """A built torso's shape with a rigger's outline (rigfill.trunk)."""
        i = names_idx[tag]
        mine = set(step["parts"][tag])
        blocked = np.zeros((H, W), bool)
        for s_, m_ in peeled.items():
            if s_ not in mine:
                blocked |= m_

        def in_edit(q):
            m = np.zeros((H, W), bool)
            for s_ in step["parts"].get(q.tag, [q.tag]):
                if s_ in peeled:
                    m |= peeled[s_]
            return m if m.any() else q.full_mask(W, H)
        neck, arms = None, {}
        for q in order:
            if q.facial or q.tag == tag or q.tag not in names_idx:
                continue
            if peel.category(q.tag) not in ("body", "hair"):
                continue
            blocked |= owner == names_idx[q.tag]
            if "neck" in peel._words(q.tag):
                neck = in_edit(q)                     # the torso runs on under the neck
                blocked |= neck
            elif peel.limb_word(q.tag) == "arm":
                # of the pieces of one arm (upper arm, arm guard) the top one has the shoulder
                side = next((w for w in peel._words(q.tag) if w in ("left", "right")), "")
                m = in_edit(q)
                blocked |= m
                if m.any() and (side not in arms or np.nonzero(m)[0].mean() < arms[side][1]):
                    arms[side] = (m, float(np.nonzero(m)[0].mean()), names_idx[q.tag] > i)
        # an arm drawn in front of the torso turns on a shoulder the torso holds
        front = {sd: m for sd, (m, _, ahead) in arms.items() if ahead}
        # the torso grows into bare body only, not into a strand of hair beside the neck
        figure = rigfill.picture_silhouette(img)
        body = figure.copy()
        if len(tones):
            body &= peel.skin_like(img.reshape(-1, 3), tones).reshape(H, W) | A
        plain = rigfill.trunk(A, body, blocked, (), neck, reach=px(60, 8), grain=px(13, 3), figure=figure)
        out = rigfill.trunk(A, body, blocked, list(front.values()), neck, reach=px(60, 8), grain=px(13, 3),
                            figure=figure)
        # bare skin the picture shows inside the torso's outline that the split
        # gave to an arm (a "shoulder" that reaches onto the chest): the edit
        # shows the body without its clothes, so its split says where the arm
        # ends. An arm behind the torso gives up all it holds there; one in
        # front keeps what the edit calls arm.
        took = 0
        for q in order:
            if q.facial or q.tag == tag or peel.category(q.tag) != "body" or peel.limb_word(q.tag) != "arm":
                continue
            j = names_idx[q.tag]
            give = (owner == j) & plain
            if j > i:
                give &= ~in_edit(q)
            if len(tones) and give.any():
                ok = np.zeros((H, W), bool)
                ok[give] = peel.skin_like(src_rgb[give], tones)
                give &= ok
            if give.sum() >= px(40, 10) ** 2 // 4:
                owner[give] = i
                took += int(give.sum())
        moved = []
        if took:
            # solid under the skin it shows: where that skin reaches past the
            # edit's outline (the far shoulder under its strap), the torso
            # goes on beneath the parts in front
            kc = px(45, 7) | 1
            whole = out | (owner == i)
            out |= cv2.morphologyEx(whole.astype(np.uint8), cv2.MORPH_CLOSE,
                                    cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kc, kc))).astype(bool) & figure
        # a garment the split drew behind the torso's place that lies on the
        # torso as it now is (a strap over the far shoulder) is in front of it
        whole = out | (owner == i)
        rank = ordering.prior_rank(tag)
        for q in list(order):
            if q.facial or q.tag == tag or q.draw_index is None or q.draw_index > part_of[tag].draw_index:
                continue
            if peel.category(q.tag) != "garment" or ordering.prior_rank(q.tag) >= rank:
                continue
            mine_ = owner == names_idx[q.tag]
            n_on = int((mine_ & whole).sum())
            if n_on >= max(px(40, 10) ** 2 // 4, 0.1 * mine_.sum()):
                move_part(q.tag, part_of[tag].draw_index)
                moved.append(q.tag)
        if moved:
            log("draw order: %s moved in front of the built '%s' (they lie on it)" % (
                ", ".join("'%s'" % t for t in moved), tag))
        log("built '%s': outline %d px (the edit's shapes %d px%s%s%s)" % (
            tag, int(out.sum()), int(A.sum()), ", under the neck" if neck is not None else "",
            ", shoulder of the %s arm" % " and ".join(sorted(front)) if front else "",
            ", %d px of chest and shoulder skin taken back from the arms" % took if took else ""))
        return out

    body_core, body_whole = {}, {}     # the base-body edit's shape of each body part: as split, and with its joint ends

    def stray_rims():
        """What a body part holds away from where the base-body edit has that
        part at all (the dark rim of the shoulder, running on toward the
        neck; an outline the gap rules gave to the part in front) goes to
        the body part whose shape in the edit is nearest: a thin line from a
        little way off, anything from further. Returns notes."""
        notes = []
        kg = px(13, 3) | 1
        ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kg, kg))
        kf = 2 * px(25, 5) + 1
        far_ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kf, kf))
        for t, whole in body_whole.items():
            if t not in names_idx:
                continue
            mine = owner == names_idx[t]
            if not mine.any():
                continue
            far = mine & ~cv2.dilate(whole.astype(np.uint8), far_ker).astype(bool)
            thin = mine & ~cv2.morphologyEx(mine.astype(np.uint8), cv2.MORPH_OPEN, ker).astype(bool)
            if (peel.limb_slot(t) or ("", 0))[1] == 2:
                # a hand's fingers may lie a little differently in the edit
                stray = far & thin
            else:
                stray = far | (thin & ~cv2.dilate(whole.astype(np.uint8), ker).astype(bool))
            if stray.sum() < 30:
                continue
            x0, y0, x1, y1 = ownership.expand_box(ownership.bbox(stray), 0.0, (H, W), min_px=2 * kf)
            c_ = (slice(y0, y1), slice(x0, x1))
            best = np.full(stray[c_].shape, float(kf), np.float32)
            to = np.full(stray[c_].shape, -1, np.int32)
            for u, shape_u in body_core.items():
                if u == t or u not in names_idx or not shape_u[c_].any():
                    continue
                d = cv2.distanceTransform((~shape_u[c_]).astype(np.uint8), cv2.DIST_L2, 3)
                near_ = d < best
                best[near_], to[near_] = d[near_], names_idx[u]
            got = stray[c_] & (to >= 0)
            if got.any():
                owner[c_][got] = to[got]
                notes.append("%d px of stray rim off '%s'" % (int(got.sum()), t))
        return notes

    def body_shapes(step, A_of, img):
        """The base-body edit's shapes as a rigger would cut them (in place):
        visible bare skin to the body part the edit says it is, and round
        ends at the joints of a limb. `img`: the edit."""
        cut = {t: m.copy() for t, m in A_of.items()}          # as the edit's split cut them
        pairs = [(a, b) for a, b in step.get("joints", []) if a in cut and b in cut]
        # the piece further out is its own: a leg's shape may run on over the foot
        for a, b in pairs:
            cut[a] &= ~cut[b]
        core = dict(cut)
        for t in core:
            # a limb or a neck has a smooth outline: a spur of the split (a
            # step where the neck meets the shoulder line) comes off. Hands
            # and feet keep their fingers and toes; a torso gets its outline
            # from rigfill.trunk.
            if peel._has(t, peel.TORSO_WORDS) or (peel.limb_slot(t) or ("", 0))[1] == 2:
                continue
            if peel.limb_slot(t) is None and "neck" not in peel._words(t):
                continue
            smooth = rigfill.open_disc(core[t], 0.12 * rigfill.thickness(core[t]))
            if smooth.sum() >= 0.85 * core[t].sum():
                core[t] = smooth
        ends, joint_at, joint_w = {}, {}, {}
        for a, b in pairs:
            # (the joint is read off the shapes as they were cut: smoothing
            # rounds the very corners the two pieces meet at)
            a2, b2, j = rigfill.joint_ends(cut[a], cut[b], reach=px(6, 2))
            if j is None:
                continue
            joint_at[a], joint_w[a] = j[0], 2 * j[1]
            ends[a] = ends.get(a, False) | (a2 & ~core[a])
            ends[b] = ends.get(b, False) | (b2 & ~core[b])
            log("joint '%s' / '%s': at x %d, y %d, the limb %d px wide there" % (
                a, b, j[0][0], j[0][1], round(2 * j[1])))
        if step.get("skin_by_edit") and len(tones):
            least = px(40, 10) ** 2 // 4
            kg = px(13, 3) | 1
            ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kg, kg))
            kf = 2 * px(25, 5) + 1
            far_ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kf, kf))
            moved = []
            seams = {}       # (part, part) -> where the line between them was moved
            for t in core:
                mine = owner == names_idx[t]
                if not mine.any():
                    continue
                # how far the edit's shape may be off the picture's along an edge
                by_t = cv2.dilate(core[t].astype(np.uint8), ker).astype(bool)
                for u in core:
                    if u == t:
                        continue
                    # ... where the edit has that part and not this one; where
                    # it has both (the torso's shape runs on under the near
                    # arm's shoulder), the one drawn in front shows. Behind
                    # this part, the other one gets nothing of this one's own
                    # shape, round ends included: this part could not paint
                    # itself back under a part behind it
                    give = mine & core[u]
                    if names_idx[u] < names_idx[t]:
                        give &= ~(core[t] | ends.get(t, False))
                    if give.sum() < least:
                        continue
                    cand = give.copy()
                    ok = np.zeros((H, W), bool)
                    ok[give] = peel.skin_like(src_rgb[give], tones)
                    # (by the look of the skin around a pixel, not of the pixel
                    # alone: the grain of a painted shadow would be picked apart
                    # speck by speck)
                    x0, y0, x1, y1 = ownership.expand_box(ownership.bbox(give), 0.0, (H, W), min_px=kg)
                    c = (slice(y0, y1), slice(x0, x1))
                    share = (cv2.blur(ok[c].astype(np.float32), (kg, kg))
                             / np.maximum(cv2.blur(give[c].astype(np.float32), (kg, kg)), 1e-6))
                    ok[c] = give[c] & (share > 0.5)
                    give &= ok
                    # over an area, or well away from this part's own shape (a
                    # sliver along the shoulder line): not the line where the
                    # two shapes meet
                    give = cv2.morphologyEx(give.astype(np.uint8), cv2.MORPH_OPEN, ker).astype(bool) | (give & ~by_t)
                    if give.sum() >= least:
                        # a patch left behind in the middle of what moved (the
                        # shadow the hair casts on a shoulder is skin too, by
                        # another colour) goes with it: small beside what
                        # moved, touching it, and off this part's own shape
                        left = cand & ~give
                        n_, lab_, st_, _ = cv2.connectedComponentsWithStats(left.astype(np.uint8), connectivity=8)
                        beside = cv2.dilate(give.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
                        most = 0.15 * give.sum()
                        for i_ in np.unique(lab_[beside & left]):
                            if i_ and st_[i_, cv2.CC_STAT_AREA] <= most:
                                bx, by_, bw, bh = st_[i_, :4]
                                cc = (slice(by_, by_ + bh), slice(bx, bx + bw))
                                blob = lab_[cc] == i_
                                if (blob & ~by_t[cc]).sum() >= 0.5 * blob.sum():
                                    give[cc] |= blob
                        owner[give] = names_idx[u]
                        moved.append("%d px '%s' -> '%s'" % (int(give.sum()), t, u))
                        key = tuple(sorted((t, u)))
                        seams[key] = seams.get(key, False) | give
            # Where the line between two parts was moved it now follows the
            # split's edge here and the edit's there, in steps (a shoulder
            # under two straps: the skin between them is cut three times).
            # Beside it each pixel goes to the part that has most of its
            # surroundings. Both sides show the picture's own pixels, so the
            # line is ours to draw, and a rigger draws it in one stroke.
            rs = px(SEAM_SMOOTH, 3)
            evened = sum(even_seam(owner, names_idx[t], names_idx[u], zone, rs) for (t, u), zone in seams.items())
            if evened:
                moved.append("%d px to even out the lines between them" % evened)
            for t in core:
                body_core[t] = core[t]
                body_whole[t] = core[t] | ends.get(t, False)
            moved += stray_rims()
            if moved:
                log("bare skin by the edit's shapes: " + ", ".join(moved))
        for t in core:
            A_of[t] = core[t] | ends.get(t, False)
        for root in step.get("roots", []):
            a, b = root[0], root[1]
            length = float(root[2]) if len(root) > 2 else 0.5
            if a not in core or b not in core:
                continue
            # the end of the limb away from its next joint (the knee, the
            # elbow); with no such joint, the end nearest the trunk
            mid = rigfill.centroid(core[a])
            toward = 2 * mid - np.array(joint_at[a]) if a in joint_at else rigfill.centroid(core[b])
            # how thick the limb is: its twin on the other side of the body
            # may show more of it (the near arm, in front of the torso)
            sl, side = peel.limb_slot(a), peel._side(a)
            twins = [r[0] for r in step.get("roots", []) if r[0] != a and r[0] in core
                     and peel.limb_slot(r[0]) == sl and side and peel._side(r[0]) not in (None, side)]
            own_th = rigfill.thickness(core[a])
            thick = max([own_th] + [rigfill.thickness(core[t]) for t in twins])
            line = rigfill.joint(cut[a], cut[b], reach=px(9, 3))
            if line is None:
                continue
            if 2 * line[1] > 2 * own_th:
                # it lies along the trunk (an arm hanging at the side), part
                # of it out of sight: the ball of its shoulder, and as thick
                # behind the trunk as it is, down to its width at the next joint
                cap, j = rigfill.root_end(core[a], core[b], toward, centre=ROOT_END[0], radius=ROOT_END[1],
                                          reach=px(9, 3), thick=thick)
                if j is None:
                    continue
                jw = joint_w.get(a)
                wide = rigfill.full_width(core[a], core[b], rigfill.picture_silhouette(img), thick,
                                          reach=px(9, 3),
                                          taper=(j[0], joint_at[a], min(thick, jw)) if jw else None)
                cap |= wide
                note = "a ball of %d px at x %d, y %d, and its full width of %d px along the trunk" % (
                    round(j[1]), j[0][0], j[0][1], round(thick))
            else:
                # it meets the trunk at its end (a leg at the hip): straight on under it
                cap = rigfill.root_run(core[a], core[b], toward, length, reach=px(9, 3), thick=thick)
                note = "it runs on %d px under it" % round(length * thick)
            # (looked at, even when there is nothing to add: the plain underlap
            # rule then stays off the trunk for this limb)
            caps[a] = (cap, b)
            if cap.any():
                log("root '%s' on '%s': %s (%d px)" % (a, b, note, int(cap.sum())))

    # ---- parts the split does not have --------------------------------------
    # a peel shows a part no label found (the torso of a clothed character):
    # it joins the draw order empty, directly behind the rear-most garment or
    # hair its peeled shape lies under, and is then filled like any other
    built_tags = []
    caps = {}        # limb -> (what it has under the trunk it joins, the trunk)
    for step in plan:
        if "image" not in step or not step.get("new_parts") or no_own:
            continue
        found = None
        for tag in step["new_parts"]:
            if tag in entries or tag not in step.get("parts", {}):
                continue
            found = peel_shapes(step) if found is None else found
            A = np.zeros((H, W), bool)
            for s_ in step["parts"][tag]:
                if s_ in found:
                    A |= found[s_]
            if not A.any():
                log("new part '%s': the peel did not show it, so it is not built" % tag)
                continue
            rank = ordering.prior_rank(tag)
            least = max(50, int(0.01 * A.sum()))
            over = [q for q in order if not q.facial and q.draw_index is not None
                    and peel.category(q.tag) in ("garment", "hair") and ordering.prior_rank(q.tag) < rank
                    and int((A & (owner == names_idx[q.tag])).sum()) >= least]
            back = [q for q in order if not q.facial and q.draw_index is not None
                    and ordering.prior_rank(q.tag) > rank]
            spec = step["new_parts"][tag]
            if over:
                if spec.get("under") == "most":
                    # a piece of a limb sits under what it wears...
                    at = max(over, key=lambda q: int((A & (owner == names_idx[q.tag])).sum()))
                    # ...and directly behind the piece it hangs from, when that
                    # one is under the same gear (the forearm behind the upper
                    # arm: an elbow wrap is then in front of both)
                    up = part_of.get(spec.get("behind"))
                    if up is not None and up.draw_index is not None and up.draw_index < at.draw_index:
                        at = up
                else:
                    at = min(over, key=lambda q: q.draw_index)
                di, where = at.draw_index, "behind '%s'" % at.tag
            elif back:
                at = max(back, key=lambda q: q.draw_index)
                di, where = at.draw_index + 1, "in front of '%s'" % at.tag
            else:
                di, where = 0, "at the back"
            insert_part(tag, np.zeros((H, W), bool), di,
                        {"flags": ["built"], "built": {"from": step.get("job") or os.path.basename(step["image"]),
                                                       "placed": where}})
            built_tags.append(tag)
            log("new part: '%s', built from %s, %s" % (tag, os.path.basename(step["image"]), where))
            if peel._has(tag, peel.TORSO_WORDS):
                # a neck sits on the torso: the torso runs on under it, so the
                # neck is drawn in front (the split had no torso to weigh it against)
                for q in list(order):
                    if (not q.facial and q.draw_index is not None and "neck" in peel._words(q.tag)
                            and peel.category(q.tag) == "body" and q.draw_index < part_of[tag].draw_index):
                        move_part(q.tag, part_of[tag].draw_index)
                        log("draw order: '%s' moved in front of the built '%s'" % (q.tag, tag))

    # ---- every visible pixel to one part ------------------------------------
    # the thin strips the split leaves between parts: each part takes back its
    # own rim, the outline between two parts goes to the one in front
    gap_px, inked = {}, False
    strips, wide, reach = None, None, px(13, 3)
    if gaps and not no_own:
        strips = gapfill.thin(unowned(), 2 * reach + 1)
        # the wider strips: too wide to be a line drawn between two parts
        wide = strips & ~gapfill.thin(strips, px(12, 5))
        if strips.any():
            L = cv2.cvtColor(src_rgb, cv2.COLOR_RGB2LAB)[..., 0][strips]
            inked = bool((L < 64).mean() > 0.25)      # mostly dark lines: drawn outlines
            for i, n in gapfill.take_own(owner, strips, body_idx, reach, src_rgb).items():
                gap_px[btf[i][0]] = n
    handed = {}      # tag -> visible px given to the parts in front (strands, outlines, shadows)
    regained = {}    # tag -> visible px taken back from the parts in front
    claimed = {}     # tag -> unowned visible px taken by a fill step
    # pixels a front part was given: it keeps them only as see-through as it
    # takes to show the picture's pixel over the part behind
    shade = np.zeros((H, W), bool)

    # the character's skin colour, off the head, and the tones bare skin has
    # in this picture (lit and in shadow), off every bare body part
    skin_lab, tones = None, np.zeros((0, 3), np.float32)
    heads = [q.tag for q in order if not q.facial and peel.category(q.tag) == "body"
             and any(w in peel._words(q.tag) for w in peel.HEAD_WORDS)]
    if heads and own_of(heads[0]).any():
        skin_lab = np.median(rgb_to_lab(src_rgb[own_of(heads[0])]), axis=0)
        tones = peel.skin_tones(src_rgb, [own_of(q.tag) for q in order if not q.facial
                                          and peel.category(q.tag) == "body"
                                          and peel.is_bare(src_rgb, own_of(q.tag), skin_lab)])

    # ---- the peeled pictures: each part's whole shape and its paint ---------
    jobs = []
    shapes = {}   # each part's whole shape in the peeled pictures
    for step in plan:
        if "image" not in step:
            continue
        im = Image.open(step["image"]).convert("RGB")
        if im.size != (W, H):
            im = im.resize((W, H), Image.LANCZOS)
        img = np.asarray(im)
        gmap, grmse = None, None
        if not raw_colour:
            anchor = silhouette
            if step.get("anchors"):
                anchor = np.zeros((H, W), bool)
                for t in step["anchors"]:
                    if t in names_idx:
                        anchor |= own_of(t)
            gmap, grmse = fit_colour_map(img, src_rgb, anchor)
            log("colour map %-28s rmse %.1f" % (os.path.basename(step["image"]), grmse or -1))
        peeled = peel_shapes(step)
        if not peeled:
            log("%s: its split found nothing, so this peel adds nothing" % os.path.basename(step["image"]))
            continue
        edit_bg = rigfill.background_colour(img)
        flat = step.get("colour") == "interior"
        A_of = {}
        for tag, sources in step["parts"].items():
            if tag not in entries or tag not in names_idx:
                continue
            A = np.zeros((H, W), bool)
            for s in sources:
                if s in peeled:
                    A |= peeled[s]
            # a part the edit was asked to remove and left on: what the edit
            # shows where that part is, is that part
            still = [names_idx[t] for t in step.get("kept", {}).get(tag, []) if t in names_idx]
            if still:
                on = np.isin(owner, still)
                if (A & on).any():
                    log("peel '%s' from %s: nothing taken from under %s, which the edit left on (%d px)" % (
                        tag, os.path.basename(step["image"]),
                        ", ".join("'%s'" % t for t in step["kept"][tag]), int((A & on).sum())))
                    A &= ~on
            if A.any():
                A_of[tag] = A
        if not no_own and (step.get("skin_by_edit") or step.get("joints")):
            body_shapes(step, A_of, img)
        for tag in step["parts"]:
            if tag not in A_of:
                continue
            A = A_of[tag]
            if tag in built_tags and peel._has(tag, peel.TORSO_WORDS):
                A = built_trunk(tag, A, img, peeled, step)
                if tag in body_whole:
                    body_whole[tag] = A | body_whole[tag]
            shapes.setdefault(tag, np.zeros((H, W), bool))
            shapes[tag] |= A
            i = names_idx[tag]
            P = own_of(tag) & ~shade
            box = ownership.expand_box(ownership.bbox(A | P), 0.05, (H, W))
            bx0, by0, bx1, by1 = box
            c = (slice(by0, by1), slice(bx0, bx1))
            Ac = A[c]

            # the peel's colours brought onto the picture's. Candidates: raw,
            # the picture-wide map, a map fitted on this part, and a
            # distribution match to the part's own visible pixels; keep the
            # one that best reproduces the part where both pictures show it
            how = "raw"
            maps = {"raw": lambda q: q}
            if not raw_colour:
                ref = P & A
                if gmap is not None and grmse is not None and (
                        grmse <= max_map_rmse or step.get("colour") == "global"):
                    maps["global"] = lambda q, M=gmap: apply_colour_map(q, M)
                own_px = src_rgb[P]
                if len(own_px) >= 300:
                    gen_part = img[A]
                    maps["hist"] = lambda q, g=gen_part, o=own_px: _hist_via(q, g, o)
                if ref.sum() >= 300:
                    Mp, prmse = fit_colour_map(img, src_rgb, ref, rounds=2, keep=0.8)
                    if Mp is not None and prmse <= max_map_rmse:
                        maps["part"] = lambda q, M=Mp: apply_colour_map(q, M)
                    scores = {k: lab_err(f(img[ref]), src_rgb[ref]) for k, f in maps.items()}
                    how = min(scores, key=scores.get)
                elif "global" in maps:
                    how = "global"
                if step.get("colour") in maps:
                    how = step["colour"]
            paint = None
            if not flat:
                paint = img[c].copy()
                paint[Ac] = maps[how](paint[Ac])
                if strips is not None and not raw_colour:
                    # a strip no part owns that the peel shows as this part,
                    # in the same colours, is this part; so is a wider strip
                    # in some shadow (a sliver of thigh between the skirt and
                    # a sleeve). A narrow or much darker one is a line drawn
                    # between two parts: it goes to the one in front.
                    s_ = strips[c] & (owner[c] < 0) & Ac
                    if s_.any():
                        ys, xs = np.nonzero(s_)
                        ls, lp = rgb_to_lab(src_rgb[c][ys, xs]), rgb_to_lab(paint[ys, xs])
                        same = np.linalg.norm(ls - lp, axis=1) < 12
                        same |= wide[c][ys, xs] & _shadowy(ls, lp) & (ls[:, 0] >= 0.55 * lp[:, 0])
                        owner[c][ys[same], xs[same]] = i
                        gap_px[tag] = gap_px.get(tag, 0) + int(same.sum())
            if step.get("claim_unowned") and not no_own:
                # the wider regions no part owns, inside the peeled shape (a
                # neck no label asked for): the part takes them as they are
                # in the picture, where they join it. Only where the peel
                # shows the same thing as the picture, or, for a body part,
                # where the picture shows bare skin, lit or in shadow (the
                # chest in a V neck, which the edit covered with the base
                # layer's top): a pouch on the hip is inside the body's
                # peeled shape too, and is not the body.
                claim = np.zeros((H, W), bool)
                claim[c] = unowned(c) & Ac & ~P[c]
                whole = claim.copy()          # the regions themselves, lines and all
                if claim.any() and paint is not None and not raw_colour:
                    cc = claim[c]
                    ys, xs = np.nonzero(cc)
                    fits = np.zeros_like(cc)
                    fits[ys, xs] = np.linalg.norm(rgb_to_lab(src_rgb[c][ys, xs])
                                                  - rgb_to_lab(paint[ys, xs]), axis=1) < CLAIM_DE
                    if len(tones) and peel.category(tag) == "body":
                        fits[ys, xs] |= peel.skin_like(src_rgb[c][ys, xs], tones)
                    # only where it fits over an area, not pixel by pixel: a
                    # brown braid lying on brown skin has skin-coloured
                    # pixels all through it, and claiming those leaves the
                    # braid's pattern painted on the body
                    if CLAIM_GRAIN:
                        kg = max(3, px(CLAIM_GRAIN, 3) | 1)
                        fits = cv2.morphologyEx(fits.astype(np.uint8), cv2.MORPH_OPEN,
                                                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kg, kg))).astype(bool)
                    # region by region (without the outlines that string them
                    # together): one that mostly does not fit is an object
                    # with a few pixels of the right colour on it
                    wide_ = cc & ~strips[c] if strips is not None else cc
                    keep_ = np.zeros_like(cc)
                    n_, lab_ = cv2.connectedComponents(wide_.astype(np.uint8), connectivity=8)
                    for j_ in range(1, n_):
                        isl = lab_ == j_
                        if (fits & isl).sum() >= CLAIM_SHARE * isl.sum():
                            keep_ |= fits & isl
                    claim[c] = keep_
                if claim.any():
                    # a region joins the part when it touches it, or where it
                    # continues out of sight (through the region's own
                    # outline, which is not claimed)
                    region, _ = ownership.hidden_candidates(btf, tag, box=box, owner=owner)
                    claim &= keep_islands((A & region & ~P) | whole, P, A.sum(), min_island, reach=px(3, 2))
                    if claim.any():
                        owner[claim] = i
                        claimed[tag] = claimed.get(tag, 0) + int(claim.sum())
            jobs.append({"step": step, "tag": tag, "box": box, "Ac": Ac, "paint": paint, "how": how,
                         "image": os.path.basename(step["image"]), "raw": img[c], "bg": edit_bg})
    if strips is not None:
        # the strips still free (outlines, the soft step between two colours)
        # go to the part in front
        # ... but not the wider ones: a strip too wide to be a drawn line that
        # looks like neither of its neighbours is a thing of its own (a cord,
        # a braid, a strap no label found), and stays one
        lines_ = strips if WIDE_TO_FRONT else strips & ~cv2.dilate(
            (wide & (owner < 0)).astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
        for i, n in gapfill.take_front(owner, lines_, body_idx, reach).items():
            gap_px[btf[i][0]] = gap_px.get(btf[i][0], 0) + n
        log("gaps: %d px of thin unowned strips handed to %d parts%s" % (
            sum(gap_px.values()), len(gap_px), " (inked art)" if inked else ""))

    # ---- pieces no label asked for ------------------------------------------
    # small leftovers (specks, strips out of reach) join the part round them;
    # a larger region becomes a part of its own, named after the part it
    # touches most and placed in the draw order by depth
    left, extra_tags = [], []
    if gaps and not no_own:
        big = max(16, int((extra_min or 0.0005) * sil.sum()))
        got, left = gapfill.absorb_small(owner, unowned(), body_idx, big)
        for i, n in got.items():
            gap_px[btf[i][0]] = gap_px.get(btf[i][0], 0) + n
        notes = stray_rims()       # an outline handed to the body part in front, far along another one
        if notes:
            log("after the gaps: " + ", ".join(notes))
        if extra_min:
            near = None
            if depth is not None:
                near = M.nearness(depth, meta.get("depth_near", "bright"))
                if near.shape != (H, W):
                    near = M.resize_to(near, (H, W))
            # bare skin showing between clothes belongs behind them
            pieces = extras.find(owner, unowned(), is_body(), big, reach=px(3, 2))
            for n_piece, piece in enumerate(pieces):
                if not piece["touches"]:
                    continue                      # nothing next to it: not part of the character
                # a small piece that touches a garment and is made of that
                # garment's colours, and of no other neighbour's, is a piece
                # of it no label found (the bead and tassel at the end of a
                # strap, half behind a hand): it joins it
                if not peel.is_bare(src_rgb, piece["mask"], skin_lab):
                    likes = {j: extras.explained(src_rgb[piece["mask"]], src_rgb[owner == j])
                             for j, n in piece["touches"].items() if n >= 8}
                    mine = [j for j in likes if peel.category(order[j].tag) in ("garment", "hair")
                            and order[j].tag not in extra_tags and not order[j].facial
                            and piece["area"] <= JOIN_SHARE * int((owner == j).sum())]
                    if mine:
                        j = max(mine, key=likes.get)
                        if likes[j] >= JOIN_LIKE and all(likes[j] >= v + JOIN_LEAD for i_, v in likes.items() if i_ != j):
                            owner[piece["mask"]] = j
                            gap_px[order[j].tag] = gap_px.get(order[j].tag, 0) + piece["area"]
                            x0, y0, x1, y1 = piece["box"]
                            log("a piece of '%s' no label found joins it: %d px at x %d-%d, y %d-%d (%d%% in its colours)" % (
                                order[j].tag, piece["area"], x0, x1, y0, y1, round(100 * likes[j])))
                            continue
                front, behind = extras.depth_votes(piece, owner, near, band=px(8, 3))
                under, worn_on = [], []
                main_i = max(piece["touches"], key=piece["touches"].get)

                def bare_body(j):
                    q = order[j]
                    return (not q.facial and peel.category(q.tag) == "body" and q.tag not in heads
                            and q.tag not in extra_tags and peel.is_bare(src_rgb, owner == j, skin_lab))
                if peel.is_bare(src_rgb, piece["mask"], skin_lab):
                    under = [j for j in piece["touches"] if peel.category(order[j].tag) == "garment"]
                elif bare_body(main_i):
                    # not skin, and mostly against bare body: it is worn
                    least = max(8, 0.1 * sum(piece["touches"].values()))
                    worn_on = [j for j, n in piece["touches"].items() if n >= least and bare_body(j)]
                side, at, how = extras.position(piece, front, behind, under, worn_on)
                main = order[main_i].tag
                k = 1
                while "%s extra %d" % (main, k) in names_idx:
                    k += 1
                tag = "%s extra %d" % (main, k)
                # its place among the body parts
                di = order[at].draw_index + (1 if side == "after" else 0)
                x0, y0, x1, y1 = piece["box"]
                order_tags = [q.tag for q in order]
                info = {"touches": [order[j].tag for j in sorted(piece["touches"], key=piece["touches"].get,
                                                                  reverse=True)],
                        "in_front_of": [order[j].tag for j in (list(dict.fromkeys(front + worn_on))
                                                                if how == "worn" else front)],
                        "behind": [order[j].tag for j in behind],
                        "placed_by": how}
                lut = insert_part(tag, piece["mask"], di, {"flags": ["extra"], "in_front_of": info["in_front_of"],
                                                           "extra": info})
                for later in pieces[n_piece + 1:]:      # their neighbours, on the new indices
                    later["touches"] = {int(lut[j + 1]): c for j, c in later["touches"].items()}
                extra_tags.append(tag)
                log("extra part: '%s', %d px at x %d-%d, y %d-%d (no label found it); %s" % (
                    tag, piece["area"], x0, x1, y0, y1,
                    ("in front of " + ", ".join(info["in_front_of"])) if front and how == "depth" else
                    ("behind " + ", ".join(info["behind"])) if behind and how == "depth" else
                    ("worn on the bare body: in front of " + order_tags[at]) if how == "worn" else
                    ("bare skin, behind " + order_tags[at]) if how == "skin" else "in front of " + main))
            n_body = sum(1 for e in meta["parts"] if e.get("draw_index") is not None)
            for e in meta["parts"]:
                if e.get("draw_index") is not None:
                    e["z_order"] = n_body - 1 - e["draw_index"]
            left = [(int(a.sum()),) + ownership.bbox(a) for a in
                    (q["mask"] for q in extras.find(owner, unowned(), is_body(), big))]

    # ---- hidden paint -------------------------------------------------------
    added = {}
    for job in jobs:
        step, tag, box, Ac, paint, how = (job[k] for k in ("step", "tag", "box", "Ac", "paint", "how"))
        flat = paint is None
        i = names_idx[tag]
        bx0, by0, bx1, by1 = box
        c = (slice(by0, by1), slice(bx0, bx1))
        A = np.zeros((H, W), bool)
        A[c] = Ac
        P = own_of(tag) & ~shade
        fid = None
        given = veiled = None
        if not flat:
            if not raw_colour:
                paint, de, fid = local_cast(src_rgb[c], paint, P[c] & Ac)
                if hand_over and not no_own and fid >= min_fidelity:
                    # a loose mask cuts both ways: what the parts in front
                    # hold of this part comes back to it...
                    res = back_marks(src_rgb[c], paint, de, P[c], Ac, owner[c], i, takers=is_body(),
                                     reach=px(10, 3))
                    if res is not None:
                        mine, veiled = res
                        owner[c][mine] = i
                        shade[c][mine] = False
                        shade[c][veiled] = True
                        regained[tag] = regained.get(tag, 0) + int(mine.sum())
                        P = own_of(tag) & ~shade
                    # ...and what they left on this part (strands,
                    # outlines, their contact shadow) goes to them
                    res = front_marks(src_rgb[c], paint, de, P[c], Ac, owner[c], i, takers=is_body(),
                                      band=px(3), shadow_reach=px(40, 6), grow=px(40, 8),
                                      inside=px(8, 2))
                    if res is not None:
                        give, to = res
                        owner[c][give] = to[give]
                        shade[c][give] = True
                        given = give
                        P = own_of(tag) & ~shade

        # where the part may continue out of sight: behind the parts in
        # front of it
        region, front = ownership.hidden_candidates(btf, tag, box=box, owner=owner)
        # a limb does not continue into its own hand or foot (the rigger
        # draws the leg over the foot, not the other way round)
        skip = [names_idx[t] for t in step.get("exclude", {}).get(tag, []) if t in names_idx]
        if skip:
            region &= ~np.isin(owner, skip)
        if peel._has(tag, peel.UPPER_WORDS) and not peel._has(tag, LOWER_PARTS):
            # an upper garment does not continue down behind the skirt or
            # the sash (an edit tends to redraw a cropped jacket as a
            # long vest)
            low = np.isin(owner, [names_idx[t] for t in names_idx if peel._has(t, LOWER_PARTS)])
            k = px(13, 3) | 1
            region = region & ~(low & ~cv2.dilate(P.astype(np.uint8), np.ones((k, k), np.uint8)).astype(bool))
        hidden = A & region & ~P
        if tag in added:
            hidden &= ~added[tag]["mask"]
        # visible character pixels no part owns, inside the peeled shape:
        # the part takes them as they are in the picture
        claim = np.zeros((H, W), bool)
        if step.get("claim_unowned"):
            claim[c] = unowned(c) & Ac & ~P[c]
            if not flat and not raw_colour:
                claim[c] &= de < CLAIM_DE         # only where the peel shows what the picture shows
        keep = keep_islands(hidden | claim, P, A.sum(), min_island, reach=px(3, 2),
                            # a part joined from several of the edit's shapes (a torso:
                            # chest, bandeau, belly, briefs) has seams between them
                            gap=px(ISLAND_GAP, 3) if tag in built_tags or len(step["parts"].get(tag, [])) > 1
                            else 0)
        hidden &= keep
        claim &= keep
        if given is not None:
            # a pixel is only given away where this part has paint to
            # show under it; the rest it keeps
            back = given & ~hidden[c]
            if back.any():
                owner[c][back] = i
                shade[c][back] = False
                P = own_of(tag) & ~shade
            handed[tag] = handed.get(tag, 0) + int(given.sum() - back.sum())
        if veiled is not None:
            shade[c][veiled & ~hidden[c]] = False
        if claim.any():
            claimed[tag] = claimed.get(tag, 0) + int(claim.sum())
            if not no_own:
                owner[claim] = i
                P = own_of(tag) & ~shade
        if not hidden.any() and not (no_own and claim.any()):
            continue
        rec = added.setdefault(tag, _new_rec(H, W))
        hc = hidden[c]
        if flat:
            # a part behind the head / body: one flat deep-shadow colour
            idx = [names_idx[t] for t in step.get("interior_of", [tag]) if t in names_idx]
            rec["rgb"][c][hc] = rigfill.interior_colour(src_rgb[np.isin(owner, idx)])
            how = "interior"
        else:
            if not raw_colour:
                paint = ease_join(src_rgb[c], paint, P[c], hc, px(40, 8), band=px(3))
                if peel.category(tag) == "body" and len(tones) and hc.any():
                    # the edit left a gap in a body part (a slit of background
                    # between thumb and fist): no hole is painted into bare
                    # skin, the colours beside it close it
                    ys, xs = np.nonzero(hc)
                    raw = job["raw"][ys, xs]
                    gap = (np.linalg.norm(rgb_to_lab(raw) - rgb_to_lab(job["bg"][None])[0], axis=1) < 30) \
                        & ~peel.skin_like(raw, tones) & ~peel.skin_like(paint[ys, xs], tones)
                    if gap.any() and gap.mean() < 0.2:
                        gm = np.zeros_like(hc)
                        gm[ys[gap], xs[gap]] = True
                        gm = cv2.dilate(gm.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool) & hc
                        good = (hc & ~gm) | P[c]
                        if good.sum() >= 50:
                            comp_ = src_rgb[c].copy()
                            comp_[hc] = paint[hc]
                            paint[gm] = rigfill.nearest_colours(comp_, good, gm, inset=2)
            rec["rgb"][c][hc] = paint[hc]
        rec["mask"] |= hidden
        if no_own and claim.any():
            rec["mask"] |= claim
            rec["rgb"][claim] = src_rgb[claim]
        if not flat and not inked and hidden.any():
            # the peel's own edge round the hidden part (a neighbour's
            # colour bled in, a soft dark rim) is not part of the layer:
            # a thin band at the edge takes the colours just inside it
            # where it is much different. Drawn outlines are kept.
            S = (P | rec["mask"])[c]
            kb = 2 * px(6, 2) + 1
            band = hc & ~cv2.erode(S.astype(np.uint8), np.ones((kb, kb), np.uint8)).astype(bool)
            inner = cv2.erode(S.astype(np.uint8), np.ones((kb + 2, kb + 2), np.uint8)).astype(bool)
            if band.any() and inner.sum() >= 0.2 * S.sum():
                comp = src_rgb[c].copy()
                rm = rec["mask"][c]
                comp[rm] = rec["rgb"][c][rm]
                cols = rigfill.nearest_colours(comp, inner, band, inset=0)
                bad = np.linalg.norm(rgb_to_lab(comp[band]) - rgb_to_lab(cols), axis=1) > 10
                ys, xs = np.nonzero(band)
                rec["rgb"][c][ys[bad], xs[bad]] = cols[bad]
        if fid is not None:
            rec["peel_fidelity"] = round(fid, 3)
        rec.setdefault("colour", []).append(how)
        rec["behind"] |= set(front)
        rec["sources"].append(job["image"])

    for area, x0, y0, x1, y1 in left[:5]:
        log("unowned: %d px at x %d-%d, y %d-%d belong to no part (no label found them)" % (
            area, x0, x1, y0, y1))

    # rule-based fills: a part continues inside the closed outline of a group
    # (back hair behind the head: inside the outline of all the hair), painted
    # with a flat colour taken from the part's own visible pixels
    for step in plan:
        if "hull" not in step:
            continue
        h = step["hull"]
        tag = h["tag"]
        if tag not in entries:
            continue
        grp = np.zeros((H, W), bool)
        for t, m in btf:
            if t in h.get("group", [tag]):
                grp |= m
        if not grp.any():
            continue
        x0, y0, x1, y1 = ownership.bbox(grp)
        if h.get("mode") == "convex":
            pts = cv2.findNonZero(grp.astype(np.uint8))
            closed = np.zeros((H, W), np.uint8)
            cv2.fillConvexPoly(closed, cv2.convexHull(pts), 1)
            closed = closed.astype(bool)
        else:
            k = max(5, int(h.get("close", 0.08) * max(x1 - x0, y1 - y0)) | 1)
            closed = cv2.morphologyEx(grp.astype(np.uint8), cv2.MORPH_CLOSE,
                                      cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
            ff = np.pad(closed, 1)
            cv2.floodFill(ff, None, (0, 0), 2)
            closed = (ff[1:-1, 1:-1] != 2)
        P = own_of(tag)
        region, front = ownership.hidden_candidates(btf, tag, box=(x0, y0, x1, y1), owner=owner)
        add = closed & region & ~P
        if tag in added:
            add &= ~added[tag]["mask"]
        if not add.any() or P.sum() < 50:
            continue
        if h.get("below") in names_idx:
            # back hair hangs from the scalp: nothing above the top of the head
            head = own_of(h["below"]) | (added[h["below"]]["mask"] if h["below"] in added else False)
            if head.any():
                add[:ownership.bbox(head)[1]] = False
        mode = h.get("colour", "shadow")
        if mode == "interior":
            # behind the head and body the rig paints deep shadow
            idx = [names_idx[t] for t in h.get("group", [tag]) if t in names_idx]
            rgb = rigfill.interior_colour(src_rgb[np.isin(owner, idx)])
        else:
            lab = rgb_to_lab(src_rgb[P])
            if mode == "shadow":
                dark = lab[:, 0] <= np.quantile(lab[:, 0], 0.3)
                c = np.median(lab[dark], axis=0)
            else:
                c = np.median(lab, axis=0)
            rgb = lab_to_rgb(c[None, :])[0]
        rec = added.setdefault(tag, _new_rec(H, W))
        rec["mask"] |= add
        rec["rgb"][add] = rgb
        rec["behind"] |= set(front)
        rec["sources"].append("hull:" + "+".join(h.get("group", [tag])))
        rec.setdefault("colour", []).append("flat-" + h.get("colour", "shadow"))

    # ---- rigging conventions: underlaps and back panels --------------------
    paint = {}

    def part_paint(tag):
        """(filled mask, colours) of a body part after the fills so far: the
        picture where the part is visible, its hidden paint elsewhere."""
        if tag not in paint:
            m = own_of(tag).copy()
            if no_own:
                rgb = np.zeros((H, W, 3), np.uint8)
                part_of[tag].paint_onto(rgb, np.zeros((H, W), bool))
            else:
                rgb = src_rgb.copy()
            rec = added.get(tag)
            if rec is not None:
                extra = rec["mask"] & ~m
                rgb[extra] = rec["rgb"][extra]
                m |= extra
            paint[tag] = (m, rgb)
        return paint[tag]

    # under the facial features the head is plain skin: the rigger paints the
    # face layer without eyes or mouth, which are layers of their own
    for step in plan:
        if "skin_under" not in step:
            continue
        su = step["skin_under"]
        tag = su["tag"]
        if tag not in entries:
            continue
        under = [names_idx[t] for t in su.get("features", []) if t in names_idx]
        face, rgb = part_paint(tag)
        k = px(9, 3) | 1
        # (inside the face as the split found it: its mask runs on under the
        # features, which own those pixels in the picture)
        whole = face | btf[names_idx[tag]][1]
        region = np.isin(owner, under) & cv2.dilate(whole.astype(np.uint8), np.ones((k, k), np.uint8)).astype(bool)
        if region.sum() < 20:
            continue
        # a face-rig part carries a see-through margin of the skin round it
        # (facerig): the face shows through that, so there it keeps the picture
        solid = np.zeros((H, W), bool)
        for t in su.get("features", []):
            q = part_of.get(t)
            if q is not None:
                solid |= q.full_mask(W, H, 255 if "face_rig" in (q.meta.get("flags") or []) else 128)
        soft = region & ~solid
        x0, y0, x1, y1 = ownership.expand_box(ownership.bbox(region), 0.1, (H, W))
        known = (face[y0:y1, x0:x1] & ~region[y0:y1, x0:x1]) | soft[y0:y1, x0:x1]
        crop = src_rgb[y0:y1, x0:x1].copy() if soft.any() else rgb[y0:y1, x0:x1].copy()
        crop[known & ~soft[y0:y1, x0:x1]] = rgb[y0:y1, x0:x1][known & ~soft[y0:y1, x0:x1]]
        # plain skin as a smooth wash of the skin round the feature
        filled = known[..., None] * crop.astype(np.float32) + (~known)[..., None] * rigfill.wash(crop, known)
        filled = np.clip(np.round(filled), 0, 255).astype(np.uint8)
        r = region[y0:y1, x0:x1]
        rec = added.setdefault(tag, _new_rec(H, W))
        rec["mask"][y0:y1, x0:x1] |= r
        rec["rgb"][y0:y1, x0:x1][r] = filled[r]
        rec["sources"].append("skin_under:" + "+".join(t for t in su.get("features", []) if t in names_idx))
        rec.setdefault("colour", []).append("inpaint")
        paint.pop(tag, None)

    def lay_stub(tag, stub, into, source, soften=0, fade=0):
        """A rule's continuation of a part, in the colours of its nearest own
        pixels. `soften` (px): blend them over that distance, for a wide
        stub (copied straight out from an edge they come in flat facets).
        `fade` (px): over that distance from the part the colours turn into
        the part's tone in shade, which is how the rigger paints what is out
        of sight (a thigh's top under the briefs, the far arm's inner half)."""
        child, rgb = part_paint(tag)
        ks = px(21, 5) | 1
        cols = rigfill.nearest_colours(rgb, child, stub, inset=max(6, ks // 2 + 1), smooth=ks)
        if soften or fade:
            x0, y0, x1, y1 = ownership.expand_box(ownership.bbox(stub), 0.0, (H, W),
                                                  min_px=3 * max(soften, 2))
            c_ = (slice(y0, y1), slice(x0, x1))
            m = stub[c_]
        if soften:
            acc_ = np.zeros(m.shape + (3,), np.float32)
            acc_[m] = cols
            wt = cv2.GaussianBlur(m.astype(np.float32), (0, 0), soften)
            acc_ = cv2.GaussianBlur(acc_, (0, 0), soften)
            cols = np.clip(acc_[m] / np.maximum(wt[m], 1e-3)[:, None], 0, 255).astype(np.uint8)
        tone = rigfill.shade_tone(rgb[child]) if fade else None
        if tone is not None:
            far = cv2.distanceTransform((~child[c_]).astype(np.uint8), cv2.DIST_L2, 5)[m]
            t = np.clip(far / float(fade), 0.0, 1.0)[:, None]
            t = t * t * (3 - 2 * t)                          # eased at both ends
            cols = np.clip((1 - t) * cols + t * tone[None, :].astype(np.float32), 0, 255).astype(np.uint8)
        if TRACE is not None:
            TRACE.append((tag, source, stub.copy()))
        rec = added.setdefault(tag, _new_rec(H, W))
        rec["mask"] |= stub
        rec["rgb"][stub] = cols
        rec["behind"] |= set(into)
        rec["sources"].append("%s:%s" % (source, "+".join(into)))
        rec.setdefault("colour", []).append("nearest")
        paint.pop(tag, None)

    held = {}        # limb -> (its underlap, the parts it runs under)
    for step in plan:
        if "underlap" not in step:
            continue
        u = step["underlap"]
        tag = u["tag"]
        into = [t for t in u.get("into", []) if t in entries]
        if tag in caps:
            # a limb whose joint with the trunk the base-body edit showed has
            # its own continuation under the trunk, below. It still runs on
            # under what else it joins (a sleeveless jacket over the shoulder),
            # when that is drawn in front of it
            into = [t for t in into if t != caps[tag][1] and names_idx.get(t, -1) > names_idx.get(tag, 1 << 30)]
        if tag not in entries or not into:
            continue
        child, rgb = part_paint(tag)
        parent = np.zeros((H, W), bool)
        for t in into:
            parent |= part_paint(t)[0]
        allowed, front = ownership.hidden_candidates(btf, tag, box=(0, 0, W, H), owner=owner)
        stub = rigfill.underlap(child, parent, allowed, float(u.get("length", 0.5)),
                                round_end=bool(u.get("round")), strands=bool(u.get("strands")))
        if stub.sum() < 50:
            continue
        if tag in caps:
            held[tag] = (stub, into)       # laid with what it has under the trunk, below
            continue
        lay_stub(tag, stub, into, "underlap")

    # a limb's round end under the trunk, where the base-body edit showed the joint
    for tag, (cap, trunk_tag) in caps.items():
        if tag not in entries:
            continue
        allowed, front = ownership.hidden_candidates(btf, tag, box=(0, 0, W, H), owner=owner)
        child = part_paint(tag)[0]
        stub = cap & allowed & ~child & ~by_bg
        # it has to be mostly out of sight: a limb that lies on top of the
        # trunk (the near arm) turns on a joint the trunk holds, and the
        # slivers of it under a strap that crosses the shoulder are no end
        want = cap & ~child & ~by_bg
        if not want.any():
            continue
        if stub.sum() >= max(50, ROOT_MIN_HIDDEN * want.sum()):
            into = [trunk_tag]
            if tag in held:
                # with what it has under a garment on the trunk: one shape and
                # one coat of paint, not two patches side by side
                more, into_ = held.pop(tag)
                stub = stub | (more & ~child)
                into += [t for t in into_ if t not in into]
            # no spur on it: what a ball of a fifth of the limb's thickness
            # cannot reach from inside comes off
            both = child | stub
            stub &= rigfill.open_disc(both, 0.2 * rigfill.thickness(both))
            if stub.sum() >= 50:
                lay_stub(tag, stub, into, "root", soften=px(16, 3), fade=px(ROOT_FADE, 6))
        else:
            log("root '%s' on '%s': it lies in front there (%d%% of its end out of sight): left as it is" % (
                tag, trunk_tag, round(100.0 * stub.sum() / max(1, want.sum()))))
    for tag, (stub, into) in held.items():
        lay_stub(tag, stub, into, "underlap")

    new_parts = []
    back_hair = [i for i, (t, _) in enumerate(btf) if "hair" in t.lower() and "back" in t.lower()]
    for step in plan:
        if "back_panel" not in step:
            continue
        b = step["back_panel"]
        ofs = [t for t in ([b["of"]] if isinstance(b["of"], str) else b["of"]) if t in entries]
        if not ofs or b.get("tag") in entries:
            continue
        g = np.zeros((H, W), bool)
        own = np.zeros((H, W), bool)
        outline = np.zeros((H, W), bool)
        for t in ofs:
            g |= part_paint(t)[0]
            own |= own_of(t)
            # the outline comes from the peeled picture when there is one (a
            # whole vest), so a stray cuff or a thin visible strip does not
            # bend it
            outline |= shapes.get(t, np.zeros((H, W), bool))
        outline |= g
        is_hair = bool(b.get("hair"))
        panel = rigfill.back_panel(outline) & ~g & (owner >= 0)
        if not is_hair and own.any():
            # a peeled garment can come out longer than the real one: the back
            # panel stays between the visible garment's top and hem
            vb = ownership.bbox(rigfill.main_islands(own, 0.25))
            panel[:vb[1]] = False
            panel[vb[3]:] = False
        if not is_hair:
            panel &= ~np.isin(owner, back_hair)
        below = b.get("below")
        if below in entries:
            head = part_paint(below)[0]
            if head.any():
                panel[:ownership.bbox(head)[1]] = False
        if panel.sum() < max(200, 0.03 * g.sum()):
            continue
        # no hairline slits in the panel (it is out of sight wherever a part
        # other than the back hair is)
        kc_ = px(7, 3) | 1
        closed = cv2.morphologyEx(panel.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((kc_, kc_), np.uint8)).astype(bool)
        panel |= closed & (owner >= 0) & ~np.isin(owner, back_hair)
        panel &= ~by_bg
        own_px = src_rgb[own] if own.any() else src_rgb[g]
        new_parts.append({"tag": b.get("tag", ofs[0] + " back"), "of": "+".join(ofs), "mask": panel,
                          "rgb": rigfill.interior_colour(own_px), "hair": is_hair})
    # back hair made here goes to the very back, garment backs just in front of it
    new_parts.sort(key=lambda q: not q["hair"])

    # ---- write the parts ---------------------------------------------------
    # visible pixels straight from the picture, so the parts put back together
    # ARE the picture; hidden paint only where a part in front covers it.
    # Parts are written back to front while `acc` keeps the picture they add
    # up to so far: a contact shadow is un-mixed against what lies under it.
    report = []
    kc = px(7, 3) | 1
    acc = np.empty((H, W, 3), np.uint8)       # the parts so far, over the picture's background
    acc[:] = bg
    cov = np.zeros((H, W), bool)              # where they have solid paint
    seen = np.zeros((H, W), bool)             # where they have any

    def lay(rgba, x0, y0):
        """Draw an RGBA crop over `acc` at (x0, y0)."""
        h, w = rgba.shape[:2]
        xa, ya, xb, yb = max(0, x0), max(0, y0), min(W, x0 + w), min(H, y0 + h)
        if xb <= xa or yb <= ya:
            return
        sub = rgba[ya - y0:yb - y0, xa - x0:xb - x0]
        al = sub[..., 3:4].astype(np.float32) / 255.0
        dst = acc[ya:yb, xa:xb]
        dst[...] = np.round(al * sub[..., :3] + (1 - al) * dst).astype(np.uint8)
        cov[ya:yb, xa:xb] |= sub[..., 3] >= 128
        seen[ya:yb, xa:xb] |= sub[..., 3] > 0

    def _hand(t):
        t = re.sub(r" extra \d+$", "", t)                    # (a glove no label found is named after its hand)
        return peel.category(t) == "body" and peel.limb_slot(t) == ("arm", 2)
    hand_like = np.array([_hand(t) for t, _ in btf] + [False])   # (the last one answers for "no part", -1)

    def build(p):
        """The filled part: (RGBA canvas, mask), or None when the split's own
        file stands as it is."""
        tag = p.tag
        idx = names_idx[tag]
        full = btf[idx][1]
        own = own_of(tag)
        rec = added.get(tag)
        lost = int(full.sum()) - owned0[tag] if not no_own else 0
        if rec is None and (own == full).all() and tag not in extra_tags and tag not in built_tags:
            return None  # untouched
        canvas = np.zeros((H, W, 4), np.uint8)
        if no_own:
            p.paint_onto(canvas[..., :3], np.zeros((H, W), bool))
            canvas[~own, :3] = 0
        else:
            canvas[own, :3] = src_rgb[own]
        canvas[own, 3] = 255
        m = own.copy()
        n_add = n_slit = n_smooth = 0
        if rec is not None:
            # hidden paint stops short of the character's outer edge: the
            # last pixels there are part background, and paint under them
            # would show through as a dark fringe
            add = rec["mask"] & ~own & ~by_bg
            canvas[add, :3] = rec["rgb"][add]
            canvas[add, 3] = 255
            m |= add
            n_add = int(add.sum())
            if n_add and not no_own:
                # hairline slits between the visible part and its hidden paint
                # (a peeled shape stops a little short too): closed where a
                # part in front covers them, from the colours beside them
                x0, y0, x1, y1 = ownership.expand_box(ownership.bbox(m), 0.0, (H, W), min_px=kc + 2)
                c = (slice(y0, y1), slice(x0, x1))
                mc = m[c]
                closed = cv2.morphologyEx(mc.astype(np.uint8), cv2.MORPH_CLOSE,
                                          np.ones((kc, kc), np.uint8)).astype(bool)
                slit = closed & ~mc & (owner[c] > idx) & ~by_bg[c]
                # a hole right through the part, out of sight under a part in
                # front (the edit drew the fist under a glove with a gap by the
                # thumb), is closed the same way
                hole = rigfill._fill_holes(mc | slit) & ~mc & ~slit & (owner[c] > idx) & ~by_bg[c]
                if hole.any() and hole.sum() <= 0.05 * mc.sum():
                    slit |= hole
                if slit.any():
                    cols = rigfill.nearest_colours(np.ascontiguousarray(canvas[c][..., :3]), mc, slit, inset=1)
                    ys, xs = np.nonzero(slit)
                    canvas[c][ys, xs, :3] = cols
                    canvas[c][ys, xs, 3] = 255
                    mc[ys, xs] = True
                    n_slit = len(ys)
                    n_add += n_slit
                if tag in body_whole:
                    # The outline of what is out of sight is ours to draw. A body
                    # part's has no steps where its hidden paint meets what shows,
                    # no spurs, and a limb's has no bite either (the edit drew the
                    # fist in front of the thigh, so its split cut the fist out of
                    # it). Only out of sight: what shows keeps the picture's edge.
                    sl = peel.limb_slot(tag)
                    hid_ok = (owner[c] > idx) & ~by_bg[c]
                    own_c = own[c]
                    grown = mc
                    if sl is not None and sl[1] != 2:
                        th = rigfill.thickness(mc)
                        grown = mc | (rigfill.close_disc(mc, LIMB_BITE * th) & hid_ok)
                        for _ in range(2):
                            even = rigfill.smooth_shape(grown, LIMB_EVEN * th)
                            grown = (grown & (even | own_c)) | (even & hid_ok)
                    r = px(EDGE_SMOOTH, 3) if (sl is None or sl[1] != 2) else px(5, 2)
                    target = rigfill.open_disc(rigfill.close_disc(grown, r), r)
                    fill = (target | grown) & ~mc & hid_ok
                    spur = mc & ~target & ~own_c
                    if spur.any():
                        ys, xs = np.nonzero(spur)
                        canvas[c][ys, xs] = 0
                        mc[ys, xs] = False
                        n_add -= len(ys)
                    if fill.any() and mc.any():
                        cols = rigfill.nearest_colours(np.ascontiguousarray(canvas[c][..., :3]), mc, fill,
                                                       inset=px(6, 2), smooth=px(21, 5) | 1)
                        ys, xs = np.nonzero(fill)
                        canvas[c][ys, xs, :3] = cols
                        canvas[c][ys, xs, 3] = 255
                        mc[ys, xs] = True
                        n_add += len(ys)
                        n_smooth = len(ys)
                elif peel.category(tag) == "garment" and "peel_fidelity" in rec:
                    # The edit that showed the garment whole kept the arms. Where
                    # a hand hangs in front of it the split of the edit cut the
                    # hand's shape out of the garment: a bite in its side. The
                    # garment runs on behind the hand. (Only a hand: an arm lies
                    # along the body, and what a jacket does under it is not a
                    # bite to be closed.)
                    under = (owner[c] > idx) & hand_like[owner[c]] & ~by_bg[c]
                    bite = np.zeros_like(mc)
                    if under.any():
                        bite = rigfill.close_disc(mc, HAND_BITE * rigfill.thickness(mc)) & under & ~mc
                    if bite.sum() >= 20:
                        cols = rigfill.nearest_colours(np.ascontiguousarray(canvas[c][..., :3]), mc, bite,
                                                       inset=px(6, 2), smooth=px(21, 5) | 1)
                        ys, xs = np.nonzero(bite)
                        canvas[c][ys, xs, :3] = cols
                        canvas[c][ys, xs, 3] = 255
                        mc[ys, xs] = True
                        n_add += len(ys)
                        n_smooth = len(ys)
        sh = own & shade
        if sh.any():
            # what the part was given from the parts behind it (its strands,
            # outline, contact shadow): as see-through as it takes to give the
            # picture's pixel over their paint
            ys, xs = np.nonzero(sh)
            k, al = unmix(src_rgb[ys, xs], acc[ys, xs])
            bare = ~cov[ys, xs]                      # nothing underneath: it stays solid
            k[bare] = src_rgb[ys, xs][bare]
            al[bare] = 255
            canvas[ys, xs, :3] = k
            canvas[ys, xs, 3] = al
        rim = own & by_bg & ~shade
        inner = own & ~by_bg
        if rim.any() and inner.any() and not no_own:
            # the character's outer edge: its last pixels are a mix with the
            # background (and a mask can overshoot into it). They get the
            # share of the part they show, so the part has a clean soft edge
            # on any background and still gives the picture's pixel on this one
            x0, y0, x1, y1 = ownership.bbox(own)
            c = (slice(y0, y1), slice(x0, x1))
            near = rigfill.nearest_source(inner[c], rim[c], inset=0)
            ys, xs = np.nonzero(rim[c])
            px_ = src_rgb[c][ys, xs]
            share = rigfill.edge_alpha(px_, src_rgb[c][near[0], near[1]], bg)
            k, al = unmix(px_, acc[c][ys, xs], at_least=share)
            canvas[c][ys, xs, :3] = k
            canvas[c][ys, xs, 3] = al
            m[c][ys[al == 0], xs[al == 0]] = False
        e = entries[tag]
        if not m.any():
            e["flags"] = sorted(set(e.get("flags", [])) | {"fully_covered"})
            report.append((tag, lost, 0, []))
            return canvas, m
        bx0, by0, bx1, by1 = ownership.bbox(m)
        Image.fromarray(canvas[by0:by1, bx0:bx1]).save(os.path.join(out, e["file"]))
        e["xyxy"] = [bx0, by0, bx1, by1]
        e["xyxy_full"] = [bx0, by0, bx1, by1]
        e["area_px"] = int(m.sum())
        flags = set(e.get("flags", []))
        if lost > 0:
            flags.add("owned")
        edges = {k_: v for k_, v in (("gap_px", gap_px.get(tag, 0)), ("given_px", handed.get(tag, 0)),
                                     ("taken_px", int(sh.sum())), ("regained_px", regained.get(tag, 0)),
                                     ("claimed_unowned_px", claimed.get(tag, 0))) if v}
        if edges:
            e["visible"] = edges
        if n_add:
            flags.add("filled")
            e["fill"] = {"added_px": n_add, "behind": sorted(rec["behind"]),
                         "sources": rec["sources"], "colour": rec.get("colour", []),
                         "claimed_unowned_px": claimed.get(tag, 0)}
            if n_slit:
                e["fill"]["closed_px"] = n_slit
            if n_smooth:
                e["fill"]["smoothed_px"] = n_smooth
            if "peel_fidelity" in rec:
                e["fill"]["peel_fidelity"] = rec["peel_fidelity"]
                if rec["peel_fidelity"] < min_fidelity:
                    flags.add("peel_redrawn")
        e["flags"] = sorted(flags)
        report.append((tag, lost, n_add, sorted(rec["behind"]) if rec else []))
        return canvas, m

    # the draw order, with the new back panels where they will sit: back hair
    # made here at the very back, garment backs just in front of the back hair
    last_back_hair = max([j for j, p in enumerate(order)
                          if not p.facial and "hair" in p.tag.lower() and "back" in p.tag.lower()], default=-1)
    seq = [q for q in new_parts if q["hair"]]
    if last_back_hair < 0:
        seq += [q for q in new_parts if not q["hair"]]
    for j, p in enumerate(order):
        seq.append(p)
        if j == last_back_hair:
            seq += [q for q in new_parts if not q["hair"]]
    for item in seq:
        if isinstance(item, dict):
            acc[item["mask"]] = item["rgb"]
            cov |= item["mask"]
            seen |= item["mask"]
            continue
        built = build(item) if (not item.facial and item.tag in entries) else None
        if built is None:
            lay(item.rgba, item.x0, item.y0)
        elif built[1].any():
            x0, y0, x1, y1 = ownership.bbox(built[0][..., 3] > 0)
            lay(built[0][y0:y1, x0:x1], x0, y0)

    # a part that was to be built but got no pixels is not a part
    for tag in list(built_tags):
        e = entries.get(tag)
        if e is not None and "fully_covered" in e.get("flags", []):
            meta["parts"].remove(e)
            entries.pop(tag)
            built_tags.remove(tag)
            for o in meta["parts"]:
                if o.get("draw_index") is not None and o["draw_index"] > e["draw_index"]:
                    o["draw_index"] -= 1
            report[:] = [r for r in report if r[0] != tag]
            log("new part '%s': nothing of it could be built" % tag)
    if built_tags:
        n_body = sum(1 for e in meta["parts"] if e.get("draw_index") is not None)
        for e in meta["parts"]:
            if e.get("draw_index") is not None:
                e["z_order"] = n_body - 1 - e["draw_index"]

    # back panels: new parts directly in front of the back hair
    if new_parts:
        body_entries = meta["parts"]
        hair_idx = [e.get("draw_index", 0) for e in body_entries
                    if "hair" in e["tag"].lower() and "back" in e["tag"].lower()]
        n_hair = sum(1 for q in new_parts if q["hair"])
        pos = (max(hair_idx) + 1 + n_hair) if hair_idx else n_hair
        prefix = meta.get("character") or "part"
        k_hair = k_rest = 0
        for npart in new_parts:
            if npart["hair"]:
                at, k_hair = k_hair, k_hair + 1
            else:
                at, k_rest = pos + k_rest, k_rest + 1
            m = npart["mask"]
            bx0, by0, bx1, by1 = ownership.bbox(m)
            canvas = np.zeros((by1 - by0, bx1 - bx0, 4), np.uint8)
            sub = m[by0:by1, bx0:bx1]
            canvas[sub, :3] = npart["rgb"]
            canvas[sub, 3] = 255
            slug = "_".join(npart["tag"].lower().split())
            fn = "%s_%s.png" % (prefix, slug)
            Image.fromarray(canvas).save(os.path.join(out, fn))
            for e in body_entries:
                if e.get("draw_index") is not None and e["draw_index"] >= at:
                    e["draw_index"] += 1
            body_entries.append({
                "tag": npart["tag"], "source_part": npart["of"], "file": fn, "mask_file": None,
                "mask_type": None, "xyxy": [bx0, by0, bx1, by1], "xyxy_full": [bx0, by0, bx1, by1],
                "draw_index": at, "passthrough": False, "area_px": int(m.sum()),
                "flags": ["back_panel", "filled"], "in_front_of": [],
                "fill": {"added_px": int(m.sum()), "sources": ["back_panel:" + npart["of"]],
                         "colour": ["interior"]}})
            report.append((npart["tag"], 0, int(m.sum()), ["(new part behind the body)"]))
        n = len(body_entries)
        for e in body_entries:
            if e.get("draw_index") is not None:
                e["z_order"] = n - 1 - e["draw_index"]

    meta["fill"] = {"plan": plan_name, "owned": not no_own, "colour_match": not raw_colour,
                    "mode": "full_masks" if no_own else "exact_rest_pose", "inked": inked,
                    "gap_px": int(sum(gap_px.values())), "given_px": int(sum(handed.values())),
                    "extra_parts": extra_tags, "built_parts": [t for t in built_tags if t in entries],
                    "unowned_px": int(sum(a_ for a_, *_ in left)),
                    "unowned_regions": [{"area_px": a_, "xyxy": [x0, y0, x1, y1]}
                                        for a_, x0, y0, x1, y1 in left[:8]]}
    meta_path = os.path.join(out, "parts_metadata.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    log("%-16s %9s %9s  behind" % ("part", "-owned", "+filled"))
    for tag, lost, n, front in report:
        log("%-16s %9d %9d  %s" % (tag, lost, n, ", ".join(front) or "-"))
    if check:
        # the parts put back together, against the picture
        res = checks.compare(acc, seen, src_rgb, sil)
        meta["fill"]["rest_pose"] = res
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)
        log("rest pose: %.2f%% of the character differs from the picture, %.2f%% is missing"
            " (%.1f%% covered)" % (100 * res["differs"], 100 * res["missing"], 100 * res["covered"]))
    log("filled pass -> %s" % out)
    return report
