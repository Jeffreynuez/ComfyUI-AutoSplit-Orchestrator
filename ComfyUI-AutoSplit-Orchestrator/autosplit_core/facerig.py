"""
The face as a rigger cuts it.

The facial pass finds what the picture shows: each eye, its white, its lash
line and its liner, the brows, the nose, the two lips. A face that can blink,
look round and speak needs more than the picture shows:

  eyeball        the whole white, also where the lids and the iris cover it
  iris           the whole disc, also the part under the upper lid
  upper eyelid   the lash line with the skin above it; lower eyelid: the liner
                 with the skin below it. The skin is what closes the eye, and
                 what hides the rest of the eyeball
  nose, lips     with a soft margin of the skin round them, so they can move
                 over the face without a cut edge showing
  mouth          the dark inside, and upper teeth / lower teeth: the picture's
                 closed mouth shows none of them. Simple shapes, sized to the
                 lips and out of sight behind them

rig_pass() reads a facial pass and writes it again as these parts, in the
picture's own frame, back to front as a face rig is stacked: mouth, teeth,
lips, the far eye (eyeball, iris, lower lid, upper lid), the nose, the near
eye, each brow after its eye. Put back together they give the picture: every part shows the
picture's own pixels where it is in view, and a margin is see-through skin
over the same skin.

Labels it reads (left/right are the character's own):

    left eye, right eye                      the whole eye, lashes and all
    left eyeball, right eyeball              the white of the eye
    left upper eyelid, right upper eyelid    the upper lash line
    left lower eyelid, right lower eyelid    the liner / lower lash line
    left iris, right iris                    optional: the iris is what is left of the eye
    left eyebrow, right eyebrow, nose, upper lips, lower lips

numpy + OpenCV.
"""
import json
import os

import numpy as np
from PIL import Image

try:
    import cv2
except ImportError:  # pragma: no cover
    cv2 = None

from . import rigfill
from .parts import back_to_front, load_pass

HEADS = ("face", "head")
EYE_UNDER = 0.3        # the eyeball runs on under the lids by this share of the eye's opening
LID_SKIN = 0.6         # the upper lid carries solid skin this share of the opening above its lash line
LID_SOFT = 0.4         # a lid's skin fades out over this share of the opening, past what hides the eyeball
LIP_SKIN = 0.25        # a lip carries solid skin this share of the lips' height past itself ...
LIP_SOFT = 0.35        # ... and fades out over this much more
NOSE_SKIN = 0.06       # the nose carries solid skin this share of its width round it ...
NOSE_SOFT = 0.12       # ... and fades out over this much more
IRIS_CORE = 0.3        # what is left of an eye is the iris where a ball of this share of its thickness fits
EDGE = 1.3           # a mark takes this many pixels of its own edge with it (px at 3200): they are half mark
EYE_SAME = 0.3         # two eye finds that share this much (IoU) are one eye found twice
EYE_WHITE = 0.15       # an eye is read when its white and iris are at least this share of it; less, and the
                       # "eye" is something else (the markings round a beast's eye) and is left as it was found
TEETH = (244, 242, 238)
PARTS = ("eyeball", "iris", "lower eyelid", "upper eyelid")     # back to front


def has_rig_labels(tags):
    """Whether a facial pass names what a face rig is built from: for at
    least one side an eye's white and one of its lids."""
    t = {x.lower() for x in tags}
    return any(s + " eyeball" in t and (s + " upper eyelid" in t or s + " lower eyelid" in t) for s in ("left", "right"))


def _dist(mask):
    """Distance of every pixel to `mask` (0 inside)."""
    return cv2.distanceTransform((~mask).astype(np.uint8), cv2.DIST_L2, 5)


def _largest(mask):
    n, lab, st, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    if n <= 1:
        return np.zeros_like(mask)
    return lab == (1 + int(np.argmax(st[1:, 4])))


def _hull(mask):
    out = np.zeros(mask.shape, np.uint8)
    ys, xs = np.nonzero(mask)
    if len(xs) >= 3:
        cv2.fillConvexPoly(out, cv2.convexHull(np.column_stack([xs, ys]).astype(np.int32)), 1)
    return out.astype(bool) | mask


def _soft(solid, zone, width):
    """Alpha (uint8): 255 on `solid`, fading to 0 over `width` px inside `zone`."""
    a = np.where(solid, 255, 0).astype(np.float32)
    if width >= 1 and zone.any():
        d = _dist(solid)
        t = np.clip(1.0 - d / float(width + 1), 0.0, 1.0)
        fade = zone & ~solid
        a[fade] = np.round(255.0 * t[fade])
    return a.astype(np.uint8)


def _grown(mark, skin, px_):
    """`mark` with the `px_` pixels of skin along its edge: the last pixels
    beside a brow or a lash line are half brow, and stay with it."""
    if px_ < 1 or not mark.any():
        return mark
    k = 2 * int(px_) + 1
    return mark | (cv2.dilate(mark.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))).astype(bool) & skin)


def sort_eyes(masks, centre_x=None, log=print):
    """`masks` with every eye mark on the eye it lies on.

    A text prompt with "left" or "right" in it finds eyes well and sides
    badly: both "lower eyelid" finds may lie on one eye, and "left eye" and
    "right eye" may be one eye found twice. So the two eye masks say where
    the eyes are, and each piece of a white, an iris or a lid goes to the
    eye it is nearer to. One eye found twice is one eye: the character's
    right when it lies on the viewer's left of `centre_x` (the middle of the
    head), else its left."""
    eyes = {s: masks.get(s + " eye") for s in ("left", "right")}
    have = [s for s in eyes if eyes[s] is not None and eyes[s].any()]
    if len(have) < 2:
        return masks
    out = dict(masks)
    a, b = eyes["left"], eyes["right"]
    kinds = ("eyeball", "iris", "upper eyelid", "lower eyelid")
    if (a & b).sum() >= EYE_SAME * (a | b).sum():
        one = a | b
        xs = np.nonzero(one)[1]
        side = "right" if (centre_x is None or xs.mean() < centre_x) else "left"
        other = "left" if side == "right" else "right"
        log("face rig: the left and the right eye are one eye found twice; it is the %s eye" % side)
        out[side + " eye"] = one
        out.pop(other + " eye", None)
        for k in kinds:
            both = [masks[s + " " + k] for s in ("left", "right") if masks.get(s + " " + k) is not None]
            out.pop(other + " " + k, None)
            if both:
                out[side + " " + k] = np.logical_or.reduce(both)
        return out
    da, db = _dist(a), _dist(b)
    for k in kinds:
        both = [masks[s + " " + k] for s in ("left", "right") if masks.get(s + " " + k) is not None]
        if not both:
            continue
        n, lab = cv2.connectedComponents(np.logical_or.reduce(both).astype(np.uint8), connectivity=8)
        new = {"left": np.zeros_like(a), "right": np.zeros_like(a)}
        for j in range(1, n):
            piece = lab == j
            new["left" if da[piece].mean() <= db[piece].mean() else "right"] |= piece
        for s in ("left", "right"):
            was = masks.get(s + " " + k)
            if was is not None and (new[s] ^ was).sum() > 0.2 * max(1, was.sum()):
                log("face rig: the %s %s is what lies on the %s eye, not what its label found" % (s, k, s))
            if new[s].any():
                out[s + " " + k] = new[s]
            else:
                out.pop(s + " " + k, None)
    return out


def iris_of(eye, white, upper, lower, hint=None):
    """The iris the picture shows: what is left of the eye without its white
    and its lash lines, where it is round: the disc round the place a ball
    fits (the lower lash line and stray lashes are thin, and reach out of
    it). `hint`: the iris label's own mask, used when the eye leaves nothing."""
    rest = eye & ~white & ~upper & ~lower
    core = np.zeros_like(rest)
    if rest.sum() >= 12:
        r = IRIS_CORE * rigfill.thickness(rest)
        core = _largest(rigfill.open_disc(rest, r) if r >= 1 else rest)
        if core.any():
            ys, xs = np.nonzero(core)
            (cx, cy), rad = cv2.minEnclosingCircle(np.column_stack([xs, ys]).astype(np.float32))
            yy, xx = np.mgrid[0:rest.shape[0], 0:rest.shape[1]]
            core = _largest(rest & ((xx - cx) ** 2 + (yy - cy) ** 2 <= (rad + 1.0) ** 2))
    if not core.any() and hint is not None:
        core = hint & ~white
    return core


def _ring_paint(rgb, seen, target, centre):
    """Colours for `target` from the pixels of `seen` at the same distance
    from `centre`: an iris goes on round under the lid, ring by ring."""
    ys, xs = np.nonzero(seen)
    rs = np.round(np.hypot(xs - centre[0], ys - centre[1])).astype(int)
    px = rgb[ys, xs].astype(np.float32)
    by = {}
    for r in np.unique(rs):
        by[int(r)] = np.median(px[rs == r], axis=0)
    known = np.array(sorted(by))
    ty, tx = np.nonzero(target)
    tr = np.round(np.hypot(tx - centre[0], ty - centre[1])).astype(int)
    near = known[np.clip(np.searchsorted(known, tr), 0, len(known) - 1)]
    return np.array([by[int(r)] for r in near], np.float32).clip(0, 255).astype(np.uint8)


def eye_parts(rgb, eye, white, upper, lower, skin, hint=None):
    """The four parts of one eye. Masks are full-canvas bools; `skin`: the
    head's bare skin round the features. Returns {name: (alpha uint8 HxW,
    paint HxWx3 or None for the picture's own, how)} for the names in PARTS
    that could be made."""
    H, W = eye.shape
    none = np.zeros((H, W), bool)
    upper = upper if upper is not None else none
    lower = lower if lower is not None else none
    eye = eye | white | upper | lower
    # the last pixel of the white along a lash line is half lash: it is the lid's
    rim = white & cv2.dilate((upper | lower).astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    if rim.sum() < 0.5 * white.sum():
        white = white & ~rim
        to_up = (_dist(upper) <= _dist(lower)) if (upper.any() and lower.any()) else np.full(white.shape, bool(upper.any()))
        upper, lower = upper | (rim & to_up), lower | (rim & ~to_up)
    iris = iris_of(eye, white, upper, lower, hint)
    opening = rigfill._fill_holes(white | iris)
    if not opening.any():
        return {}
    # what is left of the eye is lash: it goes to the lid it is nearer to
    left = eye & ~opening & ~upper & ~lower
    if left.any():
        if upper.any() and lower.any():
            to_up = _dist(upper) <= _dist(lower)
        else:
            cy = np.nonzero(opening)[0].mean()
            to_up = (np.arange(H)[:, None] < cy) & np.ones((1, W), bool)
        upper, lower = upper | (left & to_up), lower | (left & ~to_up)
    size = max(2.0, rigfill.thickness(opening))
    under = max(2.0, EYE_UNDER * size)
    soft = max(2.0, LID_SOFT * size)
    du, dl = _dist(upper) if upper.any() else np.full((H, W), 1e6, np.float32), \
        _dist(lower) if lower.any() else np.full((H, W), 1e6, np.float32)
    out = {}
    lids = {}
    for name, mark, d, other in (("upper eyelid", upper, du, dl), ("lower eyelid", lower, dl, du)):
        if not mark.any():
            continue
        reach = max(under + 1, LID_SKIN * size) if name == "upper eyelid" else under + 1
        solid = mark | (skin & (d <= reach) & (d <= other))
        zone = skin & (d <= reach + soft)
        lids[name] = solid
        out[name] = (_soft(solid, zone, soft), None, "the picture: its lash line and the skin that goes with it")
    cover = none.copy()
    for s in lids.values():
        cover |= s
    # the eyeball: the opening, rounded, and on under the lids as far as they hide it
    k = 2 * int(round(under)) + 1
    ball = cv2.dilate(_hull(opening).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))).astype(bool)
    ball = opening | (ball & cover)
    ball = opening | (rigfill.open_disc(rigfill.close_disc(ball, 2), 2) & cover)       # (no corners on it)
    # out of sight it is the white in shade, as under a lid: one flat tone
    paint = rgb.copy()
    hid = ball & ~white
    if white.any() and hid.any():
        tone = rigfill.shade_tone(rgb[white])
        paint[hid] = tone if tone is not None else np.median(rgb[white], axis=0)
    out["eyeball"] = (np.where(ball, 255, 0).astype(np.uint8), paint, "the white the picture shows, and on under the iris and the lids")
    if iris.any():
        ys, xs = np.nonzero(iris)
        (cx, cy), r = cv2.minEnclosingCircle(np.column_stack([xs, ys]).astype(np.float32))
        yy, xx = np.mgrid[0:H, 0:W]
        disc = (xx - cx) ** 2 + (yy - cy) ** 2 <= (r + 0.5) ** 2
        whole = iris | (disc & cover & ball)
        paint_i = rgb.copy()
        more = whole & ~iris
        if more.any():
            paint_i[more] = _ring_paint(rgb, iris, more, (cx, cy))
        out["iris"] = (np.where(whole, 255, 0).astype(np.uint8), paint_i, "the iris the picture shows, made round under the lid")
    return out


def mouth_parts(rgb, upper, lower, skin):
    """Upper lips, lower lips, the mouth's inside and the two rows of teeth.
    Returns {name: (alpha, paint or None, how)}."""
    H, W = upper.shape
    lips = upper | lower
    # the line between the lips belongs to the upper one
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    gap = cv2.morphologyEx(lips.astype(np.uint8), cv2.MORPH_CLOSE, k).astype(bool) & ~lips
    upper = upper | gap
    lips = upper | lower
    size = max(3.0, rigfill.thickness(lips))
    solid_w, soft = LIP_SKIN * size, max(2.0, LIP_SOFT * size)
    # the mouth's own frame: along it, and toward the nose
    ys, xs = np.nonzero(lips)
    pts = np.column_stack([xs, ys]).astype(np.float32)
    c = pts.mean(0)
    _, _, vt = np.linalg.svd(pts - c, full_matrices=False)
    ax = vt[0] if vt[0][0] >= 0 else -vt[0]
    up = np.array([ax[1], -ax[0]])
    u, v = (pts - c) @ ax, (pts - c) @ up
    half_w, half_h = 0.5 * float(np.ptp(u)), 0.5 * float(np.ptp(v))
    yy, xx = np.mgrid[0:H, 0:W]
    U = (xx - c[0]) * ax[0] + (yy - c[1]) * ax[1] - 0.5 * (u.max() + u.min())
    V = (xx - c[0]) * up[0] + (yy - c[1]) * up[1]
    seam_v = float(np.median(((np.column_stack(np.nonzero(gap)[::-1]) - c) @ up))) if gap.sum() >= 5 else 0.0
    du, dl = _dist(upper), _dist(lower) if lower.any() else np.full((H, W), 1e6, np.float32)
    out, cover = {}, np.zeros((H, W), bool)
    for name, mark, d, other, side in (("upper lips", upper, du, dl, V >= seam_v), ("lower lips", lower, dl, du, V <= seam_v)):
        if not mark.any():
            continue
        solid = mark | (skin & side & (d <= solid_w) & (d < other))
        out[name] = (_soft(solid, skin & side & (d <= solid_w + soft), soft), None, "the picture: the lip and the skin that moves with it")
        cover |= solid
    # the inside: behind the lips, nearly as big as they are together
    V = V - 0.5 * (v.max() + v.min())
    inside = ((U / max(1.0, 0.9 * half_w)) ** 2 + (V / max(1.0, 0.95 * half_h)) ** 2 <= 1.0) & cover
    if inside.sum() >= 20:
        seam = rgb[gap] if gap.sum() >= 5 else rgb[lips]
        lum = seam.astype(np.float32).sum(1)
        dark = np.median(seam[lum <= np.percentile(lum, 30)], axis=0)
        paint = np.zeros((H, W, 3), np.uint8)
        paint[:] = np.clip(0.75 * dark, 0, 255).astype(np.uint8)
        out["mouth"] = (np.where(inside, 255, 0).astype(np.uint8), paint, "drawn: the dark inside, behind the lips")
        teeth = np.zeros((H, W, 3), np.uint8)
        teeth[:] = TEETH
        for name, at, tall in (("upper teeth", 0.3, 0.22), ("lower teeth", -0.35, 0.3)):
            row = ((U / max(1.0, 0.75 * half_w)) ** 2 + ((V - at * half_h) / max(1.0, tall * half_h)) ** 2 <= 1.0) & inside
            if row.sum() >= 8:
                out[name] = (np.where(row, 255, 0).astype(np.uint8), teeth, "drawn: a row of teeth, behind the lips")
    return out


def build(masks, rgb, skin, log=print):
    """The face rig's parts from a facial pass's masks.

    masks  {tag (lower case): HxW bool}
    skin   HxW bool: the head's bare skin, outside every feature
    Returns [(tag, alpha uint8 HxW, paint HxWx3 or None, how)], back to front."""
    H, W = rgb.shape[:2]
    made = {}
    up, lo = masks.get("upper lips", masks.get("upper lip")), masks.get("lower lips", masks.get("lower lip"))
    if up is not None and lo is not None:
        made.update(mouth_parts(rgb, up, lo, skin))
    for side in ("left", "right"):
        white = masks.get(side + " eyeball")
        if white is None or not white.any():
            continue
        eye = masks.get(side + " eye")
        if eye is not None and eye.any() and (white & eye).sum() < EYE_WHITE * eye.sum():
            log("face rig: the %s eye is not read (its white is %d%% of what the eye label found): left as it was found" % (
                side, round(100.0 * (white & eye).sum() / eye.sum())))
            continue
        got = eye_parts(rgb, eye if eye is not None else white, white, masks.get(side + " upper eyelid"),
                        masks.get(side + " lower eyelid"), skin, masks.get(side + " iris"))
        for name, v in got.items():
            made["%s %s" % (side, name)] = v
        if "iris" not in got:
            log("face rig: no iris could be told from the %s eye" % side)
    edge = max(1, int(round(EDGE * max(H, W) / 3200.0)))
    if not any(k.endswith(" eyeball") for k in made):
        log("face rig: no eye could be read, so the facial pass stays as it is")
        return []
    nose = masks.get("nose")
    if nose is not None and nose.any():
        size = rigfill.thickness(nose)
        d = _dist(nose)
        solid = nose | (skin & (d <= max(edge, NOSE_SKIN * size)))
        soft = max(2.0, NOSE_SOFT * size)
        made["nose"] = (_soft(solid, skin & (_dist(solid) <= soft), soft), None, "the picture: the nose, fading into the skin round it")
    for side in ("left", "right"):
        b = masks.get(side + " eyebrow", masks.get("eyebrow_" + side))
        if b is not None and b.any():
            b = _grown(b, skin, edge)
            made[side + " eyebrow"] = (_soft(b, skin & (_dist(b) <= 1.5), 1), None, "the picture")
    order = ["mouth", "upper teeth", "lower teeth", "upper lips", "lower lips"]
    # the nose lies over the corner of the far eye and under the lids of the
    # near one; the far eye is the one the picture shows smaller
    size = {s: int(masks[s + " eyeball"].sum()) if masks.get(s + " eyeball") is not None else 0 for s in ("left", "right")}
    far, near = ("left", "right") if size["left"] < size["right"] else ("right", "left")
    if size[far]:
        order += ["%s %s" % (far, n) for n in PARTS]
    order += ["nose", "%s eyebrow" % far] + ["%s %s" % (near, n) for n in PARTS] + ["%s eyebrow" % near]
    return [(t,) + made[t] for t in order if t in made]


def rig_pass(face_run, body_run, rgb, out, log=print):
    """Write the facial pass `face_run` again as a face rig, in `out`.

    body_run  the body pass (its face / head part says where the skin is)
    rgb       the picture, HxWx3 uint8
    Returns the list of tags written (empty: nothing to build from, and no
    folder is written)."""
    H, W = rgb.shape[:2]
    with open(os.path.join(face_run, "parts_metadata.json"), encoding="utf-8") as f:
        meta = json.load(f)
    if isinstance(meta, dict) and meta.get("face_rig"):
        return []                               # it is one already
    parts = load_pass(face_run)
    masks = {p.tag.lower(): p.full_mask(W, H) for p in parts}
    if not has_rig_labels(masks):
        return []
    head = np.zeros((H, W), bool)
    for p in load_pass(body_run, facial=False):
        if p.tag.lower() in HEADS:
            head |= p.full_mask(W, H)
    feats = np.zeros((H, W), bool)
    for m in masks.values():
        feats |= m
    skin = head & ~feats
    masks = sort_eyes(masks, float(np.nonzero(head)[1].mean()) if head.any() else None, log)
    made = build(masks, rgb, skin, log)
    if not made:
        return []
    if os.path.isdir(out):
        for name in os.listdir(out):            # a run before this one may have made other parts
            if name.lower().endswith(".png") or name == "parts_metadata.json":
                os.remove(os.path.join(out, name))
    os.makedirs(out, exist_ok=True)
    character = meta.get("character") or "part"
    entries = []
    for i, (tag, alpha, paint, how) in enumerate(made):
        ys, xs = np.nonzero(alpha)
        if not len(xs):
            continue
        x0, y0, x1, y1 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
        img = np.zeros((y1 - y0, x1 - x0, 4), np.uint8)
        img[..., :3] = (rgb if paint is None else paint)[y0:y1, x0:x1]
        img[..., 3] = alpha[y0:y1, x0:x1]
        img[img[..., 3] == 0, :3] = 0
        name = "%s_%s.png" % (character, tag.replace(" ", "_"))
        Image.fromarray(img).save(os.path.join(out, name))
        entries.append({"tag": tag, "source_part": tag, "file": name, "mask_file": None, "mask_type": None,
                        "xyxy": [x0, y0, x1, y1], "xyxy_full": [x0, y0, x1, y1], "draw_index": i,
                        "area_px": int((alpha >= 128).sum()), "passthrough": False, "flags": ["face_rig"],
                        "fill": {"how": how}})
    n = len(entries)
    for e in entries:
        e["z_order"] = e["z_rank"] = n - 1 - e["draw_index"]
    new = {"schema_version": 2, "character": meta.get("character"), "pass": "facial",
           "run_id": os.path.basename(out.rstrip("/\\")), "image_size": [W, H],
           "lr_convention": meta.get("lr_convention"), "character_facing": meta.get("character_facing"),
           "order_method": "face_rig", "missing": [], "face_rig": {"from": os.path.basename(face_run.rstrip("/\\"))},
           "parts": entries}
    with open(os.path.join(out, "parts_metadata.json"), "w", encoding="utf-8") as f:
        json.dump(new, f, indent=1)
    log("face rig: %d parts in %s (%s)" % (n, out, ", ".join(e["tag"] for e in entries)))
    return [e["tag"] for e in entries]
