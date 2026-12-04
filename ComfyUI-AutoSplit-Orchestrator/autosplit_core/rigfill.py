"""
Rule-based hidden-area fills that follow rigging conventions, not the
picture: what a rigger paints behind other parts so the puppet holds up when
it moves.

  underlap     a limb continues under the part it joins, toward the joint:
               the thigh up under the briefs to the hip, the upper arm in
               under the torso / jacket at the shoulder, the neck up behind
               the head. The child's edge where it meets the parent is swept
               toward the parent by a share of the child's thickness.
  trunk        a torso built from an edit (the split found none under the
               clothes) gets a rigger's outline: it takes the body next to
               it that no label claimed (the shoulder line, the seam between
               chest and briefs), bridges the notch under the neck, and
               takes the ball of an arm drawn in front of it, so the arm
               has a shoulder to turn on. On Jeffrey's Jorra rig (Nov 2026)
               the torso holds the near shoulder whole and runs straight
               across under the neck.
  back panel   an open or wrap-around garment gets a separate back layer
               behind the body (jacket back, skirt back), inside its own
               outline, painted in the garment's deep interior shadow.

Lengths and colours were read off Jeffrey's hand-cut Salena FA rig (Oct 2026):
thighs reach ~0.6 of the leg's thickness above the briefs line, the far
sleeve ~0.35 of the arm's thickness behind the jacket, the neck ~0.5 of the
torso's thickness up behind the head, and garment backs are near black
(the garment's colour at a quarter of its lightness, little chroma).

Pure numpy + OpenCV.
"""
import numpy as np

try:
    import cv2
except ImportError:  # pragma: no cover
    cv2 = None


def thickness(mask):
    """Twice the largest inscribed radius: how wide a limb is."""
    if not mask.any():
        return 0.0
    d = cv2.distanceTransform(np.pad(mask, 1).astype(np.uint8), cv2.DIST_L2, 5)
    return 2.0 * float(d.max())


def centroid(mask):
    ys, xs = np.nonzero(mask)
    return np.array([xs.mean(), ys.mean()]) if len(xs) else None


def _crop_box(masks, pad, shape):
    H, W = shape
    m = np.zeros(shape, bool)
    for x in masks:
        m |= x
    ys, xs = np.nonzero(m)
    if not len(xs):
        return None
    return (max(0, xs.min() - pad), max(0, ys.min() - pad),
            min(W, xs.max() + 1 + pad), min(H, ys.max() + 1 + pad))


def underlap(child, parent, allowed, length_frac, touch_px=4, step=3):
    """Pixels where `child` continues under `parent`.

    child, parent  full-canvas bool masks (after any fill)
    allowed        where the child may go (hidden behind parts in front of it)
    length_frac    sweep length as a share of the child's thickness

    The child's pixels touching the parent are swept along the direction from
    the child's centroid to the parent's, up to the length, and kept inside
    the parent and `allowed`."""
    if cv2 is None or not child.any() or not parent.any():
        return np.zeros_like(child)
    L = length_frac * thickness(child)
    if L < 2:
        return np.zeros_like(child)
    box = _crop_box([child, parent], int(L) + 8, child.shape)
    x0, y0, x1, y1 = box
    c, p, a = child[y0:y1, x0:x1], parent[y0:y1, x0:x1], allowed[y0:y1, x0:x1]
    k = 2 * touch_px + 1
    contact = c & cv2.dilate(p.astype(np.uint8), np.ones((k, k), np.uint8)).astype(bool)
    if not contact.any():
        return np.zeros_like(child)
    v = centroid(p) - centroid(c)
    n = np.linalg.norm(v)
    if n < 1e-6:
        return np.zeros_like(child)
    v /= n
    h, w = c.shape
    stub = np.zeros_like(c)
    ys, xs = np.nonzero(contact)
    for t in np.arange(step, L + step, step):
        yy = np.round(ys + v[1] * t).astype(int)
        xx = np.round(xs + v[0] * t).astype(int)
        ok = (yy >= 0) & (yy < h) & (xx >= 0) & (xx < w)
        stub[yy[ok], xx[ok]] = True
    # close the gaps a rounded sweep leaves, then keep it inside the parent
    stub = cv2.morphologyEx(stub.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)).astype(bool)
    stub &= p & a & ~c
    out = np.zeros_like(child)
    out[y0:y1, x0:x1] = stub
    return out


def _fill_holes(mask):
    inv = (~mask).astype(np.uint8)
    _, lab = cv2.connectedComponents(inv, connectivity=4)
    edge = np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))
    return mask | ~np.isin(lab, edge)


def limb_ball(limb, toward, centre=0.45, radius=0.62):
    """The ball at a limb's end: its pixels inside a disc on its main axis,
    at the end nearest the point `toward` (x, y). The disc's centre sits
    `centre` limb-thicknesses in from that end and its radius is `radius`
    thicknesses, so a hanging upper arm gives its shoulder, cut round below."""
    out = np.zeros_like(limb)
    ys, xs = np.nonzero(limb)
    if len(xs) < 20:
        return out
    pts = np.column_stack([xs, ys]).astype(np.float32)
    mean = pts.mean(0)
    axis = np.linalg.svd(pts - mean, full_matrices=False)[2][0]
    t = (pts - mean) @ axis
    if (np.asarray(toward, np.float32) - mean) @ axis < 0:
        axis, t = -axis, -t
    th = thickness(limb)
    c = mean + axis * (float(t.max()) - centre * th)
    keep = np.hypot(pts[:, 0] - c[0], pts[:, 1] - c[1]) <= radius * th
    out[ys[keep], xs[keep]] = True
    return out


def _under_neck(torso, neck, margin=12):
    """Straight across under the neck: the neck's pixels below the line from
    the torso's top on one side of the neck to its top on the other."""
    out = np.zeros_like(torso)
    H, W = torso.shape
    # where the neck stands on the torso
    foot = neck & cv2.dilate(torso.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
    if not foot.any():
        return out
    xs = np.nonzero(foot.any(axis=0))[0]
    xl, xr = int(xs.min()), int(xs.max())

    def top(x0, x1):
        cols = torso[:, max(0, x0):min(W, x1)]
        cols = cols[:, cols.any(axis=0)]
        return float(np.median(np.argmax(cols, axis=0))) if cols.shape[1] else None
    yl, yr = top(xl - margin, xl), top(xr + 1, xr + 1 + margin)
    if yl is None or yr is None or xr <= xl:
        return out
    yy = np.arange(H)[:, None]
    line = yl + (yr - yl) * (np.arange(xl, xr + 1) - xl) / float(xr - xl)
    out[:, xl:xr + 1] = (yy >= line[None, :]) & neck[:, xl:xr + 1]
    return out & ~torso


def trunk(shape, body, blocked, arms=(), neck=None, reach=60, grain=13, figure=None):
    """A rigger's outline for a torso built from an edit.

    shape    what the edit's split calls torso, chest and underwear, joined
    body     the edit's character silhouette
    blocked  where the torso may not grow: the other body parts and the hair
    arms     shapes of the arms drawn in front of the torso
    neck     the neck's shape, when there is one (the torso runs on under it)
    reach    how far it grows into unclaimed body next to it, in pixels
    grain    spikes thinner than this are dropped
    figure   the edit's whole silhouette: a hole is only filled where the
             figure is (the gap between an arm and the side stays a gap)

    Returns the new shape (the old one plus what was added, cleaned)."""
    if cv2 is None or not shape.any():
        return shape
    free = body & ~blocked
    # it grows at the top only, into the shoulder line: lower down the skin
    # next to it is a forearm or a hand hanging at the hip
    ys = np.nonzero(shape.any(axis=1))[0]
    free[int(ys.min() + 0.3 * (ys.max() - ys.min())):] = False
    # the seams between the edit's shapes (chest, bandeau, belly, briefs)
    ks = max(3, int(grain) | 1)
    shape = shape | (cv2.morphologyEx(shape.astype(np.uint8), cv2.MORPH_CLOSE,
                                      cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ks, ks))).astype(bool)
                     & body & ~blocked)
    cur, k3 = shape.copy(), np.ones((3, 3), np.uint8)
    for _ in range(int(reach)):                      # grow, a pixel at a time, staying on the body
        new = cv2.dilate(cur.astype(np.uint8), k3).astype(bool) & free & ~cur
        if not new.any():
            break
        cur |= new
    solid = (lambda m: _fill_holes(m) & (figure | m)) if figure is not None else _fill_holes
    cur = solid(cur)
    ys, xs = np.nonzero(shape)
    top = (float(xs.mean()), float(ys.min()))
    if neck is not None and neck.any():
        cur |= _under_neck(cur, neck)
    # what grew out of the shape has to hold on to it broadly: a wedge of skin
    # along the far shoulder is not torso
    g = max(3, int(max(grain, 0.7 * reach)) | 1)
    cur = cv2.morphologyEx(cur.astype(np.uint8), cv2.MORPH_OPEN,
                           cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (g, g))).astype(bool) | shape
    limbs = np.zeros_like(shape)
    for arm in arms:
        ball = limb_ball(arm, top)
        # only a ball that sits against the torso is a shoulder
        if ball.any() and (cv2.dilate(cur.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool) & ball).any():
            cur |= ball
            limbs |= arm
    if limbs.any():
        # round the corner where the shoulder meets the side, inside the arm
        kc = max(3, int(0.5 * reach) | 1)
        closed = cv2.morphologyEx(cur.astype(np.uint8), cv2.MORPH_CLOSE,
                                  cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kc, kc))).astype(bool)
        cur |= closed & limbs
    g = max(3, int(grain) | 1)
    cur = cv2.morphologyEx(cur.astype(np.uint8), cv2.MORPH_OPEN,
                           cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (g, g))).astype(bool) | shape
    n, lab, st, _ = cv2.connectedComponentsWithStats(cur.astype(np.uint8), connectivity=8)
    if n > 2:
        # keep what holds together with the original shape
        keep = np.unique(lab[shape & cur])
        cur = np.isin(lab, keep[keep > 0])
    return solid(cur)


def nearest_source(src, target, inset=0):
    """For every `target` pixel, the nearest `src` pixel: (ys, xs) arrays in
    the target's raster order (None when either mask is empty). With `inset`
    the source is first shrunk by that many pixels (when enough of it is
    left), so the answer comes from inside the source, clear of its edge."""
    if not target.any() or not src.any():
        return None
    box = _crop_box([src, target], 2, src.shape)
    x0, y0, x1, y1 = box
    s = src[y0:y1, x0:x1]
    if inset:
        k = 2 * inset + 1
        inner = cv2.erode(s.astype(np.uint8), np.ones((k, k), np.uint8)).astype(bool)
        if inner.sum() >= 0.2 * s.sum():
            s = inner
    _, lab = cv2.distanceTransformWithLabels((~s).astype(np.uint8), cv2.DIST_L2, 5,
                                             labelType=cv2.DIST_LABEL_PIXEL)
    sy, sx = np.nonzero(s)
    # label ids of the source pixels, in the same raster order distanceTransform uses
    lut = np.zeros(lab.max() + 1, np.int64)
    lut[lab[sy, sx]] = np.arange(len(sy))
    ty, tx = np.nonzero(target[y0:y1, x0:x1])
    k = lut[lab[ty, tx]]
    return sy[k] + y0, sx[k] + x0


def nearest_colours(rgb, src, target, inset=6, smooth=0):
    """Colours for `target` pixels copied from the nearest `src` pixel, taken a
    few pixels inside the source so edge lines and cast shadows are not
    smeared across the fill. With `smooth` (an odd window size) the colours
    are read off a median-filtered copy, so a thin line crossing the source
    where the fill starts (the chin's shadow line on a neck) is not drawn out
    into stripes. Returns an (N, 3) uint8 array in target order."""
    if not target.any():
        return np.zeros((0, 3), np.uint8)
    near = nearest_source(src, target, inset)
    if near is None:
        return np.zeros((int(target.sum()), 3), np.uint8)
    if smooth and smooth >= 3:
        k = int(smooth) | 1
        y0, y1 = max(0, int(near[0].min()) - k), int(near[0].max()) + k + 1
        x0, x1 = max(0, int(near[1].min()) - k), int(near[1].max()) + k + 1
        med = cv2.medianBlur(np.ascontiguousarray(rgb[y0:y1, x0:x1]), k)
        return med[near[0] - y0, near[1] - x0]
    return rgb[near[0], near[1]]


def main_islands(mask, min_share=0.1):
    """The mask without islands smaller than `min_share` of its largest one
    (stray cuffs or specks left by ownership)."""
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    if n <= 2:
        return mask.copy()
    areas = stats[1:, cv2.CC_STAT_AREA]
    keep = [i + 1 for i, a in enumerate(areas) if a >= min_share * areas.max()]
    return np.isin(labels, keep)


def back_panel(garment, min_share=0.25):
    """Inside the garment's convex outline but not the garment itself: where
    its back panel shows between and around the front panels. Islands under a
    quarter of the largest (a cuff the split gave the jacket) are left out of
    the outline."""
    g = main_islands(garment, min_share)
    pts = cv2.findNonZero(g.astype(np.uint8))
    if pts is None:
        return np.zeros_like(garment)
    hull = np.zeros(garment.shape, np.uint8)
    cv2.fillConvexPoly(hull, cv2.convexHull(pts), 1)
    return hull.astype(bool) & ~garment


def interior_colour(rgb_pixels, lightness=0.25, chroma=0.3):
    """The garment's deep interior shadow: its median colour at a share of the
    lightness and chroma (Salena's jacket and skirt backs are near black)."""
    lab = cv2.cvtColor(rgb_pixels.reshape(-1, 1, 3).astype(np.uint8), cv2.COLOR_RGB2LAB)
    lab = np.median(lab.reshape(-1, 3).astype(float), axis=0)
    lab[0] *= lightness
    lab[1:] = 128 + (lab[1:] - 128) * chroma
    out = cv2.cvtColor(np.clip(lab, 0, 255).astype(np.uint8).reshape(1, 1, 3), cv2.COLOR_LAB2RGB)
    return out.reshape(3)


def background_colour(rgb, border=8):
    """The plain background's colour (RGB uint8), read off the picture's border."""
    edge = np.concatenate([rgb[:border].reshape(-1, 3), rgb[-border:].reshape(-1, 3),
                           rgb[:, :border].reshape(-1, 3), rgb[:, -border:].reshape(-1, 3)])
    return np.median(edge, axis=0).round().astype(np.uint8)


def edge_alpha(c, f, b, max_off=14.0, min_span=30.0):
    """How much of an edge pixel is the part: the picture's pixel `c` as a
    mix of the part's colour `f` (taken just inside it) and the background
    `b`. Pixels that are not such a mix (off the line between the two by more
    than `max_off`, or a part too close to the background's colour to tell)
    count as all part. c, f: (N, 3); b: (3,). Returns (N,) float 0..1."""
    c, f, b = c.astype(np.float32), f.astype(np.float32), np.asarray(b, np.float32)
    fb = f - b
    den = (fb * fb).sum(axis=1)
    t = ((c - b) * fb).sum(axis=1) / np.maximum(den, 1.0)
    off = np.linalg.norm(c - (b + t[:, None] * fb), axis=1)
    mix = (den > min_span ** 2) & (off < max_off) & (t < 0.97)
    return np.where(mix, np.clip(t, 0.0, 1.0), 1.0).astype(np.float32)


def picture_silhouette(rgb, tol=8.0, border=8, max_hole=0.002):
    """The character's pixels in a picture on a plain background: everything
    more than `tol` (Lab) from the background colour, read off the picture's
    border. Lets a fill claim visible pixels the split left to no part (a
    neck between face and torso).

    Background-coloured islands inside the character count as character when
    they are small (the white of an eye on a white page): up to `max_hole` of
    the character's area. A larger one is the background seen through, as
    between an arm and the body (None: fill every enclosed hole)."""
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    edge = np.concatenate([lab[:border].reshape(-1, 3), lab[-border:].reshape(-1, 3),
                           lab[:, :border].reshape(-1, 3), lab[:, -border:].reshape(-1, 3)])
    bg = np.median(edge, axis=0)
    fg = (np.linalg.norm(lab - bg, axis=2) > tol).astype(np.uint8)
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    ff = np.pad(fg, 1)
    cv2.floodFill(ff, None, (0, 0), 2)
    holes = ff[1:-1, 1:-1] == 0
    sil = fg.astype(bool)
    if max_hole is None:
        return sil | holes
    if holes.any():
        n, labels, stats, _ = cv2.connectedComponentsWithStats(holes.astype(np.uint8), connectivity=4)
        small = [i for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] <= max_hole * sil.sum()]
        sil |= np.isin(labels, small)
    return sil
