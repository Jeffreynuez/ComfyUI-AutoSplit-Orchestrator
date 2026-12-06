"""
Rule-based hidden-area fills that follow rigging conventions, not the
picture: what a rigger paints behind other parts so the puppet holds up when
it moves.

  underlap     a limb continues under the part it joins, toward the joint:
               the thigh up under the briefs to the hip, the upper arm in
               under the torso / jacket at the shoulder, the neck up behind
               the head. The child's edge where it meets the parent is swept
               toward the parent by a share of the child's thickness, and
               its far end is rounded, as the end of a limb is.
  joint ends   two pieces of one limb that meet at a joint (upper arm and
               forearm, forearm and hand, leg and foot) each run on past it
               with a round end: the disc on the line where they meet, as
               wide as the limb is there. Turned about the joint, neither
               piece opens a gap. On Jeffrey's Jorra rig the upper arm ends
               in a round elbow under the forearm, the hand in a round wrist
               under the bracer and the foot in an ankle cap under the leg.
  roots        where a limb joins the trunk and is drawn behind it: a leg
               runs straight on under the briefs to a round end (root_run);
               the far arm, hanging along the body, has the ball of its
               shoulder (root_end) and is as thick behind the torso as the
               near arm is in front of it (full_width).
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


def open_disc(mask, r):
    """Opening by a disc of radius r (what a ball of that size can reach from
    inside), by two distance transforms: fast however big the disc."""
    if r < 1 or not mask.any():
        return mask.copy()
    pad = int(r) + 2
    m = np.pad(mask, pad).astype(np.uint8)
    # (exact distances: the 5x5 approximation turns a big ball into a polygon)
    inner = cv2.distanceTransform(m, cv2.DIST_L2, cv2.DIST_MASK_PRECISE) > r
    if not inner.any():
        return np.zeros_like(mask)
    out = cv2.distanceTransform((~inner).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE) <= r
    return out[pad:-pad, pad:-pad]


def close_disc(mask, r):
    """Closing by a disc of radius r (what a ball of that size cannot get into
    from outside is filled); see open_disc."""
    if r < 1 or not mask.any():
        return mask.copy()
    pad = 2 * int(r) + 4                      # room for the ball to roll round the outside
    m = np.pad(mask, pad)
    return ~open_disc(~m, r)[pad:-pad, pad:-pad]


def smooth_shape(mask, sigma):
    """The shape with its outline evened out: what is left of it after a blur
    of `sigma` px. A straight edge stays where it is, a wobble or a step of
    about that size is levelled, a corner is rounded."""
    if sigma < 0.7 or not mask.any():
        return mask.copy()
    pad = int(3 * sigma) + 2
    m = np.pad(mask, pad).astype(np.float32)
    return (cv2.GaussianBlur(m, (0, 0), float(sigma)) > 0.5)[pad:-pad, pad:-pad]


def shade_tone(rgb_pixels, lo=15, hi=40):
    """The tone a part has where it is in shade: the median colour of its
    pixels between the `lo`th and `hi`th percentile of lightness (darker than
    its lit side, lighter than its outlines). Jeffrey paints what is out of
    sight in about this tone. Returns RGB uint8 (3,), or None."""
    if rgb_pixels is None or len(rgb_pixels) < 50:
        return None
    lab = cv2.cvtColor(np.asarray(rgb_pixels).reshape(-1, 1, 3).astype(np.uint8), cv2.COLOR_RGB2LAB).reshape(-1, 3)
    a, b = np.percentile(lab[:, 0], [lo, hi])
    pick = lab[(lab[:, 0] >= a) & (lab[:, 0] <= b)]
    if len(pick) < 10:
        return None
    med = np.median(pick, axis=0).astype(np.uint8).reshape(1, 1, 3)
    return cv2.cvtColor(med, cv2.COLOR_LAB2RGB).reshape(3)


STRAND_LONG = 2.0    # a piece of a part this many times longer than wide where it meets another is a strand


def underlap(child, parent, allowed, length_frac, touch_px=4, step=3, round_end=False, strands=False):
    """Pixels where `child` continues under `parent`.

    child, parent  full-canvas bool masks (after any fill)
    allowed        where the child may go (hidden behind parts in front of it)
    length_frac    sweep length as a share of the child's thickness
    round_end      round the far end of the sweep, like the end of a limb
    strands        each place the child meets the parent runs on its own way:
                   a strap that comes in at a slant goes on at that slant
                   (the braids of a harness under the belt they hang from)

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
    sweeps = [(contact, v)]
    if strands:
        # every place they meet by itself: a long thin piece of the child
        # there (a strap) gives its own direction, a wide one keeps the
        # common one
        sweeps = []
        n_, lab = cv2.connectedComponents(contact.astype(np.uint8), connectivity=8)
        for j in range(1, n_):
            piece = lab == j
            py, px_ = np.nonzero(piece)
            across = float(max(np.ptp(px_), np.ptp(py))) + 1.0
            reach = int(2.5 * across) + 4
            y_, x_ = int(py.mean()), int(px_.mean())
            win = c[max(0, y_ - reach):y_ + reach + 1, max(0, x_ - reach):x_ + reach + 1]
            wy, wx = np.nonzero(win)
            d = v
            if len(wx) >= 30:
                pts = np.column_stack([wx, wy]).astype(np.float32)
                pts -= pts.mean(0)
                _, sv, vt = np.linalg.svd(pts, full_matrices=False)
                if sv[1] > 1e-6 and sv[0] / sv[1] >= STRAND_LONG:
                    d = vt[0].astype(np.float64)
                    d = d if d @ v >= 0 else -d
                    if d @ v < 0.3:
                        d = v                         # it lies along the edge they share: not coming in
            sweeps.append((piece, d))
    for piece, d in sweeps:
        ys, xs = np.nonzero(piece)
        for t in np.arange(step, L + step, step):
            yy = np.round(ys + d[1] * t).astype(int)
            xx = np.round(xs + d[0] * t).astype(int)
            ok = (yy >= 0) & (yy < h) & (xx >= 0) & (xx < w)
            stub[yy[ok], xx[ok]] = True
    # close the gaps a rounded sweep leaves, then keep it inside the parent
    stub = cv2.morphologyEx(stub.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)).astype(bool)
    if round_end:
        # the end of a limb is round: each piece of the sweep loses its far
        # corners to a ball as wide as the piece (no wider than the sweep is
        # long allows)
        across = np.array([-v[1], v[0]])
        n_, lab = cv2.connectedComponents((stub & ~c).astype(np.uint8), connectivity=8)
        rounded = np.zeros_like(stub)
        for j in range(1, n_):
            piece = lab == j
            py, px_ = np.nonzero(piece)
            if len(px_) < 20:
                continue
            w = float(np.ptp(px_ * across[0] + py * across[1]))
            r = 0.45 * min(w, 2.0 * L)
            rounded |= piece & open_disc(c | piece, r) if r >= 3 else piece
        stub = rounded
    stub &= p & a & ~c
    out = np.zeros_like(child)
    out[y0:y1, x0:x1] = stub
    return out


def _fill_holes(mask):
    inv = (~mask).astype(np.uint8)
    _, lab = cv2.connectedComponents(inv, connectivity=4)
    edge = np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))
    return mask | ~np.isin(lab, edge)


def joint(a, b, reach=6):
    """Where two pieces of a limb meet: ((x, y) of the joint, half the limb's
    width there), or None when they do not touch. The joint is the middle of
    the line along which the two shapes meet (the longest one, when they meet
    more than once)."""
    if cv2 is None or not a.any() or not b.any():
        return None
    box = _crop_box([a, b], reach + 2, a.shape)
    x0, y0, x1, y1 = box
    ac, bc = a[y0:y1, x0:x1], b[y0:y1, x0:x1]
    ker = np.ones((2 * reach + 1, 2 * reach + 1), np.uint8)
    band = ((ac & cv2.dilate(bc.astype(np.uint8), ker).astype(bool))
            | (bc & cv2.dilate(ac.astype(np.uint8), ker).astype(bool)))
    # the two sides of one meeting line are one line, seam and all
    n, lab, st, _ = cv2.connectedComponentsWithStats(cv2.dilate(band.astype(np.uint8), ker), connectivity=8)
    if n < 2:
        return None
    k = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    ys, xs = np.nonzero(band & (lab == k))
    if len(xs) < 12:
        return None
    pts = np.column_stack([xs, ys]).astype(np.float32)
    mean = pts.mean(0)
    axis = np.linalg.svd(pts - mean, full_matrices=False)[2][0]
    t = (pts - mean) @ axis
    lo, hi = np.percentile(t, [2, 98])
    c = mean + axis * 0.5 * (lo + hi)
    return (float(c[0] + x0), float(c[1] + y0)), 0.5 * float(hi - lo)


def joint_ends(a, b, grow=1.1, reach=6):
    """Round ends for two limb pieces that meet at a joint.

    a, b    their shapes (full-canvas bool masks that do not overlap)
    grow    the ball's radius, in half limb widths at the joint
    Returns (a with its round end, b with its round end, the joint or None):
    each piece takes the ball round the joint, inside the limb."""
    j = joint(a, b, reach)
    if j is None:
        return a, b, None
    (cx, cy), half = j
    r = grow * half
    H, W = a.shape
    x0, y0 = max(0, int(cx - r) - 1), max(0, int(cy - r) - 1)
    x1, y1 = min(W, int(cx + r) + 2), min(H, int(cy + r) + 2)
    yy, xx = np.ogrid[y0:y1, x0:x1]
    disc = (xx - cx) ** 2 + (yy - cy) ** 2 <= r * r
    both = (a | b)[y0:y1, x0:x1]
    k = 2 * reach + 1                         # the seam the two shapes leave between them
    limb = both | cv2.morphologyEx(both.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((k, k), np.uint8)).astype(bool)
    ball = np.zeros_like(a)
    ball[y0:y1, x0:x1] = disc & limb
    return a | ball, b | ball, j


def limb_end(limb, toward, centre=0.45, thick=None):
    """The joint at a limb's end: ((x, y), the limb's thickness). The point
    sits on the limb's main axis, `centre` thicknesses in from the end
    nearest the point `toward` (x, y). None for a shape too small to tell.
    `thick`: the limb's thickness when the shape does not show all of it."""
    ys, xs = np.nonzero(limb)
    if len(xs) < 20:
        return None
    pts = np.column_stack([xs, ys]).astype(np.float32)
    mean = pts.mean(0)
    axis = np.linalg.svd(pts - mean, full_matrices=False)[2][0]
    t = (pts - mean) @ axis
    if (np.asarray(toward, np.float32) - mean) @ axis < 0:
        axis, t = -axis, -t
    th = thick or thickness(limb)
    c = mean + axis * (float(t.max()) - centre * th)
    return (float(c[0]), float(c[1])), th


def disc(shape, centre, r):
    """A filled disc as a full-canvas bool mask."""
    H, W = shape
    out = np.zeros(shape, bool)
    cx, cy = centre
    x0, y0 = max(0, int(cx - r) - 1), max(0, int(cy - r) - 1)
    x1, y1 = min(W, int(cx + r) + 2), min(H, int(cy + r) + 2)
    if x1 > x0 and y1 > y0:
        yy, xx = np.ogrid[y0:y1, x0:x1]
        out[y0:y1, x0:x1] = (xx - cx) ** 2 + (yy - cy) ** 2 <= r * r
    return out


def limb_ball(limb, toward, centre=0.45, radius=0.62):
    """The ball at a limb's end: its pixels inside a disc on its main axis,
    at the end nearest the point `toward` (x, y). The disc's centre sits
    `centre` limb-thicknesses in from that end and its radius is `radius`
    thicknesses, so a hanging upper arm gives its shoulder, cut round below."""
    end = limb_end(limb, toward, centre)
    if end is None:
        return np.zeros_like(limb)
    return limb & disc(limb.shape, end[0], radius * end[1])


def full_width(limb, trunk, figure, width, reach=6, taper=None):
    """A limb that lies along the trunk, half out of sight behind it (the far
    arm, hanging at the side): what it lacks of its width, on the trunk.

    limb    what shows of it;  trunk: the trunk's shape
    figure  the character's silhouette: the limb's free edge is where it
            borders the background
    width   how thick the limb is when all of it shows (its twin on the
            other side of the body says)
    taper   ((x, y) of the limb's joint with the trunk, (x, y) of its next
            joint, its width there): the limb thins from `width` to that
            width along the way
    Everything on the trunk within `width` of the limb's free edge, rounded
    to a limb's outline. Returns a mask (without the limb itself)."""
    out = np.zeros_like(limb)
    if cv2 is None or not limb.any() or width < 4:
        return out
    k3 = np.ones((5, 5), np.uint8)
    free = limb & cv2.dilate((~figure).astype(np.uint8), k3).astype(bool)
    if free.sum() < 20:
        return out
    pad = int(width) + 8
    x0, y0, x1, y1 = _crop_box([limb], pad, limb.shape)
    lc, tc, fc = limb[y0:y1, x0:x1], trunk[y0:y1, x0:x1], free[y0:y1, x0:x1]
    k = 2 * reach + 1
    on = tc | (cv2.morphologyEx((lc | tc).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((k, k), np.uint8)).astype(bool) & ~lc)
    d = cv2.distanceTransform((~fc).astype(np.uint8), cv2.DIST_L2, 5)
    wide = float(width)
    if taper is not None:
        (rx, ry), (ex, ey), w_end = taper
        ax, ay = ex - rx, ey - ry
        n2 = ax * ax + ay * ay
        if n2 > 1:
            yy, xx = np.mgrid[y0:y1, x0:x1]
            along = np.clip(((xx - rx) * ax + (yy - ry) * ay) / n2, 0.0, 1.0)
            wide = width + (w_end - width) * along
    band = (d <= wide) & on & ~lc
    # what holds on to the limb, with a limb's round outline
    whole = open_disc(lc | band, 0.3 * width) | lc
    n, lab = cv2.connectedComponents(whole.astype(np.uint8), connectivity=8)
    keep = np.unique(lab[lc])
    out[y0:y1, x0:x1] = np.isin(lab, keep[keep > 0]) & band
    return out


ROOT_FROM = 5     # root_run measures from this percentile of the meeting line along the limb (5: its nearest point)
ROOT_DIR = 1.0    # ... and runs along the limb's axis (0) or toward the middle of the trunk (1), or between


def root_run(limb, trunk, toward, length_frac, reach=6, thick=None):
    """A limb that meets the trunk at its end (a leg at the hip) runs on under
    it: straight on along its own axis, as wide as it is where the two meet,
    for `length_frac` of its thickness past the nearest point of the line
    where they meet, with a round end. `toward`: a point (x, y) beyond that
    end of the limb. Returns a mask on the trunk (without the limb itself).

    The line where a leg meets the briefs may run at a slant (from the crotch
    up to the hip bone). Measured from its nearest point, the thigh ends at
    the same height whatever the cut of the briefs; on Jeffrey's rigs that is
    0.6 to 0.9 of the thigh's thickness above the crotch (Jorra and Salena).
    It runs toward the middle of the trunk (ROOT_DIR), where the joint is."""
    out = np.zeros_like(limb)
    ys, xs = np.nonzero(limb)
    if cv2 is None or len(xs) < 20 or not trunk.any():
        return out
    pts = np.column_stack([xs, ys]).astype(np.float32)
    mean = pts.mean(0)
    u = np.linalg.svd(pts - mean, full_matrices=False)[2][0]
    if (np.asarray(toward, np.float32) - mean) @ u < 0:
        u = -u
    if ROOT_DIR:
        # ... leaning toward the middle of the trunk, where the joint is
        tc_ = centroid(trunk) - mean
        tc_ = tc_ / max(1e-6, float(np.linalg.norm(tc_)))
        u = (1 - ROOT_DIR) * u + ROOT_DIR * tc_.astype(np.float32)
        u = u / max(1e-6, float(np.linalg.norm(u)))
    v = np.array([-u[1], u[0]], np.float32)
    ker = np.ones((2 * reach + 1, 2 * reach + 1), np.uint8)
    band = limb & cv2.dilate(trunk.astype(np.uint8), ker).astype(bool)
    n, lab, st, _ = cv2.connectedComponentsWithStats(cv2.dilate(band.astype(np.uint8), ker), connectivity=8)
    if n < 2:
        return out
    by, bx = np.nonzero(band & (lab == 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))))
    if len(bx) < 12:
        return out
    bp = np.column_stack([bx, by]).astype(np.float32) - mean
    t0 = float(np.percentile(bp @ u, ROOT_FROM))
    lo, hi = np.percentile(bp @ v, [1, 99])
    L = length_frac * (thick or thickness(limb))
    if L < 2 or hi - lo < 4:
        return out
    H, W = limb.shape
    pad = int(L) + 8
    x0, y0, x1, y1 = max(0, int(bx.min()) - pad), max(0, int(by.min()) - pad), min(W, int(bx.max()) + pad), min(H, int(by.max()) + pad)
    yy, xx = np.mgrid[y0:y1, x0:x1]
    t = (xx - mean[0]) * u[0] + (yy - mean[1]) * u[1]
    w = (xx - mean[0]) * v[0] + (yy - mean[1]) * v[1]
    lc, tc = limb[y0:y1, x0:x1], trunk[y0:y1, x0:x1]
    both = lc | tc
    on = both | cv2.morphologyEx(both.astype(np.uint8), cv2.MORPH_CLOSE, ker).astype(bool)
    run = (t > t0) & (t <= t0 + L) & (w >= lo) & (w <= hi) & on & ~lc
    # the end of a limb is round, and what does not hold on to the limb is not it
    whole = open_disc(lc | run, 0.45 * min(float(hi - lo), 2.0 * L)) | lc
    n, lab = cv2.connectedComponents(whole.astype(np.uint8), connectivity=8)
    keep = np.unique(lab[lc])
    out[y0:y1, x0:x1] = np.isin(lab, keep[keep > 0]) & run
    return out


def root_end(limb, trunk, toward, centre=0.45, radius=0.62, reach=6, thick=None):
    """Where a limb joins the trunk (hip, shoulder): the ball at that end of
    the limb, as far as it lies on the trunk. `toward`: a point (x, y) beyond
    that end. Returns (mask of the limb's round end on the trunk, the joint
    ((x, y), radius)), or (empty mask, None)."""
    end = limb_end(limb, toward, centre, thick)
    if end is None:
        return np.zeros_like(limb), None
    r = radius * end[1]
    both = limb | trunk
    k = 2 * reach + 1                         # the seam the two shapes leave between them
    both = both | cv2.morphologyEx(both.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((k, k), np.uint8)).astype(bool)
    return disc(limb.shape, end[0], r) & both & ~limb, (end[0], r)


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


def wash(rgb, known, rounds=150):
    """`rgb` with everything outside `known` painted as a smooth wash of the
    known colours round it: each pixel gets the colours near it, from as far
    as it takes to find some (push-pull over an image pyramid), then the
    wash is evened out until it meets the known pixels without a seam. For
    skin where a feature was: no streaks, no edges, just the shading going on.
    Returns HxWx3 float32."""
    a = known.astype(np.float32)
    c = rgb.astype(np.float32) * a[..., None]
    levels = [(c, a)]
    while min(levels[-1][1].shape) > 2:
        levels.append((cv2.pyrDown(levels[-1][0]), cv2.pyrDown(levels[-1][1])))
    c, a = levels[-1]
    cur = c / np.maximum(a, 1e-4)[..., None]
    for c, a in reversed(levels[:-1]):
        up = cv2.pyrUp(cur, dstsize=(a.shape[1], a.shape[0]))
        t = np.clip(a, 0.0, 1.0)[..., None]
        cur = c + (1.0 - t) * up
    fixed = rgb.astype(np.float32)
    for _ in range(rounds):
        cur = cv2.blur(cur, (3, 3))
        cur[known] = fixed[known]
    return cur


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
