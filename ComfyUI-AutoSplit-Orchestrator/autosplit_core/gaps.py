"""
The character pixels a split gives to no part.

SAM 3 masks stop a few pixels short of a part's real edge, so the rims of
the parts and the outlines drawn between them belong to nobody. Left alone
they are missing from the rig: light lines where two parts meet, and holes
that open as soon as a part moves. Before any hidden area is filled, the
thin strips are handed out:

  1. every part takes back the strip pixels that look like it (its own rim);
  2. what is left (ink lines, the soft step between two colours) goes to the
     part in FRONT, which is where a rigger keeps an outline. The part behind
     then continues underneath it as hidden paint.
Between the two, the fill gives a strip to the part a peeled picture shows
there in the same colours (a sliver of thigh between the skirt and a sleeve).

Wide regions no part owns (a neck no label asked for, a pouch) are not
strips; they stay unowned for a fill step to claim, or to be reported.

numpy + OpenCV.
"""
import numpy as np

try:
    import cv2
except ImportError:  # pragma: no cover
    cv2 = None

from . import ownership, rigfill


def thin(free, width):
    """The pixels of `free` in strips narrower than `width`: the mask without
    what survives an opening by a disc that wide."""
    k = max(3, int(width) | 1)
    big = cv2.morphologyEx(free.astype(np.uint8), cv2.MORPH_OPEN,
                           cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    return free & ~big.astype(bool)


def _boxes(owner, free, eligible, reach):
    """Per eligible part with free pixels near it: (crop slices, its pixels there)."""
    H, W = owner.shape
    boxes = {}
    for i in sorted(eligible, reverse=True):
        own = owner == i
        b = ownership.bbox(own)
        if b is None:
            continue
        c = (slice(max(0, b[1] - reach), min(H, b[3] + reach)), slice(max(0, b[0] - reach), min(W, b[2] + reach)))
        if free[c].any():
            boxes[i] = (c, own[c].copy())
    return boxes


def take_own(owner, free, eligible, reach, rgb, tol=12.0):
    """Step 1: every part takes back the `free` pixels that look like it.

    The parts grow together, a pixel at a time, each only into pixels within
    `tol` (Lab) of its own nearby colour, so a strip that looks like two
    parts is shared at the middle. `owner` is modified in place.
    Returns {index: pixels gained}."""
    gained = {}
    free = free & (owner < 0)
    if not free.any():
        return gained
    boxes = _boxes(owner, free, eligible, reach)
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    k3 = np.ones((3, 3), np.uint8)
    k = 2 * reach + 1
    like, cur = {}, {}
    for i, (c, o) in boxes.items():
        cand = free[c] & cv2.dilate(o.astype(np.uint8), np.ones((k, k), np.uint8)).astype(bool)
        near = rigfill.nearest_source(o, cand, inset=2)
        if near is None:
            continue
        ok = np.zeros_like(cand)
        ok[cand] = np.linalg.norm(lab[c][cand] - lab[c][near[0], near[1]], axis=1) < tol
        if ok.any():
            like[i], cur[i] = ok, o.astype(np.uint8)
    for _ in range(reach):
        moved = False
        for i in like:                       # front-most first
            c = boxes[i][0]
            new = cv2.dilate(cur[i], k3).astype(bool) & like[i] & free[c]
            if new.any():
                owner[c][new] = i
                free[c][new] = False
                cur[i][new] = 1
                gained[i] = gained.get(i, 0) + int(new.sum())
                moved = True
        if not moved:
            break
    return gained


def take_front(owner, free, eligible, reach):
    """Step 2: what is left of the `free` pixels goes to the part in front.

    Front-most part first, each grows through the free pixels within `reach`
    of it, so a line that looks like neither of two parts goes whole to the
    one in front. `owner` is modified in place.
    Returns {index: pixels gained}."""
    gained = {}
    free = free & (owner < 0)
    if not free.any():
        return gained
    k3 = np.ones((3, 3), np.uint8)
    for i, (c, o) in _boxes(owner, free, eligible, reach).items():
        cur = o.astype(np.uint8)
        got = np.zeros(o.shape, bool)
        for _ in range(reach):
            new = cv2.dilate(cur, k3).astype(bool) & free[c]
            if not new.any():
                break
            got |= new
            cur[new] = 1
            free[c][new] = False
        if got.any():
            owner[c][got] = i
            gained[i] = int(got.sum())
    return gained


def assign(owner, free, eligible, reach, rgb=None, tol=12.0):
    """Hand the `free` pixels out to the parts next to them: take_own (when
    the picture `rgb` is given), then take_front. Returns {index: gained}."""
    gained = take_own(owner, free, eligible, reach, rgb, tol) if rgb is not None else {}
    for i, n in take_front(owner, free, eligible, reach).items():
        gained[i] = gained.get(i, 0) + n
    return gained


def absorb_small(owner, free, eligible, max_px):
    """Give each leftover island of `free` no larger than `max_px` to the
    eligible part it shares the longest border with. Returns
    ({index: pixels gained}, the islands left: [(area, x0, y0, x1, y1)])."""
    gained, left = {}, []
    free = free & (owner < 0)
    if not free.any():
        return gained, left
    n, labels, stats, _ = cv2.connectedComponentsWithStats(free.astype(np.uint8), connectivity=8)
    ok = np.zeros(owner.max() + 2, bool)
    ok[[i for i in eligible if i <= owner.max()]] = True
    H, W = owner.shape
    for j in range(1, n):
        x, y, w, h, area = stats[j]
        if area > max_px:
            left.append((int(area), int(x), int(y), int(x + w), int(y + h)))
            continue
        x0, y0, x1, y1 = max(0, x - 1), max(0, y - 1), min(W, x + w + 1), min(H, y + h + 1)
        isl = labels[y0:y1, x0:x1] == j
        ring = cv2.dilate(isl.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool) & ~isl
        nb = owner[y0:y1, x0:x1][ring]
        nb = nb[(nb >= 0) & ok[np.clip(nb, 0, None)]]
        if not len(nb):
            left.append((int(area), int(x), int(y), int(x + w), int(y + h)))
            continue
        i = int(np.bincount(nb).argmax())
        owner[y0:y1, x0:x1][isl] = i
        gained[i] = gained.get(i, 0) + int(area)
    left.sort(reverse=True)
    return gained, left
