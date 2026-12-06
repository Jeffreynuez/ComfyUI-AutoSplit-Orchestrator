"""
Pieces of the character no label asked for.

A split only finds what its labels name. A belt pouch, a neck between a
scarf and a tunic, a strap: when nothing asked for them they belong to no
part, and the rig comes out with a hole there. The fill turns each such
region into a part of its own:

  name    after the part it shares the longest border with: "belt extra 1";
  order   from the depth map where the two meet: in front of the neighbours
          it is nearer than, behind the ones it is farther than. Without a
          depth map, or when depth does not say: bare skin showing between
          clothes goes behind them, anything else directly in front of the
          neighbour it touches most. What is not skin and lies mostly against
          bare body is worn (a braided strap, a glove): it goes in front of
          every bare body part it touches, so a strap that crosses the chest
          and an arm is in front of both.

Small regions are not worth a part; gaps.absorb_small gives them to the part
round them first.

numpy + OpenCV.
"""
import numpy as np

try:
    import cv2
except ImportError:  # pragma: no cover
    cv2 = None


def find(owner, free, takers, min_px, reach=3):
    """The regions of `free` (character pixels no part owns) of `min_px` or
    more, largest first.

    owner   owner map (index into the back-to-front part list, -1 = none)
    takers  bool per part index: the parts that count as neighbours
    Returns [{"mask": HxW bool, "box": (x0, y0, x1, y1), "area": px,
              "touches": {index: border px}}]."""
    free = free & (owner < 0)
    out = []
    if not free.any():
        return out
    n, labels, stats, _ = cv2.connectedComponentsWithStats(free.astype(np.uint8), connectivity=8)
    H, W = owner.shape
    k = 2 * reach + 1
    for j in range(1, n):
        x, y, w, h, area = (int(v) for v in stats[j])
        if area < min_px:
            continue
        x0, y0, x1, y1 = max(0, x - reach), max(0, y - reach), min(W, x + w + reach), min(H, y + h + reach)
        isl = labels[y0:y1, x0:x1] == j
        ring = cv2.dilate(isl.astype(np.uint8), np.ones((k, k), np.uint8)).astype(bool) & ~isl
        nb = owner[y0:y1, x0:x1][ring]
        nb = nb[nb >= 0]
        nb = nb[takers[nb]]
        ids, cnt = np.unique(nb, return_counts=True)
        mask = np.zeros((H, W), bool)
        mask[y0:y1, x0:x1] = isl
        out.append({"mask": mask, "box": (x, y, x + w, y + h), "area": area,
                    "touches": {int(i): int(c) for i, c in zip(ids, cnt)}})
    out.sort(key=lambda e: -e["area"])
    return out


def explained(piece_rgb, part_rgb, present=0.002):
    """Share of a piece's pixels in colours the part has (each at least
    `present` of the part's pixels): a bead and a tassel at the end of a
    strap are made of what the rest of the harness is made of, a pouch on a
    skirt is not. Colours are compared in coarse Lab bins. 0..1."""
    if cv2 is None or len(piece_rgb) == 0 or len(part_rgb) < 50:
        return 0.0
    return float((colour_hist(part_rgb)[colour_bins(piece_rgb)] >= present).mean())


N_BINS = 8 * 484


def colour_bins(rgb_pixels):
    """A coarse Lab bin per pixel (8 of lightness, 22 x 22 of colour)."""
    lab = cv2.cvtColor(np.asarray(rgb_pixels).reshape(-1, 1, 3).astype(np.uint8), cv2.COLOR_RGB2LAB).reshape(-1, 3).astype(np.int32)
    return (lab[:, 0] // 32) * 484 + (lab[:, 1] // 12) * 22 + lab[:, 2] // 12


def colour_hist(rgb_pixels):
    """Share of the pixels in each bin of colour_bins."""
    hist = np.bincount(colour_bins(rgb_pixels), minlength=N_BINS).astype(np.float64)
    return hist / max(1.0, hist.sum())


def depth_votes(piece, owner, near, band=8, min_share=0.1, decide=0.25):
    """Which neighbours the piece is in front of and behind, read off the
    depth map where they meet.

    near   HxW map, higher = closer (masks.nearness)
    For every neighbour with a real share of the border, the piece's median
    nearness in a band along the contact is compared with the neighbour's
    (the same measure the draw-order code uses: the difference over 8% of
    the map's range, in -1..1).
    Returns (in_front_of, behind): lists of part indices."""
    front, behind = [], []
    if near is None or not piece["touches"]:
        return front, behind
    x0, y0, x1, y1 = piece["box"]
    H, W = owner.shape
    pad = 2 * band + 2
    c = (slice(max(0, y0 - pad), min(H, y1 + pad)), slice(max(0, x0 - pad), min(W, x1 + pad)))
    E, own_c, nm = piece["mask"][c], owner[c], near[c]
    span = float(near.max() - near.min()) or 1.0
    k = 2 * band + 1
    ker = np.ones((k, k), np.uint8)
    by_piece = cv2.dilate(E.astype(np.uint8), ker).astype(bool)
    total = float(sum(piece["touches"].values()))
    for j, border in piece["touches"].items():
        if border < max(8, min_share * total):
            continue
        part = own_c == j
        zone_p = part & by_piece                               # the neighbour, along the contact
        zone_e = E & cv2.dilate(zone_p.astype(np.uint8), ker).astype(bool)
        if zone_p.sum() < 10 or zone_e.sum() < 10:
            continue
        v = float(np.clip((np.median(nm[zone_e]) - np.median(nm[zone_p])) / (0.08 * span), -1, 1))
        if v > decide:
            front.append(j)
        elif v < -decide:
            behind.append(j)
    return front, behind


def position(piece, in_front_of, behind, under=(), worn_on=()):
    """Where the piece goes in the draw order: ("after" | "before", index of
    a neighbour, how it was decided: "depth" | "worn" | "skin" | "border").

    It must come after every part it is in front of and before every part it
    is behind. `worn_on`: the bare body parts a piece that is not skin lies
    on; it is in front of each of them unless depth says otherwise. When
    depth says nothing, or contradicts itself:
      - bare skin showing between clothes goes behind them (`under`: the
        clothing neighbours of a piece that looks like skin);
      - anything else goes directly in front of the neighbour it touches
        most (or directly behind it, when depth says so of that neighbour)."""
    if not piece["touches"]:
        return None
    main = max(piece["touches"], key=piece["touches"].get)
    worn = [j for j in worn_on if j not in behind]
    lo_d = max(in_front_of) if in_front_of else None
    lo = max(list(in_front_of) + worn) if (in_front_of or worn) else None
    hi = min(behind) if behind else None
    if lo is not None and (hi is None or lo < hi):
        return "after", lo, ("depth" if lo == lo_d else "worn")
    if hi is not None and lo is None:
        return "before", hi, "depth"
    if main in behind:
        return "before", main, "depth"
    if main in in_front_of:
        return "after", main, "depth"
    if under:
        return "before", min(under), "skin"
    return "after", main, "border"
