"""
Pixel ownership + hidden-area fill from "peeled" pictures.

A peeled picture is the same character with some front layers taken away,
made by an image-edit model in the same pose (the base body without its
clothes, the skirt without its sash, the head without its hair...). Splitting
the peeled picture gives a part's shape and paint where the original picture
hides it. This tool merges that back into a split:

  ownership   every visible pixel goes to the front-most part (draw order),
              so a jacket no longer carries the sleeves drawn in front of it
  fill        for each part named in the plan
                hidden candidates = pixels owned by parts in front of it, and
                                    the character pixels no part owns (the
                                    outlines between parts) next to them
                added             = peeled mask AND hidden candidates
                part              = owned pixels + `added`, painted from the
                                    peel, with the picture's own pixels
                                    wherever they agree with it (peel_first)
              so the visible and hidden halves meet without a seam, and the
              outlines, strands and cast shadows of the parts in front drop
              out. A peel that disagrees with the picture over much of the
              part redrew it: then the picture is kept and only the seam band
              is cleaned. picture_first=True is the earlier merge (picture
              pixels kept everywhere, the peel pasted only where hidden).

Writes a copy of the body pass (schema 2) for evaluate.py and wiggle.py.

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

A step may instead be a rule-based fill with no peeled picture:
  {"hull": {"tag": "hair_back", "group": ["hair_back", "hair_front"],
            "close": 0.08, "colour": "interior" | "shadow" | "median",
            "mode": "close" | "convex", "below": "face"}}
fills the part inside the closed (or convex) outline of the group, behind the parts in
front of it, no higher than the top of `below`, with one flat colour: "interior" is
the group's deep shadow (what the Salena rig paints behind the head), "shadow" the
part's own darkest visible pixels.

Rigging-convention steps (autosplit_core/rigfill.py), applied after the fills:
  {"underlap": {"tag": "left leg", "into": ["torso"], "length": 0.6}}
      the part continues under the parts it joins, toward them, by a share of
      its thickness, coloured from its nearest own pixels;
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
import shutil

import numpy as np
from PIL import Image

try:
    import cv2
except ImportError:  # pragma: no cover
    cv2 = None

from . import ownership, peel, rigfill
from .parts import back_to_front, load_pass


# lower-body garments and what sits on them at the waist
LOWER_PARTS = peel.LOWER_WORDS + ("sash", "belt")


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


def keep_islands(add, P, A_area, min_share, reach=2):
    """Keep added islands that touch the part's own pixels (within `reach`
    pixels), or that are a large share of its peeled shape. A hidden area
    continues what is visible; a detached island is usually something the
    edit invented (a cuff left floating at the jacket's hem)."""
    n, labels, stats, _ = cv2.connectedComponentsWithStats(add.astype(np.uint8), connectivity=8)
    k = 2 * reach + 1
    near = cv2.dilate(P.astype(np.uint8), np.ones((k, k), np.uint8)).astype(bool)
    touching = set(np.unique(labels[near & add]).tolist())
    thr = min_share * A_area
    ok = [i for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= thr or i in touching]
    return np.isin(labels, ok) & add


def _drop_small(mask, min_px):
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    return np.isin(labels, [i for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= min_px])


def peel_first(src, paint, A, own, may, hidden=None, keep_de=13.0, edge_px=3, offset_share=0.2,
               reach=None, min_fidelity=0.85, rim_px=6):
    """A part built from its peel, with the picture's own pixels where they agree.

    The peeled picture shows the whole part in one piece, so it is the base:
    no seam where the visible part meets the hidden part, no outline or
    cast shadow of the parts in front, no strands of hair left on a face.
    The picture is sharper than the peel (the edits are made at ~1.5 MP), so
    its pixels come back wherever they show the same paint as the peel.

    All arrays are crops of one box:
      src    the picture (HxWx3)
      paint  the peeled picture, colour-mapped onto the picture (valid inside A)
      A      the part in the peeled picture
      own    the part's visible pixels (it is the front-most part there)
      may    where it may continue: pixels owned by parts in front of it, and
             character pixels no part owns (the outlines between parts)
      hidden the part's hidden pixels when the caller has chosen them
             (default: A & may)
      reach  replace the picture only this far from the parts in front (a
             share of the part's size), where their outlines, strands and
             shadows are; None: anywhere the peel disagrees
      rim_px how deep the peel's own outline round the part is cleaned
      min_fidelity  a peel that agrees with the picture on less than this
             share of the visible part redrew it (a cropped jacket turned
             into a vest): then the picture is kept, and only the band along
             the parts in front is re-coloured, from the part's own colours
    Returns (shape, rgb, w, fidelity): the part's shape, its colours, the
    picture's share (0..1) of each visible pixel, and the share of the
    visible part where the peel agreed with the picture."""
    S = own | ((A & may) if hidden is None else hidden)
    # close the hairline gaps the split leaves between parts, but only into
    # pixels the part may take
    S = cv2.morphologyEx(S.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8)).astype(bool)
    S = rigfill.main_islands(S & (own | may), 0.05)
    h, w_ = S.shape
    lab_src = cv2.cvtColor(src, cv2.COLOR_RGB2LAB).astype(np.float32)
    lab_pm = cv2.cvtColor(paint, cv2.COLOR_RGB2LAB).astype(np.float32)
    # the picture's local colour cast, carried a short way into the peel
    # (fitted only where the two agree, so cast shadows do not spread)
    d = lab_src - lab_pm
    agree = (own & A & (np.linalg.norm(d, axis=2) < 15)).astype(np.float32)
    sig = max(2.0, offset_share * max(h, w_))
    wgt = cv2.GaussianBlur(agree, (0, 0), sig)
    off = np.stack([cv2.GaussianBlur(d[..., c] * agree, (0, 0), sig) for c in range(3)], -1)
    off *= (np.clip(wgt / 0.05, 0, 1) / np.maximum(wgt, 1e-3))[..., None]
    lab_pc = lab_pm + off
    pc = cv2.cvtColor(np.clip(lab_pc, 0, 255).astype(np.uint8), cv2.COLOR_LAB2RGB)
    # keep the picture where it agrees with the peel (or where the peel shows
    # something else: a neckline cut wider), never in a thin band along the
    # parts in front (their outline and cast shadow); specks are cleaned and
    # the switch is softened over a couple of pixels
    k = 2 * edge_px + 1
    edge_front = own & cv2.dilate(may.astype(np.uint8), np.ones((k, k), np.uint8)).astype(bool)
    keep = own & ((np.linalg.norm(lab_src - lab_pc, axis=2) < keep_de) | ~A)
    both = own & A
    fidelity = float(keep[both].mean()) if both.any() else 1.0
    redrawn = fidelity < min_fidelity
    if redrawn:
        keep = own.copy()
    elif reach is not None and may.any():
        ys, xs = np.nonzero(S)
        size = max(ys.max() - ys.min(), xs.max() - xs.min()) + 1
        dist = cv2.distanceTransform((~may).astype(np.uint8), cv2.DIST_L2, 5)
        keep |= own & (dist > reach * size)
    keep = (cv2.medianBlur(keep.astype(np.uint8) * 255, 5) > 127) & own & ~edge_front
    min_px = max(30, int(0.002 * own.sum()))
    keep = _drop_small(keep, min_px)
    n, labels, stats, _ = cv2.connectedComponentsWithStats((own & ~keep).astype(np.uint8), connectivity=8)
    touch = set(np.unique(labels[edge_front]).tolist())
    keep |= np.isin(labels, [i for i in range(1, n)
                             if stats[i, cv2.CC_STAT_AREA] < min_px and i not in touch])
    # soften on the kept side, so a dropped pixel keeps none of the picture
    keep = cv2.erode(keep.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    w = cv2.GaussianBlur(keep.astype(np.float32), (0, 0), 1.0) * own
    w[own & ~A & ~edge_front] = 1.0
    if redrawn:
        # the peel redrew the part: the band along the parts in front takes
        # the part's own colour from just inside it, not the peel's
        inside = own & ~edge_front
        if inside.any() and edge_front.any():
            pc = pc.copy()
            pc[edge_front] = rigfill.nearest_colours(src, inside, edge_front, inset=1)
    rgb = (w[..., None] * src + (1 - w[..., None]) * pc).round().astype(np.uint8)
    # shape pixels the peel does not paint (closed gaps): nearest painted colour
    unpainted = S & ~A & (w < 0.5)
    if unpainted.any() and (S & ~unpainted).any():
        rgb[unpainted] = rigfill.nearest_colours(rgb, S & ~unpainted, unpainted, inset=2)
    # the peel's own outline round the part (an ink line, or a neighbour's
    # colour bled in) is not part of the layer: re-colour a thin band at the
    # edge from the colours just inside it where it is much different
    kb = 2 * rim_px + 1
    band = S & ~cv2.erode(S.astype(np.uint8), np.ones((kb, kb), np.uint8)).astype(bool) & (w < 0.5)
    inner = cv2.erode(S.astype(np.uint8), np.ones((kb + 2, kb + 2), np.uint8)).astype(bool)
    if band.any() and inner.sum() >= 0.2 * S.sum():
        cols = rigfill.nearest_colours(rgb, inner, band, inset=0)
        bad = np.linalg.norm(rgb_to_lab(rgb[band]) - rgb_to_lab(cols), axis=1) > 10
        bi = np.flatnonzero(band.ravel())[bad]
        rgb.reshape(-1, 3)[bi] = cols[bad]
    return S, rgb, w, fidelity


def feather(mask, rgb, sigma=0.7):
    """A soft edge for a hard-edged part: alpha from a sub-pixel blur of the
    shape (at least half inside it), the ring just outside painted from the
    nearest pixel inside. Returns (alpha 0..255, rgb)."""
    a = np.clip(cv2.GaussianBlur(mask.astype(np.float32), (0, 0), sigma), 0, 1)
    a[mask] = np.maximum(a[mask], 0.5)
    a[a < 0.02] = 0
    ring = (a > 0) & ~mask
    rgb = rgb.copy()
    if ring.any():
        rgb[ring] = rigfill.nearest_colours(rgb, mask, ring, inset=1)
    return (a * 255).round().astype(np.uint8), rgb


def merge(runs, source, plan, out, no_own=False, raw_colour=False, min_island=0.3,
          max_map_rmse=8.0, plan_name=None, log=print, picture_first=False, peel_opts=None):
    """Merge the peels and rules of `plan` into a copy of the body pass.

    runs        [body pass folder, facial pass folder]
    source      the picture that was split (path, or HxWx3 uint8 array)
    plan        plan steps (list) or a plan.json path
    out         folder for the filled body pass
    no_own      keep each part's full SAM 3 mask instead of the pixels it owns
    raw_colour  keep the peeled pictures' colours as they are
    min_island  keep an added island that does not touch the part when it is
                at least this share of the part's peeled shape
    max_map_rmse ignore a fitted colour map whose fit error (Lab) is above this
    picture_first the June-October behaviour: keep every visible pixel of the
                picture and paste the peel only where the part is hidden (seams
                where they meet, front parts' outlines and shadows left in).
                By default a peeled part is built from the peel, with the
                picture's pixels where they agree (peel_first)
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
    btf = [(p.tag, p.full_mask(W, H)) for p in order]
    owner, _ = ownership.owner_map(btf)
    vis = {n: owner == i for i, (n, _) in enumerate(btf)}
    silhouette = np.zeros((H, W), bool)
    for _, m in btf:
        silhouette |= m
    # visible character pixels the split gave to no part: a fill may claim them
    # (keeping their own colour) where its peeled shape covers them
    orphan = rigfill.picture_silhouette(src_rgb) & (owner < 0)
    names_idx = {n: i for i, (n, _) in enumerate(btf)}

    body_dir = runs[0]
    os.makedirs(out, exist_ok=True)
    for fn in os.listdir(body_dir):
        if fn.lower().endswith(".png") or fn == "parts_metadata.json":
            shutil.copy2(os.path.join(body_dir, fn), os.path.join(out, fn))
    with open(os.path.join(out, "parts_metadata.json"), encoding="utf-8") as f:
        meta = json.load(f)
    entries = {e["tag"]: e for e in meta["parts"]}

    # what each part gets added, from every plan step that names it
    added = {}
    shapes = {}   # each part's whole shape in the peeled pictures
    for step in plan:
        if "image" not in step:
            continue
        im = Image.open(step["image"]).convert("RGB")
        if im.size != (W, H):
            im = im.resize((W, H), Image.LANCZOS)
        img = np.asarray(im)
        gmap, grmse = None, None
        if (not raw_colour):
            anchor = silhouette
            if step.get("anchors"):
                anchor = np.zeros((H, W), bool)
                for t in step["anchors"]:
                    if t in vis:
                        anchor |= vis[t]
            gmap, grmse = fit_colour_map(img, src_rgb, anchor)
            log("colour map %-28s rmse %.1f" % (os.path.basename(step["image"]), grmse or -1))
        peeled = {}
        for p in load_pass(step["run"]):
            peeled.setdefault(p.tag, np.zeros((H, W), bool))
            peeled[p.tag] |= p.full_mask(W, H)
        for tag, sources in step["parts"].items():
            if tag not in entries:
                continue
            A = np.zeros((H, W), bool)
            for s in sources:
                if s in peeled:
                    A |= peeled[s]
            if not A.any():
                continue
            shapes.setdefault(tag, np.zeros((H, W), bool))
            shapes[tag] |= A
            P = vis[tag] if not no_own else next(p for p in order if p.tag == tag).full_mask(W, H)
            box = ownership.expand_box(ownership.bbox(A | P), 0.05, (H, W))
            region, front = ownership.hidden_candidates(btf, tag, box=box, owner=owner)
            bx0, by0, bx1, by1 = box
            if step.get("claim_unowned"):
                claim = np.zeros((H, W), bool)
                claim[by0:by1, bx0:bx1] = orphan[by0:by1, bx0:bx1]
                region = region | claim
            # a limb does not continue into its own hand or foot (the rigger
            # draws the leg over the foot, not the other way round)
            skip = [names_idx[t] for t in step.get("exclude", {}).get(tag, []) if t in names_idx]
            if skip:
                region &= ~np.isin(owner, skip)
            first = (not picture_first and not raw_colour and tag not in added
                     and step.get("colour") != "interior")
            if first:
                if peel._has(tag, peel.UPPER_WORDS) and not peel._has(tag, LOWER_PARTS):
                    # an upper garment does not continue down behind the
                    # skirt or the sash (an edit tends to redraw a cropped
                    # jacket as a long vest)
                    low = np.isin(owner, [names_idx[t] for t in names_idx if peel._has(t, LOWER_PARTS)])
                    region = region & ~(low & ~cv2.dilate(P.astype(np.uint8), np.ones((13, 13), np.uint8)).astype(bool))
                # hidden pixels: islands that reach the visible part across
                # the split's hairline gaps; then the character pixels no part
                # owns (the outlines between parts) next to them
                add = keep_islands(A & region & ~P, P, A.sum(), min_island, reach=4)
                near = cv2.dilate((P | add).astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
                orph = np.zeros((H, W), bool)
                orph[by0:by1, bx0:bx1] = orphan[by0:by1, bx0:bx1]
                add |= A & orph & near & ~P
                may = region | orph
            else:
                add = A & region & ~P
                if tag in added:
                    add &= ~added[tag]["mask"]
            if not add.any():
                continue
            if not first:
                add = keep_islands(add, P, A.sum(), min_island)
            rec = added.setdefault(tag, {"mask": np.zeros((H, W), bool),
                                         "rgb": np.zeros((H, W, 3), np.uint8), "behind": set(),
                                         "sources": []})
            px = img[add]
            how = "raw"
            if (not raw_colour):
                # candidates: raw, the picture-wide map, a map fitted on this
                # part, and a distribution match to the part's own visible
                # pixels; keep the one that best reproduces the part where both
                # pictures show it
                ref = P & A
                maps = {"raw": lambda q: q}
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
                elif step.get("colour") in maps:
                    how = step["colour"]
                elif "global" in maps:
                    how = "global"
                if step.get("colour") in maps:
                    how = step["colour"]
                if first:
                    # build the whole part from the peel (peel_first), in the box
                    c = (slice(by0, by1), slice(bx0, bx1))
                    Ac = A[c]
                    paint = img[c].copy()
                    paint[Ac] = maps[how](paint[Ac])
                    Sc, rgbc, wc, fid = peel_first(src_rgb[c], paint, Ac, P[c], may[c], hidden=add[c],
                                              **(peel_opts or {}))
                    shape = np.zeros((H, W), bool)
                    shape[c] = Sc
                    add = shape & ~P
                    rec["mask"] |= add
                    rec["rgb"][c][Sc] = rgbc[Sc]
                    rec["repaint"] = P.copy()
                    rec["claimed"] = rec.get("claimed", 0) + int((add & orphan).sum())
                    rec["picture_share"] = round(float((wc[P[c]] > 0.5).mean()) if P.any() else 0.0, 3)
                    rec["peel_fidelity"] = round(fid, 3)
                    rec.setdefault("colour", []).append(how + "+peel_first")
                    rec["behind"] |= set(front)
                    rec["sources"].append(os.path.basename(step["image"]))
                    continue
                px = maps[how](px)
            if step.get("colour") == "interior":
                # a part behind the head / body: one flat deep-shadow colour
                idx = [names_idx[t] for t in step.get("interior_of", [tag]) if t in names_idx]
                px = np.repeat(rigfill.interior_colour(src_rgb[np.isin(owner, idx)])[None], len(px), 0)
                how = "interior"
            rec["mask"] |= add
            rec["rgb"][add] = px
            seen = add & orphan                          # visible: keep the picture's paint
            rec["rgb"][seen] = src_rgb[seen]
            rec["claimed"] = rec.get("claimed", 0) + int(seen.sum())
            rec.setdefault("colour", []).append(how)
            rec["behind"] |= set(front)
            rec["sources"].append(os.path.basename(step["image"]))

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
        P = vis[tag]
        region, front = ownership.hidden_candidates(btf, tag, box=(x0, y0, x1, y1), owner=owner)
        add = closed & region & ~P
        if tag in added:
            add &= ~added[tag]["mask"]
        if not add.any() or P.sum() < 50:
            continue
        if h.get("below") in names_idx:
            # back hair hangs from the scalp: nothing above the top of the head
            head = vis[h["below"]] | (added[h["below"]]["mask"] if h["below"] in added else False)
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
        rec = added.setdefault(tag, {"mask": np.zeros((H, W), bool),
                                     "rgb": np.zeros((H, W, 3), np.uint8), "behind": set(),
                                     "sources": []})
        rec["mask"] |= add
        rec["rgb"][add] = rgb
        rec["behind"] |= set(front)
        rec["sources"].append("hull:" + "+".join(h.get("group", [tag])))
        rec.setdefault("colour", []).append("flat-" + h.get("colour", "shadow"))

    # ---- rigging conventions: underlaps and back panels --------------------
    paint = {}

    def part_paint(tag):
        """(filled mask, colours) of a body part after the fills so far."""
        if tag not in paint:
            p = next(q for q in order if q.tag == tag)
            rgb = np.zeros((H, W, 3), np.uint8)
            pm = np.zeros((H, W), bool)
            p.paint_onto(rgb, pm)
            m = (pm if no_own else vis[tag]).copy()
            rec = added.get(tag)
            if rec is not None:
                rgb[rec["mask"]] = rec["rgb"][rec["mask"]]
                if rec.get("repaint") is not None:
                    rgb[rec["repaint"]] = rec["rgb"][rec["repaint"]]
                m |= rec["mask"]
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
        region = np.isin(owner, under) & cv2.dilate(face.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
        if region.sum() < 20:
            continue
        x0, y0, x1, y1 = ownership.expand_box(ownership.bbox(region), 0.1, (H, W))
        known = face[y0:y1, x0:x1] & ~region[y0:y1, x0:x1]
        crop = rgb[y0:y1, x0:x1].copy()
        crop[~known] = 0
        hole = (~known & (region[y0:y1, x0:x1] | ~face[y0:y1, x0:x1])).astype(np.uint8)
        filled = cv2.inpaint(np.ascontiguousarray(crop), hole, 7, cv2.INPAINT_TELEA)
        r = region[y0:y1, x0:x1]
        rec = added.setdefault(tag, {"mask": np.zeros((H, W), bool),
                                     "rgb": np.zeros((H, W, 3), np.uint8), "behind": set(),
                                     "sources": []})
        rec["mask"][y0:y1, x0:x1] |= r
        rec["rgb"][y0:y1, x0:x1][r] = filled[r]
        rec["sources"].append("skin_under:" + "+".join(t for t in su.get("features", []) if t in names_idx))
        rec.setdefault("colour", []).append("inpaint")
        paint.pop(tag, None)

    for step in plan:
        if "underlap" not in step:
            continue
        u = step["underlap"]
        tag = u["tag"]
        into = [t for t in u.get("into", []) if t in entries]
        if tag not in entries or not into:
            continue
        child, rgb = part_paint(tag)
        parent = np.zeros((H, W), bool)
        for t in into:
            parent |= part_paint(t)[0]
        allowed, front = ownership.hidden_candidates(btf, tag, box=(0, 0, W, H), owner=owner)
        stub = rigfill.underlap(child, parent, allowed, float(u.get("length", 0.5)))
        if stub.sum() < 50:
            continue
        cols = rigfill.nearest_colours(rgb, child, stub)
        rec = added.setdefault(tag, {"mask": np.zeros((H, W), bool),
                                     "rgb": np.zeros((H, W, 3), np.uint8), "behind": set(),
                                     "sources": []})
        rec["mask"] |= stub
        rec["rgb"][stub] = cols
        rec["behind"] |= set(into)
        rec["sources"].append("underlap:" + "+".join(into))
        rec.setdefault("colour", []).append("nearest")
        paint.pop(tag, None)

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
            own |= vis[t]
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
        own_px = src_rgb[own] if own.any() else src_rgb[g]
        new_parts.append({"tag": b.get("tag", ofs[0] + " back"), "of": "+".join(ofs), "mask": panel,
                          "rgb": rigfill.interior_colour(own_px), "hair": is_hair})
    # back hair made here goes to the very back, garment backs just in front of it
    new_parts.sort(key=lambda q: not q["hair"])

    report = []
    for p in order:
        if p.facial or p.tag not in entries:
            continue
        tag = p.tag
        full = p.full_mask(W, H)
        own = full if no_own else vis[tag]
        rec = added.get(tag)
        if rec is None and (own == full).all():
            continue  # untouched
        rgb = np.zeros((H, W, 3), np.uint8)
        pm = np.zeros((H, W), bool)
        p.paint_onto(rgb, pm)
        m = own.copy()
        canvas = np.zeros((H, W, 4), np.uint8)
        canvas[own, :3] = rgb[own]
        canvas[own, 3] = 255
        n_add = 0
        if rec is not None:
            add = rec["mask"] & ~own
            canvas[add, :3] = rec["rgb"][add]
            canvas[add, 3] = 255
            if rec.get("repaint") is not None:
                rp = rec["repaint"] & own
                canvas[rp, :3] = rec["rgb"][rp]
            m |= add
            n_add = int(add.sum())
        e = entries[tag]
        if not m.any():
            e["flags"] = sorted(set(e.get("flags", [])) | {"fully_covered"})
            report.append((tag, int(full.sum() - own.sum()), 0, []))
            continue
        if rec is not None and rec.get("repaint") is not None:
            # a part built from its peel gets a soft edge like the split's parts
            fb = ownership.expand_box(ownership.bbox(m), 0.02, (H, W))
            c = (slice(fb[1], fb[3]), slice(fb[0], fb[2]))
            a, frgb = feather(m[c], canvas[c][..., :3])
            canvas[c][..., :3] = frgb
            canvas[c][..., 3] = a
            m = canvas[..., 3] > 0
        bx0, by0, bx1, by1 = ownership.bbox(m)
        Image.fromarray(canvas[by0:by1, bx0:bx1]).save(os.path.join(out, e["file"]))
        e["xyxy"] = [bx0, by0, bx1, by1]
        e["xyxy_full"] = [bx0, by0, bx1, by1]
        e["area_px"] = int(m.sum())
        flags = set(e.get("flags", []))
        if own.sum() < full.sum():
            flags.add("owned")
        if n_add:
            flags.add("filled")
            e["fill"] = {"added_px": n_add, "behind": sorted(rec["behind"]),
                         "sources": rec["sources"], "colour": rec.get("colour", []),
                         "claimed_unowned_px": rec.get("claimed", 0)}
            if "picture_share" in rec:
                e["fill"]["picture_share"] = rec["picture_share"]
                e["fill"]["peel_fidelity"] = rec["peel_fidelity"]
        e["flags"] = sorted(flags)
        report.append((tag, int(full.sum() - own.sum()), n_add, sorted(rec["behind"]) if rec else []))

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

    meta["fill"] = {"plan": plan_name, "owned": not no_own,
                    "colour_match": not raw_colour,
                    "mode": "picture_first" if (picture_first or raw_colour) else "peel_first"}
    with open(os.path.join(out, "parts_metadata.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    log("%-16s %9s %9s  behind" % ("part", "-owned", "+filled"))
    for tag, lost, n, front in report:
        log("%-16s %9d %9d  %s" % (tag, lost, n, ", ".join(front) or "-"))
    log("filled pass -> %s" % out)
    return report

