"""
The part list: plain labels and group lines.

One label per line asks SAM 3 for that part. A group line makes ONE part out
of several labels:

    waist wrap = red sash + leather belt
    left leg armor = left leg armor + left knee wrap
    dress = loincloth + braided border - tan skirt

A rigger's part is often several things a text prompt finds one at a time (a
sash and the belt on it, a garment and its trim). Each label on the right is
segmented like any other line, left/right pairs included; the pieces after a
"+" are joined under the name on the left, and what a piece after a "-" covers
is cut away (a prompt that finds the dress's front panel together with the
skirt under it, minus the skirt). The operators need a space on both sides, so
"t-shirt" stays one label. The name itself is not a prompt unless it is
repeated on the right. A piece may also be a name the split derives from
another line (hair_front, hair_back, hand_left ...), or the piece of another
part: a label that is only ever cut away does not become a part of its own.

Pure Python + numpy (OpenCV for the clean-up after a cut), so it can be tested
without ComfyUI.
"""
import re

import numpy as np

try:
    import cv2
except ImportError:  # pragma: no cover
    cv2 = None

_OPS = re.compile(r"\s+([+-])\s+")
CUT_SLIVER = 7     # what a cut leaves along its edge, thinner than twice this, is no part (px at 3200)
ISLAND = 0.02      # a separate bit of a piece under this share of the piece's largest bit is noise (as masks.clean has it)
OWN_LIKE = 0.6     # a patch both masks cover is the part's when this share of it is in the part's colours ...
OWN_LEAD = 0.2     # ... and that is this much more than what is in the cut's


def _rims_off(out, gone):
    """`out` (a mask after a cut) without the thin rims left hanging along
    what the cut took (`gone`)."""
    r = int(round(CUT_SLIVER * max(out.shape) / 3200.0))
    if cv2 is None or r < 2 or not out.any() or not gone.any():
        return out                          # (a picture too small for a rim to be told from a part)
    disc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    thick = cv2.morphologyEx(out.astype(np.uint8), cv2.MORPH_OPEN, disc).astype(bool)
    near = cv2.dilate(gone.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (4 * r + 1, 4 * r + 1))).astype(bool)
    return out & (thick | ~near)


def _own_patches(rgb, both, mine, theirs):
    """The patches of `both` (what the part's mask and the cut's mask both
    cover) that are the part's after all. The prompt for the skirt's cloth
    also takes streaks of the cream panel that lies on it; cut away with the
    cloth, they would be holes in the panel.

    Each separate patch is judged whole, by what it is made of: it stays with
    the part when it is in the colours the part has where it is alone
    (`mine`), and not in the colours of the cut: where the cut is alone
    (`theirs`) and in the patches that are plainly not the part's. With
    nothing to tell the cut's colours from, colour says nothing and the cut
    takes it all."""
    from .extras import explained
    none = np.zeros_like(both)
    r = max(2, int(round(CUT_SLIVER * max(both.shape) / 3200.0)))
    disc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    solid = cv2.morphologyEx(mine.astype(np.uint8), cv2.MORPH_OPEN, disc).astype(bool)   # not the rims along the cut
    if both.sum() < 50 or solid.sum() < 500:
        return none
    part_px = rgb[solid]
    n, lab, st, _ = cv2.connectedComponentsWithStats(both.astype(np.uint8), connectivity=8)
    like, px = {}, {}
    for j in range(1, n):
        x, y, w, h = (int(v) for v in st[j, :4])
        px[j] = rgb[y:y + h, x:x + w][lab[y:y + h, x:x + w] == j]
        like[j] = explained(px[j], part_px)
    cut_px = [px[j] for j in like if like[j] < OWN_LIKE]
    if theirs.any():
        cut_px.append(rgb[theirs])
    if sum(len(q) for q in cut_px) < 200:
        return none
    cut_px = np.concatenate(cut_px)
    keep = [j for j in like if like[j] >= OWN_LIKE and like[j] >= explained(px[j], cut_px) + OWN_LEAD]
    return np.isin(lab, keep) if keep else none


def _cut(mask, cut, rgb=None):
    """(`mask` without what `cut` covers, the patches both cover that stayed
    with the mask). See cut_away."""
    both = mask & cut
    own = np.zeros_like(mask)
    if not both.any():
        return mask & ~cut, own
    if rgb is not None and cv2 is not None:
        own = _own_patches(rgb, both, mask & ~cut, cut & ~mask)
    gone = both & ~own
    return _rims_off(mask & ~gone, gone), own


def cut_away(mask, cut, rgb=None):
    """`mask` without what `cut` covers.

    With the picture (`rgb`, HxWx3 uint8), a patch both masks cover stays
    with the part when it is made of what the part is made of and not of what
    the cut is (see _own_patches).

    Without the thin rims the cut leaves hanging on along its edge: two masks
    never follow the same edge to the pixel, so "loincloth - tan skirt" keeps
    the skirt's fur hem as a line a few pixels wide. That is the two masks
    disagreeing, not a piece of the dress. The rims are left to no part: the
    fill gives a strip nobody owns back to the part it belongs to."""
    return _cut(mask, cut, rgb)[0]


def join_pieces(pieces, cuts=(), rgb=None):
    """One mask out of a group line's pieces (HxW bool each), less its cuts.

    Each piece is taken on its own terms. Noise is judged within the label
    that found it: a tassel is a speck next to a whole dress, not next to the
    braids it hangs from, and it was the braids' prompt that found it. The
    same goes for the crumbs a cut leaves of a piece.

    Returns (mask, taken): `taken` is what the cuts took. A hole filled in
    the part later must not give that back."""
    from .masks import drop_islands
    out = np.zeros_like(np.asarray(pieces[0], bool))
    for m in pieces:
        m = drop_islands(np.asarray(m, bool), ISLAND)
        cut_here = False
        for c in cuts:
            if (m & c).any():
                m, cut_here = _cut(m, np.asarray(c, bool), rgb)[0], True
        out |= drop_islands(m, ISLAND) if cut_here else m
    taken = np.zeros_like(out)
    for c in cuts:
        taken |= np.asarray(c, bool) & ~out
    return out, taken


def parse_part_list(text, derived=()):
    """Read the node's part_labels text.

    Returns (labels, groups, cuts):
      labels  what to segment, in order, each once (group pieces included)
      groups  {part name: [pieces joined]} in the order written
      cuts    {part name: [pieces cut away]}
    `derived` are names the split makes itself from other labels: a piece with
    such a name is looked up after the split, not sent as a prompt."""
    derived = {d.lower() for d in derived}
    labels, groups, cuts, seen = [], {}, {}, set()

    def want(label):
        k = label.lower()
        if k not in seen and k not in derived:
            seen.add(k)
            labels.append(label)

    for line in (text or "").split("\n"):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if "=" not in line:
            want(line)
            continue
        name, _, right = line.partition("=")
        name = name.strip()
        toks = _OPS.split(" " + right.strip() + " ")
        plus, minus, op = [], [], "+"
        for i, tok in enumerate(toks):
            tok = tok.strip()
            if i % 2:
                op = tok
            elif tok:
                (plus if op == "+" else minus).append(tok)
        if not name or not plus:
            if name:
                want(name)
            continue
        have = groups.setdefault(name, [])
        for p in plus:
            if p.lower() not in [h.lower() for h in have]:
                have.append(p)
            want(p)
        for p in minus:
            if p.lower() not in [h.lower() for h in cuts.setdefault(name, [])]:
                cuts[name].append(p)
            want(p)
    return labels, groups, cuts


def line(name, pieces, cut=()):
    """The group line for a part: 'dress = loincloth + braided border - tan skirt'."""
    return "%s = %s%s" % (name, " + ".join(pieces), "".join(" - " + c for c in cut))


def _only_cut(groups, cuts, plain):
    """Labels that are cut away somewhere and are neither a line of their own
    nor a joined piece: they do not become parts."""
    joined = {p.lower() for ps in groups.values() for p in ps}
    return {c.lower() for cs in cuts.values() for c in cs} - joined - {p.lower() for p in plain}


def part_names(labels, groups, cuts=None, plain=()):
    """The parts the list asks for: the groups, and the labels that are not a
    piece of one. `plain` are the labels written on a line of their own."""
    cuts = cuts or {}
    joined = {p.lower() for ps in groups.values() for p in ps}
    skip = _only_cut(groups, cuts, plain)
    out, done = [], set()
    for lab in labels:
        k = lab.lower()
        if k in skip:
            continue
        name = next((g for g, ps in groups.items() if k in [p.lower() for p in ps]), None) if k in joined else lab
        if name.lower() not in done:
            done.add(name.lower())
            out.append(name)
    for g in groups:
        if g.lower() not in done:
            out.append(g)
    return out


def plain_lines(text):
    """The labels written on a line of their own."""
    return [ln.strip() for ln in (text or "").split("\n")
            if ln.strip() and not ln.strip().startswith("#") and "=" not in ln]


def merge_groups(items, groups, cuts=None, plain=(), rgb=None):
    """Join the split's pieces into the grouped parts. `rgb`: the picture
    (HxWx3 uint8), for telling what a cut should leave (see cut_away).

    items   the split's parts: dicts with name, mask (HxW bool or None),
            score, prompt, n_inst, lr_source, flags, source
    Returns (items, notes): each group's joined pieces replaced by one item at
    the place of its first piece, with "group": [{label, found, score,
    area_px, cut?}] and "cut_mask" (what its cuts took, or None; see
    join_pieces); notes are lines for the report. A piece two groups join
    goes to the first; a label that is only cut away is dropped."""
    cuts = cuts or {}
    if not groups:
        return items, []
    by = {it["name"].lower(): it for it in items}
    taken_names, notes, made, owner = set(), [], {}, {}
    for name, pieces in groups.items():
        mask, taken, found, rows, flags, got, cut_masks = None, None, [], [], [], [], []
        for p in pieces:
            it = by.get(p.lower())
            if it is None or p.lower() in taken_names:
                rows.append({"label": p, "found": False, "score": 0.0, "area_px": 0})
                if it is not None:
                    notes.append("  WARN  '%s' -- '%s' is already part of '%s'" % (name, p, owner[p.lower()]))
                continue
            taken_names.add(p.lower())
            owner[p.lower()] = name
            if it["mask"] is None:
                rows.append({"label": p, "found": False, "score": 0.0, "area_px": 0})
                continue
            m = np.asarray(it["mask"], bool)
            got.append(m)
            found.append(it)
            rows.append({"label": p, "found": True, "score": round(float(it.get("score") or 0.0), 4),
                         "area_px": int(m.sum())})
            for f in it.get("flags") or []:
                if f not in flags:
                    flags.append(f)
        whole = None
        for m in got:
            whole = m.copy() if whole is None else (whole | m)
        for c in cuts.get(name, []):
            it = by.get(c.lower())
            ok = it is not None and it["mask"] is not None
            cut_px = 0
            if ok and whole is not None:
                m = np.asarray(it["mask"], bool)
                cut_px = int((whole & m).sum())
                cut_masks.append(m)
            rows.append({"label": c, "found": bool(ok), "score": round(float(it.get("score") or 0.0), 4) if ok else 0.0,
                         "area_px": cut_px, "cut": True})
        if got:
            mask, taken = join_pieces(got, cut_masks, rgb)
            if not cut_masks:
                taken = None
        if mask is not None and not mask.any():
            mask = None
        lost = [r["label"] for r in rows if not r["found"]]
        if found and lost:
            flags.append("group_piece_missing")
        if mask is None:
            flags.append("not_detected")
        made[name] = {
            "name": name, "mask": mask, "source": name,
            "score": float(np.mean([it.get("score") or 0.0 for it in found])) if found else 0.0,
            "prompt": " + ".join(str(it.get("prompt") or it["name"]) for it in found) or None,
            "n_inst": int(sum(it.get("n_inst") or 0 for it in found)),
            "lr_source": next((it.get("lr_source") for it in found if it.get("lr_source")), None),
            "flags": flags, "group": rows, "cut_mask": taken,
        }
        notes.append("  GROUP '%s' = %s" % (name, "".join(
            "%s%s (%s)" % ((" - " if r.get("cut") else " + ") if i else "", r["label"],
                           "%.2f" % r["score"] if r["found"] else "not found") for i, r in enumerate(rows))))
    drop = _only_cut(groups, cuts, plain)
    out, placed = [], set()
    for it in items:
        k = it["name"].lower()
        if k in taken_names:
            g = owner[k]
            if g not in placed:
                placed.add(g)
                out.append(made[g])
            continue
        if k in drop:
            continue
        out.append(it)
    for name in groups:
        if name not in placed:
            out.append(made[name])
    return out, notes
