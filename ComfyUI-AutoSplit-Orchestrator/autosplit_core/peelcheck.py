"""
Check an edit before its peel is merged.

A peel is only worth merging when the edit did what it was asked: the front
layer gone, everything else where it was. An edit model does not always
oblige. It leaves the layer on, redraws the part in another shape, moves an
arm, or draws a garment the split then knows by another name ("under shirt"
comes back as a "tank top"). The fill used to merge whatever came back. This
module measures each edit against the split it was planned from, so the fill
node can accept it, make it again with another seed, or leave it out.

For every part an edit is meant to uncover (a target):

  shape      which of the peel's shapes is this part. The ones its labels
             found, when they sit on the part; otherwise any shape that does,
             whatever it is called (found by position).
  recall     share of the part's visible pixels the shape covers. Low: the
             shape is another part, or the part moved.
  spill      share of the shape lying where the part cannot be: on the
             background, or on visible pixels of parts drawn behind it.
  fidelity   share of the part's visible pixels the edit left as they were.
             Low: the edit redrew the part, so what it shows of the hidden
             area may not join what is visible.
  removed    share of the area where the removed parts hide the part, next
             to it, that the edit changed. Low: the layer is still there.
  uncovered  share of that area the shape now covers: what the peel adds.

and for the edit as a whole:

  pose       share of the pixels that had no reason to change (the visible
             pixels of the parts that were not removed) that are unchanged.

Colours are compared after the edit's overall colour shift is taken out (edit
models drift a little in tone), so a pixel counts as changed only when its
content did.

A target fails when there is no shape for it, recall is low, spill is high, or
the layer is still there while the shape runs on under it (it then shows the
layer, not the part): it is left out of the merge. An edit is worth making
again when a target fails or was redrawn, its front layer is still there, or
the pose moved. Of the attempts the best is kept for each part.

An edit often takes off some of the layers it was asked to and leaves one on
(the belt and the pouch go, the braided harness over the skirt stays). Each
removed part is therefore looked at by itself: one that still covers the
target unchanged is named in the target's `kept`, and the merge takes nothing
from under it (what the edit shows there is that part, not the target).

numpy + OpenCV.
"""
import numpy as np

try:
    import cv2
except ImportError:  # pragma: no cover
    cv2 = None

from . import ownership, peel

MIN_RECALL = 0.6       # below: not this part
MAX_SPILL = 0.5        # above: not this part's shape
POS_MAX_SPILL = 0.35   # a shape found by position has to fit better than one found by label
MIN_FIDELITY = 0.75    # below: the edit redrew the part (a skirt that lost its fur hem keeps 64%)
MIN_REMOVED = 0.3      # below: the front layer is still there
SHOWS_UNDER = 0.15     # a shape covering this much of what was hidden shows something under the layer
MIN_POSE = 0.6         # below: the rest of the picture moved
KEPT_SHARE = 0.1       # a removed part hiding this share of a target's zone is judged by itself
SAME_DE = 15.0         # Lab distance up to which a pixel counts as unchanged
GONE_DE = 20.0         # ... and from which it counts as changed


def _lab(rgb):
    return cv2.cvtColor(np.ascontiguousarray(rgb[..., :3]).astype(np.uint8), cv2.COLOR_RGB2LAB).astype(np.float32)


def changed_map(src_rgb, edit_rgb, still=None):
    """Lab distance between the picture and the edit, per pixel. With `still`
    (pixels that had no reason to change) the edit's overall colour shift is
    fitted there and taken out first."""
    if still is not None and still.sum() >= 500:
        from .fillmerge import apply_colour_map, fit_colour_map
        M, rmse = fit_colour_map(edit_rgb, src_rgb, still)
        if M is not None:
            h, w = edit_rgb.shape[:2]
            edit_rgb = apply_colour_map(edit_rgb[..., :3].reshape(-1, 3), M).reshape(h, w, 3)
    return np.linalg.norm(_lab(src_rgb) - _lab(edit_rgb), axis=2)


def _zone(btf, owner, tag, P, removes_mask, touch_frac=0.04):
    """Where the removed parts hide the part, close to what is visible of it."""
    region, _ = ownership.hidden_candidates(btf, tag, owner=owner)
    zone = region & removes_mask
    if not zone.any() or not P.any():
        return zone
    b = ownership.bbox(P)
    r = max(9, int(touch_frac * np.hypot(b[2] - b[0], b[3] - b[1])))
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    return zone & cv2.dilate(P.astype(np.uint8), k).astype(bool)


def measure(shape, P, cannot, zone, de):
    """How a peeled shape sits on a part.

    shape   HxW bool, the shape in the peel
    P       the part's visible pixels in the picture
    cannot  where the part cannot be (background, visible parts behind it)
    zone    where the removed parts hide it (see _zone)
    de      changed_map(picture, edit)"""
    n = int(shape.sum())
    if n == 0:
        return {"px": 0, "recall": 0.0, "spill": 1.0, "fidelity": 0.0, "uncovered": 0.0, "removed": None}
    both = shape & P
    return {
        "px": n,
        "recall": float(both.sum() / max(1, int(P.sum()))) if P.any() else None,
        "spill": float((shape & cannot).sum() / n),
        "fidelity": float((de[both] < SAME_DE).mean()) if both.any() else None,
        "uncovered": float((shape & zone).sum() / zone.sum()) if zone.any() else None,
        "removed": float((de[zone] > GONE_DE).mean()) if zone.any() else None,
    }


def _fits(m, max_spill=MAX_SPILL):
    return m["px"] > 0 and (m["recall"] is None or m["recall"] >= MIN_RECALL) and m["spill"] <= max_spill


def check(job, btf, owner, src_rgb, edit_rgb, peeled, silhouette, new_parts=()):
    """Measure one edit.

    job        the peel job (autosplit_core.peel.plan): parts {tag: [labels]},
               removes [tags], anchors [tags]
    btf        [(tag, full mask)] back to front; owner: ownership.owner_map
    peeled     {label: HxW bool}: what the split of the edit found
    new_parts  targets the split does not have (a torso built from the edit)
    Returns {"targets": {tag: {px, recall, spill, fidelity, removed,
             uncovered, labels, by, ok, redo, why, quality}},
             "pose", "moved", "ok", "redo", "score", "problems": [str]}:
      ok     at least one target can be merged
      redo   worth making the edit again with another seed"""
    idx = {n: i for i, (n, _) in enumerate(btf)}
    facial = {n for n in idx if peel.category(n) == "facial"}
    # the visible pixels of the parts that were not removed (the job's
    # anchors, when it names them): they had no reason to change
    gone = set(job.get("removes", []))
    still = np.zeros(owner.shape, bool)
    for t in (job.get("anchors") or [n for n, _ in btf if n not in gone]):
        if t in idx:
            still |= owner == idx[t]
    de = changed_map(src_rgb, edit_rgb, still)
    removes_mask = np.zeros(owner.shape, bool)
    for t in gone:
        if t in idx:
            removes_mask |= owner == idx[t]
    if not gone:
        removes_mask = owner >= 0
    # what stayed in front: a part cannot show through it (the features of a
    # face sit on it and do not count)
    stayed = (owner >= 0) & ~removes_mask & ~np.isin(owner, [idx[n] for n in facial])
    # labels the job gives to some target: a shape found under one of them is
    # that target's, and no other target may take it by position
    spoken = {}
    for tag, labels in job["parts"].items():
        for s in labels:
            spoken.setdefault(s, tag)

    out, problems, taken = {}, [], set()
    for tag, labels in job["parts"].items():
        new = tag in new_parts or tag not in idx
        if new:
            # a new part lies under what was removed, or on pixels no part owns
            P = np.zeros(owner.shape, bool)
            cannot = ~silhouette | stayed
            strict = cannot
            zone = removes_mask
        else:
            i = idx[tag]
            P = owner == i
            cannot = ~silhouette | ((owner >= 0) & (owner < i))
            strict = cannot | (stayed & (owner > i))
            zone = _zone(btf, owner, tag, P, removes_mask & (owner > i))
        A = np.zeros(owner.shape, bool)
        used = [s for s in labels if s in peeled and peeled[s].any()]
        for s in used:
            A |= peeled[s]
        m = measure(A, P, cannot, zone, de)
        by = "label" if used else None
        if not _fits(m) and not new:
            # by position: the shape that sits on the part, whatever its name
            best = None
            for s, shape in peeled.items():
                if s in taken or (s in spoken and spoken[s] != tag):
                    continue
                ms = measure(shape, P, strict, zone, de)
                if _fits(ms, POS_MAX_SPILL):
                    q = ms["recall"] - ms["spill"]
                    if best is None or q > best[0]:
                        best = (q, s, ms)
            if best is not None:
                m, used, by = best[2], [best[1]], "position"
        rec = dict(m, labels=used, by=by)
        # the removed parts one by one: which of them the edit left on
        kept = []
        if not new and zone.any():
            for t in gone:
                if t not in idx:
                    continue
                zk = zone & (owner == idx[t])
                if zk.sum() >= max(200, KEPT_SHARE * zone.sum()) and float((de[zk] > GONE_DE).mean()) < MIN_REMOVED:
                    kept.append(t)
        rec["kept"] = sorted(kept, key=lambda t: idx[t])
        # the layer was not taken off, yet the shape runs on under it: what
        # the edit shows there is the layer itself, and merging it would
        # paint the front part into the part behind
        layer_on = (m["removed"] is not None and m["removed"] < MIN_REMOVED
                    and m["uncovered"] is not None and m["uncovered"] >= SHOWS_UNDER)
        if not _fits(m) or layer_on:
            rec["ok"], rec["redo"] = False, True
            rec["why"] = ("no shape found" if m["px"] == 0 else
                          "the shape covers only %.0f%% of the part" % (100 * m["recall"])
                          if m["recall"] is not None and m["recall"] < MIN_RECALL else
                          "%.0f%% of the shape lies where the part cannot be" % (100 * m["spill"])
                          if m["spill"] > MAX_SPILL else
                          "the layer in front is still there (%.0f%% of it changed)" % (100 * m["removed"]))
            rec["labels"], rec["by"] = [], None
            problems.append("'%s': %s" % (tag, rec["why"]))
        else:
            taken.update(used)
            why = []
            if m["fidelity"] is not None and m["fidelity"] < MIN_FIDELITY:
                why.append("redrawn (%.0f%% of its visible pixels kept)" % (100 * m["fidelity"]))
            if m["removed"] is not None and m["removed"] < MIN_REMOVED:
                why.append("the layer in front is still there (%.0f%% of it changed)" % (100 * m["removed"]))
            elif rec["kept"]:
                why.append("still there: %s" % ", ".join("'%s'" % t for t in rec["kept"]))
            rec["ok"], rec["redo"], rec["why"] = True, bool(why), "; ".join(why)
            if why:
                problems.append("'%s': %s" % (tag, rec["why"]))
        out[tag] = rec

    pose = float((de[still] < SAME_DE).mean()) if still.any() else None
    moved = pose is not None and pose < MIN_POSE
    if moved:
        problems.append("the rest of the picture changed (%.0f%% kept)" % (100 * pose))
    for r in out.values():
        if not r["ok"]:
            r["quality"] = 0.0
            continue
        f = 1.0 if r["fidelity"] is None else min(1.0, r["fidelity"] / 0.85)
        u = 1.0 if r["uncovered"] is None else min(1.0, r["uncovered"] / 0.5)
        g = 1.0 if r["removed"] is None else min(1.0, r["removed"] / 0.6)
        r["quality"] = round((0.3 + 0.3 * f + 0.2 * u + 0.2 * g)
                             * (1.0 if pose is None else 0.7 + 0.3 * min(1.0, pose / 0.85)), 4)
    return {"targets": out, "pose": pose, "moved": moved, "ok": any(r["ok"] for r in out.values()),
            "redo": moved or any(r["redo"] for r in out.values()),
            "score": float(np.mean([r["quality"] for r in out.values()])) if out else 0.0,
            "problems": problems}


def accepted_parts(result):
    """{tag: [labels]} for the targets that can be merged, with the labels
    their shapes were found under (which may differ from the job's)."""
    return {t: r["labels"] for t, r in result["targets"].items() if r["ok"]}


def left_on(result):
    """True when the edit did not take off what it was asked to (a layer
    still there over some target, or a target it did not show at all): worth
    asking again in other words, not just with another seed."""
    for r in result["targets"].values():
        if not r.get("px") or r.get("kept"):
            return True
        if r.get("removed") is not None and r["removed"] < MIN_REMOVED:
            return True
    return False


def kept_layers(result, tags=None):
    """{tag: [removed parts the edit left on over it]} for the targets that
    can be merged (only those in `tags`, when given) and have any."""
    return {t: list(r["kept"]) for t, r in result["targets"].items()
            if r["ok"] and r.get("kept") and (tags is None or t in tags)}


def summary(result):
    """One line per target for the fill report."""
    lines = []

    def pc(v):
        return " -- " if v is None else "%3.0f%%" % (100 * v)
    for t, r in result["targets"].items():
        if not r.get("px"):
            lines.append("    %-16s not found in this edit" % t)
            continue
        lines.append("    %-16s %-11s on the part %s  kept %s  layer removed %s  uncovered %s  misplaced %s%s" % (
            t, "by " + r["by"] if r["by"] else "rejected", pc(r["recall"]), pc(r["fidelity"]),
            pc(r.get("removed")), pc(r["uncovered"]), pc(r["spill"]),
            ("   <- " + r["why"]) if r["why"] else ""))
    if result.get("moved"):
        lines.append("    the rest of the picture changed: %s of it kept" % pc(result["pose"]).strip())
    return lines
