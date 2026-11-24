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

Pure Python + numpy, so it can be tested without ComfyUI.
"""
import re

import numpy as np

_OPS = re.compile(r"\s+([+-])\s+")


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


def merge_groups(items, groups, cuts=None, plain=()):
    """Join the split's pieces into the grouped parts.

    items   the split's parts: dicts with name, mask (HxW bool or None),
            score, prompt, n_inst, lr_source, flags, source
    Returns (items, notes): each group's joined pieces replaced by one item at
    the place of its first piece, with "group": [{label, found, score,
    area_px, cut?}]; notes are lines for the report. A piece two groups join
    goes to the first; a label that is only cut away is dropped."""
    cuts = cuts or {}
    if not groups:
        return items, []
    by = {it["name"].lower(): it for it in items}
    taken, notes, made, owner = set(), [], {}, {}
    for name, pieces in groups.items():
        mask, found, rows, flags = None, [], [], []
        for p in pieces:
            it = by.get(p.lower())
            if it is None or p.lower() in taken:
                rows.append({"label": p, "found": False, "score": 0.0, "area_px": 0})
                if it is not None:
                    notes.append("  WARN  '%s' -- '%s' is already part of '%s'" % (name, p, owner[p.lower()]))
                continue
            taken.add(p.lower())
            owner[p.lower()] = name
            if it["mask"] is None:
                rows.append({"label": p, "found": False, "score": 0.0, "area_px": 0})
                continue
            m = np.asarray(it["mask"], bool)
            mask = m.copy() if mask is None else (mask | m)
            found.append(it)
            rows.append({"label": p, "found": True, "score": round(float(it.get("score") or 0.0), 4),
                         "area_px": int(m.sum())})
            for f in it.get("flags") or []:
                if f not in flags:
                    flags.append(f)
        for c in cuts.get(name, []):
            it = by.get(c.lower())
            ok = it is not None and it["mask"] is not None
            cut_px = 0
            if ok and mask is not None:
                m = np.asarray(it["mask"], bool)
                cut_px = int((mask & m).sum())
                mask = mask & ~m
            rows.append({"label": c, "found": bool(ok), "score": round(float(it.get("score") or 0.0), 4) if ok else 0.0,
                         "area_px": cut_px, "cut": True})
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
            "flags": flags, "group": rows,
        }
        notes.append("  GROUP '%s' = %s" % (name, "".join(
            "%s%s (%s)" % ((" - " if r.get("cut") else " + ") if i else "", r["label"],
                           "%.2f" % r["score"] if r["found"] else "not found") for i, r in enumerate(rows))))
    drop = _only_cut(groups, cuts, plain)
    out, placed = [], set()
    for it in items:
        k = it["name"].lower()
        if k in taken:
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
