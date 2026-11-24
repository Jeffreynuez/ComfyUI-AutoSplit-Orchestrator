"""
Ground truth from a Spine rig: the rigger's own parts, placed on the flat picture they were cut from.

A finished rig holds the answer AutoSplit is trying to reach, but not in the picture's frame: the parts
are scaled, straightened and re-posed on bones. This script puts them back.

  1. tools/spine_pose.js poses the skeleton (setup pose, the skins you name) with the official runtime
     and says where every drawn attachment sits in the rig's world.
  2. Each part's image is registered on the artist's picture: against the layers of the PSD view it was
     cut from, by feature matching (a part is the layer's own paint, scaled and turned). The rig gives
     the scale to expect, and the place of a part whose paint the rigger made himself (a bare leg under
     its armour has nothing to match): it goes where the rig puts it beside a part that did register.
  3. The parts are written in the picture's frame, in the rig's draw order:

    <out>/composite.png        the artist's view alone, RGBA
    <out>/composite_flat.png   the same on a flat background (the test input)
    <out>/layers/NNN_<slug>.png one RGBA crop per part, NNN = draw order (000 = back-most)
    <out>/gt.json              as tools/gt_from_psd.py writes it, plus per part: the PSD layer it came
                               from, how much of it is that layer's own paint, how it was placed, the
                               bone it hangs on and that bone's position in the picture (the joint)
    <out>/check.jpg            the picture, the parts put back together, and where the two differ

Keep the output OUT of git: it is the artist's artwork.

    node tools/spine_pose.js Jorra.json Jorra.atlas pose.json "default,Outfit 1"
    python tools/gt_from_spine.py --pose pose.json --images "Parts/Jorra" \\
        --psd JorraTurnaround04-2.psd --group "2/4" --skip "Head *" "Whip*" --keep "Head blank" \\
        --out ground_truth/jorra_fa2

numpy, OpenCV, Pillow; psd-tools for --psd (or --layers with a folder exported earlier).
"""
import argparse
import fnmatch
import json
import os
import re

import cv2
import numpy as np
from PIL import Image

OVERLAY_WORDS = ("shadow", "highlight", "shade", "glow")


def slugify(name):
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_") or "part"


def flat_on(rgba, bg=(128, 128, 128)):
    a = rgba[..., 3:4].astype(np.float32) / 255.0
    return np.round(rgba[..., :3] * a + np.array(bg, np.float32) * (1 - a)).astype(np.uint8)


def lab(rgb):
    return cv2.cvtColor(np.ascontiguousarray(rgb), cv2.COLOR_RGB2LAB).astype(np.float32)


# ------------------------------------------------------------------ the rig --
def load_pose(pose_path, images_dir):
    """Per drawn slot: its image and the affine map image px -> rig world (least squares over the
    mesh's vertices; `rms` says how far the mesh is from a plain placement of the image)."""
    pose = json.load(open(pose_path, encoding="utf-8"))
    parts = []
    for s in pose["slots"]:
        fp = os.path.join(images_dir, s["path"] + ".png")
        if not os.path.exists(fp):
            continue
        img = np.asarray(Image.open(fp).convert("RGBA"))
        uv = np.array(s["image"], np.float64).reshape(-1, 2) * (img.shape[1], img.shape[0])
        w = np.array(s["world"], np.float64).reshape(-1, 2)
        A = np.column_stack([uv, np.ones(len(uv))])
        M = np.linalg.lstsq(A, w, rcond=None)[0]
        err = np.linalg.norm(A @ M - w, axis=1)
        M3 = np.array([[M[0, 0], M[1, 0], M[2, 0]], [M[0, 1], M[1, 1], M[2, 1]], [0, 0, 1]])   # image px -> world
        # named after its image: two attachments can carry the same name in the rig
        parts.append({"slot": s["slot"], "name": os.path.basename(s["path"]), "path": s["path"], "bone": s["bone"], "order": s["order"],
                      "img": img, "M": M3, "rms": float(np.sqrt((err ** 2).mean())),
                      "rig_scale": float(np.hypot(M3[0, 0], M3[1, 0]))})
    return pose, parts


# ------------------------------------------------------------- the picture --
def psd_view_layers(psd_path, group, skip_groups=("don't use*",)):
    """[(name, RGBA crop, (x0, y0))] of a PSD group's visible pixel layers, back-most first."""
    from psd_tools import PSDImage
    psd = PSDImage.open(psd_path)

    def find(g):
        for layer in g:
            if layer.is_group():
                if layer.name.strip().lower() == group.strip().lower():
                    return layer
                r = find(layer)
                if r is not None:
                    return r
    view = find(psd)
    if view is None:
        raise SystemExit("no group named %r in %s" % (group, psd_path))
    out = []

    def walk(g, path=""):
        for layer in g:
            if not layer.visible:
                continue
            if layer.is_group():
                if not any(fnmatch.fnmatch(layer.name.lower(), p.lower()) for p in skip_groups):
                    walk(layer, path + layer.name + "/")
            else:
                im = layer.topil()
                if im is not None and layer.bbox[2] > layer.bbox[0]:
                    out.append((path + layer.name, np.asarray(im.convert("RGBA")), (layer.bbox[0], layer.bbox[1])))
    walk(view)
    return out


def folder_layers(folder):
    """The same from a folder written earlier: layers.json + one PNG per layer."""
    meta = json.load(open(os.path.join(folder, "layers.json"), encoding="utf-8"))
    out = []
    for L in meta["layers"]:
        if L.get("visible", True):
            im = np.asarray(Image.open(os.path.join(folder, L["file"])).convert("RGBA"))
            out.append((L["name"], im, (L["bbox"][0], L["bbox"][1])))
    return out


def picture_from(layers, pad):
    """The view's canvas (padded box of all layers), each layer on it, and the layers put together."""
    x0 = min(o[0] for _, _, o in layers) - pad
    y0 = min(o[1] for _, _, o in layers) - pad
    x1 = max(o[0] + im.shape[1] for _, im, o in layers) + pad
    y1 = max(o[1] + im.shape[0] for _, im, o in layers) + pad
    W, H = x1 - x0, y1 - y0
    full, acc = [], np.zeros((H, W, 4), np.float32)
    for name, im, (ox, oy) in layers:
        c = np.zeros((H, W, 4), np.uint8)
        c[oy - y0:oy - y0 + im.shape[0], ox - x0:ox - x0 + im.shape[1]] = im
        full.append({"name": name, "rgba": c})
        p = c.astype(np.float32) / 255.0
        p[..., :3] *= p[..., 3:4]
        acc = p + acc * (1 - p[..., 3:4])
    rgb = np.clip(acc[..., :3] / np.maximum(acc[..., 3:4], 1e-6), 0, 1)
    comp = (np.dstack([rgb, acc[..., 3]]) * 255).round().astype(np.uint8)
    return full, comp, (x0, y0)


# ------------------------------------------------------------ registration --
def warp(part_rgba, M, size, box=None):
    """The part placed by M (2x3 or 3x3, part px -> picture px): (rgb uint8, alpha 0..1), cropped to
    `box` (x0, y0, x1, y1) when given."""
    M = np.asarray(M, np.float64)[:2].copy()
    W, H = size
    if box is not None:
        M[0, 2] -= box[0]
        M[1, 2] -= box[1]
        W, H = box[2] - box[0], box[3] - box[1]
    pm = part_rgba.astype(np.float32) / 255.0
    pm[..., :3] *= pm[..., 3:4]
    s = float(np.hypot(M[0, 0], M[1, 0]))
    w = cv2.warpAffine(pm, M, (W, H), flags=cv2.INTER_AREA if s < 0.7 else cv2.INTER_CUBIC if s > 1.3 else cv2.INTER_LINEAR)
    a = np.clip(w[..., 3], 0, 1)
    rgb = np.clip(w[..., :3] / np.maximum(a[..., None], 1e-6), 0, 1)
    return (rgb * 255).round().astype(np.uint8), a


def part_box(part_rgba, M, size, pad=4):
    h, w = part_rgba.shape[:2]
    c = (np.asarray(M)[:2] @ np.array([[0, 0, 1], [w, 0, 1], [w, h, 1], [0, h, 1]], np.float64).T).T
    x0, y0 = np.floor(c.min(axis=0)).astype(int) - pad
    x1, y1 = np.ceil(c.max(axis=0)).astype(int) + pad
    return max(0, x0), max(0, y0), min(size[0], x1), min(size[1], y1)


def agreement(part_rgba, M, target_rgb, target_a, de_max=10.0):
    """Share of the part's solid pixels that are the target's own paint there."""
    H, W = target_a.shape
    box = part_box(part_rgba, M, (W, H))
    if box[2] <= box[0] or box[3] <= box[1]:
        return 0.0
    rgb, a = warp(part_rgba, M, (W, H), box)
    solid = a > 0.9
    if not solid.any():
        return 0.0
    c = (slice(box[1], box[3]), slice(box[0], box[2]))
    de = np.linalg.norm(lab(rgb) - lab(target_rgb[c]), axis=2)
    return float((solid & (de < de_max) & (target_a[c] > 128)).sum() / solid.sum())


def features(sift, rgba, erode=5):
    mask = cv2.erode((rgba[..., 3] > 128).astype(np.uint8) * 255, np.ones((erode, erode), np.uint8))
    return sift.detectAndCompute(cv2.cvtColor(flat_on(rgba), cv2.COLOR_RGB2GRAY), mask)


def match(kp, des, kp_t, des_t):
    """A similarity transform part -> target from matched features, or None."""
    if des is None or des_t is None or len(kp) < 4 or len(kp_t) < 4:
        return None
    good = [m[0] for m in cv2.BFMatcher(cv2.NORM_L2).knnMatch(des, des_t, k=2)
            if len(m) == 2 and m[0].distance < 0.8 * m[1].distance]
    if len(good) < 4:
        return None
    src = np.float32([kp[m.queryIdx].pt for m in good])
    dst = np.float32([kp_t[m.trainIdx].pt for m in good])
    M, inl = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=3.0,
                                         maxIters=5000, confidence=0.999)
    if M is None:
        return None
    return np.vstack([M, [0, 0, 1]]), int(inl.sum())


def nudge(part_rgba, M, target_rgb, target_a, steps=(8, 4, 2, 1), turns=(-1.0, -0.5, 0.0, 0.5, 1.0)):
    """Small moves and turns round M that make the part agree with the target on more pixels."""
    h, w = part_rgba.shape[:2]
    best = (agreement(part_rgba, M, target_rgb, target_a), np.array(M, np.float64))
    c = (best[1] @ np.array([w / 2, h / 2, 1.0]))[:2]
    for dr in turns:
        R = np.vstack([cv2.getRotationMatrix2D((float(c[0]), float(c[1])), -dr, 1.0), [0, 0, 1]])
        Mr = R @ np.array(M, np.float64)
        a = agreement(part_rgba, Mr, target_rgb, target_a)
        for step in steps:
            moved = True
            while moved:
                moved = False
                for dx, dy in ((step, 0), (-step, 0), (0, step), (0, -step)):
                    Mt = Mr.copy()
                    Mt[0, 2] += dx
                    Mt[1, 2] += dy
                    at = agreement(part_rgba, Mt, target_rgb, target_a)
                    if at > a + 1e-4:
                        a, Mr, moved = at, Mt, True
        if a > best[0] + 1e-4:
            best = (a, Mr)
    return best


def register(parts, layers, comp, log=print, strong=0.6, weak=0.35, scale_tol=0.03):
    """Place every part on the picture. Sets on each part: R (3x3, part px -> picture px), layer,
    same_paint, placed_by ("its own paint" | "the part beside it" | "the rig")."""
    sift = cv2.SIFT_create(nfeatures=0, contrastThreshold=0.02)
    H, W = comp.shape[:2]
    comp_rgb = flat_on(comp)
    for L in layers:
        L["rgb"] = flat_on(L["rgba"])
        L["a"] = L["rgba"][..., 3]
        L["kp"], L["des"] = features(sift, L["rgba"], erode=3)
    cands = {}
    for p in parts:
        kp, des = features(sift, p["img"])
        found = []
        for L in layers:
            m = match(kp, des, L["kp"], L["des"])
            if m is not None:
                found.append((agreement(p["img"], m[0], L["rgb"], L["a"]), m[1], L, m[0]))
        cands[p["slot"]] = sorted(found, key=lambda c: -c[0])
    # the rig in the picture (world -> picture): from the parts that register beyond doubt
    Gs = [c[0][3] @ np.linalg.inv(p["M"]) for p in parts for c in [cands[p["slot"]]]
          if c and c[0][0] >= strong and c[0][1] >= 12]
    if len(Gs) < 3:
        raise SystemExit("only %d parts could be matched to the picture: is this the view the rig was made from?" % len(Gs))
    scales = np.array([np.hypot(g[0, 0], g[1, 0]) for g in Gs])
    g_scale = float(np.median(scales))
    near = [g for g, s in zip(Gs, scales) if abs(s / g_scale - 1) < 0.02]
    G = np.median(np.array(near), axis=0)
    log("the rig sits in the picture at scale %.4f (from %d parts)" % (g_scale, len(near)))
    sil = comp[..., 3] > 128

    def fits(p, M):
        """How well a placement sits in the picture: what the picture shows of the part agrees, and the
        part stays inside the character (a leg under its armour cannot stick out of the figure)."""
        box = part_box(p["img"], M, (W, H))
        _, a = warp(p["img"], M, (W, H), box)
        solid = a > 0.9
        inside = float((solid & sil[box[1]:box[3], box[0]:box[2]]).sum() / max(1, solid.sum()))
        return agreement(p["img"], M, comp_rgb, comp[..., 3]) + inside

    by_bone, unsure = {}, {}
    for p in parts:
        c = [c for c in cands[p["slot"]] if abs(np.hypot(c[3][0, 0], c[3][1, 0]) / (p["rig_scale"] * g_scale) - 1) < scale_tol]
        if c and c[0][0] >= weak:
            a, M = nudge(p["img"], c[0][3], c[0][2]["rgb"], c[0][2]["a"], steps=(2, 1), turns=(0.0,))
            if a >= strong:
                p.update(R=M, layer=c[0][2]["name"], same_paint=a, placed_by="its own paint")
                by_bone.setdefault(p["bone"], []).append(p)
            else:
                unsure[p["slot"]] = (a, M, c[0][2]["name"])     # half repainted: check it against the rig's place
    for p in parts:
        if "R" in p:
            continue
        # where the rig puts it beside a part on the same bone that did register, else in the rig as a whole
        sib = max(by_bone.get(p["bone"], []), key=lambda q: q["same_paint"], default=None)
        Gp = (sib["R"] @ np.linalg.inv(sib["M"])) if sib is not None else G
        R0 = Gp @ p["M"]
        # what little of it the picture shows may still settle it: the layer it agrees with most
        best = (0.0, R0, None)
        for L in layers:
            box = part_box(p["img"], R0, (W, H))
            if not L["a"][box[1]:box[3], box[0]:box[2]].any():
                continue
            a, M = nudge(p["img"], R0, L["rgb"], L["a"], steps=(8, 4, 2, 1), turns=(-2.0, -1.0, 0.0, 1.0, 2.0))
            if a > best[0]:
                best = (a, M, L["name"])
        beside = "the part beside it" if sib is not None else "the rig"
        options = [(fits(p, R0), R0, best[2], best[0], beside)]
        if best[2] is not None and best[0] >= 0.15:
            options.append((fits(p, best[1]), best[1], best[2], best[0], beside + ", then its own paint"))
        if p["slot"] in unsure:
            a, M, name = unsure[p["slot"]]
            options.append((fits(p, M), M, name, a, "its own paint"))
        _, R, layer, same, how = max(options, key=lambda o: o[0])
        p.update(R=R, layer=layer, same_paint=same, placed_by=how)
    for p in parts:
        p["visible"] = agreement(p["img"], p["R"], comp_rgb, comp[..., 3])
    return G, g_scale


# ------------------------------------------------------------------ output --
def write(out, parts, comp, origin, pose, G, background, source, log=print):
    H, W = comp.shape[:2]
    os.makedirs(os.path.join(out, "layers"), exist_ok=True)
    Image.fromarray(comp).save(os.path.join(out, "composite.png"))
    bg = tuple(int(background.lstrip("#")[i:i + 2], 16) for i in (0, 2, 4))
    Image.fromarray(flat_on(comp, bg)).save(os.path.join(out, "composite_flat.png"))
    bones = {b["name"]: b for b in pose["bones"]}
    acc = np.zeros((H, W, 4), np.float32)
    layers = []
    for i, p in enumerate(sorted(parts, key=lambda p: p["order"])):
        box = part_box(p["img"], p["R"], (W, H), pad=1)
        rgb, a = warp(p["img"], p["R"], (W, H), box)
        ys, xs = np.nonzero(a > 1 / 255.0)
        if not len(xs):
            continue
        bx0, by0, bx1, by1 = box[0] + xs.min(), box[1] + ys.min(), box[0] + xs.max() + 1, box[1] + ys.max() + 1
        crop = np.dstack([rgb, (a * 255).round().astype(np.uint8)])[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
        slug = slugify(p["name"])
        fn = "layers/%03d_%s.png" % (i, slug)
        Image.fromarray(crop).save(os.path.join(out, fn))
        pm = np.dstack([rgb.astype(np.float32) / 255.0 * a[..., None], a])
        c = (slice(box[1], box[3]), slice(box[0], box[2]))
        acc[c] = pm + acc[c] * (1 - pm[..., 3:4])
        b = bones.get(p["bone"])
        Gp = p["R"] @ np.linalg.inv(p["M"])
        joint = (Gp @ np.array([b["x"], b["y"], 1.0]))[:2].round(1).tolist() if b else None
        layers.append({"index": i, "name": p["name"], "slug": slug, "file": fn, "bbox": [int(bx0), int(by0), int(bx1), int(by1)],
                       "blend_mode": "normal", "opacity": 255,
                       "is_overlay": any(wd in p["name"].lower() for wd in OVERLAY_WORDS),
                       "slot": p["slot"], "bone": p["bone"], "joint": joint, "source_layer": p["layer"],
                       "same_paint": round(p["same_paint"], 3), "visible_in_picture": round(p["visible"], 3),
                       "placed_by": p["placed_by"], "rig_fit_rms": round(p["rms"], 2)})
    # the parts put back together, against the picture
    rgb = np.clip(acc[..., :3] / np.maximum(acc[..., 3:4], 1e-6), 0, 1)
    back = (np.dstack([rgb, acc[..., 3]]) * 255).round().astype(np.uint8)
    char = comp[..., 3] > 128
    de = np.linalg.norm(lab(flat_on(back, bg)) - lab(flat_on(comp, bg)), axis=2)
    differs = float((char & (de > 20)).sum() / max(1, char.sum()))
    missing = float((char & (back[..., 3] < 128)).sum() / max(1, char.sum()))
    gt = {"source": source, "group": "spine setup pose", "canvas": [W, H], "background": background,
          "origin_in_psd": [int(origin[0]), int(origin[1])],
          "draw_order": "index 0 is back-most; higher index draws in front",
          "lr_convention": "anatomical (as named by the rigger)",
          "rig_in_picture": np.asarray(G).round(5).tolist(),
          "put_back_together": {"differs": round(differs, 4), "missing": round(missing, 4)},
          "layers": layers}
    with open(os.path.join(out, "gt.json"), "w", encoding="utf-8") as f:
        json.dump(gt, f, indent=1)
    heat = flat_on(comp, bg).copy()
    heat[char & (de > 20)] = (255, 0, 255)
    heat[char & (back[..., 3] < 128)] = (0, 255, 255)
    sheet = Image.fromarray(np.concatenate([flat_on(comp, bg), flat_on(back, bg), heat], axis=1))
    sheet.thumbnail((2400, 1600))
    sheet.save(os.path.join(out, "check.jpg"), quality=88)
    log("the parts put back together: %.1f%% of the character differs from the picture, %.1f%% is not covered"
        % (100 * differs, 100 * missing))
    return gt


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pose", required=True, help="output of tools/spine_pose.js")
    ap.add_argument("--images", required=True, help="the rig's images folder (the atlas paths are relative to it)")
    ap.add_argument("--psd", help="the turnaround PSD the parts were cut from")
    ap.add_argument("--group", help="the PSD group of this view")
    ap.add_argument("--layers", help="instead of --psd: a folder with layers.json and one PNG per layer")
    ap.add_argument("--skip", nargs="*", default=[], help="slots to leave out (wildcards), e.g. 'Head *' 'Whip*'")
    ap.add_argument("--keep", nargs="*", default=[], help="slots to keep although --skip matches them")
    ap.add_argument("--background", default="#DEE0E4")
    ap.add_argument("--pad", type=int, default=80)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    pose, parts = load_pose(args.pose, args.images)
    parts = [p for p in parts if p["slot"] in args.keep
             or not any(fnmatch.fnmatch(p["slot"].lower(), s.lower()) for s in args.skip)]
    raw = folder_layers(args.layers) if args.layers else psd_view_layers(args.psd, args.group)
    layers, comp, origin = picture_from(raw, args.pad)
    print("%d parts of the rig, %d layers in the picture (%d x %d)" % (len(parts), len(layers), comp.shape[1], comp.shape[0]))
    G, _ = register(parts, layers, comp)
    print("%-3s %-26s %-26s %-10s %-9s %s" % ("#", "part", "from the artist's layer", "same paint", "visible", "placed by"))
    for p in sorted(parts, key=lambda p: p["order"]):
        print("%-3d %-26s %-26s %9.0f%% %8.0f%%  %s" % (p["order"], p["name"], p["layer"] or "-", 100 * p["same_paint"],
                                                      100 * p["visible"], p["placed_by"]))
    write(args.out, parts, comp, origin, pose, G, args.background, os.path.basename(args.psd or args.layers))
    print("ground truth -> %s" % os.path.abspath(args.out))


if __name__ == "__main__":
    main()
