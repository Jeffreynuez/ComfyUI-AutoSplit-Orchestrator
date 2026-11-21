"""
Rest-pose check: do the parts, put back together, give the picture back?

Draws a pass (or a body pass and its facial pass) back to front where the
split found the parts, over the picture's own background, and compares with
the picture. A split or a fill that leaves the art alone scores 0% differing;
"missing" is the share of the character no part covers (a piece no label
asked for). With --out it also writes a sheet: picture | parts | differences
(magenta: repainted, cyan: missing).

    python tools/rest_check.py --source <picture> --run <body pass> [--run <facial pass>] [--out sheet.jpg]
"""
import argparse
import os
import sys

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "ComfyUI-AutoSplit-Orchestrator"))
from autosplit_core import checks, rigfill  # noqa: E402
from autosplit_core.parts import back_to_front, composite, load_pass  # noqa: E402

try:
    import cv2
except ImportError:  # pragma: no cover
    cv2 = None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", required=True, help="the picture that was split")
    ap.add_argument("--run", action="append", required=True)
    ap.add_argument("--out", help="write a picture | parts | differences sheet here")
    ap.add_argument("--de", type=float, default=20.0, help="colour difference (Lab) that counts as differing")
    args = ap.parse_args()
    rgb = np.asarray(Image.open(args.source).convert("RGB"))
    H, W = rgb.shape[:2]
    parts = []
    for r in args.run:
        parts += load_pass(r)
    order = back_to_front(parts)
    sil = rigfill.picture_silhouette(rgb)
    res = checks.rest_pose(order, rgb, sil, de=args.de)
    print("character: %d px, %.1f%% covered by parts" % (res["character_px"], 100 * res["covered"]))
    print("differs from the picture: %.2f%% (%d px)" % (100 * res["differs"], res["differs_px"]))
    print("missing: %.2f%% (%d px)" % (100 * res["missing"], res["missing_px"]))
    if args.out:
        comp = np.asarray(composite(order, W, H)).astype(np.float32)
        a = comp[..., 3:4] / 255.0
        over = np.round(a * comp[..., :3] + (1 - a) * rigfill.background_colour(rgb)).astype(np.uint8)
        lab = lambda x: cv2.cvtColor(np.ascontiguousarray(x), cv2.COLOR_RGB2LAB).astype(np.float32)  # noqa: E731
        off = sil & (np.linalg.norm(lab(over) - lab(rgb), axis=2) > args.de)
        seen = comp[..., 3] > 0
        heat = rgb.copy()
        heat[off & seen] = (255, 0, 255)
        heat[off & ~seen] = (0, 255, 255)
        ys, xs = np.nonzero(sil)
        y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
        sheet = Image.fromarray(np.concatenate([rgb[y0:y1, x0:x1], over[y0:y1, x0:x1], heat[y0:y1, x0:x1]], axis=1))
        sheet.thumbnail((2400, 1500))
        sheet.save(args.out, quality=90)
        print("sheet ->", args.out)


if __name__ == "__main__":
    main()
