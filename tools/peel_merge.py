"""
Pixel ownership + hidden-area fill from "peeled" pictures (command line).

The merge itself lives in autosplit_core/fillmerge.py, which the fill node
uses too; this script is its command line. See that module for what it does
and for the plan file's format.

In short: a peeled picture is the same character with some front layers
taken away (made by an image-edit model in the same pose). Its split gives a
part's shape and paint where the original picture hides it. The merge gives
every visible pixel to one part, paints each part's hidden area from its
peel, and never repaints a pixel the picture shows: the parts put back
together are the picture. It writes a copy of the body pass (schema 2) for
evaluate.py and wiggle.py and prints the rest-pose check.

    python tools/peel_merge.py --run <body pass> [--run <facial pass>] --source <picture> \
        --plan plan.json --out <new body pass folder> [--depth <depth map>]
"""
import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "ComfyUI-AutoSplit-Orchestrator"))
from autosplit_core.fillmerge import (_hist_via, apply_colour_map, fit_colour_map,  # noqa: E402,F401
                                      keep_islands, lab_err, lab_to_rgb, merge, rgb_to_lab)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", action="append", required=True)
    ap.add_argument("--plan", required=True)
    ap.add_argument("--source", required=True, help="the picture that was split (sets the frame)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--no-own", action="store_true",
                    help="keep each part's full SAM 3 mask and its own pixels (no ownership, gap or edge handling)")
    ap.add_argument("--raw-colour", action="store_true",
                    help="keep the peeled picture's colours as they are")
    ap.add_argument("--min-island", type=float, default=0.3,
                    help="keep an added island that does not touch the part when it is at"
                         " least this share of the part's peeled shape")
    ap.add_argument("--max-map-rmse", type=float, default=8.0,
                    help="ignore a fitted colour map whose fit error (Lab) is above this")
    ap.add_argument("--no-gaps", action="store_true",
                    help="leave the thin strips between parts unowned (as the split left them)")
    ap.add_argument("--no-hand-over", action="store_true",
                    help="keep strands, outlines and shadows of the parts in front on the part behind")
    ap.add_argument("--min-fidelity", type=float, default=0.85,
                    help="below this share of agreement with the picture a peel counts as a redraw"
                         " and is not trusted to say what belongs to the parts in front")
    ap.add_argument("--depth", help="the depth map the split used (an image): places the extra parts"
                                    " in the draw order")
    ap.add_argument("--no-extras", action="store_true",
                    help="leave the pieces of the character no label asked for out, instead of writing"
                         " each as a part of its own")
    args = ap.parse_args()
    depth = None
    if args.depth:
        import numpy as np
        from PIL import Image
        depth = np.asarray(Image.open(args.depth).convert("L"), np.float32) / 255.0
    merge(args.run, args.source, args.plan, args.out, no_own=args.no_own, raw_colour=args.raw_colour,
          min_island=args.min_island, max_map_rmse=args.max_map_rmse, gaps=not args.no_gaps,
          hand_over=not args.no_hand_over, min_fidelity=args.min_fidelity, depth=depth,
          extra_min=None if args.no_extras else 0.002)


if __name__ == "__main__":
    main()
