"""
Checks on a finished pass.

rest pose   the parts drawn back to front where the split found them, over
            the picture's own background, must give the picture back. How
            much of the character they cover, and how much of it differs from
            the picture (repainted or shifted pixels), says whether the split
            and the fill left the art alone.

numpy + OpenCV + Pillow.
"""
import numpy as np

try:
    import cv2
except ImportError:  # pragma: no cover
    cv2 = None

from . import rigfill
from .parts import composite


def compare(comp_rgb, covered, rgb, silhouette=None, de=20.0):
    """A composite over the picture's background (HxWx3, and where any part
    has paint) against the picture.

    Returns {"covered": share of the character's pixels some part covers,
             "differs": share of the character's pixels that are covered but
                        more than `de` (Lab) from the picture,
             "missing": share that no part covers and that so shows the
                        background instead of the character,
             "differs_px", "missing_px", "character_px"}."""
    sil = rigfill.picture_silhouette(rgb) if silhouette is None else silhouette
    lab_c = cv2.cvtColor(np.ascontiguousarray(comp_rgb), cv2.COLOR_RGB2LAB).astype(np.float32)
    lab_s = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    off = sil & (np.linalg.norm(lab_c - lab_s, axis=2) > de)
    n = max(1, int(sil.sum()))
    differs, missing = int((off & covered).sum()), int((off & ~covered).sum())
    return {"covered": round(float((sil & covered).sum() / n), 4), "differs": round(differs / n, 5),
            "missing": round(missing / n, 5), "differs_px": differs, "missing_px": missing,
            "character_px": n}


def rest_pose(parts_btf, rgb, silhouette=None, de=20.0):
    """Composite `parts_btf` (back to front) over the picture's background
    and compare with the picture (see compare)."""
    H, W = rgb.shape[:2]
    comp = np.asarray(composite(parts_btf, W, H)).astype(np.float32)
    a = comp[..., 3:4] / 255.0
    over = np.round(a * comp[..., :3] + (1 - a) * rigfill.background_colour(rgb).astype(np.float32))
    return compare(over.astype(np.uint8), comp[..., 3] > 0, rgb, silhouette, de)
