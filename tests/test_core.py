"""
Unit tests for autosplit_core (numpy + OpenCV only, no GPU, no ComfyUI).

    python -m pytest tests          # or
    python tests/test_core.py
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                "ComfyUI-AutoSplit-Orchestrator"))
from autosplit_core import drawing, masks, ordering, ownership, peel, rigfill, sides  # noqa: E402


def rect(h, w, y0, y1, x0, x1):
    m = np.zeros((h, w), bool)
    m[y0:y1, x0:x1] = True
    return m


# ---------------------------------------------------------------- sides --
def test_anatomical_front_view_mirrors():
    viewer_left = rect(100, 200, 40, 60, 10, 40)
    viewer_right = rect(100, 200, 40, 60, 160, 190)
    left, right, info = sides.assign(viewer_left, viewer_right, "anatomical", "front")
    assert left is viewer_right and right is viewer_left and info["mirrored"]


def test_viewer_convention_and_back_view_do_not_mirror():
    a = rect(100, 200, 40, 60, 10, 40)
    b = rect(100, 200, 40, 60, 160, 190)
    left, _, _ = sides.assign(b, a, "viewer", "front")
    assert left is a
    left, _, info = sides.assign(a, b, "anatomical", "back")
    assert left is a and not info["mirrored"]


def test_pick_pair_drops_duplicates_and_tiny_partners():
    a = rect(100, 200, 40, 60, 10, 40)
    a_dup = rect(100, 200, 41, 60, 10, 40)
    b = rect(100, 200, 40, 60, 160, 190)
    speck = rect(100, 200, 0, 2, 0, 2)
    pair = sides.pick_pair([(a, 0.9), (a_dup, 0.8), (speck, 0.7), (b, 0.6)])
    assert len(pair) == 2 and pair[1][0] is b


def test_split_union_names_components():
    both = rect(100, 200, 40, 60, 10, 40) | rect(100, 200, 40, 60, 160, 190)
    left, right, info = sides.split_union(both)
    assert masks.centroid(left)[0] > masks.centroid(right)[0]  # anatomical: left on viewer right
    assert info["lr_source"] == "components"


# ---------------------------------------------------------------- masks --
def test_fill_holes_and_clean_keep_size_at_border():
    m = rect(20, 20, 2, 18, 2, 18)
    m[8:12, 8:12] = False
    assert masks.fill_holes(m)[10, 10]
    assert masks.clean(m).sum() == 256


def test_split_by_depth():
    m = rect(100, 100, 10, 90, 10, 90)
    near = np.zeros((100, 100), np.float32)
    near[10:40, 10:90] = 1.0          # top band is closer
    front, back = masks.split_by_depth(m, near)
    assert front[20, 50] and back[70, 50]


def test_nearness_flips_dark_convention():
    d = np.array([[0.1, 0.9]], np.float32)
    assert masks.nearness(d, "dark")[0, 0] > masks.nearness(d, "dark")[0, 1]
    assert masks.nearness(d, "bright")[0, 1] > masks.nearness(d, "bright")[0, 0]


# ------------------------------------------------------------- ordering --
def _scene():
    """Skin-coloured torso with a green strap across it, an eye on a face."""
    h, w = 240, 240
    img = np.full((h, w, 3), 80, np.uint8)
    torso = rect(h, w, 100, 220, 60, 180)
    img[torso] = (210, 150, 120)
    strap = rect(h, w, 150, 170, 60, 180)
    img[strap] = (40, 160, 60)
    face = rect(h, w, 10, 90, 80, 160)
    img[face] = (220, 170, 140)
    eye = rect(h, w, 40, 52, 95, 115)
    img[eye] = (250, 250, 250)
    return img, {
        # SAM-style masks: the torso and face come back with the strap / eye
        # inside them (holes filled), the strap and eye on their own
        "torso": torso, "strap": strap, "face": face, "left eye": eye,
    }


def test_strap_and_eye_drawn_in_front():
    img, ms = _scene()
    res = ordering.compute_order(img, ms)
    z = res["z_order"]
    assert z["strap"] < z["torso"], res["edges"]
    assert z["left eye"] < z["face"], res["edges"]


def test_colour_beats_a_wrong_prior():
    img, ms = _scene()
    # pretend the name table thinks torso goes in front of the strap
    res = ordering.compute_order(img, ms, prior={"strap": 15, "torso": 10})
    assert res["z_order"]["strap"] < res["z_order"]["torso"]


def test_prior_rank_handles_suffixes_and_unknowns():
    r = ordering.prior_rank
    assert r("iris_left") == r("left iris") < r("left eye") < r("face")
    assert r("left shin brace") < r("left leg")
    assert r("green sash") < r("skirt")
    assert r("hair_back") > r("torso") > r("hair_front")


# -------------------------------------------------------------- drawing --
def test_merge_puts_facial_parts_in_front_of_face_only():
    body = [{"tag": "hair_back"}, {"tag": "torso"}, {"tag": "face"}, {"tag": "hair_front"}]
    face = [{"tag": "left eye"}, {"tag": "left iris"}]
    merged = [e["tag"] for e in drawing.merge(body, face)]
    assert merged == ["hair_back", "torso", "face", "left eye", "left iris", "hair_front"]


def test_merge_without_anchor_goes_on_top():
    merged = [e["tag"] for e in drawing.merge([{"tag": "torso"}], [{"tag": "nose"}])]
    assert merged == ["torso", "nose"]


# ------------------------------------------------------------ ownership --
def test_owner_map_gives_each_pixel_to_the_front_most_part():
    jacket = rect(100, 100, 20, 80, 10, 90)        # SAM 3 jacket includes the sleeve
    sleeve = rect(100, 100, 20, 80, 70, 90)        # drawn in front of the jacket
    vis = ownership.visible([("jacket", jacket), ("sleeve", sleeve)])
    assert not (vis["jacket"] & vis["sleeve"]).any()
    assert vis["sleeve"].sum() == sleeve.sum()
    assert vis["jacket"].sum() == jacket.sum() - sleeve.sum()


def test_nested_sub_part_keeps_its_pixels_whatever_the_order():
    jacket = rect(100, 100, 20, 80, 10, 90)        # swallowed the far sleeve
    far_sleeve = rect(100, 100, 30, 80, 75, 88)    # drawn BEHIND the jacket
    vis = ownership.visible([("far sleeve", far_sleeve), ("jacket", jacket)])
    assert vis["far sleeve"].sum() == far_sleeve.sum()
    assert not (vis["jacket"] & far_sleeve).any()
    # the jacket is drawn in front, so it must not be filled over the sleeve
    region, front = ownership.hidden_candidates([("far sleeve", far_sleeve), ("jacket", jacket)],
                                                "jacket", expand=0.2)
    assert front == [] and not region.any()


def test_hidden_candidates_are_front_parts_near_the_part():
    torso = rect(200, 200, 40, 70, 80, 120)        # only the neck shows
    shirt = rect(200, 200, 70, 150, 60, 140)       # in front, right below it
    far = rect(200, 200, 180, 199, 0, 20)          # in front, but far away
    btf = [("torso", torso), ("shirt", shirt), ("far", far)]
    region, front = ownership.hidden_candidates(btf, "torso", expand=1.0)
    assert front == ["shirt"]
    assert region[90, 100] and not region[190, 10] and not region[50, 100]
    assert abs(ownership.hidden_share(btf, "torso")) < 1e-9


# ----------------------------------------------------------------- peel --
def test_peel_categories_and_names():
    assert peel.category("left shin brace") == "garment"
    assert peel.category("under shirt") == "garment"
    assert peel.category("hair_back") == "hair"
    assert peel.category("left leg") == "body" and peel.category("face") == "body"
    assert peel.category("bottom lips") == "facial" and peel.category("eyebrow_left") == "facial"
    assert peel.category("glowing amulet") == "garment"          # unknown: an accessory
    assert peel.readable("hair_front") == "front hair"
    assert peel.join_names(["the brown left shin brace", "the brown right shin brace", "the sash"]) \
        == "both brown shin braces and the sash"
    assert peel.describe("green sash", np.full((10, 3), 120, np.uint8)) == "the green sash"


def test_peel_colour_words_and_shades():
    def name(rgb):
        return peel.colour_word(np.array([rgb] * 4, np.uint8))
    assert name((99, 71, 59)) == "brown"            # muted dark brown, not "dark grey"
    assert name((127, 103, 72)) == "brown" and name((197, 185, 160)) == "beige"
    assert name((102, 151, 83)) == "green" and name((37, 83, 65)) == "dark green"
    assert name((80, 80, 80)) == "dark grey" and name((40, 80, 200)) == "blue"
    assert name((220, 30, 30)) == "red" and name((120, 50, 160)) == "purple"
    assert peel.shade_apart("the green sash", "the green skirt", 66, 58) == "the light green sash"
    assert peel.shade_apart("the green sash", "the green skirt", 60, 58) == "the green sash"
    assert peel.shade_apart("the brown jacket", "the green skirt", 30, 58) == "the brown jacket"
    assert peel.limbs_phrase(["right hand"]) == "both of the character's hands"
    assert peel.limbs_phrase(["left arm", "right hand"]) == "both of the character's arms and hands"


def test_peel_garment_prompts():
    p = peel.garment_prompt("the green skirt", ["the light green sash"], ["right hand"], False)
    assert p.startswith("Remove the light green sash that lies over the green skirt and remove both"
                        " of the character's hands, so that the green skirt is fully visible")
    p = peel.garment_prompt("the brown jacket", [], ["right arm"], True)
    assert "as if the character had no arms" in p and "the brown jacket as a sleeveless vest" in p
    assert "right" not in p.split("Keep")[0]


def test_peel_plan_from_a_split():
    H, W = 240, 200
    rgb = np.full((H, W, 3), 80, np.uint8)
    skin, shirt, cloth = (225, 160, 135), (235, 225, 195), (75, 160, 75)
    face = rect(H, W, 10, 50, 70, 130)
    hair_back = rect(H, W, 5, 70, 55, 145)
    hair_front = rect(H, W, 5, 25, 60, 140)
    torso = rect(H, W, 50, 150, 60, 140)        # mostly under the shirt
    top = rect(H, W, 60, 120, 55, 145)
    leg = rect(H, W, 140, 235, 75, 125)
    skirt = rect(H, W, 140, 190, 55, 145)       # covers the top of the leg
    sash = rect(H, W, 145, 185, 100, 140)
    for m, c in ((hair_back, (30, 120, 90)), (face, skin), (torso, skin), (leg, skin),
                 (top, shirt), (skirt, cloth), (sash, (165, 215, 140)), (hair_front, (40, 150, 110))):
        rgb[m] = c
    btf = [("hair_back", hair_back), ("torso", torso), ("leg", leg), ("face", face),
           ("under shirt", top), ("skirt", skirt), ("green sash", sash), ("hair_front", hair_front)]
    jobs = peel.plan(btf, rgb)
    kinds = {j.get("kind", "rule") for j in jobs}
    assert {"base body", "garment", "head", "rule"} <= kinds, kinds
    base = next(j for j in jobs if j.get("kind") == "base body")
    assert set(base["targets"]) == {"torso", "leg"}
    assert "skirt" in base["removes"] and "under shirt" in base["removes"]
    assert "underwear" in base["parts"]["torso"]
    assert base["exclude"] == {}                                 # no foot in this scene
    assert "sports top" in base["prompt"]                      # never a topless base body
    skirt_job = next(j for j in jobs if j.get("name") == "garment_skirt")
    assert "the light green sash that lies over the green skirt" in skirt_job["prompt"]
    assert skirt_job["model"] == "4b"
    assert any("hull" in j and j["hull"]["tag"] == "hair_back" for j in jobs)


def test_peel_jacket_behind_arm_and_skirt():
    H, W = 240, 200
    rgb = np.full((H, W, 3), 80, np.uint8)
    jacket = rect(H, W, 40, 150, 50, 150)
    skirt = rect(H, W, 130, 200, 50, 150)       # the jacket hem tucks behind the skirt
    arm = rect(H, W, 40, 160, 40, 75)           # a sleeve over the jacket's side
    for m, c in ((jacket, (127, 103, 72)), (skirt, (102, 151, 83)), (arm, (120, 95, 65))):
        rgb[m] = c
    jobs = peel.plan([("jacket", jacket), ("skirt", skirt), ("right arm", arm)], rgb)
    job = next(j for j in jobs if j.get("name") == "garment_jacket")
    assert job["removes"] == ["right arm"] and job["model"] == "9b"
    assert "sleeveless vest" in job["prompt"] and "skirt" not in job["prompt"]
    assert "vest" in job["sam_labels"]


# -------------------------------------------------------------- rigfill --
def test_underlap_sweeps_a_limb_under_its_parent():
    H, W = 300, 200
    torso = rect(H, W, 40, 160, 50, 150)
    leg = rect(H, W, 160, 290, 60, 100)
    stub = rigfill.underlap(leg, torso, torso, 0.6)
    ys, xs = np.nonzero(stub)
    assert stub.any() and ys.max() < 160 and ys.min() >= 160 - 0.6 * 40 - 4   # up, ~0.6 of its width
    assert not (stub & ~torso).any()
    arm = rect(H, W, 50, 200, 150, 185)
    xs = np.nonzero(rigfill.underlap(arm, torso, torso, 0.35))[1]
    assert xs.max() < 150 and xs.min() >= 150 - 0.35 * 35 - 4                  # sideways into the body


def test_nearest_colours_skip_the_edge_line():
    H, W = 120, 60
    leg = rect(H, W, 40, 120, 10, 50)
    rgb = np.zeros((H, W, 3), np.uint8)
    rgb[leg] = (200, 150, 120)
    rgb[40:44, 10:50] = (40, 30, 20)                  # a dark line where the briefs end
    stub = rect(H, W, 20, 40, 10, 50)
    cols = rigfill.nearest_colours(rgb, leg, stub)
    assert (cols == (200, 150, 120)).all()


def test_back_panel_fills_between_front_panels_in_deep_shadow():
    H, W = 200, 200
    jacket = rect(H, W, 60, 150, 40, 80) | rect(H, W, 60, 150, 120, 160) | rect(H, W, 170, 175, 10, 15)
    panel = rigfill.back_panel(jacket)
    assert panel[100, 100] and not panel[172, 12] and not (panel & jacket).any()
    lab = rigfill.interior_colour(np.array([[127, 103, 72]] * 4, np.uint8)).astype(int)
    assert lab.max() < 60                                                        # near black


def test_rig_rules_for_a_split():
    names = ["hair_back", "left leg", "torso", "left arm", "face", "left shin brace", "jacket", "skirt",
             "green sash"]
    cats = {n: ("facial" if False else peel.category(n)) for n in names}
    rules = peel.rig_rules(names, cats, heads=["face"])
    under = {r["underlap"]["tag"]: r["underlap"] for r in rules if "underlap" in r}
    assert under["left leg"]["into"] == ["torso"] and under["left arm"]["into"] == ["torso", "jacket"]
    assert under["torso"]["into"] == ["face"]
    panels = [r["back_panel"]["tag"] for r in rules if "back_panel" in r]
    assert panels == ["jacket back", "skirt back"]


def test_picture_silhouette_keys_out_a_plain_background():
    rgb = np.full((80, 80, 3), 83, np.uint8)
    rgb[20:60, 20:60] = (200, 150, 120)
    rgb[35:45, 35:45] = 83                       # a background-coloured hole inside
    sil = rigfill.picture_silhouette(rgb)
    assert sil[40, 40] and sil[25, 25] and not sil[5, 5] and not sil[70, 30]


def test_plan_paints_plain_skin_under_the_facial_features():
    H, W = 120, 120
    rgb = np.full((H, W, 3), 80, np.uint8)
    face = rect(H, W, 10, 80, 30, 90)
    hair = rect(H, W, 5, 30, 25, 95)
    nose = rect(H, W, 40, 50, 55, 65)
    rgb[face] = (225, 160, 135)
    rgb[hair] = (40, 150, 110)
    rgb[nose] = (200, 120, 100)
    jobs = peel.plan([("face", face), ("nose", nose), ("hair_front", hair)], rgb, facial={"nose"})
    su = [j["skin_under"] for j in jobs if "skin_under" in j]
    assert su == [{"tag": "face", "features": ["nose"]}]
    head = next(j for j in jobs if j.get("kind") == "head")
    assert head["claim_unowned"] is True


def test_split_hair_keeps_visible_long_hair_in_front():
    H, W = 100, 100
    nm = np.full((H, W), 0.4)
    face = rect(H, W, 20, 60, 30, 70)
    nm[face] = 0.45
    top = rect(H, W, 10, 20, 30, 70)
    nm[top] = 0.47
    side = rect(H, W, 20, 90, 10, 25)          # long hair beside the face, a bit farther
    nm[side] = 0.42
    behind = rect(H, W, 62, 75, 75, 90)        # hair behind the neck
    nm[behind] = 0.2
    front, back = masks.split_hair(top | side | behind, nm, head=face)
    assert front[15, 50] and front[50, 15] and back[70, 80] and not back[50, 15]
    front, back = masks.split_hair(top | side, nm, head=face)
    assert back is None and front.sum() == (top | side).sum()


def test_plan_builds_back_hair_when_the_split_found_none():
    H, W = 120, 120
    rgb = np.full((H, W, 3), 80, np.uint8)
    face = rect(H, W, 20, 80, 30, 90)
    hair = rect(H, W, 5, 30, 25, 95)
    rgb[face] = (225, 160, 135)
    rgb[hair] = (40, 150, 110)
    jobs = peel.plan([("face", face), ("hair_front", hair)], rgb)
    bp = [j["back_panel"] for j in jobs if "back_panel" in j]
    assert bp == [{"of": ["hair_front"], "tag": "hair_back", "hair": True, "below": "face"}]


def test_fill_node_finds_the_run_folders():
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "nodes_fill", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                   "ComfyUI-AutoSplit-Orchestrator", "nodes_fill.py"))
    nf = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(nf)
    rep = "Parts: 18\n  WARN  something\n  Output: C:\\out\\autosplit_eval\\p1_body\\f2b"
    assert nf.run_dir_from_report(rep) == "C:\\out\\autosplit_eval\\p1_body\\f2b"
    assert nf.run_dir_from_report("") is None
    opts = ["Flux1\\x.safetensors", "Flux2\\flux-2-klein-9b-int8-convrot.safetensors",
            "Flux2\\flux-2-klein-9b-kv-fp8.safetensors", "Flux2\\flux-2-klein-4b-fp8.safetensors"]
    assert nf._pick(opts, "klein", "4b").endswith("4b-fp8.safetensors")
    assert nf._pick(opts, "klein", "9b", "fp8").endswith("kv-fp8.safetensors")


def test_fill_node_names_the_passes_saved_without_transparency():
    import importlib.util
    import json
    import tempfile
    from PIL import Image
    spec = importlib.util.spec_from_file_location(
        "nodes_fill", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                   "ComfyUI-AutoSplit-Orchestrator", "nodes_fill.py"))
    nf = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(nf)
    root = tempfile.mkdtemp()

    def pass_dir(name, mode):
        d = os.path.join(root, name)
        os.makedirs(d)
        files = []
        if mode:
            a = np.zeros((20, 20, 4), np.uint8)
            a[5:15, 5:15] = (200, 100, 50, 255)
            solid = np.where(a[..., 3:] > 0, a[..., :3], 255).astype(np.uint8)
            im = Image.fromarray(a) if mode == "alpha" else Image.fromarray(solid)
            im.save(os.path.join(d, "x_part.png"))
            files = [{"tag": "part", "file": "x_part.png"}]
        with open(os.path.join(d, "parts_metadata.json"), "w") as f:
            json.dump({"parts": files}, f)
        return d

    body_a, body_s = pass_dir("ba", "alpha"), pass_dir("bs", "solid")
    face_a, face_s, face_0 = pass_dir("fa", "alpha"), pass_dir("fs", "solid"), pass_dir("f0", None)
    assert nf.opaque_passes([body_a, face_a]) == []
    assert nf.opaque_passes([body_a, face_s]) == ["facial"]
    assert nf.opaque_passes([body_s, face_s]) == ["body", "facial"]
    assert nf.opaque_passes([body_a, face_0]) == []


def test_peel_first_joins_the_hidden_part_without_a_seam():
    from autosplit_core.fillmerge import peel_first
    H, W = 80, 120
    shirt = np.array([200, 190, 160], np.uint8)
    src = np.zeros((H, W, 3), np.uint8)
    src[:] = (90, 90, 90)
    src[10:70, 10:110] = shirt
    src[10:70, 60:110] = (120, 80, 40)            # a jacket over the right half
    src[10:70, 58:60] = (20, 20, 20)              # its outline, which no part owns
    src[30:40, 50:58] = (80, 60, 40)              # its cast shadow on the shirt
    own = np.zeros((H, W), bool)
    own[10:70, 10:58] = True
    may = np.zeros((H, W), bool)
    may[10:70, 58:110] = True                     # the jacket and the outline
    A = np.zeros((H, W), bool)
    A[10:70, 10:100] = True                       # the shirt in the peel
    paint = np.zeros((H, W, 3), np.uint8)
    paint[:] = (90, 90, 90)
    paint[A] = shirt
    S, rgb, w, fid = peel_first(src, paint, A, own, may)
    assert S[10:70, 10:100].all() and not S[:, 101:].any()       # one piece, outline closed
    assert np.abs(rgb[40:50, 56:62].astype(int) - shirt).max() <= 3  # no seam or outline left
    assert np.abs(rgb[32:38, 52:56].astype(int) - shirt).max() <= 3  # cast shadow gone
    assert w[45:55, 20:40].min() > 0.99                           # picture kept where it agrees
    # a peel that redrew the part keeps the picture, only the seam is cleaned
    paint[A] = (60, 140, 200)
    S, rgb, w, fid = peel_first(src, paint, A, own, may)
    assert fid < 0.85 and S[10:70, 10:100].all()
    assert np.abs(rgb[45:55, 20:40].astype(int) - shirt).max() <= 1   # picture kept
    assert np.abs(rgb[45:55, 56:58].astype(int) - shirt).max() <= 3   # band from its own colour


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    failed = 0
    for fn in fns:
        try:
            fn()
            print("ok   ", fn.__name__)
        except AssertionError as e:
            failed += 1
            print("FAIL ", fn.__name__, e)
    print("%d/%d passed" % (len(fns) - failed, len(fns)))
    sys.exit(1 if failed else 0)
