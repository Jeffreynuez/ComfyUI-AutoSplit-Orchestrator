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
from autosplit_core import drawing, labels, masks, ordering, ownership, peel, rigfill, sides  # noqa: E402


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


def test_what_is_worn_on_a_limb_is_drawn_in_front_of_it():
    w, r = ordering.worn_on, ordering.prior_rank
    assert w("left leg armor", "left leg") and w("arm guard", "right arm")
    assert w("right_leg_wrap", "right leg") and w("left shin brace", "left shin")
    assert not w("left leg armor", "right leg")          # the other side's
    assert not w("left upper arm", "left arm")           # a piece of the limb, not worn on it
    assert not w("left leg", "left leg armor")
    assert r("left leg armor") < r("left leg") and r("right arm guard") < r("right upper arm")
    assert r("waist wrap") < r("skirt")
    # armour below a bare thigh: the two only touch, and the depth map calls the
    # thigh nearer. The names settle it, so the fill can run the leg under.
    img = np.full((120, 80, 3), 235, np.uint8)
    leg = np.zeros((120, 80), bool); leg[10:60, 25:55] = True
    arm = np.zeros((120, 80), bool); arm[60:110, 22:58] = True
    img[leg] = (190, 120, 90); img[arm] = (70, 90, 80)
    near = np.zeros((120, 80), np.float32); near[leg] = 0.9; near[arm] = 0.3
    res = ordering.compute_order(img, {"right leg": leg, "right leg armor": arm}, near=near)
    assert res["z_order"]["right leg armor"] < res["z_order"]["right leg"], res["edges"]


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
    assert "bandeau top" in base["prompt"] and "{colour}" not in base["prompt"]   # never a topless base body
    assert "soft, simple shading" in base["prompt"]
    skirt_job = next(j for j in jobs if j.get("name") == "garment_skirt")
    assert "the light green sash that lies over the green skirt" in skirt_job["prompt"]
    assert not skirt_job["hard"] and "model" not in skirt_job    # the node picks the model, not the plan
    # the peel is also split with plain names for a skirt: the part is found by position among them
    assert skirt_job["parts"] == {"skirt": ["skirt", "green skirt"]} and "shorts" in skirt_job["sam_labels"]
    assert any("hull" in j and j["hull"]["tag"] == "hair_back" for j in jobs)


def test_part_list_reads_group_lines():
    text = ("face\nhair\n# a note\nwaist wrap = red sash + leather belt\nhead = face + hair_front\n\nleft hand\n"
            "skirt = tan skirt\ndress = loincloth + braided border - tan skirt - t-shirt")
    labs, groups, cuts = labels.parse_part_list(text, derived=["hair_front", "hair_back"])
    # each label once; derived names are not prompts; a hyphen inside a word is not an operator
    assert labs == ["face", "hair", "red sash", "leather belt", "left hand", "tan skirt", "loincloth", "braided border", "t-shirt"]
    assert groups == {"waist wrap": ["red sash", "leather belt"], "head": ["face", "hair_front"],
                      "skirt": ["tan skirt"], "dress": ["loincloth", "braided border"]}
    assert cuts == {"dress": ["tan skirt", "t-shirt"]}
    plain = labels.plain_lines(text)
    assert plain == ["face", "hair", "left hand"]
    # "t-shirt" is only ever cut away: not a part
    assert labels.part_names(labs, groups, cuts, plain) == ["head", "hair", "waist wrap", "left hand", "skirt", "dress"]
    assert labels.parse_part_list("torso\n= nothing\nbelt =") == (["torso", "belt"], {}, {})
    assert labels.line("dress", ["loincloth", "braided border"], ["tan skirt"]) == "dress = loincloth + braided border - tan skirt"
    assert labels.parse_part_list(labels.line("dress", ["a", "b"], ["c"]))[1:] == ({"dress": ["a", "b"]}, {"dress": ["c"]})


def _item(name, mask, score=0.8, flags=()):
    return {"name": name, "mask": mask, "source": name, "score": score, "prompt": name,
            "n_inst": 1, "lr_source": None, "flags": list(flags)}


def test_group_pieces_become_one_part():
    H, W = 40, 60
    sash, belt, face, torso = rect(H, W, 10, 20, 5, 55), rect(H, W, 14, 17, 5, 55), rect(H, W, 0, 8, 20, 40), rect(H, W, 8, 40, 10, 50)
    items = [_item("face", face), _item("torso", torso), _item("red sash", sash, 0.6),
             _item("leather belt", belt, 0.4, ["low_confidence"]), _item("buckle", None, 0.0, ["not_detected"]),
             _item("cape", None, 0.0, ["not_detected"])]
    out, notes = labels.merge_groups(items, {"waist wrap": ["red sash", "leather belt", "buckle"], "cloak": ["cape"]})
    by = {it["name"]: it for it in out}
    assert [it["name"] for it in out] == ["face", "torso", "waist wrap", "cloak"]   # at its first piece's place
    ww = by["waist wrap"]
    assert (ww["mask"] == (sash | belt)).all() and abs(ww["score"] - 0.5) < 1e-6
    assert ww["flags"] == ["low_confidence", "group_piece_missing"]
    assert [(g["label"], g["found"]) for g in ww["group"]] == [("red sash", True), ("leather belt", True), ("buckle", False)]
    assert by["cloak"]["mask"] is None and "not_detected" in by["cloak"]["flags"]   # no piece found: the part is missing
    assert any("GROUP 'waist wrap' = red sash (0.60) + leather belt (0.40) + buckle (not found)" in n for n in notes)
    assert labels.merge_groups(items, {})[0] is items


def test_group_line_cuts_a_piece_away():
    """A prompt finds the dress's front panel together with the skirt cloth
    under it; the skirt has a prompt of its own. The dress is the first minus
    the second, the skirt stays a part, and a label that is only cut away
    (the pouch here) does not become one."""
    H, W = 60, 60
    cloth, panel, braid, pouch = rect(H, W, 20, 50, 5, 55), rect(H, W, 20, 55, 22, 38), rect(H, W, 30, 34, 5, 55), rect(H, W, 22, 30, 8, 18)
    items = [_item("loincloth", cloth | panel), _item("braided border", braid), _item("tan skirt", cloth & ~panel & ~braid),
             _item("pouch", pouch)]
    groups, cuts = {"skirt": ["tan skirt"], "dress": ["loincloth", "braided border"]}, {"dress": ["tan skirt", "pouch"]}
    out, notes = labels.merge_groups(items, groups, cuts)
    by = {it["name"]: it for it in out}
    assert sorted(by) == ["dress", "skirt"]
    assert (by["dress"]["mask"] == ((panel | braid) & ~pouch)).all()
    assert (by["skirt"]["mask"] == (cloth & ~panel & ~braid)).all()
    assert [(g["label"], bool(g.get("cut"))) for g in by["dress"]["group"]] == [
        ("loincloth", False), ("braided border", False), ("tan skirt", True), ("pouch", True)]
    assert any("GROUP 'dress' = loincloth (0.80) + braided border (0.80) - tan skirt (0.80) - pouch (0.80)" in n for n in notes)
    # written on a line of its own, the pouch stays a part
    out2, _ = labels.merge_groups(items, groups, cuts, plain=["pouch"])
    assert "pouch" in [it["name"] for it in out2]


def test_plan_splits_an_edit_with_the_group_line_of_a_grouped_part():
    H, W = 200, 200
    rgb = np.full((H, W, 3), 80, np.uint8)
    wrap = rect(H, W, 90, 120, 50, 150)
    pouch = rect(H, W, 95, 125, 60, 95)             # hangs over the wrap
    rgb[wrap] = (150, 30, 30)
    rgb[pouch] = (110, 80, 50)
    line = "waist wrap = red sash + leather belt"
    jobs = peel.plan([("waist wrap", wrap), ("pouch", pouch)], rgb, lines={"waist wrap": line})
    job = next(j for j in jobs if j.get("kind") and "waist wrap" in j.get("targets", []))
    # the edit is split with the same line, so the part comes back as "waist wrap"
    assert line in job["sam_labels"] and "waist wrap" not in job["sam_labels"]
    assert job["parts"]["waist wrap"][0] == "waist wrap"


def test_base_layer_takes_the_outfits_accent_colour():
    rng = np.random.default_rng(5)
    leather = np.clip(rng.normal((110, 80, 50), 6, (6000, 3)), 0, 255).astype(np.uint8)     # browns: muted
    cloth = np.clip(rng.normal((225, 215, 185), 6, (5000, 3)), 0, 255).astype(np.uint8)     # cream
    sash = np.clip(rng.normal((120, 20, 20), 6, (1500, 3)), 0, 255).astype(np.uint8)        # the accent
    assert peel.accent_colour(np.concatenate([leather, cloth, sash])) == "dark red"
    assert peel.accent_colour(np.concatenate([leather, cloth])) is None                    # nothing stands out
    assert peel.accent_colour(sash[:50]) is None
    t = peel.base_layer_text(peel.BASE_LAYER, "dark red")
    assert t.startswith("a plain dark red bandeau top and plain dark red high-waisted boyshort briefs")
    assert peel.base_layer_text(peel.BASE_LAYER, None).startswith("a plain bandeau top and plain high-waisted boyshort briefs")
    assert peel.base_layer_text("plain grey shorts", "dark red") == "plain grey shorts"     # the user's wording as typed
    # in a plan: a skin torso under a brown shirt with a red sash on it
    H, W = 240, 200
    rgb = np.full((H, W, 3), 80, np.uint8)
    face, torso = rect(H, W, 10, 50, 70, 130), rect(H, W, 50, 200, 60, 140)
    shirt, sash_m = rect(H, W, 60, 190, 55, 145), rect(H, W, 120, 140, 55, 145)
    rgb[face] = rgb[torso] = (225, 160, 135)
    rgb[shirt] = (110, 80, 50)
    rgb[sash_m] = (120, 20, 20)
    jobs = peel.plan([("torso", torso), ("face", face), ("shirt", shirt), ("sash", sash_m)], rgb)
    base = next(j for j in jobs if j.get("name") == "base_body")
    assert "plain dark red bandeau top" in base["prompt"] and base["base_layer"].count("dark red") == 2
    base = next(j for j in peel.plan([("torso", torso), ("face", face), ("shirt", shirt), ("sash", sash_m)], rgb,
                                     base_layer="plain grey shorts") if j.get("name") == "base_body")
    assert "wearing only plain grey shorts." in base["prompt"]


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
    assert job["removes"] == ["right arm"] and job["hard"]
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
    rgb = np.full((300, 300, 3), 83, np.uint8)
    rgb[40:260, 40:260] = (200, 150, 120)
    rgb[60:66, 60:66] = 83                       # a small background-coloured detail inside
    rgb[120:200, 120:200] = 83                   # the background seen through (arm akimbo)
    sil = rigfill.picture_silhouette(rgb)
    assert sil[62, 62] and sil[50, 50] and not sil[5, 5] and not sil[280, 30]
    assert not sil[160, 160]
    assert rigfill.picture_silhouette(rgb, max_hole=None)[160, 160]
    assert tuple(rigfill.background_colour(rgb)) == (83, 83, 83)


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


def test_gap_strips_go_back_to_their_part_and_the_line_to_the_front_part():
    from autosplit_core import gaps
    H, W = 60, 120
    rgb = np.zeros((H, W, 3), np.uint8)
    rgb[:, :58] = (200, 190, 160)                 # shirt (behind)
    rgb[:, 58:62] = (20, 20, 20)                  # the line drawn between them
    rgb[:, 62:] = (120, 80, 40)                   # jacket (in front)
    owner = np.full((H, W), -1, np.int32)
    owner[:, :52] = 0                             # both masks stop short of the line
    owner[:, 68:] = 1
    free = owner < 0
    assert gaps.thin(free, 21)[30, 60] and not gaps.thin(free, 9)[30, 60]
    got = gaps.assign(owner, gaps.thin(free, 21), [0, 1], reach=8, rgb=rgb)
    assert (owner[:, 52:58] == 0).all()           # the shirt's own rim
    assert (owner[:, 58:] == 1).all()             # the line and the jacket's rim: the part in front
    assert got == {0: 6 * H, 1: 10 * H}
    # a wide region is not a strip; a small island joins the part round it
    owner[:] = 0
    owner[20:40, 30:60] = -1
    assert not gaps.thin(owner < 0, 9)[30, 45]
    owner[5:8, 100:103] = -1
    got, left = gaps.absorb_small(owner, owner < 0, [0], max_px=50)
    assert (owner[5:8, 100:103] == 0).all() and left == [(600, 30, 20, 60, 40)]


def test_unmix_and_edge_alpha_give_the_picture_back():
    from autosplit_core.fillmerge import unmix
    rng = np.random.default_rng(1)
    c = rng.integers(0, 256, (500, 3)).astype(np.uint8)
    p = rng.integers(0, 256, (500, 3)).astype(np.uint8)
    for at_least in (None, rng.random(500).astype(np.float32)):
        k, a = unmix(c, p, at_least)
        af = a[:, None] / 255.0
        back = af * k + (1 - af) * p
        assert np.abs(back - c).max() <= 1.5
    k, a = unmix(np.array([[60, 50, 40]], np.uint8), np.array([[200, 180, 160]], np.uint8))
    assert 150 < a[0] < 255 and k.max() < 60      # a shadow: dark and see-through
    k, a = unmix(np.array([[10, 10, 10]], np.uint8), np.array([[200, 180, 160]], np.uint8))
    assert a[0] == 255                            # an outline: solid
    # the outer edge: half part, half background
    f, b = np.array([[20, 20, 20]] * 3, np.uint8), np.array([222, 222, 222], np.uint8)
    c = np.array([[121, 121, 121], [20, 20, 20], [60, 200, 60]], np.uint8)
    al = rigfill.edge_alpha(c, f, b)
    assert abs(al[0] - 0.5) < 0.01 and al[1] == 1.0 and al[2] == 1.0     # mix, part, not a mix


def _shirt_and_jacket():
    """A shirt with a jacket over its right half: the jacket's outline and a
    strand of it lie on the shirt's visible pixels, and it casts a shadow."""
    H, W = 640, 1120
    shirt, jacket, bgc = (200, 190, 160), (120, 80, 40), (90, 90, 90)
    src = np.full((H, W, 3), bgc, np.uint8)
    src[80:560, 80:960] = shirt
    src[80:560, 560:960] = jacket
    src[80:560, 554:560] = (20, 20, 20)           # the jacket's outline
    src[240:250, 500:554] = jacket                # a strand of it over the shirt
    src[360:440, 546:554] = (150, 142, 120)       # its shadow on the shirt
    peel_img = np.full((H, W, 3), bgc, np.uint8)
    peel_img[80:560, 80:880] = shirt              # the shirt with the jacket taken away
    return H, W, src, peel_img, shirt, jacket


def test_front_marks_finds_the_outline_strand_and_shadow_of_the_part_in_front():
    from autosplit_core import fillmerge
    H, W, src, peel_img, shirt, jacket = _shirt_and_jacket()
    owner = np.full((H, W), -1, np.int32)
    owner[80:560, 80:557] = 0                     # the shirt's mask runs onto the outline
    owner[80:560, 557:960] = 1
    own, A = owner == 0, rect(H, W, 80, 560, 80, 880)
    paint, de, fid = fillmerge.local_cast(src, peel_img, own & A)
    assert fid > 0.85
    give, to = fillmerge.front_marks(src, paint, de, own, A, owner, 0, band=1, shadow_reach=14, grow=14,
                                     inside=3)
    assert give[300, 555] and give[245, 510] and give[400, 550]   # outline, strand, shadow
    assert not give[150, 300] and (to[give] == 1).all()           # the shirt itself stays
    # a peel that redrew the part does not agree with the picture: the merge
    # then leaves the part's edges alone
    other = peel_img.copy()
    other[80:560, 80:880] = (60, 140, 200)
    assert fillmerge.local_cast(src, other, own & A)[2] < 0.85
    # the other way round: a jacket mask reaching onto the shirt gives it back
    owner[80:560, 548:557] = 1
    own = owner == 0
    paint, de, fid = fillmerge.local_cast(src, peel_img, own & A)
    mine, veiled = fillmerge.back_marks(src, paint, de, own, A, owner, 0, reach=4)
    assert mine[150, 549] and not mine[150, 556] and not mine[245, 549]   # shirt back; outline, strand not


def _write_pass(folder, W, H, parts, character="t", facial=False):
    """A schema-2 pass folder: parts = [(tag, mask, HxWx3 rgb)], back to front."""
    import json
    from PIL import Image
    os.makedirs(folder)
    entries = []
    for k, (tag, m, rgb) in enumerate(parts):
        x0, y0, x1, y1 = ownership.bbox(m)
        rgba = np.zeros((y1 - y0, x1 - x0, 4), np.uint8)
        rgba[..., :3] = rgb[y0:y1, x0:x1]
        rgba[..., 3] = m[y0:y1, x0:x1] * 255
        fn = "%s_%s.png" % (character, tag.replace(" ", "_"))
        Image.fromarray(rgba).save(os.path.join(folder, fn))
        entries.append({"tag": tag, "file": fn, "xyxy": [x0, y0, x1, y1], "xyxy_full": [x0, y0, x1, y1],
                        "draw_index": k, "z_order": len(parts) - 1 - k, "flags": []})
    with open(os.path.join(folder, "parts_metadata.json"), "w") as f:
        json.dump({"schema_version": 2, "character": character, "pass": "facial" if facial else "body",
                   "image_size": [W, H], "crop_transform": None, "parts": entries}, f)
    return folder


def _on_canvas(part, H, W):
    full = np.zeros((H, W, 4), np.uint8)
    full[part.y0:part.y0 + part.rgba.shape[0], part.x0:part.x0 + part.rgba.shape[1]] = part.rgba
    return full


def test_fill_merge_gives_the_picture_back_and_keeps_the_part_behind_clean():
    import json
    import tempfile
    from PIL import Image
    from autosplit_core import checks, fillmerge
    from autosplit_core.parts import back_to_front, load_pass
    H, W, src, peel_img, shirt, jacket = _shirt_and_jacket()
    root = tempfile.mkdtemp()
    # the split: both masks stop short of the parts' edges, and the shirt's runs onto the outline
    body = _write_pass(os.path.join(root, "body"), W, H, [
        ("shirt", rect(H, W, 84, 556, 84, 557), src), ("jacket", rect(H, W, 84, 556, 564, 956), src)])
    run = _write_pass(os.path.join(root, "peel"), W, H, [("shirt", rect(H, W, 82, 558, 82, 878), peel_img)])
    Image.fromarray(peel_img).save(os.path.join(root, "peel.png"))
    plan = [{"image": os.path.join(root, "peel.png"), "run": run, "parts": {"shirt": ["shirt"]}}]
    out = os.path.join(root, "filled")
    lines = []
    fillmerge.merge([body], src, plan, out, log=lines.append)
    with open(os.path.join(out, "parts_metadata.json")) as f:
        meta = json.load(f)
    # the parts put back together are the picture
    assert meta["fill"]["mode"] == "exact_rest_pose" and any("rest pose" in ln for ln in lines)
    assert meta["fill"]["rest_pose"]["differs_px"] == 0 and meta["fill"]["rest_pose"]["missing_px"] == 0
    parts = {p.tag: p for p in load_pass(out)}
    res = checks.rest_pose(back_to_front(list(parts.values())), src)
    assert res["differs_px"] == 0 and res["missing_px"] == 0
    sh, jk = _on_canvas(parts["shirt"], H, W), _on_canvas(parts["jacket"], H, W)
    # the shirt continues under the jacket, in one piece, in its own colour:
    # no outline, no strand, no hard-edged shadow left on it
    assert (sh[90:550, 90:870, 3] == 255).all()
    assert np.abs(sh[90:550, 90:870, :3].astype(int) - shirt).max() <= 12
    # ...because they are the jacket's: outline solid, strand all but solid, shadow dark and see-through
    assert jk[300, 556, 3] == 255 and jk[245, 510, 3] >= 200
    assert np.abs(jk[245, 510, :3].astype(int) - jacket).max() <= 25
    assert 0 < jk[400, 550, 3] < 200 and jk[400, 550, :3].max() < 100
    # the character's outer edge is the picture's, never a pixel of background colour kept solid
    assert sh[300, 80, 3] == 255 and jk[300, 959, 3] == 255 and sh[300, 78, 3] == 0


def test_fill_merge_closes_the_slit_a_short_peel_leaves():
    import tempfile
    from PIL import Image
    from autosplit_core import fillmerge
    from autosplit_core.parts import load_pass
    H, W = 640, 1120
    src = np.full((H, W, 3), 90, np.uint8)
    src[80:560, 80:960] = (200, 190, 160)
    src[80:560, 560:960] = (120, 80, 40)
    peel_img = np.full((H, W, 3), 90, np.uint8)
    peel_img[80:560, 80:880] = (200, 190, 160)
    root = tempfile.mkdtemp()
    body = _write_pass(os.path.join(root, "body"), W, H, [
        ("shirt", rect(H, W, 80, 560, 80, 560), src), ("jacket", rect(H, W, 80, 560, 560, 960), src)])
    # the peel's own split misses a 2 px strip right where the jacket's edge was
    a = rect(H, W, 80, 560, 80, 560) | rect(H, W, 80, 560, 562, 880)
    run = _write_pass(os.path.join(root, "peel"), W, H, [("shirt", a, peel_img)])
    Image.fromarray(peel_img).save(os.path.join(root, "peel.png"))
    out = os.path.join(root, "filled")
    fillmerge.merge([body], src, [{"image": os.path.join(root, "peel.png"), "run": run,
                                   "parts": {"shirt": ["shirt"]}}], out, log=lambda s: None)
    sh = _on_canvas({p.tag: p for p in load_pass(out)}["shirt"], H, W)
    assert (sh[300, 90:870, 3] == 255).all()              # no see-through slit at x 560-561
    assert np.abs(sh[300, 555:566, :3].astype(int) - (200, 190, 160)).max() <= 6


def test_extra_piece_is_named_after_its_neighbour_and_placed_by_depth():
    from autosplit_core import extras
    H, W = 200, 300
    owner = np.full((H, W), -1, np.int32)
    owner[20:180, 20:150] = 0                     # tunic
    owner[20:180, 150:280] = 1                    # belt
    owner[80:120, 100:150] = -1                   # a pouch nobody asked for, mostly on the tunic
    free = np.zeros((H, W), bool)
    free[80:120, 100:150] = True
    free[5:8, 290:295] = True                     # a speck: too small to be a part
    pieces = extras.find(owner, free, np.array([True, True]), min_px=100)
    assert len(pieces) == 1 and pieces[0]["area"] == 40 * 50 and pieces[0]["box"] == (100, 80, 150, 120)
    t = pieces[0]["touches"]
    assert t[0] > t[1] > 0                        # touches the tunic most, the belt too
    near = np.full((H, W), 0.5, np.float32)
    assert extras.depth_votes(pieces[0], owner, near) == ([], [])
    assert extras.position(pieces[0], [], []) == ("after", 0, "border")          # in front of the tunic
    assert extras.position(pieces[0], [], [], under=[0, 1]) == ("before", 0, "skin")
    near[80:120, 100:150] = 0.9                   # nearer than both
    front, behind = extras.depth_votes(pieces[0], owner, near)
    assert sorted(front) == [0, 1] and behind == []
    assert extras.position(pieces[0], front, behind) == ("after", 1, "depth")
    near[80:120, 100:150] = 0.1                   # farther than both
    front, behind = extras.depth_votes(pieces[0], owner, near)
    assert front == [] and extras.position(pieces[0], front, behind) == ("before", 0, "depth")


def test_a_cord_no_label_found_stays_a_piece_and_a_drawn_line_does_not():
    """Two thin things cross the shirt, cut out of its mask by the split: a
    cord as wide as a cord is (wider than a drawn line, the colour of neither
    neighbour) and a dark outline. The line goes to the shirt, as outlines do;
    the cord is a thing of its own and becomes an extra part, with the shirt
    running on under it."""
    import json
    import tempfile
    from PIL import Image
    from autosplit_core import fillmerge
    from autosplit_core.parts import load_pass
    H, W, src, peel_img, shirt, jacket = _shirt_and_jacket()
    cord, line = rect(H, W, 300, 307, 150, 450), rect(H, W, 200, 202, 150, 450)
    src[cord] = (230, 60, 60)             # not the shirt in shadow either: another hue
    src[line] = (25, 20, 20)
    root = tempfile.mkdtemp()
    shirt_mask = rect(H, W, 84, 556, 84, 557) & ~cord & ~line
    body = _write_pass(os.path.join(root, "body"), W, H, [
        ("shirt", shirt_mask, src), ("jacket", rect(H, W, 84, 556, 564, 956), src)])
    run = _write_pass(os.path.join(root, "peel"), W, H, [("shirt", rect(H, W, 82, 558, 82, 878), peel_img)])
    Image.fromarray(peel_img).save(os.path.join(root, "peel.png"))
    plan = [{"image": os.path.join(root, "peel.png"), "run": run, "parts": {"shirt": ["shirt"]}}]
    out = os.path.join(root, "filled")
    fillmerge.merge([body], src, plan, out, log=lambda s_: None)
    with open(os.path.join(out, "parts_metadata.json")) as f:
        meta = json.load(f)
    assert meta["fill"]["extra_parts"] == ["shirt extra 1"], meta["fill"]["extra_parts"]
    assert meta["fill"]["rest_pose"]["missing_px"] == 0 and meta["fill"]["rest_pose"]["differs_px"] == 0
    parts = {p.tag: p for p in load_pass(out)}
    ex = _on_canvas(parts["shirt extra 1"], H, W)
    assert (ex[301:306, 160:440, 3] == 255).all() and (ex[301:306, 160:440, :3] == (230, 60, 60)).all()
    assert (ex[200:202, 150:450, 3] == 0).all()                       # the outline is not part of it
    sh = _on_canvas(parts["shirt"], H, W)
    assert (sh[200:202, 160:440, 3] == 255).all()                     # the shirt took its outline back
    assert (sh[301:306, 160:440, 3] == 255).all()                     # and runs on under the cord, from the peel
    assert np.abs(sh[301:306, 160:440, :3].astype(int) - shirt).max() <= 12


def test_limb_ball_is_the_end_of_the_limb_nearest_the_torso():
    H, W = 200, 120
    arm = rect(H, W, 30, 170, 40, 80)                      # hangs down, 40 wide
    ball = rigfill.limb_ball(arm, toward=(60, 0))
    ys = np.nonzero(ball)[0]
    assert ball.any() and (ball & ~arm).sum() == 0
    assert ys.min() == 30 and 55 <= ys.max() <= 80        # the top of it, about one thickness deep
    low = rigfill.limb_ball(arm, toward=(60, 199))
    assert np.nonzero(low)[0].max() == 169 and np.nonzero(low)[0].min() >= 120


def test_trunk_gives_a_built_torso_a_riggers_outline():
    """The edit's split calls a block 'torso'. Next to it lie: unclaimed skin
    along the shoulder line, a neck standing in a notch, an arm drawn in
    front, an arm drawn behind, and a thin wedge of skin running off to the
    side. The outline takes the shoulder line, runs straight across under the
    neck (inside the neck only), takes the front arm's shoulder and nothing
    of the other arm, and leaves the wedge."""
    H, W = 320, 320
    torso = rect(H, W, 80, 300, 100, 220)
    torso[80:110, 140:180] = False                         # the notch the neck stands in
    neck = rect(H, W, 40, 110, 140, 180)
    band = rect(H, W, 62, 80, 100, 220) & ~neck            # skin along the shoulders no label claimed
    arm_front = rect(H, W, 70, 260, 50, 100)
    arm_back = rect(H, W, 70, 260, 220, 270)
    wedge = rect(H, W, 150, 156, 270, 315)                 # runs off past the far arm
    body = torso | neck | band | arm_front | arm_back | wedge
    blocked = neck | arm_front | arm_back
    out = rigfill.trunk(torso, body, blocked, arms=[arm_front], neck=neck, reach=30, grain=7, figure=body)
    assert (out & torso).sum() == torso.sum()
    assert out[70, 110] and out[70, 210]                   # the shoulder line
    assert out[95, 160] and not out[60, 160]               # under the neck, to the line across, no further up
    assert out[85, 60] and not out[240, 75]                # the front arm's shoulder, not the arm
    assert not (out & arm_back).any() and not (out & wedge).any()
    plain = rigfill.trunk(torso, body, blocked, arms=(), neck=neck, reach=30, grain=7, figure=body)
    assert not (plain & arm_front).any()


def test_hidden_islands_across_a_seam_are_one_for_a_built_part():
    """An edit's torso comes back as two shapes, the chest and the briefs,
    with a seam of a few pixels between them. Only the chest touches what the
    part owns. With a gap allowed the briefs stay; a cuff floating far off
    still goes."""
    from autosplit_core.fillmerge import keep_islands
    H, W = 120, 80
    own = rect(H, W, 5, 12, 20, 60)                 # the visible neck
    chest, briefs, cuff = rect(H, W, 12, 60, 20, 60), rect(H, W, 64, 90, 22, 58), rect(H, W, 108, 116, 5, 15)
    add = chest | briefs | cuff
    kept = keep_islands(add, own, add.sum(), 0.5, reach=2)
    assert kept[30, 40] and not kept[75, 40] and not kept[110, 10]
    kept = keep_islands(add, own, add.sum(), 0.5, reach=2, gap=3)
    assert kept[30, 40] and kept[75, 40] and not kept[110, 10]
    assert not kept[62, 40]                         # the seam itself is not painted in


def test_a_braid_on_bare_skin_is_not_claimed_speck_by_speck():
    """The split found half a torso; the rest of the chest is bare skin no part
    owns, with a braid lying on it that no label found. The braid is dark with
    skin-coloured flecks all through it. The torso, built out from an edit
    that shows the chest bare, claims the skin, and none of the braid: not
    its flecks either, or the braid's pattern would stay painted on the body."""
    import json
    import tempfile
    from PIL import Image
    from autosplit_core import fillmerge
    from autosplit_core.parts import load_pass
    H, W = 640, 1120
    skin, dark, fleck = (200, 140, 110), (70, 45, 40), (188, 130, 102)
    src = np.full((H, W, 3), 245, np.uint8)
    chest = rect(H, W, 100, 540, 100, 900)
    src[chest] = skin
    band = rect(H, W, 300, 320, 560, 860)                 # the braid, on the unowned half
    yy, xx = np.mgrid[0:H, 0:W]
    src[band] = dark
    src[band & (((yy // 4) + (xx // 4)) % 2 == 0)] = fleck
    peel_img = np.full((H, W, 3), 245, np.uint8)
    peel_img[chest] = skin                                # the edit: the chest without the braid
    root = tempfile.mkdtemp()
    body = _write_pass(os.path.join(root, "body"), W, H, [("torso", rect(H, W, 100, 540, 100, 500), src)])
    run = _write_pass(os.path.join(root, "peel"), W, H, [("torso", chest, peel_img)])
    Image.fromarray(peel_img).save(os.path.join(root, "peel.png"))
    plan = [{"image": os.path.join(root, "peel.png"), "run": run, "parts": {"torso": ["torso"]}, "claim_unowned": True}]
    out = os.path.join(root, "filled")
    lines = []
    fillmerge.merge([body], src, plan, out, log=lines.append)
    with open(os.path.join(out, "parts_metadata.json")) as f:
        meta = json.load(f)
    assert meta["fill"]["extra_parts"] == ["torso extra 1"], (meta["fill"]["extra_parts"], lines)
    assert meta["fill"]["rest_pose"]["missing_px"] == 0 and meta["fill"]["rest_pose"]["differs_px"] == 0
    parts = {p.tag: p for p in load_pass(out)}
    ex = _on_canvas(parts["torso extra 1"], H, W)
    # the whole braid, flecks and all (but for a pixel of fringe on the flecks along its edge)
    assert (ex[rect(H, W, 302, 318, 562, 858)][:, 3] == 255).all() and (ex[band][:, 3] == 255).mean() > 0.9
    to = _on_canvas(parts["torso"], H, W)
    assert (to[chest & ~band][:, 3] == 255).all()         # the bare chest is the torso's now
    under = to[band][:, :3].astype(int)                   # under the braid: plain skin from the edit, no pattern
    assert (to[band][:, 3] == 255).all() and np.abs(under - skin).max() <= 12, np.abs(under - skin).max()


def test_fill_merge_writes_an_unlabelled_piece_as_its_own_part():
    import json
    import tempfile
    from PIL import Image
    from autosplit_core import fillmerge
    from autosplit_core.parts import back_to_front, load_pass
    H, W, src, peel_img, shirt, jacket = _shirt_and_jacket()
    src[440:520, 200:300] = (90, 60, 30)          # a pouch on the shirt: no label asked for it
    root = tempfile.mkdtemp()
    shirt_mask = rect(H, W, 84, 556, 84, 557) & ~rect(H, W, 436, 524, 196, 304)
    body = _write_pass(os.path.join(root, "body"), W, H, [
        ("shirt", shirt_mask, src), ("jacket", rect(H, W, 84, 556, 564, 956), src)])
    run = _write_pass(os.path.join(root, "peel"), W, H, [("shirt", rect(H, W, 82, 558, 82, 878), peel_img)])
    Image.fromarray(peel_img).save(os.path.join(root, "peel.png"))
    plan = [{"image": os.path.join(root, "peel.png"), "run": run, "parts": {"shirt": ["shirt"]}}]
    near = np.full((H, W), 0.4, np.float32)
    near[436:524, 196:304] = 0.9                  # the depth map has the pouch nearer than the shirt
    for depth, want in ((near, ["shirt", "shirt extra 1", "jacket"]), (1.0 - near, ["shirt extra 1", "shirt", "jacket"])):
        out = os.path.join(root, "filled_%d" % int(depth[450, 250] * 10))
        lines = []
        fillmerge.merge([body], src, plan, out, log=lines.append, depth=depth)
        with open(os.path.join(out, "parts_metadata.json")) as f:
            meta = json.load(f)
        assert meta["fill"]["extra_parts"] == ["shirt extra 1"] and meta["fill"]["unowned_px"] == 0
        assert meta["fill"]["rest_pose"]["missing_px"] == 0 and meta["fill"]["rest_pose"]["differs_px"] == 0
        assert [e["tag"] for e in sorted(meta["parts"], key=lambda e: e["draw_index"])] == want
        assert [p.tag for p in back_to_front(load_pass(out))] == want
        e = next(e for e in meta["parts"] if e["tag"] == "shirt extra 1")
        assert "extra" in e["flags"] and e["extra"]["touches"] == ["shirt"] and e["extra"]["placed_by"] == "depth"
        assert any("extra part: 'shirt extra 1'" in ln for ln in lines)
        parts = {p.tag: p for p in load_pass(out)}
        ex = _on_canvas(parts["shirt extra 1"], H, W)
        assert (ex[445:515, 205:295, 3] == 255).all() and (ex[445:515, 205:295, :3] == (90, 60, 30)).all()
        sh = _on_canvas(parts["shirt"], H, W)
        if want[1] == "shirt extra 1":
            # the pouch is in front: the shirt continues under it, from the peel
            assert (sh[445:515, 205:295, 3] == 255).all()
            assert np.abs(sh[445:515, 205:295, :3].astype(int) - shirt).max() <= 12
        else:
            assert (sh[445:515, 205:295, 3] == 0).all()
    # switched off, the piece stays missing and is reported
    out = os.path.join(root, "filled_off")
    fillmerge.merge([body], src, plan, out, log=lambda s: None, extra_min=None)
    with open(os.path.join(out, "parts_metadata.json")) as f:
        meta = json.load(f)
    assert meta["fill"]["extra_parts"] == [] and meta["fill"]["unowned_regions"][0]["area_px"] > 7000
    assert meta["fill"]["rest_pose"]["missing_px"] > 7000


# ------------------------------------------------- torso, checked peels --
def _clothed():
    """A clothed character with no torso in its split: face, bare legs, a
    tunic with a belt over it, shorts, and a neck no label asked for."""
    H, W = 640, 480
    skin, bgc = (228, 170, 140), (90, 90, 90)
    src = np.full((H, W, 3), bgc, np.uint8)
    face = rect(H, W, 40, 150, 180, 300)
    neck = rect(H, W, 150, 180, 215, 265)
    tunic = rect(H, W, 180, 380, 140, 340)
    belt = rect(H, W, 300, 330, 140, 340)
    shorts = rect(H, W, 380, 470, 150, 330)
    leg_r, leg_l = rect(H, W, 470, 620, 160, 230), rect(H, W, 470, 620, 250, 320)   # anatomical sides
    for m, c in ((face, skin), (neck, skin), (leg_l, skin), (leg_r, skin), (tunic, (236, 226, 190)),
                 (shorts, (95, 110, 60)), (belt, (90, 55, 30))):
        src[m] = c
    btf = [("left leg", leg_l), ("right leg", leg_r), ("face", face), ("shorts", shorts),
           ("tunic", tunic & ~belt), ("belt", belt)]
    # the base-body edit: the clothes gone, a plain top and briefs on the body
    edit = np.full((H, W, 3), bgc, np.uint8)
    body = rect(H, W, 180, 470, 160, 320)
    for m, c in ((face, skin), (neck, skin), (body, skin), (rect(H, W, 380, 620, 160, 230), skin),
                 (rect(H, W, 380, 620, 250, 320), skin), (rect(H, W, 190, 290, 160, 320), (170, 190, 180)),
                 (rect(H, W, 380, 440, 160, 320), (150, 150, 150))):
        edit[m] = c
    shapes = {"torso": body, "neck": neck, "right leg": rect(H, W, 440, 620, 160, 230),
              "left leg": rect(H, W, 440, 620, 250, 320)}
    return H, W, src, btf, edit, shapes


def test_plan_builds_a_torso_when_the_split_has_none():
    H, W, src, btf, edit, shapes = _clothed()
    jobs = peel.plan(btf, src)
    base = next(j for j in jobs if j.get("kind") == "base body")
    assert peel.NEW_TORSO in base["parts"] and base["new_parts"] == {"torso": {"category": "body"}}
    assert {"torso", "neck", "sports top", "briefs"} <= set(base["parts"]["torso"])
    # the belt lies over the tunic: it goes with it, though it covers no bare skin
    assert set(base["removes"]) == {"shorts", "tunic", "belt"} and "belt" in base["prompt"]
    # the rules count on the torso: the legs go under it, it goes up behind the head
    under = [j["underlap"] for j in jobs if "underlap" in j]
    assert {"tag": "left leg", "into": ["torso"], "length": 0.6} in under
    assert any(u["tag"] == "torso" and u["into"] == ["face"] for u in under)
    step = peel.peel_step(base, "e.png", "run", {"left leg": ["left leg"]})
    assert "new_parts" not in step and step["parts"] == {"left leg": ["left leg"]}   # the torso was not shown
    # a split that has a torso gets none built, and build_torso=False turns it off
    with_torso = btf[:2] + [("torso", shapes["neck"])] + btf[2:]
    assert not next(j for j in peel.plan(with_torso, src) if j.get("kind") == "base body")["new_parts"]
    assert not next(j for j in peel.plan(btf, src, build_torso=False)
                    if j.get("kind") == "base body")["new_parts"]


def test_plan_peels_a_left_and_right_pair_in_one_edit():
    H, W = 300, 300
    rgb = np.full((H, W, 3), 90, np.uint8)
    sock_r, sock_l = rect(H, W, 150, 260, 60, 110), rect(H, W, 150, 260, 190, 240)
    boot_r, boot_l = rect(H, W, 200, 290, 50, 120), rect(H, W, 200, 290, 180, 250)
    for m, c in ((sock_r, (236, 226, 190)), (sock_l, (236, 226, 190)), (boot_r, (120, 70, 40)), (boot_l, (120, 70, 40))):
        rgb[m] = c
    jobs = peel.plan([("right sock", sock_r), ("left sock", sock_l), ("right boot", boot_r), ("left boot", boot_l)], rgb)
    garment = [j for j in jobs if j.get("kind") == "garment"]
    # an edit model reads "the right boot" as the boot on the viewer's right: both socks share one edit
    assert len(garment) == 1 and garment[0]["name"] == "garment_both_sock"
    job = garment[0]
    assert job["targets"] == ["right sock", "left sock"] and set(job["removes"]) == {"right boot", "left boot"}
    assert job["prompt"].startswith("Remove both brown boots that lie over both cream socks, so that both cream socks are")
    assert set(job["parts"]) == {"right sock", "left sock"} and "left sock" in job["parts"]["left sock"]
    assert {"right sock", "left sock", "sock"} <= set(job["sam_labels"])


def test_plan_makes_no_edit_when_there_is_nothing_it_could_name():
    H, W = 300, 300
    rgb = np.full((H, W, 3), 90, np.uint8)
    bracer, torso = rect(H, W, 100, 220, 60, 200), rect(H, W, 80, 200, 120, 260)
    rgb[bracer] = (120, 30, 30)
    rgb[torso] = (228, 170, 140)
    # a "bracer" label that found something half under the torso: "remove the torso" is no instruction
    jobs = peel.plan([("right bracer", bracer), ("torso", torso)], rgb)
    assert not [j for j in jobs if j.get("kind") == "garment"]
    assert all(j["prompt"][0].isupper() for j in jobs if "prompt" in j)


def test_fill_merge_builds_the_torso_from_the_base_body_peel():
    import json
    import tempfile
    from PIL import Image
    from autosplit_core import checks, fillmerge
    from autosplit_core.parts import back_to_front, load_pass
    H, W, src, btf, edit, shapes = _clothed()
    root = tempfile.mkdtemp()
    body = _write_pass(os.path.join(root, "body"), W, H, [(t, m, src) for t, m in btf])
    run = _write_pass(os.path.join(root, "peel"), W, H, [(t, m, edit) for t, m in shapes.items()])
    Image.fromarray(edit).save(os.path.join(root, "peel.png"))
    jobs = peel.plan(btf, src)
    base = next(j for j in jobs if j.get("kind") == "base body")
    plan = [peel.peel_step(base, os.path.join(root, "peel.png"), run)] + [j for j in jobs if peel.is_rule(j)]
    out = os.path.join(root, "filled")
    lines = []
    fillmerge.merge([body], src, plan, out, log=lines.append)
    with open(os.path.join(out, "parts_metadata.json")) as f:
        meta = json.load(f)
    e = {p["tag"]: p for p in meta["parts"]}
    assert meta["fill"]["built_parts"] == ["torso"] and "built" in e["torso"]["flags"]
    assert meta["fill"]["extra_parts"] == []                 # the neck is the torso's, not a piece of its own
    # behind every garment over it, in front of the legs
    assert e["left leg"]["draw_index"] < e["torso"]["draw_index"] < min(
        e[t]["draw_index"] for t in ("shorts", "tunic", "belt"))
    parts = {p.tag: p for p in load_pass(out)}
    torso = _on_canvas(parts["torso"], H, W)
    assert torso[165, 240, 3] == 255 and tuple(torso[165, 240, :3]) == tuple(src[165, 240])   # the visible neck
    assert (torso[200:460, 170:310, 3] == 255).all()         # whole under the tunic, belt and shorts
    assert np.abs(torso[340, 240, :3].astype(int) - (228, 170, 140)).max() <= 12   # skin under the belt
    res = checks.rest_pose(back_to_front(list(parts.values())), src)
    assert res["differs_px"] == 0 and res["missing_px"] == 0
    # a peel whose split found nothing adds nothing and breaks nothing
    os.remove(os.path.join(run, "parts_metadata.json"))
    lines = []
    fillmerge.merge([body], src, plan, os.path.join(root, "filled2"), log=lines.append)
    assert any("found nothing" in ln for ln in lines) and any("did not show it" in ln for ln in lines)
    with open(os.path.join(root, "filled2", "parts_metadata.json")) as f:
        meta2 = json.load(f)
    assert meta2["fill"]["built_parts"] == [] and "torso" not in {p["tag"] for p in meta2["parts"]}
    assert meta2["fill"]["extra_parts"] == ["face extra 1"]  # the neck is then a piece of its own again


def test_peel_check_finds_the_part_by_position_and_names_what_went_wrong():
    from autosplit_core import peelcheck
    H, W, src, peel_img, shirt, jacket = _shirt_and_jacket()
    btf = [("under shirt", rect(H, W, 80, 560, 80, 560)), ("jacket", rect(H, W, 80, 560, 560, 960))]
    owner, _ = ownership.owner_map(btf)
    sil = rigfill.picture_silhouette(src)
    job = {"parts": {"under shirt": ["under shirt", "beige under shirt"]}, "removes": ["jacket"]}
    whole = rect(H, W, 80, 560, 80, 880)
    # found under its own label
    r = peelcheck.check(job, btf, owner, src, peel_img, {"under shirt": whole}, sil)
    t = r["targets"]["under shirt"]
    assert r["ok"] and not r["redo"] and t["by"] == "label" and t["recall"] > 0.95 and t["uncovered"] > 0.6
    assert peelcheck.accepted_parts(r) == {"under shirt": ["under shirt"]}
    # the edit drew a tank top: no label of the job found it, its position does
    r = peelcheck.check(job, btf, owner, src, peel_img, {"tank top": whole, "sock": rect(H, W, 600, 630, 80, 120)}, sil)
    t = r["targets"]["under shirt"]
    assert t["ok"] and t["by"] == "position" and t["labels"] == ["tank top"]
    # nothing where the part is: left out, and worth another seed
    r = peelcheck.check(job, btf, owner, src, peel_img, {"sock": rect(H, W, 600, 630, 80, 120)}, sil)
    assert not r["ok"] and r["redo"] and "no shape" in r["problems"][0]
    assert peelcheck.accepted_parts(r) == {}
    # the edit left the jacket on: the picture did not change where it is
    r = peelcheck.check(job, btf, owner, src, src, {"under shirt": rect(H, W, 80, 560, 80, 560)}, sil)
    t = r["targets"]["under shirt"]
    assert t["ok"] and t["redo"] and "still there" in t["why"] and t["removed"] < 0.1   # nothing gained, nothing lost
    # ...and a shape that runs on under a layer that is still there shows the layer: not merged
    r = peelcheck.check(job, btf, owner, src, src, {"under shirt": whole}, sil)
    assert not r["targets"]["under shirt"]["ok"] and "still there" in r["targets"]["under shirt"]["why"]
    # the edit redrew the shirt (stripes no colour shift explains)
    other = peel_img.copy()
    other[80:560:2, 80:880] = (60, 140, 200)
    other[81:560:2, 80:880] = (230, 60, 60)
    r = peelcheck.check(job, btf, owner, src, other, {"under shirt": whole}, sil)
    assert r["targets"]["under shirt"]["redo"] and "redrawn" in r["targets"]["under shirt"]["why"]
    # a shape that is mostly background is not the part, however well it covers it
    r = peelcheck.check(job, btf, owner, src, peel_img, {"under shirt": np.ones((H, W), bool)}, sil)
    assert r["targets"]["under shirt"]["spill"] > 0.4
    r = peelcheck.check(job, btf, owner, src, peel_img, {"tank top": np.ones((H, W), bool)}, sil)
    assert not r["targets"]["under shirt"]["ok"]             # by position it has to fit better
    m = peelcheck.measure(np.ones((H, W), bool), owner == 0, owner != 0,
                          np.zeros((H, W), bool), np.zeros((H, W), np.float32))
    assert m["spill"] > peelcheck.MAX_SPILL and not peelcheck._fits(m)
    assert any("under shirt" in ln for ln in peelcheck.summary(r))


def test_fill_node_keeps_the_best_attempt_for_each_part():
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "nodes_fill", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                   "ComfyUI-AutoSplit-Orchestrator", "nodes_fill.py"))
    nf = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(nf)

    def res(moved=False, **targets):
        return {"moved": moved, "targets": {t: {"ok": q > 0, "redo": q < 0.8, "quality": q, "labels": [t]}
                                            for t, q in targets.items()}}
    first = ("a.png", "a", res(leg=0.9, arm=0.4, torso=0.0))
    assert not nf.settled([first])                           # the arm was redrawn, the torso not shown
    second = ("b.png", "b", res(leg=0.85, arm=0.95, torso=0.0))
    assert not nf.settled([first, second])                   # still no torso
    # each part from the attempt that showed it best; the torso from none
    assert nf.choose_attempts([first, second]) == [("a.png", "a", {"leg": ["leg"]}), ("b.png", "b", {"arm": ["arm"]})]
    third = ("c.png", "c", res(leg=0.5, arm=0.5, torso=0.9))
    assert nf.settled([first, second, third])
    assert nf.choose_attempts([first, second, third])[2] == ("c.png", "c", {"torso": ["torso"]})
    assert not nf.settled([("a.png", "a", res(moved=True, leg=0.9))])   # the pose moved: try again
    assert set(nf.EDIT_MODELS) == {"FLUX 3 Klein", "Flux.2 Klein 4B"}
    assert nf.peel_shapes(os.path.join(os.path.dirname(__file__), "no_such_run"), 8, 8) == {}


def test_gear_named_after_a_limb_is_clothing_and_limb_pieces_have_slots():
    # "arm guard" names an arm, and is still something worn
    for t in ("left arm guard", "shin pad", "right vambrace", "left gauntlet", "leg greaves"):
        assert peel.category(t) == "garment", t
    assert peel.category("left forearm") == "body" and peel.limb_word("left forearm") == "arm"
    assert peel.limb_slot("left upper arm") == ("arm", 0) and peel.limb_slot("right arm") == ("arm", 0)
    assert peel.limb_slot("left forearm") == ("arm", 1) == peel.limb_slot("left lower arm")
    assert peel.limb_slot("right hand") == ("arm", 2) and peel.limb_slot("left foot") == ("leg", 2)
    assert peel.limb_slot("left thigh") == ("leg", 0) and peel.limb_slot("left shin") == ("leg", 1)
    assert peel.limb_slot("neck") is None and peel.limb_slot("torso") is None


def _bracer_arm():
    """A bare arm with a bracer on the forearm: the split has the upper arm,
    the bracer and the hand, and no forearm. The split gave the upper arm a
    patch of the wrist by mistake."""
    H, W = 400, 300
    skin, bgc = (228, 170, 140), (90, 90, 90)
    face = rect(H, W, 20, 90, 110, 190)
    arm, guard = rect(H, W, 100, 350, 40, 80), rect(H, W, 190, 300, 30, 90)
    src = np.full((H, W, 3), bgc, np.uint8)
    src[face] = skin
    src[arm] = skin
    src[guard] = (60, 80, 70)
    patch = rect(H, W, 300, 320, 40, 80)
    btf = [("right hand", rect(H, W, 320, 350, 40, 80)), ("right upper arm", rect(H, W, 100, 190, 40, 80) | patch),
           ("face", face), ("right arm guard", guard)]
    edit = np.full((H, W, 3), bgc, np.uint8)       # the base-body edit: the bracer gone
    edit[face] = skin
    edit[arm] = skin
    shapes = {"right upper arm": rect(H, W, 100, 215, 40, 80), "right lower arm": rect(H, W, 215, 300, 40, 80),
              "right hand": rect(H, W, 300, 350, 40, 80)}
    return H, W, src, btf, edit, shapes


def test_plan_builds_the_forearm_under_a_bracer_and_joins_the_limb():
    H, W, src, btf, edit, shapes = _bracer_arm()
    jobs = peel.plan(btf, src)
    base = next(j for j in jobs if j.get("kind") == "base body")
    assert base["removes"] == ["right arm guard"] and "the dark green right arm guard" in base["prompt"]
    # the hand goes with its bare arm, and the forearm nobody could see is built
    assert {"right upper arm", "right hand", "right lower arm"} <= set(base["targets"])
    assert base["new_parts"]["right lower arm"] == {"category": "body", "under": "most", "behind": "right upper arm"}
    assert base["parts"]["right lower arm"] == ["right lower arm", "right forearm"]
    assert {"right lower arm", "right forearm"} <= set(base["sam_labels"])
    assert base["joints"] == [["right upper arm", "right lower arm"], ["right lower arm", "right hand"]]
    assert base["roots"] == [["right upper arm", "torso", 0.35]]      # the torso the same edit builds
    assert base["exclude"]["right lower arm"] == ["right hand"] and base["skin_by_edit"] is True
    step = peel.peel_step(base, "e.png", "run")
    assert step["joints"] == base["joints"] and step["roots"] == base["roots"] and step["skin_by_edit"] is True
    # no rule treats the bracer as an arm, and only the piece at the shoulder goes under the torso
    under = [j["underlap"]["tag"] for j in jobs if "underlap" in j]
    assert "right arm guard" not in under and "right lower arm" not in under and "right upper arm" in under
    # switched off, the limb is the two pieces the split has
    off = next(j for j in peel.plan(btf, src, build_limbs=False) if j.get("kind") == "base body")
    assert "right lower arm" not in off["parts"] and off["joints"] == [["right upper arm", "right hand"]]
    # a neck of its own ends round behind the head
    with_neck = btf[:2] + [("neck", rect(H, W, 90, 100, 130, 170))] + btf[2:]
    rules = [j["underlap"] for j in peel.plan(with_neck, src) if "underlap" in j]
    assert {"tag": "neck", "into": ["face"], "length": 0.5, "round": True} in rules


def test_joint_ends_round_two_limb_pieces_past_their_joint():
    a, b = rect(300, 200, 20, 150, 60, 120), rect(300, 200, 152, 280, 62, 118)   # a seam of two rows between them
    (x, y), half = rigfill.joint(a, b)
    assert abs(x - 89.5) < 2 and abs(y - 150.5) < 2 and 26 <= half <= 30
    a2, b2, j = rigfill.joint_ends(a, b, grow=1.0)
    lo, hi = np.nonzero(b2.any(axis=1))[0].min(), np.nonzero(a2.any(axis=1))[0].max()
    assert 118 <= lo <= 126 and 175 <= hi <= 183             # each runs on half a limb width past the joint
    assert a2[170, 90] and not a2[170, 62] and not a2[170, 118]      # a round end, not a square one
    assert not (a2 & ~(a | b))[:, :60].any() and (a2 & a == a).all()  # inside the limb; nothing is taken away
    # pieces that do not meet have no joint
    assert rigfill.joint(a, rect(300, 200, 200, 280, 62, 118)) is None
    far = rigfill.joint_ends(a, rect(300, 200, 200, 280, 62, 118))
    assert far[2] is None and (far[0] == a).all()
    # opening by a big disc (two distance transforms) rounds a square's corners
    sq = rect(200, 200, 50, 150, 50, 150)
    op = rigfill.open_disc(sq, 40)
    assert op[100, 100] and op[52, 100] and not op[52, 52] and not (op & ~sq).any()


def test_a_limb_drawn_behind_the_trunk_runs_on_under_it():
    H, W = 420, 360
    trunk = rect(H, W, 60, 300, 120, 260)
    leg = rect(H, W, 300, 410, 130, 190)                       # hangs from the trunk's lower edge
    cap, j = rigfill.root_end(leg, trunk, toward=(160, 0))
    (x, y), r = j
    assert abs(x - 159.5) < 2 and 320 <= y <= 335 and 34 <= r <= 40     # 0.62 leg thicknesses round the hip
    assert cap[290, 160] and not cap[250, 160] and not (cap & leg).any() and not (cap & ~trunk).any()
    assert not cap[299, 125]                                   # round: the corner beside the hip stays free
    # a leg runs straight on under the trunk from where the two meet, to a round end
    run = rigfill.root_run(leg, trunk, toward=(160, 0), length_frac=0.5)
    rows = np.nonzero(run.any(axis=1))[0]
    assert rows.max() == 299 and 272 <= rows.min() <= 280            # about half its 60 px thickness
    assert run[290, 160] and not run[279, 132] and not (run & leg).any() and not (run & ~trunk).any()
    cols = np.nonzero(run[295])[0]
    assert cols.min() <= 132 and cols.max() >= 187                   # as wide as the leg where they meet
    assert not rigfill.root_run(leg, rect(H, W, 60, 200, 120, 260), toward=(160, 0), length_frac=0.5).any()
    # the far arm hangs along the trunk with half its width behind it
    arm = rect(H, W, 70, 250, 100, 120)
    figure = trunk | arm | leg
    wide = rigfill.full_width(arm, trunk, figure, 50)
    assert wide[150, 140] and not wide[150, 155] and not (wide & arm).any() and not (wide & ~trunk).any()
    cols = np.nonzero(wide[150])[0]
    assert cols.min() == 120 and 146 <= cols.max() <= 152      # 50 px from its free edge
    # ... thinning toward the elbow, when the next joint says how wide it is there
    thin = rigfill.full_width(arm, trunk, figure, 50, taper=((110, 80), (110, 250), 30))
    assert np.nonzero(thin[230])[0].max() < np.nonzero(thin[90])[0].max() - 8
    # a limb with no free edge (wholly inside the figure) says nothing
    assert not rigfill.full_width(rect(H, W, 100, 200, 150, 170), trunk, figure, 50).any()


def test_skin_in_shadow_keeps_its_colour_and_a_dull_glove_does_not():
    import cv2
    lab = np.array([[[150, 150, 150]], [[110, 148, 146]], [[104, 132, 130]], [[190, 129, 130]]], np.uint8)
    rgb = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB).reshape(-1, 3)
    tones = np.array([[150, 150, 150], [112, 146, 144], [100, 142, 140]], np.float32)   # lit skin and its shadows
    lit, shaded, glove, cloth = peel.skin_like(rgb, tones)
    assert lit and shaded
    assert not glove          # as dark as the shadow and within reach of it, but grey
    assert not cloth
    assert peel.skin_like(rgb, tones, min_chroma=0.0)[2]       # (without the colour test it would pass)


def test_a_worn_piece_goes_in_front_of_every_bare_body_part_it_lies_on():
    from autosplit_core import extras
    piece = {"touches": {3: 50, 5: 40, 7: 4}}
    # depth is silent: a strap that crosses the chest (3) and an arm (5) is in front of both
    assert extras.position(piece, [], [], worn_on=[3, 5]) == ("after", 5, "worn")
    # ... unless depth puts it behind the arm
    assert extras.position(piece, [], [5], worn_on=[3, 5]) == ("after", 3, "worn")
    assert extras.position(piece, [5], [], worn_on=[3]) == ("after", 5, "depth")
    assert extras.position(piece, [], []) == ("after", 3, "border")


def test_fill_merge_builds_the_bare_arm_under_a_bracer():
    import json
    import tempfile
    from PIL import Image
    from autosplit_core import checks, fillmerge
    from autosplit_core.parts import back_to_front, load_pass
    H, W, src, btf, edit, shapes = _bracer_arm()
    edit[282:292, 55:60] = edit[0, 0]          # the edit left a slit of background in the wrist
    root = tempfile.mkdtemp()
    body = _write_pass(os.path.join(root, "body"), W, H, [(t, m, src) for t, m in btf])
    run = _write_pass(os.path.join(root, "peel"), W, H, [(t, m, edit) for t, m in shapes.items()])
    Image.fromarray(edit).save(os.path.join(root, "peel.png"))
    jobs = peel.plan(btf, src)
    base = next(j for j in jobs if j.get("kind") == "base body")
    plan = [peel.peel_step(base, os.path.join(root, "peel.png"), run)] + [j for j in jobs if peel.is_rule(j)]
    lines = []
    out = os.path.join(root, "filled")
    fillmerge.merge([body], src, plan, out, log=lines.append)
    with open(os.path.join(out, "parts_metadata.json")) as f:
        meta = json.load(f)
    e = {p["tag"]: p for p in meta["parts"]}
    assert meta["fill"]["built_parts"] == ["right lower arm"] and "built" in e["right lower arm"]["flags"]
    # directly behind the upper arm it hangs from, under what the arm wears
    assert e["right lower arm"]["draw_index"] == e["right upper arm"]["draw_index"] - 1 < e["right arm guard"]["draw_index"]
    parts = {p.tag: _on_canvas(p, H, W) for p in load_pass(out)}
    skin = (228, 170, 140)
    low, up, hand = parts["right lower arm"], parts["right upper arm"], parts["right hand"]
    # the forearm, whole under the bracer, in skin
    assert (low[225:290, 45:75, 3] == 255).all() and np.abs(low[250, 60, :3].astype(int) - skin).max() <= 12
    # each piece runs on past its joint with a round end, out of sight under the bracer
    assert up[230, 60, 3] == 255 and up[245, 60, 3] == 0 and up[233, 42, 3] == 0     # the elbow, round
    assert low[200, 60, 3] == 255 and low[185, 60, 3] == 0
    assert hand[285, 60, 3] == 255 and hand[270, 60, 3] == 0                      # the wrist
    # ... and not into the hand it ends in (the hand shows there)
    assert low[310, 60, 3] == 0
    # no hole of background is painted into bare skin
    for part in (low, hand):
        assert part[286, 57, 3] == 255 and np.abs(part[286, 57, :3].astype(int) - skin).max() <= 14
    # the wrist skin the split gave to the upper arm is the hand's: the edit's split says so
    assert hand[310, 60, 3] == 255 and up[310, 60, 3] == 0
    assert any("'right upper arm' -> 'right hand'" in ln for ln in lines)
    assert any(ln.startswith("joint 'right upper arm' / 'right lower arm'") for ln in lines)
    res = checks.rest_pose(back_to_front(load_pass(out)), src)
    assert res["differs_px"] == 0 and res["missing_px"] == 0


def test_stiff_gear_on_a_limb_asks_for_a_limb_that_fills_it():
    # by the gear's own name, or by the limb its label names
    assert peel.shell_limbs(["left bracer", "skirt"]) == ["arm"]
    assert peel.shell_limbs(["right leg armor", "left arm guard"]) == ["arm", "leg"]
    assert peel.shell_limbs(["left greave"]) == ["leg"]
    # armour on the trunk, a bracelet and a shoulder guard say nothing about a forearm or a calf
    assert peel.shell_limbs(["chest armor", "bracelet", "shoulder guard", "armband"]) == []
    assert peel.shell_text(["skirt", "belt"]) == ""
    both = peel.shell_text(["left arm guard", "left leg armor"])
    assert "arms and legs under the armour are as thick as the armour that covered them" in both
    assert "forearms that taper to the wrist" in both and "rounded calves" in both
    assert "calves" not in peel.shell_text(["left arm guard"]) and "forearms" not in peel.shell_text(["left greave"])
    # the base-body edit is told, before it is told how to paint the skin
    H, W, src, btf, edit, shapes = _bracer_arm()
    base = next(j for j in peel.plan(btf, src) if j.get("kind") == "base body")
    assert "The arms under the armour are as thick as the armour that covered them" in base["prompt"]
    assert base["prompt"].index("under the armour") < base["prompt"].index("Paint the uncovered skin")
    H, W, src, btf, edit, shapes = _clothed()
    base = next(j for j in peel.plan(btf, src) if j.get("kind") == "base body")
    assert "armour" not in base["prompt"]


def test_a_big_ball_is_round_and_a_shape_is_evened_out():
    import cv2
    # opening by a big ball rounds a corner to a circle, not to a polygon
    sq = rect(400, 400, 50, 350, 50, 350)
    op = rigfill.open_disc(sq, 100)
    edge = op & ~cv2.erode(op.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    ys, xs = np.nonzero(edge[50:150, 50:150])              # the rounded corner
    far = np.hypot(ys + 50 - 150, xs + 50 - 150)
    on_arc = (ys < 99) & (xs < 99)
    assert on_arc.sum() > 50 and np.abs(far[on_arc] - 100).max() <= 1.5
    # closing is opening from the outside
    notch = sq & ~rect(400, 400, 180, 220, 50, 80)
    assert rigfill.close_disc(notch, 40)[200, 60] and not rigfill.close_disc(notch, 10)[200, 60]
    # evening out: a straight edge stays, a step is levelled, a spur goes
    m = rect(300, 300, 50, 250, 100, 200)
    m[50:150, 88:100] = True                               # a step of 12 px half way down the left edge
    m[200:204, 200:230] = True                             # a spur
    ev = rigfill.smooth_shape(m, 10)
    assert ev[150, 195] and not ev[150, 205]               # the straight right edge, where it was
    assert not ev[202, 220]
    left = [int(np.argmax(ev[y])) for y in (70, 140, 150, 160, 230)]
    assert left[0] <= 89 and left[-1] >= 99 and left[0] < left[1] <= left[2] <= left[3] < left[-1]
    assert rigfill.smooth_shape(m, 0).sum() == m.sum()


def test_the_line_between_two_parts_is_evened_out_where_it_was_moved():
    from autosplit_core import fillmerge
    H, W = 120, 120
    owner = np.full((H, W), -1, np.int32)
    owner[10:110, 10:60] = 3
    owner[10:110, 60:110] = 5
    zone = np.zeros((H, W), bool)
    for y in range(20, 100, 16):                           # teeth of 8 px along the line
        owner[y:y + 8, 60:68] = 3
        zone[y:y + 8, 60:68] = True
    before = owner.copy()
    n = fillmerge.even_seam(owner, 3, 5, zone, 9)
    assert n > 0
    line = [int(np.argmax(owner[y] == 5)) for y in range(24, 96)]
    assert max(line) - min(line) <= 3                      # one stroke, between the two lines it was made of
    assert 60 <= min(line) and max(line) <= 68
    assert set(np.unique(owner)) == {-1, 3, 5}
    assert ((owner >= 0) == (before >= 0)).all()            # nothing else changes hands
    far = np.ones((H, W), bool)
    far[10:112, 40:90] = False
    assert (owner[far] == before[far]).all()
    assert fillmerge.even_seam(owner, 3, 5, np.zeros((H, W), bool), 9) == 0


def test_fill_merge_gives_a_limb_one_smooth_outline_out_of_sight():
    import tempfile
    from PIL import Image
    from autosplit_core import checks, fillmerge
    from autosplit_core.parts import back_to_front, load_pass
    H, W, src, btf, edit, shapes = _clothed()
    # the edit drew the left thigh 14 px narrower under the shorts than the leg that shows
    shapes["left leg"] = rect(H, W, 470, 620, 250, 320) | rect(H, W, 440, 470, 264, 320)
    edit[440:470, 250:264] = (150, 150, 150)
    root = tempfile.mkdtemp()
    body = _write_pass(os.path.join(root, "body"), W, H, [(t, m, src) for t, m in btf])
    run = _write_pass(os.path.join(root, "peel"), W, H, [(t, m, edit) for t, m in shapes.items()])
    Image.fromarray(edit).save(os.path.join(root, "peel.png"))
    jobs = peel.plan(btf, src)
    base = next(j for j in jobs if j.get("kind") == "base body")
    plan = [peel.peel_step(base, os.path.join(root, "peel.png"), run)] + [j for j in jobs if peel.is_rule(j)]
    out = os.path.join(root, "filled")
    fillmerge.merge([body], src, plan, out, log=lambda s: None)
    parts = {p.tag: p for p in load_pass(out)}
    leg = _on_canvas(parts["left leg"], H, W)
    # no step where the hidden thigh meets the leg that shows: its edge runs on, in skin
    assert leg[464, 254, 3] == 255 and leg[458, 258, 3] == 255
    assert np.abs(leg[462, 256, :3].astype(int) - (228, 170, 140)).max() <= 30
    # what shows keeps the picture's edge, and nothing is added where it would show
    assert leg[480, 250, 3] == 255 and leg[480, 248, 3] == 0
    res = checks.rest_pose(back_to_front(list(parts.values())), src)
    assert res["differs_px"] == 0 and res["missing_px"] == 0


def _skirt_under_belt_and_panel():
    """A skirt with a belt across its top and a panel hanging over its middle.
    The edit took the belt off and left the panel on."""
    H, W = 400, 600
    tan, belt_c, panel_c, bgc = (190, 150, 80), (120, 30, 30), (230, 220, 190), (90, 90, 90)
    skirt = rect(H, W, 100, 300, 100, 500)
    belt, panel = rect(H, W, 100, 170, 100, 500), rect(H, W, 170, 300, 260, 340)
    src = np.full((H, W, 3), bgc, np.uint8)
    src[skirt] = tan
    src[belt] = belt_c
    src[panel] = panel_c
    btf = [("skirt", skirt & ~belt & ~panel), ("belt", belt), ("panel", panel)]
    edit = src.copy()
    edit[belt] = tan                                  # the belt gone, the panel still there
    return H, W, src, btf, edit, skirt


def test_a_part_the_edit_left_on_is_named_and_nothing_is_taken_from_under_it():
    import json
    import tempfile
    from PIL import Image
    from autosplit_core import checks, fillmerge, peelcheck
    from autosplit_core.parts import back_to_front, load_pass
    H, W, src, btf, edit, skirt = _skirt_under_belt_and_panel()
    owner, _ = ownership.owner_map(btf)
    sil = rigfill.picture_silhouette(src)
    job = {"name": "garment_skirt", "parts": {"skirt": ["skirt"]}, "removes": ["belt", "panel"]}
    r = peelcheck.check(job, btf, owner, src, edit, {"skirt": skirt}, sil)
    t = r["targets"]["skirt"]
    # worth having (the belt is gone), worth making again (the panel is not), and the panel is named
    assert t["ok"] and t["redo"] and t["kept"] == ["panel"] and "still there: 'panel'" in t["why"]
    assert peelcheck.kept_layers(r) == {"skirt": ["panel"]} and peelcheck.kept_layers(r, ["belt"]) == {}
    assert peelcheck.left_on(r)                     # worth asking for in other words
    # an edit that took both off names none
    both = edit.copy()
    both[skirt] = src[150 + 60, 120]
    r2 = peelcheck.check(job, btf, owner, src, both, {"skirt": skirt}, sil)
    assert r2["targets"]["skirt"]["kept"] == [] and not peelcheck.left_on(r2)
    assert peelcheck.left_on(peelcheck.check(job, btf, owner, src, both, {}, sil))      # it showed no skirt at all
    # the merge step carries it, and takes the skirt from under the belt only
    step = peel.peel_step(job, "e.png", "run", {"skirt": ["skirt"]}, kept=peelcheck.kept_layers(r))
    assert step["kept"] == {"skirt": ["panel"]}
    assert "kept" not in peel.peel_step(job, "e.png", "run", {"skirt": ["skirt"]})
    root = tempfile.mkdtemp()
    body = _write_pass(os.path.join(root, "body"), W, H, [(t_, m, src) for t_, m in btf])
    run = _write_pass(os.path.join(root, "peel"), W, H, [("skirt", skirt, edit)])
    Image.fromarray(edit).save(os.path.join(root, "peel.png"))
    lines = []
    for name, kept, under_panel in (("with", peelcheck.kept_layers(r), 0), ("without", None, 255)):
        out = os.path.join(root, name)
        plan = [peel.peel_step(job, os.path.join(root, "peel.png"), run, {"skirt": ["skirt"]}, kept=kept)]
        fillmerge.merge([body], src, plan, out, log=lines.append)
        part = _on_canvas({p.tag: p for p in load_pass(out)}["skirt"], H, W)
        assert part[130, 300, 3] == 255 and tuple(part[130, 300, :3]) != tuple(src[130, 300])   # under the belt: skirt
        assert part[240, 300, 3] == under_panel, name       # under the panel: the panel's own paint, or nothing
        res = checks.rest_pose(back_to_front(load_pass(out)), src)
        assert res["differs_px"] == 0 and res["missing_px"] == 0
    assert any("nothing taken from under 'panel'" in ln for ln in lines)


def test_a_grouped_part_is_named_by_its_pieces_and_is_what_they_are():
    assert peel.line_pieces("dress = loincloth + braided border - tan skirt") == ["loincloth", "braided border"]
    assert peel.line_pieces("skirt = tan skirt") == ["tan skirt"] and peel.line_pieces("t-shirt") == []
    assert peel.line_pieces(None) == []
    H, W = 400, 600
    rgb = np.full((H, W, 3), 90, np.uint8)
    face = rect(H, W, 10, 60, 270, 330)
    skirt = rect(H, W, 100, 300, 100, 500)
    dress, belt = rect(H, W, 150, 300, 220, 380), rect(H, W, 100, 150, 100, 500)
    rgb[face] = (228, 170, 140)
    rgb[skirt] = (190, 150, 80)
    rgb[dress] = (90, 40, 45)
    rgb[belt] = (120, 30, 30)
    btf = [("face", face), ("skirt", skirt & ~dress & ~belt), ("dress", dress), ("waist wrap", belt)]
    lines = {"skirt": "skirt = tan skirt", "dress": "dress = loincloth + braided border - tan skirt",
             "waist wrap": "waist wrap = red sash + leather belt"}
    jobs = peel.plan(btf, rgb, lines=lines)
    job = next(j for j in jobs if j.get("targets") == ["skirt"])
    asks = [job["prompt"], job["retry"]["prompt"]]
    # in the words the split found the pieces under; "the dark red dress" names nothing in the picture
    plain = next(a for a in asks if a.startswith("Remove "))
    assert "Remove the loincloth, the braided border, the red sash and the leather belt that lie over the tan skirt" in plain
    assert "dress" not in plain and "so that the tan skirt is fully visible" in plain
    # ... and the other way to ask: the character in nothing but the skirt
    alone = next(a for a in asks if a.startswith("Edit this 2D character illustration. Remove "))
    assert "so that the character wears only the tan skirt over the character's plain base body, with a plain" in alone
    assert "The tan skirt is whole and complete, in one piece." in alone
    assert job["prompt"] == plain and job["claim_unowned"] is True
    # the two ways remove different things, and the check is told which
    assert job["removes"] == ["dress", "waist wrap"] and job["retry"]["removes"] == ["dress", "waist wrap"]
    ways = peel.variants(job)
    assert ways[0] is job and ways[1]["prompt"] == alone and ways[1]["name"] == job["name"]
    assert peel.variants({"prompt": "only one", "retry": None}) == [{"prompt": "only one", "retry": None}]
    # under three things (or with a third of it covered) that way is tried first
    pouch = rect(H, W, 160, 220, 400, 470)
    rgb3 = rgb.copy()
    rgb3[pouch] = (110, 80, 50)
    btf3 = [("face", face), ("skirt", skirt & ~dress & ~belt & ~pouch), ("dress", dress), ("waist wrap", belt), ("pouch", pouch)]
    job3 = next(j for j in peel.plan(btf3, rgb3, lines=lines) if j.get("targets") == ["skirt"])
    assert job3["prompt"].startswith("Edit this 2D character illustration. Remove ") and job3["retry"]["prompt"].startswith("Remove the loincloth")
    assert "wears only the tan skirt" in job3["prompt"] and "the brown pouch" in job3["prompt"]
    assert set(job3["removes"]) == {"dress", "waist wrap", "pouch"}
    # a part made of a loincloth and a braided border is no wrap, whatever it is called: no back panel
    backs = [j["back_panel"]["of"] for j in jobs if "back_panel" in j]
    assert backs == ["skirt"]
    assert [j["back_panel"]["of"] for j in peel.plan(btf, rgb) if "back_panel" in j] == ["skirt", "dress"]
    # ... and a rig may have none at all, or only the ones it names
    assert not [j for j in peel.plan(btf, rgb, lines=lines, back_panels="none") if "back_panel" in j]
    assert [j["back_panel"]["of"] for j in peel.plan(btf, rgb, back_panels="Dress") if "back_panel" in j] == ["dress"]
    # several things, plural
    text = peel.alone_prompt("the loincloth and the braided border", ["the tan skirt", "the red sash"], "plain briefs", plural=True)
    assert "The loincloth and the braided border are whole and complete. Keep" in text


def test_gear_under_gear_on_the_same_limb_runs_on_by_rule_not_by_an_edit():
    assert peel.worn_on("left elbow wrap") == ("arm", "left") and peel.worn_on("right leg armor") == ("leg", "right")
    assert peel.worn_on("waist wrap") is None and peel.worn_on("arm band") is None      # no limb, or no side
    H, W = 500, 300
    rgb = np.full((H, W, 3), 90, np.uint8)
    face, arm = rect(H, W, 10, 70, 120, 180), rect(H, W, 100, 420, 120, 180)
    wrap, guard = rect(H, W, 200, 290, 115, 185), rect(H, W, 260, 400, 105, 195)
    rgb[face] = (228, 170, 140)
    rgb[arm] = (228, 170, 140)
    rgb[wrap] = (70, 80, 85)
    rgb[guard] = (60, 90, 70)
    btf = [("face", face), ("left upper arm", arm & ~wrap & ~guard), ("left elbow wrap", wrap & ~guard), ("left arm guard", guard)]
    jobs = peel.plan(btf, rgb)
    # nobody can know how far a wrap goes on under a bracer, and an edit asked to show it draws it down the forearm
    assert not [j for j in jobs if j.get("kind") == "garment" and "left elbow wrap" in j["targets"]]
    assert {"underlap": {"tag": "left elbow wrap", "into": ["left arm guard"], "length": 0.5}} in jobs
    # a garment of the trunk over it is another matter: that is an edit
    belt = rect(H, W, 245, 290, 60, 240)
    rgb2 = rgb.copy()
    rgb2[belt] = (120, 30, 30)
    btf2 = [("face", face), ("left upper arm", arm & ~wrap & ~belt), ("left elbow wrap", wrap & ~belt), ("waist wrap", belt)]
    jobs2 = peel.plan(btf2, rgb2)
    assert [j for j in jobs2 if j.get("kind") == "garment" and "left elbow wrap" in j["targets"]]


def test_a_cut_leaves_no_rim_along_its_edge():
    H, W = 1200, 1200
    cloth = rect(H, W, 300, 900, 200, 1000)                       # "tan skirt"
    panel = rect(H, W, 300, 1000, 500, 700)                       # the front panel, found with the cloth
    found = cloth | panel | rect(H, W, 896, 902, 200, 1000)       # ... whose mask runs 2 px past the cloth's hem
    strand = rect(H, W, 100, 104, 100, 600)                       # a thin strand of the part, nowhere near the cut
    out = labels.cut_away(found | strand, cloth & ~panel)
    assert out[950, 600] and out[600, 600]                        # the panel, whole
    assert not out[900, 300] and not out[901, 900]                # the hem's rim, gone
    assert out[102, 300]                                          # the strand stays
    assert (labels.cut_away(found, np.zeros((H, W), bool)) == found).all()
    # a picture too small to tell a rim from a part is cut as it is
    small = rect(60, 60, 20, 24, 5, 55)
    assert (labels.cut_away(small | rect(60, 60, 24, 50, 5, 55), rect(60, 60, 24, 50, 5, 55)) == small).all()


def test_a_cut_leaves_the_part_what_is_in_its_own_colours():
    """The prompt for the skirt's cloth also takes a patch of the cream panel
    lying on it. Cut away with the cloth, the patch would be a hole in the panel."""
    H, W = 1200, 1200
    tan, cream, braid = (190, 150, 80), (232, 220, 185), (90, 40, 45)
    cloth = rect(H, W, 300, 900, 200, 1000)
    panel = rect(H, W, 300, 1000, 500, 700)
    patch = rect(H, W, 500, 620, 540, 660)                       # on the panel
    rgb = np.full((H, W, 3), 90, np.uint8)
    rgb[cloth] = tan
    rgb[panel] = cream
    rgb[rect(H, W, 300, 1000, 490, 500) | rect(H, W, 300, 1000, 700, 710)] = braid
    loin = cloth | panel | rect(H, W, 300, 1000, 490, 500) | rect(H, W, 300, 1000, 700, 710)   # found with the cloth
    skirt = (cloth & ~rect(H, W, 300, 1000, 490, 710)) | patch   # the cloth's own prompt, with the patch
    plain = labels.cut_away(loin, skirt)
    assert not plain[560, 600]                                   # by the masks alone: a hole in the panel
    out = labels.cut_away(loin, skirt, rgb)
    assert out[560, 600] and out[400, 600] and out[950, 600]     # with the picture: the panel is whole
    assert not out[600, 300] and not out[600, 900]               # and the cloth is still cut away
    # two things of one colour: colour tells nothing, the masks decide
    rgb2 = rgb.copy()
    rgb2[panel] = tan
    assert not labels.cut_away(loin, skirt, rgb2)[560, 600]
    items = [_item("loincloth", loin), _item("tan skirt", skirt)]
    out2, _ = labels.merge_groups(items, {"skirt": ["tan skirt"], "dress": ["loincloth"]}, {"dress": ["tan skirt"]}, rgb=rgb)
    assert {it["name"]: it for it in out2}["dress"]["mask"][560, 600]


def test_a_group_line_takes_each_piece_on_its_own_terms():
    """dress = loincloth + braided border - tan skirt. The prompt for the
    cloth takes streaks of the panel with it, and the braids' prompt finds a
    tassel that is a speck next to the whole dress."""
    from autosplit_core import masks
    H, W = 1400, 1400
    tan, cream, braid_c = (190, 150, 80), (232, 220, 185), (90, 40, 45)
    cloth = rect(H, W, 300, 900, 200, 1200)
    panel = rect(H, W, 300, 1000, 500, 800)
    braids = rect(H, W, 300, 1000, 460, 500) | rect(H, W, 300, 1000, 800, 840)
    tassel = rect(H, W, 700, 760, 300, 340)                           # on the cloth, apart from the braids
    streaks = rect(H, W, 400, 800, 560, 580) | rect(H, W, 450, 700, 640, 652) | rect(H, W, 500, 600, 720, 760)
    speck = rect(H, W, 1200, 1210, 1200, 1210)                        # the loincloth prompt's noise, far off
    rgb = np.full((H, W, 3), 90, np.uint8)
    rgb[cloth] = tan
    rgb[panel] = cream
    rgb[braids | tassel] = braid_c
    loin = cloth | panel | rect(H, W, 896, 902, 200, 1200) | speck   # found with the cloth, 2 px past its hem
    skirt = (cloth & ~panel & ~braids & ~tassel) | streaks            # the cloth's own prompt, with the streaks
    mask, taken = labels.join_pieces([loin, braids | tassel], [skirt], rgb)
    assert mask[450, 570] and mask[500, 646] and mask[550, 740]       # the streaks are the panel's: no holes in it
    assert mask[730, 320]                                             # the tassel: small, and the braids' all the same
    assert not mask[600, 300] and not mask[600, 1000]                 # the cloth is cut away
    assert not mask[900, 300] and not mask[1205, 1205]                # ... with the rim along its hem, and the speck
    assert taken[600, 300] and not taken[450, 570] and not (taken & mask).any()
    # by the masks alone the streaks go with the cloth
    assert not labels.join_pieces([loin, braids | tassel], [skirt])[0][450, 570]
    # a hole filled in the part afterwards does not give back what the cut took:
    # a patch of cloth with the part all round it stays the skirt's
    ring = rect(H, W, 300, 500, 300, 500) & ~rect(H, W, 350, 450, 350, 450)
    m2, t2 = labels.join_pieces([ring | rect(H, W, 350, 450, 350, 450)], [rect(H, W, 350, 450, 350, 450)])
    filled = masks.clean(m2, island_min_frac=0.0)
    assert filled[400, 400] and not (filled & ~t2)[400, 400]
    # with no cut there is nothing taken, and pieces are simply joined
    m3, t3 = labels.join_pieces([panel, braids])
    assert (m3 == (panel | braids)).all() and not t3.any()
    items = [_item("loincloth", loin), _item("braided border", braids | tassel), _item("tan skirt", skirt)]
    out, _ = labels.merge_groups(items, {"skirt": ["tan skirt"], "dress": ["loincloth", "braided border"]},
                                 {"dress": ["tan skirt"]}, rgb=rgb)
    by = {it["name"]: it for it in out}
    assert by["dress"]["mask"][730, 320] and by["dress"]["cut_mask"][600, 300] and by["skirt"]["cut_mask"] is None


def test_fill_merge_closes_the_bite_a_hand_left_in_a_garment():
    """The edit that shows a skirt whole keeps the arms: the fist hanging in
    front of the skirt is cut out of the skirt's shape. The skirt runs on
    behind the fist; a notch between its flaps, with no arm over it, stays."""
    import tempfile
    from PIL import Image
    from autosplit_core import checks, fillmerge
    from autosplit_core.parts import back_to_front, load_pass
    H, W = 600, 600
    tan, skin, red, bgc = (190, 150, 80), (228, 170, 140), (120, 30, 30), (90, 90, 90)
    skirt = rect(H, W, 200, 500, 150, 450)
    notch = rect(H, W, 440, 500, 280, 320)                            # between the flaps, at the hem
    fist = rect(H, W, 300, 380, 110, 190)                             # hangs in front of the skirt's side
    belt = rect(H, W, 200, 260, 150, 450)
    face = rect(H, W, 20, 100, 260, 340)
    src = np.full((H, W, 3), bgc, np.uint8)
    src[skirt & ~notch] = tan
    src[belt] = red
    src[fist] = skin
    src[face] = skin
    btf = [("face", face), ("skirt", skirt & ~notch & ~belt & ~fist), ("waist wrap", belt), ("right hand", fist)]
    edit = src.copy()
    edit[belt] = tan                                                  # the belt is gone, the fist is not
    shown = skirt & ~notch & ~fist
    root = tempfile.mkdtemp()
    body = _write_pass(os.path.join(root, "body"), W, H, [(t, m, src) for t, m in btf])
    run = _write_pass(os.path.join(root, "peel"), W, H, [("skirt", shown, edit)])
    Image.fromarray(edit).save(os.path.join(root, "peel.png"))
    job = {"name": "garment_skirt", "parts": {"skirt": ["skirt"]}, "removes": ["waist wrap"]}
    plan = [peel.peel_step(job, os.path.join(root, "peel.png"), run, {"skirt": ["skirt"]})]
    out = os.path.join(root, "filled")
    fillmerge.merge([body], src, plan, out, log=lambda ln: None)
    part = _on_canvas({p.tag: p for p in load_pass(out)}["skirt"], H, W)
    assert part[230, 300, 3] == 255                                   # under the belt, from the edit
    assert part[340, 170, 3] == 255 and tuple(int(v) for v in part[340, 170, :3]) == tan    # behind the fist: skirt
    assert part[340, 130, 3] == 0                                     # the fist beside the skirt hides nothing
    assert part[470, 300, 3] == 0                                     # the notch is the skirt's own shape
    res = checks.rest_pose(back_to_front(load_pass(out)), src)
    assert res["differs_px"] == 0 and res["missing_px"] == 0


def test_what_hangs_from_a_belt_runs_on_under_it_by_rule_and_a_belt_under_a_pouch_gets_an_edit():
    H, W = 1000, 800
    rgb = np.full((H, W, 3), 90, np.uint8)
    face = rect(H, W, 20, 120, 350, 450)
    belt = rect(H, W, 400, 480, 150, 650)
    pouch = rect(H, W, 410, 520, 200, 300)                       # sits on the belt: the belt shows on both sides of it
    straps = rect(H, W, 480, 800, 330, 370) | rect(H, W, 480, 800, 430, 470)   # hang from the belt
    for m, c in ((face, (228, 170, 140)), (straps, (90, 40, 45)), (belt, (120, 30, 30)), (pouch, (110, 80, 50))):
        rgb[m] = c
    btf = [("face", face), ("harness", straps & ~belt), ("belt", belt & ~pouch), ("pouch", pouch)]
    jobs = peel.plan(btf, rgb)
    edits = {t: j for j in jobs if j.get("kind") == "garment" for t in j["targets"]}
    rules = [j["underlap"] for j in jobs if "underlap" in j]
    # hardly any of the harness is hidden, and still its ends are: they stop under the belt, by rule
    assert "harness" not in edits
    assert {"tag": "harness", "into": ["belt"], "length": 0.5, "strands": True} in rules
    # the belt goes on under the pouch and out the other side: that takes an edit
    assert "belt" in edits and edits["belt"]["removes"] == ["pouch"]
    assert not [r for r in rules if r["tag"] == "belt"]


def test_a_strand_runs_on_under_a_part_at_its_own_slant():
    H, W = 400, 400
    belt = rect(H, W, 100, 160, 50, 350)
    strap = np.zeros((H, W), bool)
    for y in range(160, 330):                                    # comes up to the belt leaning right: 1 px over per 2 down
        x = 300 - (y - 160) // 2
        strap[y, x - 12:x + 12] = True
    allowed = belt.copy()
    plain = rigfill.underlap(strap, belt, allowed, 2.0)
    slant = rigfill.underlap(strap, belt, allowed, 2.0, strands=True)
    assert plain.any() and slant.any() and not (slant & ~belt).any()
    # under the belt it goes on to the right, where the strap was heading; the plain sweep heads for the belt's middle
    cx = lambda m: float(np.nonzero(m[110:130])[1].mean())
    assert cx(slant) > 300 + 8 and cx(plain) < 300
    # a wide piece keeps the common direction
    panel = rect(H, W, 160, 300, 100, 260)
    assert (rigfill.underlap(panel, belt, allowed, 0.3, strands=True) == rigfill.underlap(panel, belt, allowed, 0.3)).all()


def test_a_piece_in_a_garments_colours_is_told_from_one_that_is_not():
    from autosplit_core import extras
    rng = np.random.default_rng(3)
    braid = np.clip(rng.normal((90, 40, 45), 5, (4000, 3)), 0, 255).astype(np.uint8)
    bead = np.clip(rng.normal((30, 140, 150), 5, (600, 3)), 0, 255).astype(np.uint8)
    cloth = np.clip(rng.normal((190, 150, 80), 5, (9000, 3)), 0, 255).astype(np.uint8)
    harness = np.concatenate([braid, bead])
    piece = np.concatenate([bead[:200], braid[:300]])            # a bead and a tassel
    assert extras.explained(piece, harness) > 0.9 and extras.explained(piece, cloth) < 0.1
    assert extras.explained(cloth[:500], harness) < 0.1
    assert extras.explained(piece, harness[:10]) == 0.0          # too little of the part to tell


def test_fill_merge_joins_a_missed_piece_to_the_garment_it_is_made_like():
    import json
    import tempfile
    from autosplit_core import fillmerge
    from autosplit_core.parts import load_pass
    H, W = 400, 600
    tan, braid_c, teal, brown, bgc = (190, 150, 80), (90, 40, 45), (30, 140, 150), (90, 60, 30), (90, 90, 90)
    skirt = rect(H, W, 100, 300, 100, 500)
    braid, panel, bead = rect(H, W, 100, 250, 280, 310), rect(H, W, 120, 240, 330, 420), rect(H, W, 150, 170, 280, 310)
    missed = rect(H, W, 250, 264, 285, 305) | rect(H, W, 264, 284, 288, 302)   # the bead and tassel at the braid's end
    pouch = rect(H, W, 180, 240, 130, 200)
    src = np.full((H, W, 3), bgc, np.uint8)
    for m, c in ((skirt, tan), (braid | panel, braid_c), (bead, teal), (rect(H, W, 250, 264, 285, 305), teal),
                 (rect(H, W, 264, 284, 288, 302), braid_c), (pouch, brown)):
        src[m] = c
    harness = braid | panel
    root = tempfile.mkdtemp()
    body = _write_pass(os.path.join(root, "body"), W, H, [
        ("skirt", skirt & ~harness & ~missed & ~pouch, src), ("harness", harness, src)])
    lines = []
    out = os.path.join(root, "filled")
    fillmerge.merge([body], src, [], out, log=lines.append)
    with open(os.path.join(out, "parts_metadata.json")) as f:
        meta = json.load(f)
    # the pouch is a thing of its own; the bead and tassel are the harness's, though they touch the skirt more
    assert meta["fill"]["extra_parts"] == ["skirt extra 1"] and meta["fill"]["rest_pose"]["differs_px"] == 0
    parts = {p.tag: _on_canvas(p, H, W) for p in load_pass(out)}
    assert parts["harness"][257, 295, 3] == 255 and tuple(parts["harness"][257, 295, :3]) == teal
    assert parts["harness"][275, 295, 3] == 255 and parts["skirt extra 1"][210, 165, 3] == 255
    assert parts["skirt extra 1"][257, 295, 3] == 0
    assert any("a piece of 'harness' no label found joins it" in ln for ln in lines)


def _face_picture():
    """A head with one eye, a brow, a nose and a mouth, the way a facial pass
    finds them: (H, W, picture, face mask, {label: mask})."""
    H, W = 400, 400
    yy, xx = np.mgrid[0:H, 0:W]
    skin_c, white_c, lash_c, liner_c, lip_c = (200, 140, 100), (225, 225, 225), (20, 20, 40), (190, 20, 20), (150, 60, 60)
    face = ((xx - 200) / 150.0) ** 2 + ((yy - 200) / 180.0) ** 2 <= 1
    opening = ((xx - 150) / 40.0) ** 2 + ((yy - 150) / 16.0) ** 2 <= 1
    lash = (((xx - 150) / 46.0) ** 2 + ((yy - 148) / 22.0) ** 2 <= 1) & (yy < 150) & ~opening
    liner = (((xx - 150) / 44.0) ** 2 + ((yy - 152) / 21.0) ** 2 <= 1) & (yy >= 150) & ~opening
    iris_all = (xx - 155) ** 2 + (yy - 142) ** 2 <= 14 ** 2            # its top is under the lash line
    iris = iris_all & opening
    brow = rect(H, W, 70, 82, 105, 200)
    nose = ((xx - 215) / 22.0) ** 2 + ((yy - 215) / 40.0) ** 2 <= 1
    up_lip = (((xx - 200) / 45.0) ** 2 + ((yy - 300) / 12.0) ** 2 <= 1) & (yy < 300)
    lo_lip = (((xx - 200) / 40.0) ** 2 + ((yy - 300) / 14.0) ** 2 <= 1) & (yy >= 300)
    rgb = np.full((H, W, 3), 90, np.uint8)
    rgb[face] = skin_c
    rgb[opening] = white_c
    rgb[iris] = (90, 50, 30)
    rgb[iris & ((xx - 155) ** 2 + (yy - 142) ** 2 <= 36)] = (10, 10, 10)
    rgb[lash | brow] = lash_c
    rgb[liner] = liner_c
    rgb[nose] = (215, 150, 105)
    rgb[up_lip] = lip_c
    rgb[lo_lip] = (190, 90, 90)
    masks = {"right eye": opening | lash, "right eyeball": opening & ~iris, "right upper eyelid": lash,
             "right lower eyelid": liner, "right eyebrow": brow, "nose": nose, "upper lips": up_lip, "lower lips": lo_lip}
    return H, W, rgb, face, masks, iris_all


def test_the_face_is_cut_like_a_rig():
    from autosplit_core import facerig
    H, W, rgb, face, masks, iris_all = _face_picture()
    assert facerig.has_rig_labels(masks) and not facerig.has_rig_labels(["left eye", "nose", "lips"])
    feats = np.zeros((H, W), bool)
    for m in masks.values():
        feats |= m
    made = facerig.build(masks, rgb, face & ~feats, log=lambda s: None)
    by = {t: (alpha, paint) for t, alpha, paint, _ in made}
    # back to front as a face rig is stacked; the eye that was only one label is four parts
    # (the nose goes under the lids of the near eye: the only one here)
    assert [t for t, *_ in made] == ["mouth", "upper teeth", "lower teeth", "upper lips", "lower lips", "nose", "right eyeball",
                                     "right iris", "right lower eyelid", "right upper eyelid", "right eyebrow"]
    solid = {t: a == 255 for t, (a, _) in by.items()}
    # the iris is what the eye leaves, and is whole: also the part under the lash line
    iris = solid["right iris"]
    assert iris[150, 155] and iris[130, 155] and abs(int(iris.sum()) - int(iris_all.sum())) < 0.12 * iris_all.sum()
    # the eyeball runs on under the lids, and nowhere past what hides it
    ball, lids = solid["right eyeball"], solid["right upper eyelid"] | solid["right lower eyelid"]
    opening = masks["right eyeball"] | iris
    assert ball[150, 120] and ball[131, 150] and not (ball & ~opening & ~lids).any()
    assert tuple(by["right eyeball"][1][131, 150]) != tuple(rgb[131, 150])          # painted there, in the white's tone
    # a lid is its lash line and solid skin beside it, fading out
    up = by["right upper eyelid"][0]
    assert up[128, 150] == 255 and up[118, 150] == 255 and 0 < up[100, 150] < 255 and up[86, 150] == 0
    assert solid["right upper eyelid"][150, 150] == 0 and by["right upper eyelid"][1] is None
    # the mouth's inside and the teeth, which the picture does not show, lie behind the lips
    lips = solid["upper lips"] | solid["lower lips"]
    for t in ("mouth", "upper teeth", "lower teeth"):
        assert solid[t].any() and not (solid[t] & ~lips).any(), t
    assert solid["mouth"][300, 200] and solid["upper teeth"].sum() < solid["mouth"].sum()
    # an upper lip carries the skin above it, not below the mouth
    assert by["upper lips"][0][285, 200] == 255 and by["upper lips"][0][325, 200] == 0
    # put back together over the bare face they give the picture
    acc = rgb.astype(np.float32).copy()
    acc[feats] = (0, 255, 0)                                   # what is under a feature must never show
    for t, alpha, paint, _ in made:
        a = alpha[..., None].astype(np.float32) / 255.0
        acc = (1 - a) * acc + a * (rgb if paint is None else paint)
    assert np.abs(acc - rgb).max() <= 1.0


def test_a_facial_pass_is_written_again_as_a_face_rig_and_the_face_under_it_is_plain_skin():
    import json
    import tempfile
    from autosplit_core import checks, facerig, fillmerge
    from autosplit_core.parts import back_to_front, load_pass
    H, W, rgb, face, masks, _ = _face_picture()
    root = tempfile.mkdtemp()
    body = _write_pass(os.path.join(root, "body"), W, H, [("face", face, rgb)])
    facial = _write_pass(os.path.join(root, "face"), W, H, [(t, m, rgb) for t, m in masks.items()], facial=True)
    lines = []
    tags = facerig.rig_pass(facial, body, rgb, os.path.join(root, "face_filled"), log=lines.append)
    assert "right iris" in tags and "mouth" in tags and "right eye" not in tags
    rig = load_pass(os.path.join(root, "face_filled"))
    assert all(p.facial for p in rig) and [p.tag for p in back_to_front(rig)] == tags
    # a rig is not rigged again, and a pass without the labels is left alone
    assert facerig.rig_pass(os.path.join(root, "face_filled"), body, rgb, os.path.join(root, "again")) == []
    plain = _write_pass(os.path.join(root, "plain"), W, H, [("nose", masks["nose"], rgb)], facial=True)
    assert facerig.rig_pass(plain, body, rgb, os.path.join(root, "none")) == [] and not os.path.exists(os.path.join(root, "none"))
    # the fill: the face is plain skin under every feature, and the picture comes back
    out = os.path.join(root, "filled")
    plan = [{"skin_under": {"tag": "face", "features": tags}}]
    fillmerge.merge([body, os.path.join(root, "face_filled")], rgb, plan, out, log=lines.append)
    blank = _on_canvas({p.tag: p for p in load_pass(out)}["face"], H, W)
    skin = np.array((200, 140, 100))
    for y, x in ((150, 150), (215, 215), (300, 200), (76, 150)):          # eye, nose, mouth, brow
        assert blank[y, x, 3] == 255 and np.abs(blank[y, x, :3].astype(int) - skin).max() <= 12, (y, x, blank[y, x])
    res = checks.rest_pose(back_to_front(load_pass(out) + rig), rgb)
    assert res["differs_px"] == 0 and res["missing_px"] == 0, res


def test_eye_marks_go_to_the_eye_they_lie_on_and_an_eye_that_is_not_one_is_not_rigged():
    from autosplit_core import facerig
    H, W = 100, 300
    quiet = lambda s: None
    left, right = rect(H, W, 30, 60, 180, 240), rect(H, W, 30, 60, 60, 120)     # her left eye is on the viewer's right
    lash, liner = rect(H, W, 26, 30, 60, 120), rect(H, W, 56, 60, 60, 120)      # two finds, both on the right eye
    masks = {"left eye": left, "right eye": right, "left lower eyelid": lash, "right lower eyelid": liner,
             "left eyeball": rect(H, W, 35, 55, 190, 230), "right eyeball": rect(H, W, 35, 55, 70, 110)}
    out = facerig.sort_eyes(masks, log=quiet)
    assert "left lower eyelid" not in out and (out["right lower eyelid"] == (lash | liner)).all()
    assert (out["left eyeball"] == masks["left eyeball"]).all() and (out["right eye"] == right).all()
    # one eye found twice is one eye, on the side of the head it lies on
    twice = dict(masks, **{"left eye": right | lash})
    one = facerig.sort_eyes(twice, centre_x=150, log=quiet)
    assert "left eye" not in one and one["right eye"][28, 100] and "left eyeball" not in one
    assert one["right eyeball"][45, 200] and one["right eyeball"][45, 90]              # (both whites are that eye's now)
    assert "right eye" not in facerig.sort_eyes(twice, centre_x=20, log=quiet)
    # an "eye" that is mostly something else is not read, and with no eye there is no face rig
    rgb = np.full((H, W, 3), 120, np.uint8)
    lines = []
    beast = {"right eye": rect(H, W, 5, 95, 20, 220), "right eyeball": rect(H, W, 40, 50, 60, 80),
             "right upper eyelid": rect(H, W, 36, 40, 60, 80), "nose": rect(H, W, 60, 90, 230, 280)}
    assert facerig.build(beast, rgb, np.zeros((H, W), bool), log=lines.append) == []
    assert any("not read" in ln for ln in lines) and any("no eye could be read" in ln for ln in lines)


def test_the_part_list_check_says_what_every_line_found():
    from autosplit_core import listcheck
    H, W = 200, 200
    figure = rect(H, W, 20, 180, 60, 140)
    head, torso, pouch = rect(H, W, 20, 60, 80, 120), rect(H, W, 60, 120, 60, 140), rect(H, W, 100, 120, 60, 80)
    items = [_item("head", head, 0.9), _item("torso", torso, 0.8), _item("shirt", torso, 0.7),
             _item("belt", rect(H, W, 110, 120, 60, 140), 0.25, ["low_confidence"]), _item("loincloth", None, 0.0, ["not_detected"])]
    rws = listcheck.rows(items, int(figure.sum()))
    by = {r["label"]: r for r in rws}
    assert [by[n]["status"] for n in ("head", "torso", "shirt", "belt", "loincloth")] == ["ok", "same", "same", "low", "none"]
    assert "'shirt'" in by["torso"]["note"] and "another word" in by["loincloth"]["note"]
    assert abs(by["head"]["share"] - head.sum() / figure.sum()) < 1e-6
    rgb = np.full((H, W, 3), 200, np.uint8)
    sheet, left = listcheck.sheet(rgb, rws, figure, cols=3, tile=100)
    assert abs(left - (figure & ~head & ~torso).sum() / figure.sum()) < 1e-6      # the legs: no line for them yet
    wide = (sheet.size[0] - 6) // 3 - 6                                           # tiles take the figure's shape:
    assert 50 <= wide < 100 and sheet.size[0] == 3 * (wide + 6) + 6                 # a standing figure, narrow tiles
    assert sheet.size[1] == 2 * (100 + 38 + 6) + 6                                  # five lines and the left-over tile
    assert listcheck.sheet(rgb, rws, figure, tile=100)[0].size[1] == (100 + 38 + 6) + 6   # left to itself: all six in one row
    text = "\n".join(listcheck.report(rws, left))
    assert text.index("none loincloth") < text.index("ok   head") and "is in no part" in text and "4 of 5 lines need a look" in text
    # a facial pass has no left-over tile: there it is the rest of the head
    assert listcheck.sheet(rgb, rws[:1], figure, left_over=False)[1] == 0.0
    assert "every line found its part" in listcheck.report(rws[:1], 0.0)[-1]
    # an eye and its white share their pixels by design; two lids that found the same thing do not
    eye = rect(H, W, 30, 40, 85, 100)
    rws = listcheck.rows([_item("left eye", eye, 0.9), _item("left eyeball", eye, 0.9),
                          _item("left upper eyelid", head, 0.5), _item("left lower eyelid", head, 0.4)], int(figure.sum()))
    assert [r["status"] for r in rws] == ["ok", "ok", "same", "same"]


def test_a_painted_shape_takes_the_place_of_what_its_label_found():
    import json, tempfile
    from PIL import Image
    from autosplit_core import shapes
    H, W = 60, 80
    found, cut = rect(H, W, 10, 40, 10, 40), rect(H, W, 10, 20, 10, 40)
    items = [dict(_item("left arm", found, 0.31, ["low_confidence", "lr_overlap"]), cut_mask=cut),
             _item("belt", None, 0.0, ["not_detected"]), _item("torso", rect(H, W, 0, 60, 30, 80), 0.9)]
    with tempfile.TemporaryDirectory() as d:
        os.makedirs(os.path.join(d, "shapes"))
        arm = np.zeros((H, W, 4), np.uint8)
        arm[10:50, 10:30] = (40, 200, 90, 255)          # painted solid
        arm[50:55, 10:30] = (40, 200, 90, 60)           # a faint stroke: not part of the shape
        Image.fromarray(arm, "RGBA").save(os.path.join(d, "shapes", "left_arm.png"))
        Image.fromarray((rect(H, W, 28, 34, 30, 70) * 255).astype(np.uint8), "L").save(os.path.join(d, "shapes", "belt.png"))   # no alpha: brightness
        Image.fromarray(np.zeros((30, 40, 4), np.uint8), "RGBA").save(os.path.join(d, "shapes", "empty.png"))
        Image.fromarray((rect(30, 40, 0, 15, 0, 20) * 255).astype(np.uint8), "L").save(os.path.join(d, "shapes", "half.png"))       # half size
        spec = json.dumps({"folder": "shapes", "shapes": [
            {"label": "Left Arm", "file": "left_arm.png"}, {"label": "belt", "file": "belt.png"},
            {"label": "torso", "file": "empty.png"}, {"label": "cape", "file": "half.png"}, {"label": "hat", "file": "nope.png"}]})
        painted, notes = shapes.load(spec, d, (H, W))
    assert set(painted) == {"Left Arm", "belt", "cape"} and int(painted["Left Arm"].sum()) == 40 * 20
    assert int(painted["cape"].sum()) == 30 * 40                        # resized to the picture
    assert any("'torso' is empty" in n for n in notes) and any("could not read nope.png" in n for n in notes)
    out, notes = shapes.apply(items, painted)
    by = {it["name"]: it for it in out}
    assert [it["name"] for it in out] == ["left arm", "belt", "torso", "cape"]      # the list's own order, new parts after it
    assert (by["left arm"]["mask"] == painted["Left Arm"]).all() and by["left arm"]["flags"] == ["user_shape"]
    assert "cut_mask" not in by["left arm"] and by["left arm"]["score"] == 1.0
    assert by["belt"]["mask"].sum() == 6 * 40 and by["belt"]["flags"] == ["user_shape"]          # a line that had found nothing
    assert by["torso"]["flags"] == [] and by["cape"]["flags"] == ["user_shape"]
    assert any("'cape': a part of its own" in n for n in notes)
    assert shapes.load("not json", "", (H, W))[0] == {} and shapes.apply(items, {}) == (items, [])
    # the part list check takes a painted shape as found
    from autosplit_core import listcheck
    rws = {r["label"]: r for r in listcheck.rows(out, 2000)}
    assert rws["left arm"]["status"] == "ok" and rws["left arm"]["note"] == "your shape, painted by hand"


def test_a_part_list_is_written_checked_and_fixed_by_a_model():
    import io, json, tempfile, urllib.error
    from autosplit_core import partlist_agent as ag
    # what counts as the list in an answer
    assert ag.parse_list("Here.\n<part_list>\n- face\n2. Hair \n# a comment\n\nleaf cloak = cape + leaves.\nface\n```\n</part_list> bye") == \
        ["face", "Hair", "leaf cloak = cape + leaves"]
    assert ag.parse_list("no tags here\nface") == []

    picture = np.full((40, 60, 3), 200, np.uint8)
    picture[10:30, 20:40] = (150, 90, 60)       # a character on a plain page
    answers = [
        "First try.\n<part_list>\nhead\nleaf cloak\nhair sticks\n</part_list>",
        "Cloak reworded.\n<part_list>\nhead\nleaf cloak = cape + leaves\nhair sticks = chopsticks\n</part_list>",
        "Sticks dropped.\n<part_list>\nhead\nleaf cloak = cape + leaves\n</part_list>",
    ]
    seen = []

    def model(system, messages):
        seen.append(json.loads(json.dumps(messages)))      # the conversation as it stood at this call
        text = answers[len(seen) - 1]
        return {"content": [{"type": "thinking", "thinking": "hm", "signature": "sig%d" % len(seen)}, {"type": "text", "text": text}],
                "usage": {"input_tokens": 1000, "output_tokens": 200}}

    def check(text):
        rows = [{"label": ln.split("=")[0].strip(), "status": "none" if ln in ("leaf cloak", "hair sticks", "hair sticks = chopsticks") else "ok"}
                for ln in text.splitlines()]
        left = 0.47 if "leaf cloak" in text.splitlines() else 0.02
        return {"rows": rows, "left_over": left, "report": ["PART LIST CHECK", "  none ..."], "sheet": Image.new("RGB", (30, 20), (9, 9, 9))}

    from PIL import Image
    said = []
    out = ag.detect(picture, check, model, rounds=5, start="head\nmy cloak", notes="the pack is one part", log=said.append)
    assert len(seen) == 3 and out["best"] == 2 and out["part_list"] == "head\nleaf cloak = cape + leaves"     # stopped when nothing was left to fix
    assert [(r["bad"], r["left_over"]) for r in out["rounds"]] == [(2, 0.47), (1, 0.02), (0, 0.02)]
    assert out["usage"] == {"input_tokens": 3000, "output_tokens": 600} and abs(ag.cost("claude-opus-5-5", out["usage"]) - 0.024) < 1e-9
    assert ag.cost("some-other-model", out["usage"]) is None
    first = seen[0][0]["content"]
    assert first[0]["type"] == "image" and "my cloak" in first[1]["text"] and "the pack is one part" in first[1]["text"]
    # the model's turn goes back as it came (its thinking with it), then the check: the sheet and the verdicts
    assert seen[1][1] == {"role": "assistant", "content": [{"type": "thinking", "thinking": "hm", "signature": "sig1"},
                                                           {"type": "text", "text": answers[0]}]}
    assert [b["type"] for b in seen[1][2]["content"]] == ["image", "text"] and "PART LIST CHECK" in seen[1][2]["content"][1]["text"]
    assert len(said) == 3 and said[0].startswith("round 1: 3 lines; 2 found nothing")
    # one round is one look, with no check sent back; the best round wins even when it is not the last
    seen.clear()
    assert len(ag.detect(picture, check, model, rounds=1, log=lambda m: None)["rounds"]) == 1 and len(seen) == 1
    seen.clear()
    answers[2] = "Worse.\n<part_list>\nhead\nleaf cloak\n</part_list>"
    worse = ag.detect(picture, lambda t: dict(check(t), left_over=0.2 if "sticks" not in t else 0.05), model, rounds=3, log=lambda m: None)
    assert worse["best"] == 1 and "chopsticks" in worse["part_list"]
    # an answer without a list is asked for once more, then given up on
    seen.clear()
    answers[0] = answers[1] = "I would rather chat."
    try:
        ag.detect(picture, check, model, rounds=2, log=lambda m: None)
        assert False, "should have raised"
    except ag.AgentError as e:
        assert "no part list" in str(e) and len(seen) == 2 and "could not find the list" in seen[1][-1]["content"][0]["text"]
    # a blank picture is refused before the model is asked (and paid) for anything
    seen.clear()
    answers[0] = "First try.\n<part_list>\nhead\nleaf cloak\n</part_list>"
    for nothing in (np.zeros((40, 60, 3), np.uint8), np.full((40, 60, 3), 200, np.uint8), np.full((40, 60), 3, np.uint8)):
        assert ag.blank(nothing)
        try:
            ag.detect(nothing, check, model, rounds=3, log=lambda m: None)
            assert False, "should have raised"
        except ag.AgentError as e:
            assert "one flat colour" in str(e) and seen == []
    assert not ag.blank(picture)
    # a list of which every line finds nothing is not reworded: the words are not what is wrong
    said = []
    stuck = ag.detect(picture, lambda t: {"rows": [{"label": ln, "status": "none"} for ln in t.splitlines()], "left_over": 0.0,
                                          "report": [], "sheet": None}, model, rounds=3, log=said.append)
    assert len(seen) == 1 and len(stuck["rounds"]) == 1 and "stopped after round 1" in said[-1]
    assert not ag.nothing_found({"rows": []}) and not ag.nothing_found(check("head\nleaf cloak"))

    # the key: from the environment, else from a file; never from a workflow
    old = os.environ.pop(ag.KEY_ENV, None)
    try:
        with tempfile.TemporaryDirectory() as d:
            try:
                ag.read_key([d])
                assert False
            except ag.AgentError as e:
                assert os.path.join(d, ag.KEY_FILE) in str(e)
            with open(os.path.join(d, ag.KEY_FILE), "w", encoding="utf-8-sig") as f:
                f.write("  sk-file-key\r\n")
            assert ag.read_key(["/nowhere", d]) == "sk-file-key"
            os.environ[ag.KEY_ENV] = "sk-env-key"
            assert ag.read_key([d]) == "sk-env-key"
    finally:
        os.environ.pop(ag.KEY_ENV, None)
        if old is not None:
            os.environ[ag.KEY_ENV] = old

    # the call itself: the key goes in a header, an error comes back as the API's own words, without the key
    sent = {}

    class Reply(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    def ok(req, timeout=0):
        sent["headers"], sent["body"] = {k.lower(): v for k, v in req.header_items()}, json.loads(req.data)
        return Reply(json.dumps({"content": [{"type": "text", "text": "hi"}], "usage": {}}).encode())

    def refused(req, timeout=0):
        raise urllib.error.HTTPError(req.full_url, 401, "Unauthorized", {}, io.BytesIO(b'{"error": {"message": "invalid x-api-key"}}'))

    real = ag.urllib.request.urlopen
    try:
        ag.urllib.request.urlopen = ok
        res = ag.ask("sk-secret", "claude-opus-5-5", "sys", [{"role": "user", "content": "x"}])
        assert ag.answer_text(res) == "hi" and sent["headers"]["x-api-key"] == "sk-secret" and sent["headers"]["anthropic-version"] == ag.API_VERSION
        assert sent["body"]["model"] == "claude-opus-5-5" and sent["body"]["system"] == "sys" and "sk-secret" not in json.dumps(sent["body"])
        ag.urllib.request.urlopen = refused
        try:
            ag.ask("sk-secret", "claude-opus-5-5", "sys", [])
            assert False
        except ag.AgentError as e:
            assert "refused the key" in str(e) and "sk-secret" not in str(e)
    finally:
        ag.urllib.request.urlopen = real


def test_a_wash_goes_on_from_the_colours_round_a_hole_without_a_seam():
    H, W = 80, 120
    rgb = np.zeros((H, W, 3), np.uint8)
    rgb[..., 0] = np.linspace(60, 220, W).astype(np.uint8)[None, :]          # a ramp from left to right
    rgb[..., 1] = 120
    hole = rect(H, W, 20, 60, 40, 90)
    spoiled = rgb.copy()
    spoiled[hole] = (0, 255, 0)
    out = rigfill.wash(spoiled, ~hole)
    assert np.abs(out[~hole] - rgb[~hole]).max() < 0.5                       # what is known stays
    assert np.abs(out[hole] - rgb[hole]).max() < 14                          # the ramp goes on through the hole
    assert np.abs(out[40, 41] - out[40, 39]).max() < 8                       # and meets its edge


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
