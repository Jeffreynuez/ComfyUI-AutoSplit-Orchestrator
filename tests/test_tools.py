"""
Tests for the scoring and fill helpers in tools/ (numpy + OpenCV + Pillow).

    python tests/test_tools.py
"""
import importlib.util
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))


def _load(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(ROOT, "tools", name + ".py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


evaluate = _load("evaluate")
peel_merge = _load("peel_merge")
peel_plan = _load("peel_plan")
add_fill_group = _load("add_fill_group")
gt_from_spine = _load("gt_from_spine")


def test_colour_sim_same_paint_scores_one_and_other_paint_zero():
    skin = np.array([[224, 160, 140]] * 3, np.uint8)
    near = np.array([[226, 161, 141]] * 3, np.uint8)
    green = np.array([[90, 170, 90]] * 3, np.uint8)
    assert np.allclose(evaluate.colour_sim(skin, near), 1.0)
    assert np.allclose(evaluate.colour_sim(skin, green), 0.0)


def test_lab_of_white_and_black():
    lab = evaluate.srgb_to_lab(np.array([[255, 255, 255], [0, 0, 0]], np.uint8))
    assert abs(lab[0, 0] - 100) < 0.5 and abs(lab[1, 0]) < 0.5


def test_colour_map_undoes_a_global_shift_and_ignores_changed_pixels():
    rng = np.random.default_rng(1)
    orig = rng.integers(40, 200, (200, 200, 3)).astype(np.uint8)
    lab = peel_merge.rgb_to_lab(orig.reshape(-1, 3))
    peel = peel_merge.lab_to_rgb(lab * np.array([0.9, 1.05, 1.05]) + np.array([20, 3, -2]))
    peel = peel.reshape(200, 200, 3)
    peel[:60] = rng.integers(0, 255, (60, 200, 3))      # the part the edit changed
    M, rmse = peel_merge.fit_colour_map(peel, orig, np.ones((200, 200), bool))
    back = peel_merge.apply_colour_map(peel[100:].reshape(-1, 3), M)
    assert peel_merge.lab_err(back, orig[100:].reshape(-1, 3)) < 3.0
    assert M[0, 1] == 0 and M[1, 0] == 0                 # no cross-channel terms


def test_peel_workflow_wires_edit_into_a_full_size_split():
    job = {"name": "garment_skirt", "prompt": "Remove the green sash ...",
           "sam_labels": ["skirt", "green skirt"]}
    tmpl = peel_plan._template_nodes(peel_plan.DEFAULT_TEMPLATE)
    wf = peel_plan.peel_workflow(job, "picture.png", "autosplit_fill/t", tmpl)
    assert wf["1"]["inputs"]["image"] == "picture.png"
    # FLUX 3 Klein unless asked otherwise, each model with its own text encoder type and steps
    assert "flux3" in wf["3"]["inputs"]["unet_name"] and wf["4"]["inputs"]["type"] == "flux3"
    assert wf["13"]["inputs"]["steps"] == 16
    wf4 = peel_plan.peel_workflow(job, "picture.png", "autosplit_fill/t", tmpl, model="4b")
    assert "klein-4b" in wf4["3"]["inputs"]["unet_name"] and wf4["4"]["inputs"]["type"] == "flux2"
    assert wf4["13"]["inputs"]["steps"] == 4
    assert wf["41"]["inputs"]["image"] == ["14", 0]                      # edit, scaled back
    assert wf["41"]["inputs"]["width"] == ["40", 0] and wf["40"]["inputs"]["image"] == ["1", 0]
    o = wf["45"]["inputs"]
    assert o["image"] == ["41", 0] and o["depth_map"] == ["43", 0] and o["sam3_model"] == ["44", 0]
    assert o["part_labels"] == "skirt\ngreen skirt" and o["run_id"] == "garment_skirt"
    assert o["output_directory"] == "autosplit_fill/t" and o["auto_lr_split_parts"] == ""
    assert wf["42"]["inputs"]["filename_prefix"] == "autosplit_fill/t/garment_skirt_up"


def test_add_fill_group_wires_the_fill_to_the_split():
    def node(i, typ, inputs=(), outputs=()):
        return {"id": i, "type": typ, "pos": [0, 100 * i], "size": [100, 100], "mode": 0,
                "inputs": [{"name": n, "type": t, "link": l} for n, t, l in inputs],
                "outputs": [{"name": n, "type": t, "links": ls} for n, t, ls in outputs]}
    wf = {"last_node_id": 26, "last_link_id": 6, "groups": [{"id": 1, "bounding": [0, -500, 10, 10]}],
          "nodes": [node(1, "LoadImage", outputs=[("IMAGE", "IMAGE", [1, 4])]),
                    node(23, "DepthAnythingV2Preprocessor", outputs=[("IMAGE", "IMAGE", [2])]),
                    node(10, "easy sam3ModelLoader", outputs=[("sam3_model", "EASY_SAM3_MODEL", [3])]),
                    node(15, "AutoSplitOrchestratorSAM3",
                         inputs=[("image", "IMAGE", 1), ("depth_map", "IMAGE", 2),
                                 ("sam3_model", "EASY_SAM3_MODEL", 3)],
                         outputs=[("report", "STRING", None), ("preview_grid", "IMAGE", None)]),
                    node(24, "HeadCropUpscale", inputs=[("image", "IMAGE", 4)],
                         outputs=[("cropped_image", "IMAGE", [5])]),
                    node(26, "AutoSplitOrchestratorSAM3", inputs=[("image", "IMAGE", 5)],
                         outputs=[("report", "STRING", None), ("preview_grid", "IMAGE", None)])],
          "links": [[1, 1, 0, 15, 0, "IMAGE"], [2, 23, 0, 15, 1, "IMAGE"], [3, 10, 0, 15, 2, "EASY_SAM3_MODEL"],
                    [4, 1, 0, 24, 0, "IMAGE"], [5, 24, 0, 26, 0, "IMAGE"]]}
    fid = add_fill_group.add_fill_group(wf)
    fill = next(n for n in wf["nodes"] if n["id"] == fid)
    by_id = {l[0]: l for l in wf["links"]}
    src = [(by_id[i["link"]][1], by_id[i["link"]][2]) for i in fill["inputs"]]
    assert src == [(1, 0), (23, 0), (10, 0), (15, 0), (26, 0)]
    assert wf["last_link_id"] == max(by_id) and wf["last_node_id"] >= fid + 1
    assert by_id[fill["inputs"][3]["link"]][0] in next(n for n in wf["nodes"] if n["id"] == 15)["outputs"][0]["links"]
    g = wf["groups"][-1]
    assert g["bounding"][1] + g["bounding"][3] <= -500 + 1         # above the old groups
    assert fill["widgets_values"][0] == "FLUX 3 Klein" and len(fill["widgets_values"]) == 12
    # a node saved with the older Klein 4B / 9B inputs is brought up to date, keeping what still applies
    assert add_fill_group.update_fill_nodes(wf) == []              # already current
    fill["widgets_values"] = ["Flux2\\my-4b.safetensors", "my_qwen.safetensors", "Flux2\\9b.safetensors",
                              "qwen8.safetensors", "Flux2\\flux2-vae.safetensors", "a red swimsuit", 11, 4, 2.0]
    assert add_fill_group.update_fill_nodes(wf) == [fid]
    v = fill["widgets_values"]
    assert v[0] == "FLUX 3 Klein" and "flux3" in v[1] and v[3] == "Flux2\\my-4b.safetensors"
    assert v[4] == "my_qwen.safetensors" and v[6] == "a red swimsuit" and v[7] == 11
    assert v[8] == 0 and v[9] == 2.0 and v[10] == 1 and v[11] is True and "9b" not in " ".join(map(str, v))
    # a backup never writes over an earlier one
    import tempfile
    d = tempfile.mkdtemp()
    f = os.path.join(d, "wf.json")
    for text in ("one", "two", "three"):
        with open(f, "w") as fh:
            fh.write(text)
        add_fill_group.backup(f)
    assert sorted(os.listdir(d)) == ["wf.json", "wf.json.2.bak", "wf.json.3.bak", "wf.json.bak"]
    assert open(f + ".bak").read() == "one" and open(f + ".3.bak").read() == "three"


def test_ground_truth_from_a_posed_rig_puts_each_part_on_the_picture():
    """Three parts of a made-up rig; the picture shows them at 1.25 times the
    rig's size, the lower end of the first hidden behind the second. Each must
    land on the picture where it is, whole (its hidden end included), in the
    rig's draw order."""
    import json
    import tempfile

    import cv2
    from PIL import Image

    rng = np.random.default_rng(3)

    def texture(w, h, tint):
        small = rng.integers(0, 255, (h // 8, w // 8, 3)).astype(np.uint8)
        img = cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)
        img = (0.6 * img + 0.4 * np.array(tint)).astype(np.uint8)
        a = np.zeros((h, w), np.uint8)
        cv2.ellipse(a, (w // 2, h // 2), (w // 2 - 4, h // 2 - 4), 0, 0, 360, 255, -1)
        return np.dstack([img, a])

    scale = 1.25
    parts = [("back part", texture(240, 320, (200, 60, 60)), (60, 40)),      # image, where it sits in the picture
             ("front part", texture(200, 160, (60, 90, 200)), (150, 250)),
             ("side part", texture(160, 240, (70, 180, 90)), (430, 90))]
    with tempfile.TemporaryDirectory() as d:
        os.makedirs(os.path.join(d, "images", "Skin"))
        os.makedirs(os.path.join(d, "layers"))
        slots, layers = [], []
        for i, (name, img, (px, py)) in enumerate(parts):
            Image.fromarray(img).save(os.path.join(d, "images", "Skin", name + ".png"))
            h, w = img.shape[:2]
            world = []
            for u, v in ((0, 1), (0, 0), (1, 0), (1, 1)):          # bottom-left, top-left, top-right, bottom-right
                x, y = px + scale * u * w, py + scale * v * h        # in the picture
                world += [x / scale, -y / scale]                      # the rig's world: y up
            slots.append({"order": i, "slot": name, "bone": "root", "name": name, "alpha": 1, "blend": 0,
                          "type": "region", "path": "Skin/" + name, "world": world,
                          "image": [0, 1, 0, 0, 1, 0, 1, 1], "triangles": [0, 1, 2, 2, 3, 0], "size": [w, h]})
            big = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_LINEAR)
            if i == 0:
                # the artist's layer of the back part stops where the front part covers it:
                # the rigger painted that half himself
                big[int(0.75 * big.shape[0]):, :, 3] = 0
            Image.fromarray(big).save(os.path.join(d, "layers", "%d.png" % i))
            layers.append({"name": name + " layer", "file": "%d.png" % i, "visible": True,
                           "bbox": [px, py, px + big.shape[1], py + big.shape[0]]})
        json.dump({"layers": layers}, open(os.path.join(d, "layers", "layers.json"), "w"))
        pose = {"spine": "4.2", "skins": ["default"], "skeleton": {}, "slots": slots,
                "bones": [{"name": "root", "parent": None, "x": 0, "y": 0, "a": 1, "b": 0, "c": 0, "d": 1, "length": 0}]}
        json.dump(pose, open(os.path.join(d, "pose.json"), "w"))
        argv = sys.argv
        sys.argv = ["gt_from_spine.py", "--pose", os.path.join(d, "pose.json"), "--images", os.path.join(d, "images"),
                    "--layers", os.path.join(d, "layers"), "--pad", "20", "--out", os.path.join(d, "gt")]
        try:
            gt_from_spine.main()
        finally:
            sys.argv = argv
        gt = json.load(open(os.path.join(d, "gt", "gt.json")))
        by = {l["name"]: l for l in gt["layers"]}
        assert [l["name"] for l in gt["layers"]] == ["back part", "front part", "side part"]   # back to front
        ox, oy = gt["origin_in_psd"]
        for name, img, (px, py) in parts:
            x0, y0, x1, y1 = by[name]["bbox"]
            want = (px - ox, py - oy, px - ox + scale * img.shape[1], py - oy + scale * img.shape[0])
            assert max(abs(a - b) for a, b in zip((x0, y0, x1, y1), want)) <= 8, (name, by[name]["bbox"], want)
        # the back part is whole in the ground truth although the picture hides its lower end
        whole = Image.open(os.path.join(d, "gt", by["back part"]["file"]))
        assert whole.size[1] >= 0.95 * scale * 320 - 10
        assert 0.3 < by["back part"]["visible_in_picture"] < 0.95 and by["front part"]["visible_in_picture"] > 0.95
        assert gt["put_back_together"]["missing"] < 0.02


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
