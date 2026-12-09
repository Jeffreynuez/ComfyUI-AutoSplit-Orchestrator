"""
Smoke test for the SAM 3 orchestrator node with a fake SAM 3 processor.
Needs torch (CPU is fine); skipped when torch is missing.

Checks the June bugs stay fixed: both prompts of a left/right pair returning
the SAME instance, auto left/right on a plural prompt, hair that SAM 3 returns
as one blob, the image encoded once, the schema-2 sidecar, and the
low-confidence retry (recovers a real part, refuses a repeat of a found one).
"""
import json
import os
import sys
import tempfile
import types

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
NODE_DIR = os.path.join(os.path.dirname(HERE), "ComfyUI-AutoSplit-Orchestrator")
sys.path.insert(0, NODE_DIR)

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None

H, W = 300, 300


def rect(y0, y1, x0, x1):
    m = np.zeros((H, W), bool)
    m[y0:y1, x0:x1] = True
    return m


EYE_VL = rect(60, 72, 120, 136)    # viewer-left eye
EYE_VR = rect(60, 72, 164, 180)    # viewer-right eye
FACE = rect(30, 120, 110, 190)
HAIR = rect(10, 150, 90, 210) & ~rect(30, 120, 110, 190) | rect(15, 45, 110, 190)
TORSO = rect(130, 290, 100, 200)
SASH = rect(200, 220, 100, 200)
HAND_VL = rect(240, 270, 60, 90)
HAND_VR = rect(240, 270, 210, 240)
BELT = rect(180, 192, 100, 200)

PROMPTS = {
    # SAM 3 being unreliable about "left": both prompts give the viewer-left eye
    "left eye": [(EYE_VL, 0.9)], "right eye": [(EYE_VL, 0.8)],
    "eye": [(EYE_VL, 0.9), (EYE_VR, 0.88)],
    "face": [(FACE, 0.95)], "hair": [(HAIR, 0.93)], "torso": [(TORSO, 0.9)],
    "sash": [(SASH, 0.7)], "hands": [(HAND_VL, 0.9), (HAND_VR, 0.85)],
    # right answer, low score: recovered by the retry and flagged
    "belt": [(BELT, 0.25)],
    # low score that only points back at the torso: the retry must refuse it
    "cape": [(TORSO, 0.22)],
}


class FakeProcessor:
    def __init__(self):
        self.encodes = 0
        self.threshold = 0.5

    def set_image(self, pil, state=None):
        self.encodes += 1
        return {"backbone_out": {}}

    def reset_all_prompts(self, state):
        for k in ("masks", "scores"):
            state.pop(k, None)

    def set_confidence_threshold(self, t, state=None):
        self.threshold = t
        return state

    def set_text_prompt(self, prompt, state):
        found = [(m, s) for m, s in PROMPTS.get(prompt, []) if s >= self.threshold]
        if found:
            state["masks"] = torch.stack([torch.from_numpy(m)[None] for m, _ in found])
            state["scores"] = torch.tensor([s for _, s in found])
        return state


def _install_fakes(outdir):
    fp = types.ModuleType("folder_paths")
    fp.get_output_directory = lambda: outdir
    fp.get_input_directory = lambda: os.path.join(outdir, "_input")
    fp.get_user_directory = lambda: os.path.join(outdir, "_user")
    sys.modules["folder_paths"] = fp
    comfy = types.ModuleType("comfy")
    utils = types.ModuleType("comfy.utils")

    class PB:
        def __init__(self, n):
            pass

        def update(self, k):
            pass
    utils.ProgressBar = PB
    comfy.utils = utils
    sys.modules["comfy"] = comfy
    sys.modules["comfy.utils"] = utils


def test_orchestrator_end_to_end():
    if torch is None:
        print("torch missing - skipped")
        return
    out = tempfile.mkdtemp()
    _install_fakes(out)
    import nodes_sam3
    node = nodes_sam3.AutoSplitOrchestratorSAM3()

    img = np.full((H, W, 3), 0.3, np.float32)
    img[FACE] = (0.86, 0.66, 0.55)
    img[HAIR] = (0.1, 0.6, 0.4)
    img[TORSO] = (0.82, 0.58, 0.47)
    img[SASH] = (0.2, 0.7, 0.3)
    img[BELT] = (0.35, 0.2, 0.1)
    img[EYE_VL | EYE_VR] = (0.98, 0.98, 0.98)
    img[HAND_VL | HAND_VR] = (0.8, 0.55, 0.45)
    depth = np.zeros((H, W), np.float32)
    depth[HAIR & (np.arange(H)[:, None] < 50)] = 1.0      # bangs closer than back hair
    depth[FACE | TORSO] = 0.6
    proc = FakeProcessor()
    model = {"processor": proc, "model": None, "device": "cpu", "dtype": torch.float32}

    result = node.run_pipeline(
        torch.from_numpy(img)[None], torch.from_numpy(np.repeat(depth[..., None], 3, 2))[None],
        model, "face\nhair\ntorso\nsash\nbelt\ncape\nleft eye\nright eye\nhands", "fake", "smoke",
        padding=4, confidence_threshold=0.3, occlusion_threshold=0.15, mask_expand_pixels=4,
        output_mode="alpha_mask", run_id="run1", depth_near="bright")
    report, _, check = result["result"]
    meta_path = result["ui"]["autosplit"][0]["metadata"]
    meta = json.load(open(meta_path))
    tags = {p["tag"]: p for p in meta["parts"]}

    assert proc.encodes == 1, "image encoded %d times" % proc.encodes
    assert meta["schema_version"] == 2 and meta["run_id"] == "run1"
    assert os.path.dirname(meta_path).endswith(os.path.join("smoke", "run1"))
    # pair resolved from geometry: anatomical left eye is on the viewer's right
    le, re_ = tags["left eye"], tags["right eye"]
    assert le["xyxy"][0] > re_["xyxy"][0], (le["xyxy"], re_["xyxy"])
    assert le["lr_source"] == "geometry"
    # plural auto split
    assert "hand_left" in tags and "hand_right" in tags
    assert tags["hand_left"]["xyxy"][0] > tags["hand_right"]["xyxy"][0]
    # hair split by depth although SAM 3 returned one blob
    assert "hair_front" in tags and "hair_back" in tags, list(tags)
    # draw order: sash in front of torso, eyes in front of face
    assert tags["sash"]["z_order"] < tags["torso"]["z_order"]
    assert tags["left eye"]["z_order"] < tags["face"]["z_order"]
    # second chance: belt recovered and flagged, cape refused as a repeat of torso
    assert "belt" in tags and "low_confidence" in tags["belt"]["flags"], tags.get("belt")
    assert "cape" not in tags
    assert "retry_duplicate" in report, report
    assert "Missing: 1 (cape)" in report, report


def test_group_line_makes_one_part_from_several_labels():
    if torch is None:
        print("torch missing - skipped")
        return
    out = tempfile.mkdtemp()
    _install_fakes(out)
    import nodes_sam3
    node = nodes_sam3.AutoSplitOrchestratorSAM3()
    img = np.full((H, W, 3), 0.3, np.float32)
    img[FACE] = (0.86, 0.66, 0.55)
    img[HAIR] = (0.1, 0.6, 0.4)
    img[TORSO] = (0.82, 0.58, 0.47)
    img[SASH] = (0.2, 0.7, 0.3)
    img[BELT] = (0.35, 0.2, 0.1)
    depth = np.zeros((H, W), np.float32)
    depth[HAIR & (np.arange(H)[:, None] < 50)] = 1.0
    depth[FACE | TORSO] = 0.6
    model = {"processor": FakeProcessor(), "model": None, "device": "cpu", "dtype": torch.float32}
    result = node.run_pipeline(
        torch.from_numpy(img)[None], torch.from_numpy(np.repeat(depth[..., None], 3, 2))[None],
        model, "hair\ntorso\nhead = face + hair_front - eye\nwaist wrap = sash + belt + buckle", "fake", "smoke",
        padding=4, confidence_threshold=0.3, occlusion_threshold=0.15, mask_expand_pixels=4,
        output_mode="alpha_mask", run_id="run2", depth_near="bright", save_group_pieces=True)
    report, _, check = result["result"]
    meta = json.load(open(result["ui"]["autosplit"][0]["metadata"]))
    # on request, what every label of a group line found on its own, next to the parts
    from PIL import Image
    pieces = os.path.join(os.path.dirname(result["ui"]["autosplit"][0]["metadata"]), "pieces")
    assert sorted(os.listdir(pieces)) == ["belt.png", "eye.png", "face.png", "hair_front.png", "sash.png"], os.listdir(pieces)
    assert (np.asarray(Image.open(os.path.join(pieces, "sash.png"))) > 0).sum() == int(SASH.sum())
    assert "group pieces: 5 mask(s) saved" in report
    # the part list check: a verdict per line in the report, and the sheet as a third output
    assert "PART LIST CHECK" in report and "low  waist wrap" in report and check.shape[0] == 1 and check.shape[3] == 3
    # and as data beside the parts, for a program to read (the Krita plugin lights up a line's find)
    ui = result["ui"]["autosplit"][0]
    rec = json.load(open(ui["check"]))
    assert os.path.dirname(ui["check"]) == os.path.join(ui["folder"], "check") and rec["pass"] == "body"
    rows = {r["label"]: r for r in rec["rows"]}
    assert rows["waist wrap"]["status"] == "low" and rows["torso"]["status"] == "ok", rows
    assert all(os.path.isfile(os.path.join(ui["folder"], r["file"])) and len(r["xyxy_full"]) == 4 for r in rec["rows"] if r["file"])
    lo = rec["left_over"]
    if lo:      # what no line found, as a mask cropped to its box
        im = Image.open(os.path.join(ui["folder"], lo["file"]))
        assert im.mode == "RGBA" and im.size == (lo["xyxy_full"][2] - lo["xyxy_full"][0], lo["xyxy_full"][3] - lo["xyxy_full"][1])
        assert 0 < lo["share"] < 1 and np.asarray(im)[..., 3].max() == 255
    tags = {p["tag"]: p for p in meta["parts"]}
    assert set(tags) == {"head", "hair_back", "torso", "waist wrap"}, list(tags)
    ww = tags["waist wrap"]
    # the sash and the belt on it, one part; the belt came back on the retry, the buckle not at all
    assert ww["area_px"] == int((SASH | BELT).sum()), (ww["area_px"], int((SASH | BELT).sum()))
    assert [(g["label"], g["found"]) for g in ww["group"]] == [("sash", True), ("belt", True), ("buckle", False)]
    assert "group_piece_missing" in ww["flags"] and "low_confidence" in ww["flags"]
    assert ww["z_order"] < tags["torso"]["z_order"]
    # the head is the face and the hair in front of it (a name the split derives)
    assert [(g["label"], bool(g.get("cut"))) for g in tags["head"]["group"]] == [("face", False), ("hair_front", False), ("eye", True)]
    # ... minus the eyes, which are only cut away and so are not parts of their own (checked above)
    assert int(FACE.sum()) - int((EYE_VL | EYE_VR).sum()) <= tags["head"]["area_px"]
    assert "GROUP 'waist wrap' = sash (0.70) + belt (0.25) + buckle (not found)" in report, report
    assert "Parts requested: 4" in report and meta["missing"] == [], (report, meta["missing"])

    # shapes painted by hand: the torso as the user painted it (smaller than its label found),
    # and a part of its own that no line names; the rest is found as before
    import folder_paths
    shapes_dir = os.path.join(folder_paths.get_input_directory(), "autosplit_shapes", "run3")
    os.makedirs(shapes_dir)
    mine = np.zeros((H, W), bool)
    mine[100:140, 70:130] = True
    patch = np.zeros((H, W), bool)
    patch[150:160, 20:40] = True
    for name, m in (("torso.png", mine), ("patch.png", patch)):
        rgba = np.zeros((H, W, 4), np.uint8)
        rgba[m] = (255, 80, 80, 200)
        Image.fromarray(rgba, "RGBA").save(os.path.join(shapes_dir, name))
    spec = json.dumps({"folder": "autosplit_shapes/run3", "shapes": [
        {"label": "torso", "file": "torso.png"}, {"label": "knee patch", "file": "patch.png"},
        {"label": "ghost", "file": "not_there.png"}]})
    result = node.run_pipeline(
        torch.from_numpy(img)[None], torch.from_numpy(np.repeat(depth[..., None], 3, 2))[None],
        model, "hair\ntorso\nwaist wrap = sash + belt + buckle", "fake", "smoke",
        padding=4, confidence_threshold=0.3, occlusion_threshold=0.15, mask_expand_pixels=4,
        output_mode="alpha_mask", run_id="run3", depth_near="bright", user_shapes=spec)
    report = result["result"][0]
    meta = json.load(open(result["ui"]["autosplit"][0]["metadata"]))
    tags = {p["tag"]: p for p in meta["parts"]}
    assert tags["torso"]["area_px"] == int(mine.sum()) and "user_shape" in tags["torso"]["flags"], tags["torso"]
    assert tags["knee patch"]["area_px"] == int(patch.sum()) and "user_shape" in tags["knee patch"]["flags"]
    assert "user_shape" not in tags["waist wrap"]["flags"] and tags["waist wrap"]["area_px"] == int((SASH | BELT).sum())
    assert "user shape 'torso': %d px painted, in place of the" % int(mine.sum()) in report and "could not read not_there.png" in report
    rows = {r["label"]: r for r in json.load(open(result["ui"]["autosplit"][0]["check"]))["rows"]}
    assert rows["torso"]["status"] == "ok" and rows["torso"]["note"] == "your shape, painted by hand", rows["torso"]
    assert rows["knee patch"]["status"] == "ok" and rows["knee patch"]["file"]


def test_part_list_node_asks_checks_and_keeps_the_best_list():
    """The part list node with a scripted model in place of the API: every
    round is a real split of the fake character, and the best list is kept."""
    if torch is None:
        print("torch missing - skipped")
        return
    out = tempfile.mkdtemp()
    _install_fakes(out)
    import nodes_partlist
    img = np.full((H, W, 3), 0.3, np.float32)
    img[FACE] = (0.86, 0.66, 0.55)
    img[HAIR] = (0.1, 0.6, 0.4)
    img[TORSO] = (0.82, 0.58, 0.47)
    img[SASH] = (0.2, 0.7, 0.3)
    img[BELT] = (0.35, 0.2, 0.1)
    depth = np.zeros((H, W), np.float32)
    depth[FACE | TORSO] = 0.6
    model = {"processor": FakeProcessor(), "model": None, "device": "cpu", "dtype": torch.float32}
    answers = ["<part_list>\nface\nhair\nwaist sash\nloincloth\n</part_list>",
               "Reworded.\n<part_list>\nface\nhair\nwaist sash = sash\nbelt\n</part_list>",
               "Added the body.\n<part_list>\nface\nhair\nwaist sash = sash\nbelt\ntorso\n</part_list>"]
    calls = []

    def scripted(key, model_id, system, messages, **kw):
        calls.append((key, model_id, sum(1 for m in messages for b in m["content"] if isinstance(b, dict) and b.get("type") == "image")))
        return {"content": [{"type": "text", "text": answers[len(calls) - 1]}], "usage": {"input_tokens": 900, "output_tokens": 100}}

    real, old = nodes_partlist.core_agent.ask, os.environ.get("ANTHROPIC_API_KEY")
    nodes_partlist.core_agent.ask = scripted
    os.environ["ANTHROPIC_API_KEY"] = "sk-test-KEY"
    try:
        result = nodes_partlist.AutoSplitPartListClaude().run(
            torch.from_numpy(img)[None], torch.from_numpy(np.repeat(depth[..., None], 3, 2))[None], model,
            "claude-opus-5-5", 3, "", "", run_id="auto1")
    finally:
        nodes_partlist.core_agent.ask = real
        os.environ.pop("ANTHROPIC_API_KEY", None)
        if old is not None:
            os.environ["ANTHROPIC_API_KEY"] = old
    part_list, report, sheet = result["result"]
    ui = result["ui"]["autosplit_partlist"][0]
    assert [c[0] for c in calls] == ["sk-test-KEY"] * 3 and [c[2] for c in calls] == [1, 2, 3]     # the picture, then a sheet more each round
    assert part_list == "face\nhair\nwaist sash = sash\nbelt\ntorso" and ui["best"] == 2 and ui["rounds"] == 3
    assert sheet.shape[0] == 1 and sheet.shape[3] == 3
    assert open(os.path.join(ui["folder"], "part_list.txt")).read().strip() == part_list
    rec = json.load(open(os.path.join(ui["folder"], "agent.json")))
    assert [r["bad"] for r in rec["rounds"]] == [2, 0, 0] and rec["rounds"][2]["left_over"] < rec["rounds"][1]["left_over"]
    assert os.path.isfile(os.path.join(ui["body"], "check", "part_list_check.json")) and ui["body"].endswith("round_3")
    log = open(os.path.join(ui["folder"], "progress.log")).read()
    assert "round 1: 4 lines; 2 found nothing" in log and "kept the list of round 3 of 3" in log and "about $0.02" in log
    assert "sk-test-KEY" not in report + log + json.dumps(rec)                 # the key is nowhere in what is written
    # without a key the node says where to put one
    os.environ.pop("ANTHROPIC_API_KEY", None)
    try:
        nodes_partlist.AutoSplitPartListClaude().run(
            torch.from_numpy(img)[None], torch.from_numpy(np.repeat(depth[..., None], 3, 2))[None], model,
            "claude-opus-5-5", 1, "", "", run_id="auto2")
        assert False, "should have raised"
    except nodes_partlist.core_agent.AgentError as e:
        assert os.path.join("_user", "autosplit", "anthropic_api_key.txt") in str(e)
    finally:
        if old is not None:
            os.environ["ANTHROPIC_API_KEY"] = old


if __name__ == "__main__":
    test_orchestrator_end_to_end()
    test_group_line_makes_one_part_from_several_labels()
    test_part_list_node_asks_checks_and_keeps_the_best_list()
    print("smoke test passed")
