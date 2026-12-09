"""
Tests for the Krita plugin outside Krita.

The plugin's ComfyUI client is standard library only, so its part is tested
against a made-up ComfyUI (the three HTTP calls are replaced). The docker
itself needs Krita; here it runs against a small stand-in for Krita's Python
API with Qt drawing to nowhere, which checks what the docker does with a
document: the part list kept with it, the verdict list, the highlight layer,
the parts coming in as layers. Those tests are skipped where PyQt5 is not
installed.

    python tests/test_krita_plugin.py
"""
import json
import os
import sys
import tempfile
import types

import numpy as np
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PLUGIN = os.path.join(ROOT, "krita_plugin")
WORKFLOW = os.path.join(ROOT, "2D_Character_AutoSplit_Rig.json")

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
try:
    from PyQt5.QtCore import QByteArray, Qt
    from PyQt5.QtGui import QImage
    from PyQt5.QtWidgets import QApplication, QWidget
    HAVE_QT = True
except Exception:   # Krita brings its own PyQt5; a plain Python may have none
    HAVE_QT = False


def _client():
    """comfy_client alone, without the package (whose __init__ needs Krita)."""
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "autosplit_comfy_client", os.path.join(PLUGIN, "autosplit_studio", "comfy_client.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _png(path, w, h, rgba=(200, 120, 90, 255)):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    Image.fromarray(np.full((h, w, 4), rgba, np.uint8), "RGBA").save(path)


def _body_pass(folder, W=200, H=300, suffix=""):
    """A body pass as the split (or the fill) writes it: three parts and a check."""
    parts = [("torso", [60, 100, 140, 200], 0), ("face", [80, 40, 120, 90], 1), ("left arm", [140, 100, 170, 190], 2)]
    meta = {"schema_version": 2, "character": "test", "pass": "body", "image_size": [W, H], "parts": []}
    for tag, (x0, y0, x1, y1), di in parts:
        fn = "test_%s.png" % tag.replace(" ", "_")
        _png(os.path.join(folder, fn), x1 - x0, y1 - y0)
        meta["parts"].append({"tag": tag, "file": fn, "xyxy": [x0, y0, x1 - 1, y1 - 1], "xyxy_full": [x0, y0, x1, y1],
                              "draw_index": di, "z_order": 2 - di, "flags": []})
    json.dump(meta, open(os.path.join(folder, "parts_metadata.json"), "w"))
    if not suffix:
        _png(os.path.join(folder, "check", "no_label.png"), 30, 40, (255, 255, 255, 255))
        rec = {"schema_version": 1, "pass": "body", "image_size": [W, H], "rows": [
            {"label": "torso", "status": "ok", "score": 0.9, "share": 0.4, "note": "", "file": "test_torso.png", "xyxy_full": [60, 100, 140, 200]},
            {"label": "face", "status": "ok", "score": 0.8, "share": 0.1, "note": "", "file": "test_face.png", "xyxy_full": [80, 40, 120, 90]},
            {"label": "left arm", "status": "low", "score": 0.25, "share": 0.1, "note": "found only at low confidence: check that this is it",
             "file": "test_left_arm.png", "xyxy_full": [140, 100, 170, 190]},
            {"label": "belt", "status": "none", "score": 0.0, "share": 0.0, "note": "nothing found: try another word for it", "file": None, "xyxy_full": None}],
            "left_over": {"share": 0.06, "file": "check/no_label.png", "xyxy_full": [30, 100, 60, 140]}}
        json.dump(rec, open(os.path.join(folder, "check", "part_list_check.json"), "w"))
    return folder


def _face_rig(folder, W=200, H=300):
    meta = {"schema_version": 2, "character": "test", "pass": "facial", "image_size": [W, H],
            "face_rig": {"from": "x"}, "parts": []}
    for i, (tag, box) in enumerate([("left eyeball", [85, 55, 97, 63]), ("nose", [96, 60, 104, 74])]):
        fn = "test_%s.png" % tag.replace(" ", "_")
        _png(os.path.join(folder, fn), box[2] - box[0], box[3] - box[1], (250, 250, 250, 255))
        meta["parts"].append({"tag": tag, "file": fn, "xyxy": box, "xyxy_full": box, "draw_index": i, "flags": ["face_rig"]})
    json.dump(meta, open(os.path.join(folder, "parts_metadata.json"), "w"))
    return folder


class FakeComfy:
    """Stands in for ComfyUI's three calls. When a workflow is queued it
    'runs' it: writes what the nodes in it would write under `out`, and
    answers /history with the outputs those nodes report (or with none, as an
    older node package would)."""
    def __init__(self, cc, out, report_ui=True):
        self.cc, self.out, self.report_ui, self.queued, self.uploads = cc, out, report_ui, [], []
        cc.upload_image = self.upload
        cc._post_json = self.post
        cc._get_json = self.get
        cc.time.sleep = lambda s: None

    def upload(self, url, path, subfolder="", name=None):
        name = name or os.path.basename(path)
        self.uploads.append((subfolder, name, path))
        return (subfolder + "/" + name) if subfolder else name

    def post(self, url, obj, timeout=120):
        wf = obj["prompt"]
        self.queued.append(wf)
        outputs = {}
        agent = [k for k, n in wf.items() if n["class_type"] == self.cc.AGENT]
        if agent:       # the part list node: two rounds, the second kept
            i = wf[agent[0]]["inputs"]
            folder = os.path.join(self.out, i["output_directory"], i["run_id"])
            body = _body_pass(os.path.join(folder, "round_2"))
            text = "torso\nface\nleft arm\nbelt"
            with open(os.path.join(folder, "progress.log"), "w") as f:
                f.write("round 1: 4 lines; 2 found nothing\nround 2: 4 lines; 1 found nothing\n")
            json.dump({"best": 1, "part_list": text, "rounds": [{"folder": "x"}, {"folder": body}]},
                      open(os.path.join(folder, "agent.json"), "w"))
            ui = {"autosplit_partlist": [{"part_list": text, "folder": folder, "best": 1, "rounds": 2, "body": body}]}
            self.entry = {"status": {"completed": True, "status_str": "success"},
                          "outputs": {agent[0]: ui} if self.report_ui else {"9": {"images": []}}}
            return {"prompt_id": "pid1"}
        body_k = self.cc.body_orchestrator(wf)
        body = os.path.join(self.out, wf[body_k]["inputs"]["output_directory"], wf[body_k]["inputs"]["run_id"])
        _body_pass(body)
        outputs[body_k] = {"autosplit": [{"folder": body, "pass": "body", "run_id": wf[body_k]["inputs"]["run_id"],
                                          "check": os.path.join(body, "check", "part_list_check.json")}]}
        for k, n in wf.items():
            if n["class_type"] == self.cc.ORCHESTRATOR and k != body_k:
                face = os.path.join(self.out, n["inputs"]["output_directory"], n["inputs"]["run_id"])
                os.makedirs(face, exist_ok=True)
                outputs[k] = {"autosplit": [{"folder": face, "pass": "facial"}]}
            if n["class_type"] == self.cc.FILL:
                _body_pass(body + "_filled", suffix="_filled")
                _png(os.path.join(body + "_fill", "base_body_edit.png"), 8, 8)
                rig = _face_rig(face + "_filled")
                outputs[k] = {"autosplit_fill": [{"folder": body + "_filled", "work": body + "_fill",
                                                  "face": rig, "face_rig": True}]}
        self.entry = {"status": {"completed": True, "status_str": "success"},
                      "outputs": outputs if self.report_ui else {"9": {"images": []}}}
        return {"prompt_id": "pid1"}

    def get(self, url, timeout=30):
        return {"pid1": self.entry} if "/history/" in url else {}


def test_the_check_run_is_the_body_split_alone_with_the_users_list():
    cc = _client()
    wf = json.load(open(WORKFLOW, encoding="utf-8"))
    body = cc.body_orchestrator(wf)
    assert wf[body]["class_type"] == cc.ORCHESTRATOR and "crop_transform" not in wf[body]["inputs"]
    starter = cc.part_list(wf)
    assert "left arm" in starter and "face" in starter
    n_all = len(wf)
    full, folders = cc.prepare(json.loads(json.dumps(wf)), "pic.png", "head\ncape = cloak + leaves", "r1")
    assert len(full) == n_all and folders["body"].endswith("r1") and folders["face"].endswith("r1")
    assert folders["body"] != folders["face"]
    assert full[body]["inputs"]["part_labels"] == "head\ncape = cloak + leaves\n"
    assert all(n["inputs"]["output_mode"] == "alpha_mask" and n["inputs"]["run_id"] == "r1"
               for n in full.values() if n["class_type"] == cc.ORCHESTRATOR)
    assert [n["inputs"]["image"] for n in full.values() if n["class_type"] == "LoadImage"] == ["pic.png"]
    named, _ = cc.prepare(json.loads(json.dumps(wf)), "pic.png", "", "r3", character="Loot goblin (v2)")
    assert {n["inputs"]["character_name"] for n in named.values() if n["class_type"] == cc.ORCHESTRATOR} == {"Loot_goblin__v2"}
    only, folders = cc.prepare(json.loads(json.dumps(wf)), "pic.png", "", "r2", check_only=True)
    kinds = sorted(n["class_type"] for n in only.values())
    assert cc.ORCHESTRATOR in kinds and "LoadImage" in kinds and len(only) < n_all
    assert not any(k in kinds for k in (cc.FILL, "HeadCropUpscale", "PreviewImage")) and kinds.count(cc.ORCHESTRATOR) == 1
    assert folders["face"] is None and only[body]["inputs"]["part_labels"] == wf[body]["inputs"]["part_labels"]   # empty box: the starter list
    for n in only.values():     # nothing left pointing at a node that was dropped
        assert all(str(v[0]) in only for v in n["inputs"].values() if isinstance(v, list) and len(v) == 2 and isinstance(v[1], int))


def test_hand_painted_shapes_are_sent_and_named_to_the_body_split():
    cc = _client()
    with tempfile.TemporaryDirectory() as out:
        fake = FakeComfy(cc, out)
        spec = json.loads(cc.upload_shapes("http://x", [("left arm", "a.png"), ("Left/Arm", "b.png"), ("belt", "c.png")], "run 7"))
        assert spec["folder"] == "autosplit_shapes/run_7"
        assert [(s["label"], s["file"]) for s in spec["shapes"]] == [("left arm", "left_arm.png"), ("Left/Arm", "Left_Arm_.png"), ("belt", "belt.png")]
        assert [(u[0], u[1]) for u in fake.uploads] == [("autosplit_shapes/run_7", "left_arm.png"), ("autosplit_shapes/run_7", "Left_Arm_.png"),
                                                       ("autosplit_shapes/run_7", "belt.png")]
        assert cc.upload_shapes("http://x", [], "r") == ""
        wf = json.load(open(WORKFLOW, encoding="utf-8"))
        body = cc.body_orchestrator(wf)
        with_shapes, _ = cc.prepare(json.loads(json.dumps(wf)), "pic.png", "", "r1", user_shapes=json.dumps(spec))
        assert json.loads(with_shapes[body]["inputs"]["user_shapes"])["shapes"][0]["label"] == "left arm"
        assert all("user_shapes" not in n["inputs"] for k, n in with_shapes.items() if k != body)     # the facial pass gets none
        stale = json.loads(json.dumps(wf))
        stale[body]["inputs"]["user_shapes"] = "left over from an earlier run"
        without, _ = cc.prepare(stale, "pic.png", "", "r2")
        assert "user_shapes" not in without[body]["inputs"]
        # a run with shapes uploads them and says so
        said = []
        cc.run_check("http://x", WORKFLOW, "pic.png", "torso", out, progress=said.append, run_id="c9", shapes=[("torso", "t.png")])
        assert fake.uploads[-1][:2] == ("autosplit_shapes/c9", "torso.png") and "sent 1 hand-painted shape" in said
        assert json.loads(fake.queued[-1][body]["inputs"]["user_shapes"])["folder"] == "autosplit_shapes/c9"


def test_auto_detect_runs_the_part_list_node_in_the_body_splits_place():
    for report_ui in (True, False):
        cc = _client()
        wf = json.load(open(WORKFLOW, encoding="utf-8"))
        body = cc.body_orchestrator(wf)
        auto, rel = cc.prepare_autodetect(json.loads(json.dumps(wf)), "pic.png", " head\ncape ", "a1", rounds=2, notes="one pack")
        kinds = sorted(n["class_type"] for n in auto.values())
        assert cc.AGENT in kinds and cc.ORCHESTRATOR not in kinds and cc.FILL not in kinds and "LoadImage" in kinds
        a = auto["autodetect"]["inputs"]
        assert (a["image"], a["depth_map"], a["sam3_model"]) == tuple(wf[body]["inputs"][k] for k in ("image", "depth_map", "sam3_model"))
        assert a["model"] == "claude-opus-5-5" and a["rounds"] == 2 and a["starting_list"] == "head\ncape" and a["notes"] == "one pack"
        assert a["lr_convention"] == wf[body]["inputs"]["lr_convention"] and a["run_id"] == "a1" and rel.endswith("a1")
        assert "api_key" not in json.dumps(auto).lower()            # the key is never part of a workflow
        with tempfile.TemporaryDirectory() as out:
            FakeComfy(cc, out, report_ui)
            said = []
            res = cc.run_autodetect("http://x", WORKFLOW, "pic.png", "", out, progress=said.append, run_id="a2")
            assert res["part_list"] == "torso\nface\nleft arm\nbelt" and (res["rounds"], res["best"]) == (2, 1)
            assert [r["label"] for r in res["check"]["rows"]] == ["torso", "face", "left arm", "belt"]
            assert "  round 1: 4 lines; 2 found nothing" in said and "  round 2: 4 lines; 1 found nothing" in said


def test_a_check_and_a_whole_run_come_back_from_comfyui_with_their_folders():
    for report_ui in (True, False):     # a current node says where it wrote; an older one does not
        cc = _client()
        with tempfile.TemporaryDirectory() as out:
            fake = FakeComfy(cc, out, report_ui)
            said = []
            rec = cc.run_check("http://x", WORKFLOW, "pic.png", "torso\nface\nleft arm\nbelt", out, progress=said.append, run_id="c1")
            assert rec["run_id"] == "c1" and [r["label"] for r in rec["rows"]] == ["torso", "face", "left arm", "belt"]
            assert all(os.path.isfile(r["_path"]) for r in rec["rows"] if r["file"]) and rec["rows"][3]["_path"] is None
            assert os.path.isfile(rec["left_over"]["_path"]) and cc.check_summary(rec) == (2, 4, 0.06)
            assert cc.FILL not in [n["class_type"] for n in fake.queued[-1].values()]
            res = cc.run_rig("http://x", WORKFLOW, "pic.png", "torso\nface\nleft arm\nbelt", out, progress=said.append, run_id="r1")
            assert [p["pass"] for p in res["passes"]] == ["body", "facial"] and res["face_rig"]
            assert res["passes"][0]["folder"].endswith("r1_filled") and res["passes"][1]["folder"].endswith("r1_filled")
            assert res["check"]["rows"][2]["status"] == "low"
            assert any("edit drawn: base body" in m for m in said), said
            # the filled parts, back to front, the face rig directly in front of the face
            entries = cc.read_parts(out, passes=res["passes"])
            order = [e["tag"] for e in cc.draw_order(entries)]
            assert order == ["torso", "face", "left eyeball", "nose", "left arm"], order
            eye = [e for e in entries if e["tag"] == "left eyeball"][0]
            assert cc.placement(eye) == (85, 55, 12, 8, 1.0)      # a face rig is at the picture's own scale


def test_a_run_that_fails_says_what_comfyui_said():
    cc = _client()
    with tempfile.TemporaryDirectory() as out:
        fake = FakeComfy(cc, out)
        fake.post_ok = fake.post

        def post(url, obj, timeout=120):
            fake.post_ok(url, obj)
            fake.entry = {"status": {"status_str": "error", "messages": [
                ["execution_error", {"exception_message": "Auto-Split Fill: edit_model is 'FLUX 3 Klein' but its model is not chosen"}]]}}
            return {"prompt_id": "pid1"}
        cc._post_json = post
        try:
            cc.run_rig("http://x", WORKFLOW, "pic.png", "torso", out)
            assert False, "should have raised"
        except RuntimeError as e:
            assert "its model is not chosen" in str(e)


# ------------------------------------------------------------------ Qt part
def _app():
    return QApplication.instance() or QApplication([])


def test_a_find_is_shown_as_a_hole_in_a_veil_with_a_ring_round_it():
    if not HAVE_QT:
        print("PyQt5 missing - skipped")
        return
    _app()
    sys.path.insert(0, PLUGIN)
    import importlib.util
    spec = importlib.util.spec_from_file_location("autosplit_highlight", os.path.join(PLUGIN, "autosplit_studio", "highlight.py"))
    hl = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(hl)
    part = QImage(40, 30, QImage.Format_ARGB32)
    part.fill(0xFFC87850)
    over = hl.overlay(200, 120, part, 80, 40, (70, 200, 110), ring=4)
    raw = np.frombuffer(hl.pixels(over), np.uint8).reshape(120, 200, 4)     # blue, green, red, alpha
    assert tuple(raw[5, 5]) == (0, 0, 0, hl.VEIL)                 # the veil, away from the find
    assert raw[50, 100, 3] == 0                                   # the find itself shows through
    assert tuple(raw[38, 100]) == (110, 200, 70, 255)             # the ring just outside it, in the verdict's colour
    assert tuple(raw[55, 122]) == (110, 200, 70, 255) and tuple(raw[55, 130]) == (0, 0, 0, hl.VEIL)


def test_an_empty_picture_is_told_apart_and_a_see_through_one_gets_a_plain_page():
    if not HAVE_QT:
        print("PyQt5 missing - skipped")
        return
    _app()
    import importlib.util
    spec = importlib.util.spec_from_file_location("autosplit_picture", os.path.join(PLUGIN, "autosplit_studio", "picture.py"))
    pic = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pic)

    def image(w, h, blocks=(), page=0):
        """A w x h picture: `page` (0xAARRGGBB) with blocks ((x, y, w, h), 0xAARRGGBB) painted on it."""
        img = QImage(w, h, QImage.Format_ARGB32)
        img.fill(page)
        for (x, y, bw, bh), argb in blocks:
            for yy in range(y, y + bh):
                for xx in range(x, x + bw):
                    img.setPixel(xx, yy, argb)
        return img

    nothing = image(60, 40)                                         # what a document with every layer hidden exports
    assert pic.look(nothing) == {"shown": 0, "see_through": True, "flat": True} and pic.empty(pic.look(nothing))
    paper = image(60, 40, page=0xFFDCDCDC)                          # a background layer and nothing on it
    assert pic.look(paper) == {"shown": 2400, "see_through": False, "flat": True} and pic.empty(pic.look(paper))
    art = image(60, 40, [((20, 10, 20, 20), 0xFFC87850)])           # a character and no background layer
    seen = pic.look(art)
    assert seen == {"shown": 400, "see_through": True, "flat": False} and not pic.empty(seen)
    drawn = image(60, 40, [((20, 10, 20, 20), 0xFFC87850)], page=0xFFDCDCDC)
    assert not pic.look(drawn)["see_through"] and not pic.empty(pic.look(drawn))      # sent as it is

    # the page: black, unless the character itself is dark
    assert pic.page_colour(art) == pic.DARK
    flat = pic.on_page(art, pic.DARK)
    raw = np.frombuffer(pic._bytes(flat), np.uint8).reshape(40, 60, 4)      # blue, green, red, alpha
    assert tuple(raw[2, 2]) == (0, 0, 0, 255) and tuple(raw[20, 30]) == (0x50, 0x78, 0xC8, 255)
    assert not pic.look(flat)["see_through"]
    ink = image(60, 40, [((20, 10, 20, 20), 0xFFC87850), ((20, 10, 20, 2), 0xFF0A0A0C)])     # a tenth of it is black line
    assert pic.page_colour(ink) == pic.LIGHT
    ghost = image(60, 40, [((20, 10, 20, 20), 0xFFDEE0E4), ((20, 10, 20, 1), 0xFF0A0A0C)])   # pale, with a little black
    assert pic.page_colour(ghost) == pic.DARK
    edge = image(60, 40, [((20, 10, 20, 20), 0x80FFFFFF)])                  # half see-through white: half way to the page
    mixed = np.frombuffer(pic._bytes(pic.on_page(edge, pic.DARK)), np.uint8).reshape(40, 60, 4)
    assert 120 <= int(mixed[20, 30, 0]) <= 135 and mixed[20, 30, 3] == 255
    big = image(900, 500, [((300, 100, 200, 300), 0xFF0A0A0C)])             # judged on a small copy, whatever its size
    assert pic.page_colour(big) == pic.LIGHT


class _Node:
    def __init__(self, doc, name, kind):
        self.doc, self._name, self.kind, self.children, self.parent, self._visible, self.pixels = doc, name, kind, [], None, True, None
        self.canvas = np.zeros((doc.h, doc.w, 4), np.uint8)     # blue, green, red, alpha
        self.opacity = 255

    def type(self):
        return "grouplayer" if self.kind == "group" else self.kind

    def setOpacity(self, v):
        self.opacity = v

    def bounds(self):
        from PyQt5.QtCore import QRect
        ys, xs = np.nonzero(self.canvas[..., 3])
        return QRect(int(xs.min()), int(ys.min()), int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1)) if len(xs) else QRect()

    def pixelData(self, x, y, w, h):
        return QByteArray(self.canvas[y:y + h, x:x + w].tobytes())

    def name(self):
        return self._name

    def uniqueId(self):
        return types.SimpleNamespace(toString=lambda: "{%x}" % id(self))

    def visible(self):
        return self._visible

    def setVisible(self, v):
        self._visible = bool(v)

    def childNodes(self):
        return list(self.children)

    def addChildNode(self, node, above):
        node.parent = self
        self.children.append(node)
        return True

    def remove(self):
        self.parent.children.remove(self)
        return True

    def setPixelData(self, data, x, y, w, h):
        assert len(bytes(data)) == w * h * 4, (len(bytes(data)), w, h)
        self.pixels = (x, y, w, h)
        self.canvas[y:y + h, x:x + w] = np.frombuffer(bytes(data), np.uint8).reshape(h, w, 4)


class _Doc:
    def __init__(self, w, h, file_name):
        self.w, self.h, self._file, self.notes, self.modified, self.exports = w, h, file_name, {}, False, []
        self.root = _Node(self, "root", "group")

    def width(self):
        return self.w

    def height(self):
        return self.h

    def fileName(self):
        return self._file

    def name(self):
        return "doc"

    def colorModel(self):
        return "RGBA"

    def colorDepth(self):
        return "U8"

    def rootNode(self):
        return self.root

    def createNode(self, name, kind):
        return _Node(self, name, kind)

    def createGroupLayer(self, name):
        return _Node(self, name, "group")

    def setActiveNode(self, node):
        self.active = node

    def refreshProjection(self):
        pass

    def setBatchmode(self, b):
        pass

    def exportImage(self, path, info):
        # what is on show when the picture is exported: a block of paint when any layer shows,
        # on nothing at all (these documents have no background layer)
        shown = [n.name() for n in self.root.children if n.visible()]
        self.exports.append(shown)
        im = Image.new("RGBA", (self.w, self.h), (0, 0, 0, 0))
        if shown:
            im.paste((200, 120, 80, 255), (40, 30, self.w - 40, self.h - 30))
        im.save(path)
        return True

    def annotation(self, key):
        return QByteArray(self.notes.get(key, b""))

    def setAnnotation(self, key, description, data):
        self.notes[key] = bytes(data)

    def setModified(self, m):
        self.modified = m


def _fake_krita(doc):
    """A module called `krita` with as much of Krita's Python API as the
    docker uses."""
    mod = types.ModuleType("krita")

    class DockWidget(QWidget):
        def setWidget(self, w):
            self._w = w

    class Krita:
        _settings = {}

        @staticmethod
        def instance():
            return Krita

        @staticmethod
        def activeDocument():
            return mod._doc

        @staticmethod
        def addDockWidgetFactory(f):
            pass

        @staticmethod
        def readSetting(group, name, default):
            return Krita._settings.get((group, name), default)

        @staticmethod
        def writeSetting(group, name, value):
            Krita._settings[(group, name)] = value

    mod._doc = doc
    mod.Krita, mod.DockWidget, mod.InfoObject = Krita, DockWidget, type("InfoObject", (), {})
    mod.DockWidgetFactory = lambda *a: None
    mod.DockWidgetFactoryBase = type("DockWidgetFactoryBase", (), {"DockRight": 1})
    return mod


def _wait(docker):
    """Let the worker finish and its signals arrive."""
    docker._worker.wait(20000)
    for _ in range(50):
        _app().processEvents()


def test_the_docker_checks_a_list_shows_a_find_and_brings_the_filled_parts_in():
    if not HAVE_QT:
        print("PyQt5 missing - skipped")
        return
    app = _app()
    with tempfile.TemporaryDirectory() as out:
        doc = _Doc(200, 300, os.path.join(out, "hero.kra"))
        doc.root.addChildNode(_Node(doc, "Background", "paintlayer"), None)
        for name in [m for m in sys.modules if m == "krita" or m.startswith("autosplit_studio")]:
            del sys.modules[name]
        sys.modules["krita"] = _fake_krita(doc)
        sys.path.insert(0, PLUGIN)
        os.environ["AUTOSPLIT_PROJECT"] = ROOT
        os.environ["AUTOSPLIT_COMFY_OUTPUT"] = out
        try:
            from autosplit_studio import autosplit_docker as ad
            from autosplit_studio import comfy_client as cc
            FakeComfy(cc, out)
            cc.check_server = lambda url, timeout=8: None
            cc.has_node = lambda url, kind, timeout=8: True
            d = ad.AutoSplitDocker()
            assert "left arm" in d.list_edit.toPlainText() and not d.rows.isVisibleTo(d._w)    # the starter list to begin with

            # the check: the list is kept with the document, the verdicts come back worst first
            d.list_edit.setPlainText("torso\nface\nleft arm\nbelt")
            d.on_check()
            _wait(d)
            assert doc.notes[ad.ANNOTATION] == b"torso\nface\nleft arm\nbelt" and doc.modified
            texts = [d.rows.item(i).text() for i in range(d.rows.count())]
            assert texts[0].startswith("no line found this") and "6.0%" in texts[0], texts
            assert [t.split()[0] for t in texts[1:]] == ["none", "low", "ok", "ok"] and "belt" in texts[1] and "left arm" in texts[2]
            assert "2 of 4 lines need a look" in d.info.text() and d.btn.isEnabled()
            queued = sys.modules["autosplit_studio.comfy_client"]._post_json.__self__.queued[-1]
            assert {n["inputs"]["character_name"] for n in queued.values() if n["class_type"] == cc.ORCHESTRATOR} == {"hero"}

            # a click shows the find on one layer over the picture; another click replaces it
            d.on_row(d.rows.item(2))
            top = doc.root.children[-1]
            assert top.name() == ad.HIGHLIGHT_LAYER and top.pixels == (0, 0, 200, 300)
            d.on_row(d.rows.item(0))
            assert [n.name() for n in doc.root.children].count(ad.HIGHLIGHT_LAYER) == 1
            d.on_row(d.rows.item(1))            # a line that found nothing: no layer, and the reason
            assert ad.HIGHLIGHT_LAYER not in [n.name() for n in doc.root.children] and "try another word" in d.info.text()

            # Edit shape: the clicked line's find on a see-through layer of its own, ready to paint
            d.on_row(d.rows.item(2))
            d.rows.setCurrentRow(2)             # left arm, found at low confidence
            d.on_edit_shape()
            shapes = doc.root.children[-1]
            assert shapes.name() == ad.SHAPES_GROUP and shapes.opacity == ad.SHAPES_OPACITY
            assert ad.HIGHLIGHT_LAYER not in [n.name() for n in doc.root.children]
            arm = shapes.children[0]
            assert arm.name() == "left arm" and arm.pixels == (140, 100, 30, 90) and doc.active is arm
            assert int((arm.canvas[..., 3] > 0).sum()) == 30 * 90
            d.on_edit_shape()                   # a second click makes no second layer
            assert len(shapes.children) == 1 and "already a layer" in d.info.text()
            d.rows.setCurrentRow(1)             # belt found nothing: an empty layer to paint the part by hand
            d.on_edit_shape()
            assert [n.name() for n in shapes.children] == ["left arm", "belt"] and not shapes.children[1].canvas.any()
            d.rows.setCurrentRow(0)             # what no line found is not a line
            d.on_edit_shape()
            assert len(shapes.children) == 2

            # the user grows the arm with a brush; the next check sends that shape and leaves the empty one to its label
            arm.canvas[190:210, 140:170] = (90, 200, 40, 255)
            n_up = len(sys.modules["autosplit_studio.comfy_client"]._post_json.__self__.uploads)
            d.on_check()
            _wait(d)
            fake = sys.modules["autosplit_studio.comfy_client"]._post_json.__self__
            assert doc.exports[-1] == ["Background"], doc.exports          # the shapes are not in the picture that is split
            assert shapes.visible()                                         # and are shown again afterwards
            sent = [u for u in fake.uploads[n_up:] if u[0].startswith("autosplit_shapes/")]     # beside the picture itself
            assert [u[1] for u in sent] == ["left_arm.png"], fake.uploads[n_up:]
            png = np.asarray(Image.open(sent[0][2]))
            assert png.shape == (300, 200, 4) and int((png[..., 3] > 0).sum()) == 30 * 110
            body_k = cc.body_orchestrator(fake.queued[-1])
            assert json.loads(fake.queued[-1][body_k]["inputs"]["user_shapes"])["shapes"] == [{"label": "left arm", "file": "left_arm.png"}]
            assert any("shape 'belt' is empty" in ln for ln in d.log.toPlainText().splitlines())
            arm.setVisible(False)               # a hidden shape is not used
            assert d._collect_shapes(doc) == []
            arm.setVisible(True)

            # the whole run: the highlight is not in the exported picture; the parts come in as layers
            d.on_row(d.rows.item(2))
            d.on_split()
            _wait(d)
            assert doc.exports[-1] == ["Background"], doc.exports
            assert fake.uploads[-1][1] == "left_arm.png"                    # the run uses the painted shape too
            group = doc.root.children[-1]
            assert group.name() == ad.PARTS_GROUP and group.kind == "group"
            names = [n.name() for n in group.children]
            assert names == ["torso", "face", "face", "left arm"] and group.children[2].kind == "group", names
            assert [n.name() for n in group.children[2].children] == ["left eyeball", "nose"]
            assert group.children[0].pixels == (60, 100, 80, 100) and group.children[2].children[0].pixels == (85, 55, 12, 8)
            assert "Created 5 part layers" in d.info.text() and d._last_run["face_rig"]

            # a second run does not feed the first run's parts back in
            d.on_split()
            _wait(d)
            assert doc.exports[-1] == ["Background"] and [n.name() for n in doc.root.children].count(ad.PARTS_GROUP) == 2

            # Auto-detect: Claude's list lands in the box, what was typed before is kept in the log,
            # and the verdicts of the list that was kept are shown
            d.list_edit.setPlainText("torso\nmy own line")
            d.on_autodetect()
            _wait(d)
            assert d.list_edit.toPlainText() == "torso\nface\nleft arm\nbelt" and doc.notes[ad.ANNOTATION] == b"torso\nface\nleft arm\nbelt"
            assert "    my own line" in d.log.toPlainText().splitlines() and "round 2: 4 lines; 1 found nothing" in d.log.toPlainText()
            assert fake.queued[-1]["autodetect"]["inputs"]["starting_list"] == "torso\nmy own line"
            assert "kept the list of round 2 of 2" in d.info.text() and d.rows.count() == 5 and d.btn_auto.isEnabled()
            d.list_edit.setPlainText(d._starter_list())             # the untouched starter list is not a start to build on
            d.on_autodetect()
            _wait(d)
            assert fake.queued[-1]["autodetect"]["inputs"]["starting_list"] == ""

            # the picture that goes out: this document has no background layer, so it is laid on a plain page
            sent = Image.open(os.path.join(tempfile.gettempdir(), "autosplit_input.png"))
            assert sent.mode == "RGB" and sent.getpixel((2, 2)) == (0, 0, 0) and sent.getpixel((100, 150)) == (200, 120, 80)
            assert any("no background layer" in ln and "black" in ln for ln in d.log.toPlainText().splitlines())

            # the user hides the original to look at the parts on their own: the next check shows it
            # for the export and hides it again, so the parts of the earlier runs are still not fed back in
            original = doc.root.children[0]
            assert original.name() == "Background"
            original.setVisible(False)
            n_q = len(fake.queued)
            d.on_check()
            _wait(d)
            assert doc.exports[-2:] == [[], ["Background"]] and not original.visible() and len(fake.queued) == n_q + 1
            assert all(n.visible() for n in doc.root.children if n.name() in (ad.PARTS_GROUP, ad.SHAPES_GROUP))
            assert any("showed 'Background' for the export" in ln for ln in d.log.toPlainText().splitlines())
            original.setVisible(True)

            # a document with nothing of the character showing, never sent from before: no button sends
            # an empty picture; the docker says which layer to show
            lost = _Doc(200, 300, os.path.join(out, "lost.kra"))
            hid = _Node(lost, "Layer 1", "paintlayer")
            hid.setVisible(False)
            lost.root.addChildNode(hid, None)
            lost.root.addChildNode(_Node(lost, ad.PARTS_GROUP, "group"), None)
            sys.modules["krita"]._doc = lost
            d.canvasChanged(None)
            for click in (d.on_check, d.on_autodetect, d.on_split):
                d.info.setText("")
                click()
                assert len(fake.queued) == n_q + 1, click
                assert "'Layer 1'" in d.info.text() and "Show the one that holds the character" in d.info.text()
                assert lost.root.children[1].visible() and not hid.visible() and d.btn.isEnabled()
            lost.root.children[1].remove()          # and a document that is simply empty
            d.on_check()
            assert len(fake.queued) == n_q + 1 and "no character to send" in d.info.text() and "'Layer 1'" in d.info.text()
            sys.modules["krita"]._doc = doc
            d.canvasChanged(None)

            # another document: its own list (here none yet, so the starter list)
            other = _Doc(200, 300, os.path.join(out, "villain.png"))
            sys.modules["krita"]._doc = other
            d.canvasChanged(None)
            assert d.list_edit.toPlainText() == d._starter_list() and "left arm" in d._starter_list() and d.rows.count() == 0
            sys.modules["krita"]._doc = doc
            d.canvasChanged(None)
            assert d.list_edit.toPlainText() == "torso\nface\nleft arm\nbelt"
        finally:
            sys.path.remove(PLUGIN)
            for name in [m for m in sys.modules if m == "krita" or m.startswith("autosplit_studio")]:
                del sys.modules[name]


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
