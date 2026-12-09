"""
AutoSplit Studio docker.

Open a flat character image and write its part list (one part per line; the
starter list is there to begin with). Then:

  Auto-detect parts has Claude write the part list: it looks at the picture,
                    the split checks its list, it fixes the lines that found
                    nothing, up to three rounds (a minute or two). Needs an
                    Anthropic API key on the ComfyUI side; the picture is sent
                    to Anthropic. The list lands in the box for you to edit.
  Check part list   runs the split alone (seconds) and shows, for every line,
                    whether its label found its part. Click a line to see on
                    the canvas what it found; the first row shows what no line
                    found. Fix the words and check again.
  Edit shape        puts the clicked line's find on a see-through layer in a
                    "part shapes" group. Brush grows it, eraser shrinks it; a
                    line that found nothing gets an empty layer to paint the
                    part by hand. The next check or run uses the painted shape
                    in place of what the label finds. Hide or delete the layer
                    to go back to the label.
  Split and fill    runs the whole workflow (split, face, hidden-area fill;
                    minutes) and brings the filled parts in as named layers in
                    draw order, the face rig in its own group.
  Export to Spine   writes a Spine project from the parts of the last run.

The picture that is sent is the document as it shows, without the parts and
shapes of earlier runs. Hide your original to look at the parts on their own
and the next run shows it for the export, then hides it again. A document with
no background layer is sent on a plain page. A document with nothing of the
character showing is not sent at all: the docker says which layer to show.

ComfyUI does the work on a background thread, so Krita stays responsive.
Edit the CONFIG block below if any path differs on your machine.
"""
import hashlib
import os
import tempfile
import traceback

from krita import Krita, DockWidget, InfoObject
from PyQt5.QtCore import QByteArray, Qt, QThread, pyqtSignal
from PyQt5.QtGui import QBrush, QColor, QImage
from PyQt5.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QPushButton, QLabel,
                             QPlainTextEdit, QLineEdit, QListWidget, QListWidgetItem)

from . import comfy_client
from . import highlight
from . import picture
from . import spine_export
from . import restyle

# ============================== CONFIG ==============================
# Set AUTOSPLIT_PROJECT to this repo's folder and AUTOSPLIT_COMFY_ROOT to your
# ComfyUI install; everything else is derived. Or override any single value
# with its own environment variable. Nothing here is machine-specific.
# realpath, not abspath: tools/link_dev_install.cmd puts this plugin in pykrita
# as a junction, and realpath follows it back to the repo, so the plugin finds
# the workflow and spine_export/ without AUTOSPLIT_PROJECT being set.
PROJECT_DIR = os.environ.get(
    "AUTOSPLIT_PROJECT",
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.realpath(__file__)))))


def _find_comfy_root():
    """AUTOSPLIT_COMFY_ROOT, else the usual Easy-Install locations next to the
    project (C:\\dev\\AI Work\\ComfyUI-Easy-Install\\ComfyUI on Jeffrey's PC)."""
    env = os.environ.get("AUTOSPLIT_COMFY_ROOT")
    if env:
        return env
    base = os.path.dirname(PROJECT_DIR)
    for cand in (os.path.join(base, "AI Work", "ComfyUI-Easy-Install", "ComfyUI"),
                 os.path.join(base, "ComfyUI-Easy-Install", "ComfyUI")):
        if os.path.isdir(cand):
            return cand
    return os.path.join(base, "AI Work", "ComfyUI-Easy-Install", "ComfyUI")


COMFY_ROOT = _find_comfy_root()

COMFY_URL = os.environ.get("AUTOSPLIT_COMFY_URL", "http://127.0.0.1:8188")
# the whole process in one workflow: split, head crop, facial split, fill
WORKFLOW_API = os.environ.get(
    "AUTOSPLIT_WORKFLOW",
    os.path.join(PROJECT_DIR, "2D_Character_AutoSplit_Rig.json"))
COMFY_OUTPUT_DIR = os.environ.get(
    "AUTOSPLIT_COMFY_OUTPUT", os.path.join(COMFY_ROOT, "output"))
PART_SUBDIRS = ["split_parts_sam3", "split_parts_sam3_facial"]   # where older runs left their parts
SPINE_OUT_DIR = os.environ.get(
    "AUTOSPLIT_OUT", os.path.join(PROJECT_DIR, "spine_export"))
SPINE_VERSION = "4.3.22"
# Auto-detect parts: the Claude model that writes the part list, and how many lists it may try
CLAUDE_MODEL = os.environ.get("AUTOSPLIT_CLAUDE_MODEL", comfy_client.AGENT_MODEL)
CLAUDE_ROUNDS = int(os.environ.get("AUTOSPLIT_CLAUDE_ROUNDS", comfy_client.AGENT_ROUNDS))
# ====================================================================

PARTS_GROUP = "character_parts"             # the group the parts come in as
SHAPES_GROUP = "part shapes"                # the group of hand-painted shapes, one layer per line
SHAPES_OPACITY = 150                        # so the picture shows through (0 to 255)
HIGHLIGHT_LAYER = "part list check"         # the layer a clicked line is shown on
ANNOTATION = "autosplit_studio/part_list"   # the part list, kept in the .kra
SOURCES = "autosplit_studio/source_layers"  # the layers the picture was last sent from, by id
SETTINGS = "autosplit_studio"
VERDICT_ORDER = {"none": 0, "same": 1, "low": 2, "ok": 3}
LIST_HINT = ("Part list: one part per line. 'name = a + b' joins what the labels a and b find "
             "into one part, ' - c' cuts c away.")


class Worker(QThread):
    """Runs one ComfyUI job off the UI thread so Krita doesn't freeze.
    fn(say) does the work and returns its result; say(msg) reports progress."""
    progress = pyqtSignal(str)
    done = pyqtSignal(object)
    failed = pyqtSignal(str)

    def __init__(self, fn):
        super().__init__()
        self._fn = fn

    def run(self):
        try:
            self.done.emit(self._fn(lambda m: self.progress.emit(str(m))))
        except (RuntimeError, TimeoutError, OSError) as e:   # ours, or the network: the message says it
            self.failed.emit(str(e))
        except Exception as e:
            self.failed.emit("%s\n%s" % (e, traceback.format_exc()))


class RestyleWorker(QThread):
    """Runs the img2img restyle off the UI thread."""
    progress = pyqtSignal(str)
    done = pyqtSignal(str)      # restyled image path
    failed = pyqtSignal(str)

    def __init__(self, comfy_url, image_path, prompt, output_dir):
        super().__init__()
        self._url = comfy_url
        self._img = image_path
        self._prompt = prompt
        self._out = output_dir

    def run(self):
        try:
            path = restyle.run_restyle(self._url, self._img, self._prompt, self._out,
                                       progress=lambda m: self.progress.emit(str(m)))
            self.done.emit(path)
        except Exception as e:
            self.failed.emit("%s\n%s" % (e, traceback.format_exc()))


def _doc_key(doc):
    """What tells one open document from another: its file, or its name."""
    return (doc.fileName() or doc.name() or "") if doc is not None else ""


def _character(doc):
    """The character's name: the document's file name without its ending."""
    fn = doc.fileName() if doc is not None else ""
    return os.path.splitext(os.path.basename(fn))[0] if fn else "character"


def shape_colour(n):
    """A colour for the n-th shape layer: each one a good step round the
    colour wheel from the one before, so layers side by side are told apart."""
    return QColor.fromHsv(int(100 + n * 137.5) % 360, 200, 255)


def row_text(r):
    """One line of the verdict list."""
    if r.get("status") == "none":
        return "none   %s" % r["label"]
    if "your shape" in (r.get("note") or ""):
        return "%-6s %s   yours   %.1f%%" % ("ok", r["label"], 100.0 * float(r.get("share") or 0))
    return "%-6s %s   %.2f   %.1f%%" % (r.get("status", "?"), r["label"], float(r.get("score") or 0),
                                        100.0 * float(r.get("share") or 0))


class AutoSplitDocker(DockWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("AutoSplit Studio")
        self._worker = None
        self._restyle_worker = None
        self._last_run = None       # the last Split and fill: run id + the filled passes
        self._check = None          # the last part list check (comfy_client.read_check)
        self._check_doc = ""        # the document it was made on
        self._list_doc = None       # the document whose part list is in the box
        self._lists = {}            # part lists typed this session, by document
        self._starter = None

        root = QWidget()
        layout = QVBoxLayout()
        self.info = QLabel("Open a flat character image, write its part list, then check it.")
        self.info.setWordWrap(True)
        self.list_label = QLabel(LIST_HINT)
        self.list_label.setWordWrap(True)
        self.list_edit = QPlainTextEdit()
        self.list_edit.setMinimumHeight(150)
        self.list_edit.setPlainText(self._starter_list())
        self.btn_auto = QPushButton("Auto-detect parts")
        self.btn_auto.setToolTip("Claude (%s) writes the part list: it looks at the picture, the split checks "
                                 "its list, it fixes the lines that failed. Sends the picture to Anthropic and "
                                 "needs your API key on the ComfyUI side." % CLAUDE_MODEL)
        self.btn_auto.clicked.connect(self.on_autodetect)
        self.btn_check = QPushButton("Check part list")
        self.btn_check.setToolTip("Runs the split alone (seconds) and shows what every line found.")
        self.btn_check.clicked.connect(self.on_check)
        self.btn_starter = QPushButton("Starter list")
        self.btn_starter.setToolTip("Put the starter list back in the box.")
        self.btn_starter.clicked.connect(self.on_starter)
        self.btn_clear = QPushButton("Hide highlight")
        self.btn_clear.setToolTip("Take the 'part list check' layer off the canvas.")
        self.btn_clear.clicked.connect(self.on_hide_highlight)
        self.btn_shape = QPushButton("Edit shape")
        self.btn_shape.setToolTip("Put the clicked line's find on a layer you can paint: brush grows it, "
                                  "eraser shrinks it. The next check or run uses your shape for that line.")
        self.btn_shape.clicked.connect(self.on_edit_shape)
        row = QHBoxLayout()
        for w in (self.btn_auto, self.btn_check, self.btn_starter):
            row.addWidget(w)
        row2 = QHBoxLayout()
        for w in (self.btn_shape, self.btn_clear):
            row2.addWidget(w)
        self.rows = QListWidget()
        self.rows.setToolTip("Click a line to see on the canvas what its label found.")
        self.rows.itemClicked.connect(self.on_row)
        self.rows.setMinimumHeight(140)
        self.rows.hide()
        self.btn = QPushButton("Split and fill")
        self.btn.setToolTip("Runs the split, the face and the hidden-area fill (minutes), "
                            "then brings the parts in as layers.")
        self.btn.clicked.connect(self.on_split)
        self.btn_spine = QPushButton("Export to Spine")
        self.btn_spine.clicked.connect(self.on_export_spine)
        self.prompt_edit = QLineEdit()
        self.prompt_edit.setPlaceholderText("New skin prompt, e.g. black and gold dress")
        self.btn_skin = QPushButton("Generate Skin")
        self.btn_skin.clicked.connect(self.on_generate_skin)
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        layout.addWidget(self.info)
        layout.addWidget(self.list_label)
        layout.addWidget(self.list_edit)
        layout.addLayout(row)
        layout.addWidget(self.rows)
        layout.addLayout(row2)
        for w in (self.btn, self.btn_spine, self.prompt_edit, self.btn_skin, self.log):
            layout.addWidget(w)
        root.setLayout(layout)
        self.setWidget(root)

    # required by DockWidget: called when another document comes to the front
    def canvasChanged(self, canvas):
        try:
            doc = Krita.instance().activeDocument()
            key = _doc_key(doc)
            if doc is None or key == self._list_doc:
                return
            if self._list_doc is not None:      # what was typed for the document being left
                self._lists[self._list_doc] = self.list_edit.toPlainText()
            self._list_doc = key
            self.list_edit.setPlainText(self._lists.get(key) or self._stored_list(doc) or self._starter_list())
            if key != self._check_doc:      # the verdicts on show belong to another document
                self.rows.clear()
                self.rows.hide()
        except Exception:
            pass    # never let a docker callback raise into Krita

    def say(self, msg):
        self.log.appendPlainText(str(msg))

    def _set_busy(self, busy):
        for b in (self.btn, self.btn_auto, self.btn_check, self.btn_shape, self.btn_spine, self.btn_skin):
            b.setEnabled(not busy)

    # ------------------------------ part list ------------------------------
    def _starter_list(self):
        """The workflow's own part list: the body, and a comment to add a
        line for each thing the character wears."""
        if self._starter is None:
            try:
                import json
                with open(WORKFLOW_API, encoding="utf-8") as f:
                    self._starter = comfy_client.part_list(json.load(f)).strip()
            except Exception:
                self._starter = ""
        return self._starter

    def _stored_list(self, doc):
        """The part list saved with this document: in the .kra itself, else
        what was last used for this file on this computer."""
        try:
            raw = bytes(doc.annotation(ANNOTATION))
            if raw:
                return raw.decode("utf-8")
        except Exception:
            pass
        try:
            if doc.fileName():
                return Krita.instance().readSetting(SETTINGS, self._setting_name(doc), "") or ""
        except Exception:
            pass
        return ""

    def _store_list(self, doc, text):
        """Keep the part list with the document. A .kra carries it along; for
        any other file it is remembered on this computer."""
        try:
            if text != self._stored_list(doc):
                doc.setAnnotation(ANNOTATION, "AutoSplit Studio part list", QByteArray(text.encode("utf-8")))
                if (doc.fileName() or "").lower().endswith(".kra"):
                    doc.setModified(True)       # an annotation alone does not mark the file as changed
            if doc.fileName():
                Krita.instance().writeSetting(SETTINGS, self._setting_name(doc), text)
        except Exception as e:
            self.say("(could not save the part list with the document: %s)" % e)

    @staticmethod
    def _setting_name(doc):
        return "part_list_" + hashlib.md5(doc.fileName().encode("utf-8")).hexdigest()

    def on_starter(self):
        self.list_edit.setPlainText(self._starter_list())

    # ------------------------- before any run -------------------------
    def _ready(self, need_fill=False):
        """The active document when everything a run needs is there, else None
        (and the reason in the log)."""
        self.log.clear()
        doc = Krita.instance().activeDocument()
        if doc is None:
            self.say("No document open. Open a flat character image first.")
            return None
        if doc.colorModel() != "RGBA" or doc.colorDepth() != "U8":
            self.say("AutoSplit Studio works on 8-bit RGB documents; this one is %s %s.\n"
                     "Convert it with Image > Convert Image Color Space." % (doc.colorModel(), doc.colorDepth()))
            return None
        if not os.path.exists(WORKFLOW_API):
            self.say("Workflow not found:\n  %s" % WORKFLOW_API)
            return None
        try:
            comfy_client.check_server(COMFY_URL)
        except Exception as e:
            self.say("Can't use ComfyUI at %s:\n  %s" % (COMFY_URL, e))
            return None
        if need_fill and not comfy_client.has_node(COMFY_URL, comfy_client.FILL):
            self.say("The ComfyUI at %s has no fill node (Auto-Split Fill). Update the AutoSplit "
                     "node package and restart ComfyUI." % COMFY_URL)
            return None
        return doc

    def _export_flat(self, doc):
        """The picture as the user drew it, as a PNG on a plain page: the
        parts and shapes of earlier runs are hidden for the export and the
        highlight layer is taken off. None, with the reason said, when
        nothing of the picture is showing: an empty picture is never sent."""
        self._clear_highlight(doc)
        tmp = os.path.join(tempfile.gettempdir(), "autosplit_input.png")
        self.say("exporting active document (%dx%d)..." % (doc.width(), doc.height()))
        top = list(doc.rootNode().childNodes())
        hidden = [n for n in top if n.name() in (PARTS_GROUP, SHAPES_GROUP) and n.visible()]
        shown, img = [], None
        try:
            for node in hidden:
                node.setVisible(False)
            if hidden:
                doc.refreshProjection()
                self.say("(hid %s for the export)" % ", ".join(sorted(set("'%s'" % n.name() for n in hidden))))
            img = self._export(doc, tmp)
            if img is not None and picture.empty(picture.look(img)):
                # nothing shows: the layers the picture was sent from last time may be hidden now
                # (the user looking at the parts on their own); they are shown for the export
                shown = self._hidden_sources(doc, top)
                for node in shown:
                    node.setVisible(True)
                if shown:
                    doc.refreshProjection()
                    img = self._export(doc, tmp)
        finally:
            for node in shown:      # everything back as the user had it
                node.setVisible(False)
            for node in hidden:
                node.setVisible(True)
            if hidden or shown:
                doc.refreshProjection()
        if img is None:
            self.say("Failed to export the active document to PNG.")
            return None
        seen = picture.look(img)
        if picture.empty(seen):
            self._say_empty(top)
            return None
        if shown:
            self.say("(showed %s for the export: the picture this document was split from)"
                     % ", ".join("'%s'" % n.name() for n in shown))
        else:
            self._remember_sources(doc, top)
        if seen["see_through"]:     # no background layer: ComfyUI would show whatever lies under the alpha
            page = picture.page_colour(img)
            if not picture.on_page(img, page).save(tmp, "PNG"):
                self.say("Could not write the picture to %s." % tmp)
                return None
            self.say("(no background layer: the picture is sent on a plain %s page)"
                     % ("black" if page == picture.DARK else "light grey"))
        return tmp

    @staticmethod
    def _export(doc, path):
        """The document as it shows now, written to `path` and read back.
        None when the export failed."""
        try:
            os.remove(path)     # never mistake an earlier export for this one
        except OSError:
            pass
        doc.setBatchmode(True)
        try:
            ok = doc.exportImage(path, InfoObject())
        finally:
            doc.setBatchmode(False)
        if not ok or not os.path.exists(path):
            return None
        img = QImage(path)
        return None if img.isNull() else img

    @staticmethod
    def _own(node):
        """True for a layer the user made (not a group or layer of this plugin)."""
        return node.name() not in (PARTS_GROUP, SHAPES_GROUP, HIGHLIGHT_LAYER)

    @staticmethod
    def _node_id(node):
        try:
            return str(node.uniqueId().toString())
        except Exception:
            return ""

    def _remember_sources(self, doc, top):
        """Keep, with the document, which of the user's layers the picture was
        sent from, so a later run finds them again when they are hidden."""
        try:
            ids = "\n".join(i for i in (self._node_id(n) for n in top if self._own(n) and n.visible()) if i)
            if ids and ids != bytes(doc.annotation(SOURCES)).decode("utf-8", "replace"):
                doc.setAnnotation(SOURCES, "AutoSplit Studio source layers", QByteArray(ids.encode("utf-8")))
        except Exception:
            pass

    def _hidden_sources(self, doc, top):
        """The user's layers the picture was last sent from that are hidden now."""
        try:
            ids = set(bytes(doc.annotation(SOURCES)).decode("utf-8", "replace").split())
        except Exception:
            return []
        return [n for n in top if self._own(n) and not n.visible() and self._node_id(n) in ids]

    def _say_empty(self, top):
        """Why there is no picture to send, and what to do about it."""
        mine = [n for n in top if self._own(n)]
        off = ", ".join("'%s'" % n.name() for n in mine if not n.visible())
        if any(n.name() == PARTS_GROUP for n in top):
            lead = ("Nothing of your picture is showing. The parts of an earlier run ('%s') are "
                    "never sent back in, and " % PARTS_GROUP)
            if off:
                msg = lead + ("your own layers are hidden: %s. Show the one that holds the character "
                              "(its eye in Layers) and click again." % off)
            elif mine:
                msg = lead + "your own layers have nothing on them. Put the original picture back and click again."
            else:
                msg = lead + ("the document has no other layer. Put the original picture back as a layer "
                              "and click again.")
        else:
            msg = ("There is no character to send: the document shows nothing, or one flat colour."
                   + ((" Hidden layers: %s." % off) if off else ""))
        self.say(msg)
        self.info.setText(msg)

    def _start(self, fn, on_done):
        self._set_busy(True)
        self._worker = Worker(fn)
        self._worker.progress.connect(self.say)
        self._worker.done.connect(on_done)
        self._worker.failed.connect(self._on_failed)
        self._worker.start()

    def _on_failed(self, msg):
        self.say("ERROR: " + msg)
        self._set_busy(False)

    # ---------------------------- auto-detect parts ----------------------------
    def on_autodetect(self):
        doc = self._ready()
        if doc is None:
            return
        if not comfy_client.has_node(COMFY_URL, comfy_client.AGENT):
            self.say("The ComfyUI at %s has no part list node (Auto-Split Part List (Claude)). Update the "
                     "AutoSplit node package and restart ComfyUI." % COMFY_URL)
            return
        text = self.list_edit.toPlainText()
        # a list the user wrote is a start to build on; the untouched starter list is not
        start = "" if text.strip() == self._starter_list().strip() else text
        tmp = self._export_flat(doc)
        if tmp is None:
            return
        self._check_doc = _doc_key(doc)
        self._before_auto = start
        self.say("asking Claude (%s) for a part list: the picture is sent to Anthropic. Up to %d rounds of "
                 "look, check, fix; a minute or two..." % (CLAUDE_MODEL, CLAUDE_ROUNDS))
        self._start(lambda say: comfy_client.run_autodetect(COMFY_URL, WORKFLOW_API, tmp, start, COMFY_OUTPUT_DIR,
                                                            progress=say, model=CLAUDE_MODEL, rounds=CLAUDE_ROUNDS),
                    self._on_autodetect_done)

    def _on_autodetect_done(self, result):
        try:
            doc = Krita.instance().activeDocument()
            if getattr(self, "_before_auto", ""):   # nothing the user typed is lost
                self.say("your list before auto-detect:")
                for line in self._before_auto.strip().splitlines():
                    self.say("    " + line)
            self.list_edit.setPlainText(result["part_list"])
            if doc is not None and _doc_key(doc) == self._check_doc:
                self._store_list(doc, result["part_list"])
            if result.get("check"):
                self._show_check(result["check"])
            bad, n, share = comfy_client.check_summary(result.get("check"))
            self.info.setText("Auto-detect kept the list of round %d of %d: %d of %d lines need a look%s. "
                              "Edit the list, check it, or Split and fill."
                              % (result.get("best", 0) + 1, result.get("rounds", 1), bad, n,
                                 (", %.1f%% of the character in no part" % (100 * share)) if share >= 0.005 else ""))
        except Exception as e:
            self.say("ERROR showing the list: %s" % e)
            self.say(traceback.format_exc())
        finally:
            self._set_busy(False)

    # --------------------------- part list check ---------------------------
    def on_check(self):
        doc = self._ready()
        if doc is None:
            return
        text = self.list_edit.toPlainText()
        self._store_list(doc, text)
        tmp = self._export_flat(doc)
        if tmp is None:
            return
        shapes = self._collect_shapes(doc)
        self._check_doc = _doc_key(doc)
        name = _character(doc)
        self._start(lambda say: comfy_client.run_check(COMFY_URL, WORKFLOW_API, tmp, text, COMFY_OUTPUT_DIR,
                                                       progress=say, character=name, shapes=shapes),
                    self._on_check_done)

    def _on_check_done(self, rec):
        try:
            self._show_check(rec)
            bad, n, share = comfy_client.check_summary(rec)
            if bad or share >= 0.005:
                self.info.setText("%d of %d lines need a look%s. Click a line to see what it found."
                                  % (bad, n, (", and %.1f%% of the character is in no part" % (100 * share))
                                     if share >= 0.005 else ""))
            else:
                self.info.setText("Every line found its part. Split and fill when you are ready.")
        except Exception as e:
            self.say("ERROR showing the check: %s" % e)
            self.say(traceback.format_exc())
        finally:
            self._set_busy(False)

    def _show_check(self, rec):
        """The verdicts as a list: what no line found first, then the lines
        worst first."""
        self._check = rec
        self.rows.clear()
        lo = (rec or {}).get("left_over")
        if lo:
            it = QListWidgetItem("no line found this   %.1f%% of the character" % (100.0 * float(lo.get("share") or 0)))
            it.setForeground(QBrush(QColor(*highlight.COLOURS["nobody"])))
            it.setToolTip("What the list has no line for yet. Click to see it, then add a line for each thing.")
            it.setData(Qt.UserRole, -1)
            self.rows.addItem(it)
        rows = (rec or {}).get("rows", [])
        for i in sorted(range(len(rows)), key=lambda i: VERDICT_ORDER.get(rows[i].get("status"), 9)):
            r = rows[i]
            it = QListWidgetItem(row_text(r))
            it.setForeground(QBrush(QColor(*highlight.COLOURS.get(r.get("status"), (200, 200, 200)))))
            it.setToolTip(r.get("note") or "found")
            it.setData(Qt.UserRole, i)
            self.rows.addItem(it)
        self.rows.setVisible(self.rows.count() > 0)
        for r in rows:
            if r.get("status") != "ok":
                self.say("  %-5s %s%s" % (r.get("status"), r["label"], (": " + r["note"]) if r.get("note") else ""))

    def on_row(self, item):
        """Show on the canvas what the clicked line found."""
        try:
            doc = Krita.instance().activeDocument()
            rec = self._check
            if doc is None or not rec:
                return
            if _doc_key(doc) != self._check_doc:
                self.say("This check was made on another document. Check this one first.")
                return
            i = item.data(Qt.UserRole)
            if i == -1:
                lo = rec.get("left_over") or {}
                path, box, colour, what = lo.get("_path"), lo.get("xyxy_full"), highlight.COLOURS["nobody"], "what no line found"
            else:
                r = rec["rows"][int(i)]
                path, box, colour, what = r.get("_path"), r.get("xyxy_full"), highlight.COLOURS.get(r.get("status"), (200, 200, 200)), "'%s'" % r["label"]
                if not path:
                    self._clear_highlight(doc)
                    doc.refreshProjection()
                    self.info.setText("%s: %s" % (r["label"], r.get("note") or "nothing found"))
                    return
            size = rec.get("image_size") or [doc.width(), doc.height()]
            if [doc.width(), doc.height()] != [int(size[0]), int(size[1])]:
                self.say("The document is %dx%d now, the check was made at %dx%d. Check again."
                         % (doc.width(), doc.height(), size[0], size[1]))
                return
            img = QImage(path)
            if img.isNull() or not box:
                self.say("Could not load %s" % path)
                return
            w, h = int(box[2] - box[0]), int(box[3] - box[1])
            if (img.width(), img.height()) != (w, h) and w > 0 and h > 0:   # cut from an upscaled crop
                img = img.scaled(w, h, Qt.IgnoreAspectRatio, Qt.SmoothTransformation)
            over = highlight.overlay(doc.width(), doc.height(), img, int(box[0]), int(box[1]), colour)
            self._clear_highlight(doc)
            node = doc.createNode(HIGHLIGHT_LAYER, "paintlayer")
            node.setPixelData(QByteArray(highlight.pixels(over)), 0, 0, doc.width(), doc.height())
            doc.rootNode().addChildNode(node, None)
            doc.refreshProjection()
            self.info.setText("Showing %s. 'Hide highlight' takes the layer off again." % what)
        except Exception as e:
            self.say("ERROR showing the find: %s" % e)
            self.say(traceback.format_exc())

    def _clear_highlight(self, doc):
        removed = 0
        for node in list(doc.rootNode().childNodes()):
            if node.name() == HIGHLIGHT_LAYER:
                node.remove()
                removed += 1
        return removed

    def on_hide_highlight(self):
        doc = Krita.instance().activeDocument()
        if doc is not None and self._clear_highlight(doc):
            doc.refreshProjection()

    # ------------------------------ part shapes ------------------------------
    def _shapes_group(self, doc, create=False):
        for node in doc.rootNode().childNodes():
            if node.name() == SHAPES_GROUP:
                return node
        if not create:
            return None
        group = doc.createGroupLayer(SHAPES_GROUP)
        doc.rootNode().addChildNode(group, None)
        try:
            group.setOpacity(SHAPES_OPACITY)
        except Exception:
            pass
        return group

    def on_edit_shape(self):
        """The clicked line's find as a layer to paint on (empty for a line
        that found nothing)."""
        try:
            doc = Krita.instance().activeDocument()
            item = self.rows.currentItem()
            rec = self._check
            if doc is None or not rec or item is None:
                self.say("Check the part list, click a line in the list, then Edit shape.")
                return
            if _doc_key(doc) != self._check_doc:
                self.say("This check was made on another document. Check this one first.")
                return
            i = item.data(Qt.UserRole)
            if i == -1:
                self.say("That row is what no line found. Add a line for it to the part list, check again, "
                         "then pick that line (a line that finds nothing gets an empty layer to paint).")
                return
            r = rec["rows"][int(i)]
            label = r["label"]
            group = self._shapes_group(doc, create=True)
            node = None
            for child in group.childNodes():
                if child.name().strip().lower() == label.strip().lower():
                    node = child
            made = node is None
            colour = shape_colour(len(group.childNodes()))
            if made:
                node = doc.createNode(label, "paintlayer")
                box = r.get("xyxy_full")
                img = QImage(r["_path"]) if r.get("_path") else QImage()
                if not img.isNull() and box:
                    w, h = int(box[2] - box[0]), int(box[3] - box[1])
                    if (img.width(), img.height()) != (w, h) and w > 0 and h > 0:
                        img = img.scaled(w, h, Qt.IgnoreAspectRatio, Qt.SmoothTransformation)
                    flat = highlight.silhouette(img, (colour.red(), colour.green(), colour.blue()))
                    node.setPixelData(QByteArray(highlight.pixels(flat)), int(box[0]), int(box[1]), w, h)
                group.addChildNode(node, None)
            node.setVisible(True)
            group.setVisible(True)
            self._clear_highlight(doc)
            try:    # so the next stroke lands on this layer, in its colour
                doc.setActiveNode(node)
                if made:
                    from krita import ManagedColor
                    Krita.instance().activeWindow().activeView().setForeGroundColor(ManagedColor.fromQColor(colour))
            except Exception:
                pass
            doc.refreshProjection()
            self.info.setText("'%s' is %s in '%s'. Brush grows it, eraser shrinks it; the next check or run "
                              "uses it. Hide or delete the layer to go back to what the label finds."
                              % (label, "on a new layer" if made else "already a layer", SHAPES_GROUP))
        except Exception as e:
            self.say("ERROR making the shape layer: %s" % e)
            self.say(traceback.format_exc())

    def _collect_shapes(self, doc):
        """The hand-painted shapes of this document as [(label, PNG path)]:
        every visible, non-empty paint layer in the 'part shapes' group, saved
        at the size of the picture."""
        group = self._shapes_group(doc)
        if group is None:
            return []
        folder = os.path.join(tempfile.gettempdir(), "autosplit_shapes")
        os.makedirs(folder, exist_ok=True)
        out, w, h = [], doc.width(), doc.height()
        for n, node in enumerate(group.childNodes()):
            label = node.name().strip()
            if not label or node.type() != "paintlayer":
                continue
            if not node.visible():
                self.say("(shape '%s' is hidden: left to its label)" % label)
                continue
            try:
                if node.bounds().isEmpty():
                    self.say("(shape '%s' is empty: left to its label)" % label)
                    continue
            except Exception:
                pass
            raw = bytes(node.pixelData(0, 0, w, h))
            if len(raw) != w * h * 4:
                self.say("(shape '%s' could not be read)" % label)
                continue
            path = os.path.join(folder, "shape_%02d.png" % n)
            if QImage(raw, w, h, QImage.Format_ARGB32).save(path, "PNG"):
                out.append((label, path))
        if out:
            self.say("using your shape for: %s" % ", ".join(l for l, _ in out))
        return out

    # ---------------------------- split and fill ----------------------------
    def on_split(self):
        doc = self._ready(need_fill=True)
        if doc is None:
            return
        text = self.list_edit.toPlainText()
        self._store_list(doc, text)
        tmp = self._export_flat(doc)
        if tmp is None:
            return
        shapes = self._collect_shapes(doc)
        self._check_doc = _doc_key(doc)
        self.say("split, face and fill: this takes a few minutes...")
        name = _character(doc)
        self._start(lambda say: comfy_client.run_rig(COMFY_URL, WORKFLOW_API, tmp, text, COMFY_OUTPUT_DIR,
                                                     progress=say, character=name, shapes=shapes),
                    self._on_split_done)

    def _on_split_done(self, result):
        try:
            doc = Krita.instance().activeDocument()
            self._last_run = result
            if result.get("check"):
                self._show_check(result["check"])
            entries = comfy_client.read_parts(COMFY_OUTPUT_DIR, passes=result.get("passes"))
            if not entries:
                self.say("The run finished but no part metadata was found for run %s."
                         % result.get("run_id"))
                return
            for p in entries:
                for flag in p.get("flags") or []:
                    if flag in ("lr_overlap", "pair_partner_missing", "low_confidence"):
                        self.say("  check '%s': %s" % (p.get("tag"), flag.replace("_", " ")))
            if not result.get("face_rig"):
                self.say("(no face rig: the face was not read as one, so the head keeps its features)")
            self.say("importing %d parts as layers (run %s)..." % (len(entries), result.get("run_id")))
            created = self._import_parts(doc, entries)
            doc.refreshProjection()
            self.say("done - created %d layers." % created)
            bad, n, share = comfy_client.check_summary(result.get("check"))
            self.info.setText("Created %d part layers.%s" % (
                created, (" %d of %d lines of the part list need a look." % (bad, n)) if bad else ""))
        except Exception as e:
            self.say("ERROR importing: %s" % e)
            self.say(traceback.format_exc())
        finally:
            self._set_busy(False)

    # --------------------------- layer import ---------------------------
    def _import_parts(self, doc, entries):
        """Add each part as a paint layer, back-most first, inside a
        character_parts group. Facial parts go in a 'face' subgroup placed
        directly above the face layer (not above everything), so bangs that the
        split put in front of the face still cover the eyebrows."""
        order = comfy_client.draw_order(entries)
        root = doc.rootNode()
        main_group = doc.createGroupLayer(PARTS_GROUP)
        root.addChildNode(main_group, None)

        created = 0
        face_group = None
        for p in order:
            if p.get("_facial"):
                if face_group is None:
                    face_group = doc.createGroupLayer("face")
                    main_group.addChildNode(face_group, None)
                target = face_group
            else:
                target = main_group
            if self._add_part(doc, target, p):
                created += 1
        return created

    def _add_part(self, doc, parent, p):
        try:
            path = p.get("_path")
            tag = str(p.get("tag", "part")).replace("/", "_")
            img = QImage(path)
            if img.isNull():
                self.say("  skip '%s' (could not load %s)" % (tag, os.path.basename(path)))
                return False
            img = img.convertToFormat(QImage.Format_ARGB32)
            x0, y0, w, h, sc = comfy_client.placement(p)
            # only a part cut from the upscaled head crop is resized; every other
            # part goes in at its own size
            if sc != 1.0 and (img.width(), img.height()) != (w, h) and w > 0 and h > 0:
                img = img.scaled(w, h, Qt.IgnoreAspectRatio, Qt.SmoothTransformation)
                img = img.convertToFormat(QImage.Format_ARGB32)
            w, h = img.width(), img.height()

            ptr = img.bits()
            try:
                ptr.setsize(img.sizeInBytes())
            except AttributeError:
                ptr.setsize(img.byteCount())
            buf = QByteArray(bytes(ptr))

            node = doc.createNode(tag, "paintlayer")
            node.setPixelData(buf, x0, y0, w, h)
            parent.addChildNode(node, None)
            return True
        except Exception as e:
            self.say("  skip '%s' (%s)" % (p.get("tag"), e))
            return False

    # --------------------------- spine export ---------------------------
    def on_export_spine(self):
        self.log.clear()
        self.btn_spine.setEnabled(False)
        try:
            doc = Krita.instance().activeDocument()
            character = _character(doc)
            if self._last_run:
                entries = comfy_client.read_parts(COMFY_OUTPUT_DIR, passes=self._last_run.get("passes"))
            else:  # nothing split in this Krita session: fall back to the legacy folders
                entries = comfy_client.read_parts(COMFY_OUTPUT_DIR, PART_SUBDIRS)
                if entries:
                    self.say("(no split in this session - using the last parts on disk)")
            if not entries:
                self.say("No split parts found - run Split and fill first.")
                return
            self.say("exporting %d parts to Spine as '%s'..." % (len(entries), character))
            json_path = spine_export.export_to_spine(
                entries, SPINE_OUT_DIR, character, SPINE_VERSION, progress=self.say)
            self.say("done. In Spine: File -> Import Data -> %s" % os.path.basename(json_path))
            self.info.setText("Spine project written to:\n%s" % SPINE_OUT_DIR)
        except Exception as e:
            self.say("ERROR: %s" % e)
            self.say(traceback.format_exc())
        finally:
            self.btn_spine.setEnabled(True)

    # --------------------------- skin generation ---------------------------
    def on_generate_skin(self):
        self.log.clear()
        doc = Krita.instance().activeDocument()
        if doc is None:
            self.say("No document open. Open a character first.")
            return
        try:
            comfy_client.ping(COMFY_URL)
        except Exception:
            self.say("Can't reach ComfyUI at %s - is it running on port 8188?" % COMFY_URL)
            return
        tmp = os.path.join(tempfile.gettempdir(), "restyle_input.png")
        self.say("exporting character for restyle...")
        doc.setBatchmode(True)
        try:
            ok = doc.exportImage(tmp, InfoObject())
        finally:
            doc.setBatchmode(False)
        if not ok or not os.path.exists(tmp):
            self.say("Failed to export the document to PNG.")
            return
        prompt = self.prompt_edit.text()
        self._set_busy(True)
        self._restyle_worker = RestyleWorker(COMFY_URL, tmp, prompt, COMFY_OUTPUT_DIR)
        self._restyle_worker.progress.connect(self.say)
        self._restyle_worker.done.connect(self._on_restyle_done)
        self._restyle_worker.failed.connect(self._on_restyle_failed)
        self._restyle_worker.start()

    def _on_restyle_failed(self, msg):
        self.say("ERROR: " + msg)
        self._set_busy(False)

    def _on_restyle_done(self, path):
        try:
            if not path or not os.path.exists(path):
                self.say("Restyle finished but the output image wasn't found.")
                return
            self.say("opening restyled skin: %s" % os.path.basename(path))
            app = Krita.instance()
            new_doc = app.openDocument(path)
            app.activeWindow().addView(new_doc)
            self.info.setText("New skin opened. Split and fill it, then Export to Spine.")
        except Exception as e:
            self.say("ERROR opening restyle: %s" % e)
            self.say(traceback.format_exc())
        finally:
            self._set_busy(False)
