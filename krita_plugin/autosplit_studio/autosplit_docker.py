"""
AutoSplit Studio docker.

Open a flat character image and write its part list (one part per line; the
starter list is there to begin with). Then:

  Check part list   runs the split alone (seconds) and shows, for every line,
                    whether its label found its part. Click a line to see on
                    the canvas what it found; the first row shows what no line
                    found. Fix the words and check again.
  Split and fill    runs the whole workflow (split, face, hidden-area fill;
                    minutes) and brings the filled parts in as named layers in
                    draw order, the face rig in its own group.
  Export to Spine   writes a Spine project from the parts of the last run.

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
# ====================================================================

PARTS_GROUP = "character_parts"             # the group the parts come in as
HIGHLIGHT_LAYER = "part list check"         # the layer a clicked line is shown on
ANNOTATION = "autosplit_studio/part_list"   # the part list, kept in the .kra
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


def row_text(r):
    """One line of the verdict list."""
    if r.get("status") == "none":
        return "none   %s" % r["label"]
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
        self.btn_check = QPushButton("Check part list")
        self.btn_check.setToolTip("Runs the split alone (seconds) and shows what every line found.")
        self.btn_check.clicked.connect(self.on_check)
        self.btn_starter = QPushButton("Starter list")
        self.btn_starter.setToolTip("Put the starter list back in the box.")
        self.btn_starter.clicked.connect(self.on_starter)
        self.btn_clear = QPushButton("Hide highlight")
        self.btn_clear.setToolTip("Take the 'part list check' layer off the canvas.")
        self.btn_clear.clicked.connect(self.on_hide_highlight)
        row = QHBoxLayout()
        for w in (self.btn_check, self.btn_starter, self.btn_clear):
            row.addWidget(w)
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
        for b in (self.btn, self.btn_check, self.btn_spine, self.btn_skin):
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
        """The picture as the user drew it, as a PNG: earlier parts groups are
        hidden for the export and the highlight layer is taken off."""
        self._clear_highlight(doc)
        tmp = os.path.join(tempfile.gettempdir(), "autosplit_input.png")
        self.say("exporting active document (%dx%d)..." % (doc.width(), doc.height()))
        hidden = []
        for node in doc.rootNode().childNodes():
            if node.name() == PARTS_GROUP and node.visible():
                node.setVisible(False)
                hidden.append(node)
        if hidden:
            doc.refreshProjection()
            self.say("(hid %d earlier %s group(s) for the export)" % (len(hidden), PARTS_GROUP))
        doc.setBatchmode(True)
        try:
            ok = doc.exportImage(tmp, InfoObject())
        finally:
            doc.setBatchmode(False)
            for node in hidden:  # put the earlier groups back as they were
                node.setVisible(True)
            if hidden:
                doc.refreshProjection()
        if not ok or not os.path.exists(tmp):
            self.say("Failed to export the active document to PNG.")
            return None
        return tmp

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
        self._check_doc = _doc_key(doc)
        name = _character(doc)
        self._start(lambda say: comfy_client.run_check(COMFY_URL, WORKFLOW_API, tmp, text, COMFY_OUTPUT_DIR,
                                                       progress=say, character=name),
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
        self._check_doc = _doc_key(doc)
        self.say("split, face and fill: this takes a few minutes...")
        name = _character(doc)
        self._start(lambda say: comfy_client.run_rig(COMFY_URL, WORKFLOW_API, tmp, text, COMFY_OUTPUT_DIR,
                                                     progress=say, character=name),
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
