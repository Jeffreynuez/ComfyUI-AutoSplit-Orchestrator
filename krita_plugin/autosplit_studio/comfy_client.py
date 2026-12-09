"""
ComfyUI client for the AutoSplit Studio Krita plugin.

Pure standard-library (urllib) so it runs in Krita's bundled Python with no
extra packages. The standalone comfy_autosplit_test.py drives ComfyUI through
this same module.

  check the server -> upload image -> strip optional Florence-2 -> force alpha
  -> stamp a run id on every AutoSplit node -> queue -> wait -> read the run's
  own output folders (never whatever an older run left on disk)

Three runs share that path:
  run_check  the body split alone with the user's part list (seconds): what
             every line found, for the part list check;
  run_rig    the whole workflow (split, face, fill): the filled parts and the
             face rig, ready to come in as layers;
  run_autodetect  the part list written by Claude: it looks at the picture,
             the split checks its list, it fixes the lines that failed. Needs
             an Anthropic API key on the ComfyUI side (see nodes_partlist.py);
             the picture is sent to Anthropic;
  run_split  the split alone on the older two-pass workflow (the terminal
             driver still uses it).
"""
import json
import os
import time
import uuid
import urllib.request
import urllib.error


def _post_json(url, obj, timeout=120):
    data = json.dumps(obj).encode("utf-8")
    req = urllib.request.Request(
        url, data=data, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", "replace")
        raise RuntimeError("ComfyUI HTTP %d: %s" % (e.code, body[:1200]))


def _get_json(url, timeout=30):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def ping(comfy_url, timeout=8):
    """Raise if ComfyUI isn't reachable."""
    _get_json(comfy_url + "/system_stats", timeout=timeout)


def check_server(comfy_url, timeout=8):
    """Raise a clear error unless this ComfyUI has the AutoSplit nodes.

    Krita AI Diffusion can start its own managed ComfyUI on the same port;
    that server answers /system_stats but has no SAM 3 or AutoSplit nodes, and
    a split sent there fails with a confusing validation error."""
    ping(comfy_url, timeout)
    try:
        info = _get_json(comfy_url + "/object_info/AutoSplitOrchestratorSAM3", timeout=timeout)
    except Exception:
        info = {}
    if "AutoSplitOrchestratorSAM3" not in info:
        raise RuntimeError(
            "The ComfyUI at %s has no AutoSplit node. Another ComfyUI (for example "
            "Krita AI Diffusion's own server) may be holding the port. Start the "
            "Easy-Install ComfyUI, or point AUTOSPLIT_COMFY_URL at it." % comfy_url)


def has_node(comfy_url, class_type, timeout=8):
    """True when this ComfyUI has a node of that class."""
    try:
        return class_type in _get_json(comfy_url + "/object_info/" + class_type, timeout=timeout)
    except Exception:
        return False


def new_run_id():
    """Sortable, unique per split: 20261004-153012-a1b2."""
    return time.strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:4]


def upload_image(comfy_url, path, subfolder="", name=None):
    """Multipart upload into ComfyUI's input folder (into `subfolder` of it
    when one is given, under `name` when one is given). Returns the LoadImage
    ref: "<subfolder>/<name>"."""
    boundary = "----autosplit" + uuid.uuid4().hex
    fname = name or os.path.basename(path)
    with open(path, "rb") as f:
        filedata = f.read()
    parts = []
    parts.append(("--%s\r\n" % boundary).encode())
    parts.append(('Content-Disposition: form-data; name="image"; filename="%s"\r\n'
                  % fname).encode())
    parts.append(b"Content-Type: image/png\r\n\r\n")
    parts.append(filedata)
    parts.append(b"\r\n")
    if subfolder:
        parts.append(("--%s\r\n" % boundary).encode())
        parts.append(('Content-Disposition: form-data; name="subfolder"\r\n\r\n%s\r\n' % subfolder).encode())
    parts.append(("--%s\r\n" % boundary).encode())
    parts.append(b'Content-Disposition: form-data; name="overwrite"\r\n\r\ntrue\r\n')
    parts.append(("--%s--\r\n" % boundary).encode())
    body = b"".join(parts)
    req = urllib.request.Request(
        comfy_url + "/upload/image", data=body,
        headers={"Content-Type": "multipart/form-data; boundary=%s" % boundary})
    with urllib.request.urlopen(req, timeout=180) as r:
        info = json.loads(r.read().decode("utf-8"))
    name = info.get("name", fname)
    sub = info.get("subfolder", "")
    return (sub + "/" + name) if sub else name


def sanitize_workflow(wf):
    """Drop the optional Florence-2 loader (and dangling links) so the graph is
    SAM3-only and validates even when Florence-2 isn't installed."""
    drop = [k for k, n in wf.items()
            if isinstance(n, dict) and n.get("class_type") == "Florence2ModelLoader"]
    for k in drop:
        wf.pop(k, None)
    remaining = set(wf.keys())
    for n in wf.values():
        if not isinstance(n, dict):
            continue
        inp = n.get("inputs", {})
        for name, val in list(inp.items()):
            if isinstance(val, list) and len(val) == 2 and str(val[0]) not in remaining:
                inp.pop(name, None)
    return wf, len(drop)


def force_alpha_output(wf):
    """Force every AutoSplit orchestrator to save RGBA alpha cutouts (transparent
    background) instead of parts composited on solid white - required for rigging.
    Returns how many orchestrators were changed."""
    n = 0
    for node in wf.values():
        if isinstance(node, dict) and node.get("class_type") == "AutoSplitOrchestratorSAM3":
            node.setdefault("inputs", {})["output_mode"] = "alpha_mask"
            n += 1
    return n


def inject_input_image(wf, image_ref):
    count = 0
    for n in wf.values():
        if isinstance(n, dict) and n.get("class_type") == "LoadImage":
            n.setdefault("inputs", {})["image"] = image_ref
            count += 1
    return count


def stamp_run_id(wf, run_id):
    """Give every orchestrator and head-crop node the run id, so each split
    writes into <output_directory>/<run_id>/. The head crop writes its
    transform next to the facial pass that consumes it."""
    orch = {k: n for k, n in wf.items()
            if isinstance(n, dict) and n.get("class_type") == "AutoSplitOrchestratorSAM3"}
    for n in orch.values():
        n.setdefault("inputs", {})["run_id"] = run_id
    for k, n in wf.items():
        if isinstance(n, dict) and n.get("class_type") == "HeadCropUpscale":
            n.setdefault("inputs", {})["run_id"] = run_id
            for o in orch.values():
                src = o.get("inputs", {}).get("image")
                if isinstance(src, list) and str(src[0]) == str(k):
                    n["inputs"]["output_directory"] = o["inputs"].get("output_directory", "")
    return [n["inputs"].get("output_directory", "") for n in orch.values()]


ORCHESTRATOR = "AutoSplitOrchestratorSAM3"
FILL = "AutoSplitFillKlein"
AGENT = "AutoSplitPartListClaude"
AGENT_MODEL = "claude-opus-5-5"
AGENT_ROUNDS = 3


def _is_link(v, wf):
    return isinstance(v, list) and len(v) == 2 and str(v[0]) in wf and isinstance(v[1], int)


def body_orchestrator(wf):
    """Key of the body pass's orchestrator: the one that is not fed a head
    crop. None when the workflow has no split."""
    for k, n in wf.items():
        if isinstance(n, dict) and n.get("class_type") == ORCHESTRATOR \
                and not isinstance(n.get("inputs", {}).get("crop_transform"), list):
            return k
    return None


def part_list(wf):
    """The body pass's part list as the workflow has it (the starter list)."""
    k = body_orchestrator(wf)
    return str(wf[k].get("inputs", {}).get("part_labels", "")) if k is not None else ""


def set_part_list(wf, text):
    """Give the body pass the user's part list. An empty list leaves the
    workflow's own. Returns True when it was set."""
    k = body_orchestrator(wf)
    if k is None or not (text or "").strip():
        return False
    wf[k].setdefault("inputs", {})["part_labels"] = text.strip() + "\n"
    return True


def safe_name(text, default="character"):
    """A name fit for file names: letters, digits, dash and underscore."""
    out = "".join(c if (c.isalnum() or c in "-_") else "_" for c in (text or "").strip()).strip("_")
    return out or default


def set_character(wf, name):
    """Name the character on every orchestrator: its part files are
    <name>_<part>.png."""
    for n in wf.values():
        if isinstance(n, dict) and n.get("class_type") == ORCHESTRATOR:
            n.setdefault("inputs", {})["character_name"] = safe_name(name)


def upload_shapes(comfy_url, shapes, run_id):
    """Send the user's hand-painted shapes to ComfyUI and return the text the
    split's user_shapes input takes ("" when there are none). shapes: a list
    of (label, path of a PNG the size of the picture whose alpha is the
    shape). They go into input/autosplit_shapes/<run_id>/."""
    if not shapes:
        return ""
    folder = "autosplit_shapes/" + safe_name(run_id, "run")
    listed, used = [], set()
    for label, path in shapes:
        fn = safe_name(label, "shape")
        while fn.lower() in used:       # two labels that come to the same file name
            fn += "_"
        used.add(fn.lower())
        upload_image(comfy_url, path, subfolder=folder, name=fn + ".png")
        listed.append({"label": label, "file": fn + ".png"})
    return json.dumps({"folder": folder, "shapes": listed})


def keep_upstream(wf, key):
    """Only the node `key` and what feeds it: the split alone, without the
    face, the fill and the previews, for a part list check."""
    keep, todo = set(), [str(key)]
    while todo:
        k = todo.pop()
        if k in keep or k not in wf:
            continue
        keep.add(k)
        for v in (wf[k].get("inputs") or {}).values():
            if _is_link(v, wf):
                todo.append(str(v[0]))
    return {k: n for k, n in wf.items() if k in keep}


def prepare(wf, image_ref, part_list_text, run_id, check_only=False, character=None, user_shapes=""):
    """An API-format workflow made ready to queue: SAM 3 only, alpha cutouts,
    the user's part list, the run id, the uploaded picture, and the
    character's name when one is given. check_only keeps
    the body split alone. Returns (workflow, {"body", "face"}): each pass's
    folder relative to ComfyUI's output folder ("face" None when there is no
    facial pass in what is queued)."""
    wf, _ = sanitize_workflow(wf)
    force_alpha_output(wf)
    body = body_orchestrator(wf)
    if body is None:
        raise RuntimeError("The workflow has no body split (an Auto-Split Orchestrator that is "
                           "not fed a head crop). Is it the AutoSplit Rig workflow, in API format?")
    set_part_list(wf, part_list_text)
    # the user's hand-painted shapes go to the body split (and an earlier run's are never left in)
    if user_shapes:
        wf[body].setdefault("inputs", {})["user_shapes"] = user_shapes
    else:
        wf[body].setdefault("inputs", {}).pop("user_shapes", None)
    if character:
        set_character(wf, character)
    stamp_run_id(wf, run_id)
    if check_only:
        wf = keep_upstream(wf, body)
    if inject_input_image(wf, image_ref) == 0:
        raise RuntimeError("No LoadImage node in the workflow - is it API format?")
    folders = {"body": os.path.join(wf[body]["inputs"].get("output_directory", ""), run_id), "face": None}
    for k, n in wf.items():
        if n.get("class_type") == ORCHESTRATOR and k != body:
            folders["face"] = os.path.join(n["inputs"].get("output_directory", ""), run_id)
    return wf, folders


def _abs(output_dir, folder):
    return folder if (folder and os.path.isabs(folder)) else os.path.join(output_dir or "", folder or "")


def _ui(entry, key):
    """Every item an output node reported under `key` in a history entry."""
    out = []
    for node_out in (entry.get("outputs") or {}).values():
        for item in (node_out or {}).get(key, []) or []:
            if isinstance(item, dict):
                out.append(item)
    return out


def read_check(folder):
    """The part list check a split saved beside its parts
    (<pass>/check/part_list_check.json), or None when there is none (an older
    node). Rows that found something get "_path" (their part's PNG); the
    left-over, when there is one, gets "_path" too."""
    path = os.path.join(folder, "check", "part_list_check.json")
    try:
        rec = json.load(open(path, encoding="utf-8"))
    except Exception:
        return None
    for r in rec.get("rows", []):
        r["_path"] = os.path.join(folder, r["file"]) if r.get("file") else None
    lo = rec.get("left_over")
    if lo and lo.get("file"):
        lo["_path"] = os.path.join(folder, *lo["file"].split("/"))
    rec["_folder"] = folder
    return rec


def check_summary(rec):
    """(lines that need a look, lines in all, share nobody found)."""
    rows = (rec or {}).get("rows", [])
    lo = (rec or {}).get("left_over") or {}
    return sum(1 for r in rows if r.get("status") != "ok"), len(rows), float(lo.get("share") or 0.0)


def run_check(comfy_url, workflow_api_path, image_path, part_list_text, output_dir,
              progress=None, timeout_s=600, run_id=None, character=None, shapes=None):
    """The body split alone with this part list, and with the user's
    hand-painted shapes (a list of (label, PNG path)) in place of what those
    labels find. Returns the check (read_check) with "run_id" added; raises
    when the node saved none."""
    def say(m):
        if progress:
            progress(m)

    wf = json.load(open(workflow_api_path, encoding="utf-8"))
    run_id = run_id or new_run_id()
    ref = upload_image(comfy_url, image_path)
    say("uploaded %s" % os.path.basename(image_path))
    spec = upload_shapes(comfy_url, shapes, run_id)
    if spec:
        say("sent %d hand-painted shape%s" % (len(shapes), "" if len(shapes) == 1 else "s"))
    wf, folders = prepare(wf, ref, part_list_text, run_id, check_only=True, character=character, user_shapes=spec)
    entry = queue_and_wait(comfy_url, wf, progress=progress, timeout_s=timeout_s, label="split")
    folder = None
    for p in _ui(entry, "autosplit"):
        if p.get("pass") != "facial" and p.get("folder"):
            folder = _abs(output_dir, p["folder"])
    folder = folder or _abs(output_dir, folders["body"])
    rec = read_check(folder)
    if rec is None:
        raise RuntimeError("The split ran but saved no part list check in\n  %s\n"
                           "Update the AutoSplit node and restart ComfyUI." % folder)
    rec["run_id"] = run_id
    return rec


def prepare_autodetect(wf, image_ref, start_text, run_id, model=None, rounds=None, notes=""):
    """The workflow that has Claude write the part list: the picture, SAM 3
    and depth as the body split has them, and the part list node in the body
    split's place (with its left/right, facing and depth settings). Returns
    (workflow, the run's folder relative to ComfyUI's output folder)."""
    wf, _ = sanitize_workflow(wf)
    body = body_orchestrator(wf)
    if body is None:
        raise RuntimeError("The workflow has no body split (an Auto-Split Orchestrator that is "
                           "not fed a head crop). Is it the AutoSplit Rig workflow, in API format?")
    src = wf[body].get("inputs", {})
    only = keep_upstream(wf, body)
    only.pop(body)
    inputs = {"image": src.get("image"), "depth_map": src.get("depth_map"), "sam3_model": src.get("sam3_model"),
              "model": model or AGENT_MODEL, "rounds": int(rounds or AGENT_ROUNDS),
              "starting_list": (start_text or "").strip(), "notes": (notes or "").strip(),
              "output_directory": "autosplit_partlist", "run_id": run_id}
    for k in ("confidence_threshold", "lr_convention", "character_facing", "depth_near", "cluster_hair_front_back"):
        if k in src and not _is_link(src[k], wf):
            inputs[k] = src[k]
    only["autodetect"] = {"class_type": AGENT, "inputs": inputs}
    if inject_input_image(only, image_ref) == 0:
        raise RuntimeError("No LoadImage node in the workflow - is it API format?")
    return only, os.path.join("autosplit_partlist", run_id)


def new_lines(path, seen):
    """The lines a growing text file has gained since the last look. seen: a
    one-item list holding how many lines were read so far."""
    try:
        with open(path, encoding="utf-8") as f:
            lines = [ln.rstrip("\n") for ln in f]
    except OSError:
        return []
    fresh = lines[seen[0]:]
    seen[0] = len(lines)
    return fresh


def run_autodetect(comfy_url, workflow_api_path, image_path, start_text, output_dir,
                   progress=None, timeout_s=1800, run_id=None, model=None, rounds=None, notes=""):
    """Have Claude write the part list (look, check, fix). start_text: a list
    the user already wrote, to start from ("" for none). Returns {"run_id",
    "part_list", "rounds", "best", "check"}: "check" is the part list check
    of the list that was kept (read_check)."""
    def say(m):
        if progress:
            progress(m)

    wf = json.load(open(workflow_api_path, encoding="utf-8"))
    run_id = run_id or new_run_id()
    ref = upload_image(comfy_url, image_path)
    say("uploaded %s" % os.path.basename(image_path))
    wf, rel = prepare_autodetect(wf, ref, start_text, run_id, model=model, rounds=rounds, notes=notes)
    folder = _abs(output_dir, rel)
    seen = [0]

    def tick(elapsed):
        for line in new_lines(os.path.join(folder, "progress.log"), seen):
            say("  " + line)

    entry = queue_and_wait(comfy_url, wf, progress=progress, timeout_s=timeout_s, label="auto-detect", tick=tick)
    item = (_ui(entry, "autosplit_partlist") or [None])[-1]
    if item and item.get("part_list"):
        text, body = item["part_list"], _abs(output_dir, item.get("body") or "")
        n, best = int(item.get("rounds") or 1), int(item.get("best") or 0)
    else:   # the node reported nothing: read what it wrote
        try:
            rec = json.load(open(os.path.join(folder, "agent.json"), encoding="utf-8"))
        except Exception:
            raise RuntimeError("Auto-detect finished but left no part list in\n  %s" % folder)
        best, n = int(rec.get("best") or 0), len(rec.get("rounds") or [])
        text, body = rec.get("part_list") or "", _abs(output_dir, rec["rounds"][best].get("folder") or "")
    if not text.strip():
        raise RuntimeError("Auto-detect came back with an empty part list.")
    return {"prompt_id": entry.get("_prompt_id"), "run_id": run_id, "part_list": text.strip(),
            "rounds": n, "best": best, "check": read_check(body)}


def new_edits(work, seen):
    """Names of the edits the fill has drawn since the last look (it saves
    <name>_edit.png in its work folder as each one is made)."""
    try:
        names = sorted(f[:-len("_edit.png")] for f in os.listdir(work) if f.endswith("_edit.png"))
    except OSError:
        return []
    fresh = [n for n in names if n not in seen]
    seen.update(fresh)
    return fresh


def run_rig(comfy_url, workflow_api_path, image_path, part_list_text, output_dir,
            progress=None, timeout_s=3600, run_id=None, character=None, shapes=None):
    """The whole workflow: split, face, fill. Returns
    {"run_id", "passes": [{"folder", "pass"}], "face_rig": bool, "check"}:
    "passes" are the FILLED body and, when a face rig was built, its parts;
    "check" is the body pass's part list check (None from an older node)."""
    def say(m):
        if progress:
            progress(m)

    wf = json.load(open(workflow_api_path, encoding="utf-8"))
    if not any(isinstance(n, dict) and n.get("class_type") == FILL for n in wf.values()):
        raise RuntimeError("The workflow has no fill node (%s). Use 2D_Character_AutoSplit_Rig.json." % FILL)
    run_id = run_id or new_run_id()
    ref = upload_image(comfy_url, image_path)
    say("uploaded %s" % os.path.basename(image_path))
    spec = upload_shapes(comfy_url, shapes, run_id)
    if spec:
        say("sent %d hand-painted shape%s" % (len(shapes), "" if len(shapes) == 1 else "s"))
    wf, folders = prepare(wf, ref, part_list_text, run_id, character=character, user_shapes=spec)
    body = _abs(output_dir, folders["body"])
    seen = set()

    def tick(elapsed):
        for name in new_edits(body + "_fill", seen):
            say("  edit drawn: %s (%.0fs)" % (name.replace("_", " "), elapsed))

    entry = queue_and_wait(comfy_url, wf, progress=progress, timeout_s=timeout_s,
                           label="split and fill", tick=tick)
    for p in _ui(entry, "autosplit"):
        if p.get("pass") != "facial" and p.get("folder"):
            body = _abs(output_dir, p["folder"])
    fill = (_ui(entry, "autosplit_fill") or [None])[-1]
    if fill and fill.get("folder"):
        filled = _abs(output_dir, fill["folder"])
        face = _abs(output_dir, fill["face"]) if fill.get("face") and fill.get("face_rig") else None
    else:   # an older node: the folders follow from the run id
        filled = body + "_filled"
        face = _abs(output_dir, folders["face"]) + "_filled" if folders["face"] else None
        if face and not os.path.isfile(os.path.join(face, "parts_metadata.json")):
            face = None
    if not os.path.isfile(os.path.join(filled, "parts_metadata.json")):
        raise RuntimeError("The run finished but no filled parts were found in\n  %s" % filled)
    passes = [{"folder": filled, "pass": "body"}]
    if face:
        passes.append({"folder": face, "pass": "facial"})
    return {"prompt_id": entry.get("_prompt_id"), "run_id": run_id, "passes": passes,
            "face_rig": bool(face), "check": read_check(body)}


def run_split(comfy_url, workflow_api_path, image_path, progress=None, timeout_s=1200,
              run_id=None):
    """Upload image, run the SAM3 AutoSplit workflow, wait for completion.
    progress(msg) is an optional callback for status updates.

    Returns {"prompt_id", "run_id", "passes": [{"folder", "metadata", "pass"}]}.
    "folder" is relative to ComfyUI's output directory when the node did not
    report an absolute one."""
    def say(m):
        if progress:
            progress(m)

    wf = json.load(open(workflow_api_path, encoding="utf-8"))
    wf, dropped = sanitize_workflow(wf)
    if dropped:
        say("dropped optional Florence-2 loader -> SAM3-only")
    n_alpha = force_alpha_output(wf)
    if n_alpha:
        say("set %d orchestrator(s) to alpha cutout output" % n_alpha)
    run_id = run_id or new_run_id()
    out_dirs = stamp_run_id(wf, run_id)
    ref = upload_image(comfy_url, image_path)
    say("uploaded %s" % os.path.basename(image_path))
    n = inject_input_image(wf, ref)
    if n == 0:
        raise RuntimeError("No LoadImage node in the workflow - is it API format?")

    client_id = uuid.uuid4().hex
    res = _post_json(comfy_url + "/prompt", {"prompt": wf, "client_id": client_id})
    pid = res["prompt_id"]
    say("queued (%s, run %s); running split..." % (pid[:8], run_id))

    start = time.time()
    last_tick = 0
    while time.time() - start < timeout_s:
        hist = _get_json(comfy_url + "/history/" + pid)
        if pid in hist:
            entry = hist[pid]
            st = entry.get("status", {})
            if st.get("status_str") == "error":
                msgs = [m for m in st.get("messages", []) if m and m[0] == "execution_error"]
                detail = msgs[0][1].get("exception_message", "") if msgs else ""
                raise RuntimeError("ComfyUI workflow errored: %s" % (detail or "see ComfyUI console"))
            if st.get("completed") or entry.get("outputs"):
                say("split finished in %.0fs" % (time.time() - start))
                passes = []
                for node_out in entry.get("outputs", {}).values():
                    for p in node_out.get("autosplit", []) or []:
                        passes.append(p)
                if not passes:  # older node: work the folders out ourselves
                    passes = [{"folder": os.path.join(d, run_id), "metadata": None,
                               "pass": "facial" if "facial" in d.lower() else "body"}
                              for d in out_dirs]
                return {"prompt_id": pid, "run_id": run_id, "passes": passes}
        elapsed = time.time() - start
        if elapsed - last_tick >= 3:
            last_tick = elapsed
            say("...running (%.0fs)" % elapsed)
        time.sleep(1.0)
    raise TimeoutError("Split timed out after %ds." % timeout_s)


def queue_and_wait(comfy_url, wf, progress=None, timeout_s=1800, label="workflow", tick=None):
    """Queue an API-format workflow and wait for it. Returns the history
    entry; raises with ComfyUI's own error message if it fails. tick(elapsed)
    is called about once a second while it runs."""
    def say(m):
        if progress:
            progress(m)
    res = _post_json(comfy_url + "/prompt", {"prompt": wf, "client_id": uuid.uuid4().hex})
    pid = res["prompt_id"]
    say("queued %s (%s)" % (label, pid[:8]))
    start, last_tick = time.time(), 0
    while time.time() - start < timeout_s:
        hist = _get_json(comfy_url + "/history/" + pid)
        if pid in hist:
            entry = hist[pid]
            st = entry.get("status", {})
            if st.get("status_str") == "error":
                msgs = [m for m in st.get("messages", []) if m and m[0] == "execution_error"]
                detail = msgs[0][1].get("exception_message", "") if msgs else ""
                raise RuntimeError("%s failed: %s" % (label, detail or "see ComfyUI console"))
            if st.get("completed") or entry.get("outputs"):
                if tick:
                    try:
                        tick(time.time() - start)
                    except Exception:
                        pass
                say("%s finished in %.0fs" % (label, time.time() - start))
                entry["_prompt_id"] = pid
                return entry
        elapsed = time.time() - start
        if tick:
            try:
                tick(elapsed)
            except Exception:
                pass
        if elapsed - last_tick >= 10:
            last_tick = elapsed
            say("...%s running (%.0fs)" % (label, elapsed))
        time.sleep(1.0)
    raise TimeoutError("%s timed out after %ds." % (label, timeout_s))


def _pass_folders(output_dir, subdirs=None, passes=None):
    if passes:
        out = []
        for p in passes:
            folder = p.get("folder") or ""
            if not os.path.isabs(folder):
                folder = os.path.join(output_dir, folder)
            out.append((folder, p.get("pass")))
        return out
    return [(os.path.join(output_dir, sub), None) for sub in (subdirs or [])]


def read_parts(output_dir, subdirs=None, passes=None):
    """Collect part entries from a run. Pass `passes` (from run_split) to read
    exactly that run; `subdirs` alone reads the legacy fixed folders.

    Each entry gets: _path (absolute PNG path), _facial (bool) and _transform
    (the head-crop transform for facial parts, identity otherwise)."""
    entries = []
    for d, pass_name in _pass_folders(output_dir, subdirs, passes):
        meta = os.path.join(d, "parts_metadata.json")
        if not os.path.exists(meta):
            continue
        try:
            data = json.load(open(meta, encoding="utf-8"))
        except Exception:
            continue
        parts = data if isinstance(data, list) else data.get("parts", [])
        facial = (pass_name == "facial" or (isinstance(data, dict) and data.get("pass") == "facial")
                  or "facial" in os.path.basename(os.path.dirname(meta)).lower()
                  or "facial" in d.lower())
        # a face rig is written at the picture's own scale: no head-crop transform
        rigged = isinstance(data, dict) and bool(data.get("face_rig"))
        transform = read_head_transform(output_dir, d, data if isinstance(data, dict) else None) \
            if facial and not rigged else {"x_min": 0, "y_min": 0, "scale": 1.0}
        for p in parts:
            fpath = os.path.join(d, p.get("file", ""))
            if os.path.exists(fpath):
                p = dict(p)
                p["_path"] = fpath
                p["_facial"] = facial
                p["_transform"] = transform
                entries.append(p)
    return entries


def read_head_transform(output_dir, folder=None, meta=None):
    """The facial pass's head-crop transform {x_min, y_min, scale}.
    Looks in the pass metadata, then the pass folder, then the legacy global
    output/head_crop_transform.json. Identity when none is found.
    Facial parts map to the full image as: full = x_min + facial / scale."""
    cands = []
    if meta and meta.get("crop_transform"):
        cands.append(meta["crop_transform"])
    for path in ([os.path.join(folder, "head_crop_transform.json")] if folder else []) + \
            [os.path.join(output_dir, "head_crop_transform.json")]:
        try:
            cands.append(json.load(open(path, encoding="utf-8")))
        except Exception:
            pass
    for t in cands:
        try:
            scale = float(t.get("scale", 1.0)) or 1.0
            return {"x_min": int(t.get("x_min", 0)), "y_min": int(t.get("y_min", 0)),
                    "scale": scale}
        except Exception:
            continue
    return {"x_min": 0, "y_min": 0, "scale": 1.0}


def placement(p):
    """Where a part goes on the full image: (x0, y0, width, height, scale).
    width/height are the target size in full-image pixels; scale != 1 means the
    PNG (cut from the upscaled head crop) must be shrunk to fit."""
    t = p.get("_transform") or {"x_min": 0, "y_min": 0, "scale": 1.0}
    sc = float(t.get("scale", 1.0) or 1.0)
    if p.get("xyxy_full"):
        x0, y0, x1, y1 = p["xyxy_full"]
        return int(x0), int(y0), int(x1 - x0), int(y1 - y0), sc if p.get("_facial") else 1.0
    xyxy = p.get("xyxy") or [0, 0, 0, 0]
    if p.get("_facial"):
        w = int(round((xyxy[2] - xyxy[0] + 1) / sc))
        h = int(round((xyxy[3] - xyxy[1] + 1) / sc))
        return (int(round(t["x_min"] + xyxy[0] / sc)), int(round(t["y_min"] + xyxy[1] / sc)),
                w, h, sc)
    return int(xyxy[0]), int(xyxy[1]), int(xyxy[2] - xyxy[0] + 1), int(xyxy[3] - xyxy[1] + 1), 1.0


def _btf(entries):
    if entries and all(e.get("draw_index") is not None for e in entries):
        return sorted(entries, key=lambda e: e["draw_index"])
    return sorted(entries, key=lambda e: -float(e.get("z_order", e.get("z_rank", 0)) or 0))


def draw_order(entries, anchors=("face", "head")):
    """One back-to-front list for both passes. Facial parts go directly in
    front of the face, not on top of everything, so bangs and hats can still
    cover the eyebrows. (Same rule as autosplit_core.drawing.merge.)"""
    body = _btf([e for e in entries if not e.get("_facial")])
    facial = _btf([e for e in entries if e.get("_facial")])
    for a in anchors:
        for i, e in enumerate(body):
            if str(e.get("tag", "")).strip().lower().replace("_", " ") == a:
                return body[: i + 1] + facial + body[i + 1:]
    return body + facial
