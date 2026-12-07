"""
Auto-Split Fill (Klein peels) -- the hidden-area fill as one ComfyUI node.

Runs after the SAM 3 orchestrator(s). From the body pass (and the facial pass,
when connected) it plans the "peels" with no per-character prompts
(autosplit_core/peel.py), makes each one with an image-edit model inside this
node (a full-picture edit that takes the front layers away in the same pose),
splits every peel with the same SAM 3 orchestrator, checks it against the
split it was planned from (autosplit_core/peelcheck.py: an edit that redrew
the part, left the layer on or moved the pose is made again with another
seed, and a part the edit did not show is left out), and merges the peeled
shapes plus the rigging-convention rules (underlaps, back panels, deep-shadow
backs, skin under the face; autosplit_core/rigfill.py) into a new pass:

    <body pass>_filled/   parts_metadata.json + one PNG per part (and new
                          parts: "jacket back", a torso or a bare forearm
                          when the split had none, pieces no label asked for)
    <body pass>_fill/     the edited pictures and their splits (for checking)

Wire `report` from the body orchestrator into `body_report` (and the facial
orchestrator's into `face_report`) so this node runs after them and finds
their folders. It belongs in a bypassable group above the split.

Edit models (one is used for every edit of a run, chosen on the node):
  FLUX 3 Klein      flux3-image-klein + Qwen3-VL 4B, 16 steps. The default:
                    it keeps the drawing style and follows the instructions
                    Flux.2 Klein 4B ignores (taking arms away from in front
                    of a jacket).
  Flux.2 Klein 4B   flux-2-klein-4b + Qwen 3 4B, 4 steps. Faster, Apache 2.0.
Both use the Flux.2 VAE.
"""
import json
import math
import os
import re
import time

import numpy as np

try:
    from .autosplit_core import facerig, ownership, peel, peelcheck, rigfill
    from .autosplit_core.fillmerge import merge
    from .autosplit_core.parts import back_to_front, exploded, load_pass
except ImportError:  # pragma: no cover - loaded outside the package (tests)
    from autosplit_core import facerig, ownership, peel, peelcheck, rigfill
    from autosplit_core.fillmerge import merge
    from autosplit_core.parts import back_to_front, exploded, load_pass

# the edit models: name on the node -> how it is loaded and sampled
EDIT_MODELS = {
    "FLUX 3 Klein": {"clip_type": "flux3", "steps": 16},
    "Flux.2 Klein 4B": {"clip_type": "flux2", "steps": 4},
}


def _pick(options, *keys):
    """The first option whose lower-case name holds every key."""
    for o in options:
        if all(k in o.lower() for k in keys):
            return o
    return None


def run_dir_from_report(report):
    """The orchestrator report ends with '  Output: <folder>'."""
    if not report:
        return None
    m = re.findall(r"^\s*Output:\s*(.+?)\s*$", report, flags=re.M)
    return m[-1] if m else None


def _has_alpha_parts(folder):
    """True when the pass's part PNGs carry their shape in the alpha channel
    (output_mode alpha_mask), False when they are opaque rectangles
    (solid_background), None when the pass saved no parts."""
    from PIL import Image
    with open(os.path.join(folder, "parts_metadata.json"), encoding="utf-8") as f:
        meta = json.load(f)
    entries = meta if isinstance(meta, list) else meta.get("parts", [])
    seen = False
    for e in entries[:6]:
        fp = os.path.join(folder, e.get("file", ""))
        if os.path.isfile(fp):
            seen = True
            im = Image.open(fp)
            if im.mode in ("RGBA", "LA") and np.asarray(im.convert("RGBA"))[..., 3].min() < 128:
                return True
    return False if seen else None


def opaque_passes(runs):
    """Names of the passes (runs[0] body, runs[1] facial) whose parts were
    saved without transparency, so the fill cannot read their shapes."""
    names = ("body", "facial")
    return [names[min(i, 1)] for i, d in enumerate(runs) if _has_alpha_parts(d) is False]


def _contact_sheet(view, thumbs, silhouette, height=1024, pad=0.08):
    """The exploded view and the edits side by side, cropped to the
    character (padded for the parts pushed outward), `height` tall."""
    from PIL import Image
    H, W = silhouette.shape
    ys, xs = np.nonzero(silhouette)
    if len(xs):
        px, py = int(pad * W), int(pad * H)
        box = (max(0, xs.min() - px), max(0, ys.min() - py), min(W, xs.max() + px), min(H, ys.max() + py))
    else:
        box = (0, 0, W, H)
    tiles = [view.crop(box)]
    for t in thumbs:
        im = Image.fromarray(t)
        sx, sy = im.width / float(W), im.height / float(H)
        tiles.append(im.crop((int(box[0] * sx), int(box[1] * sy), int(box[2] * sx), int(box[3] * sy))))
    tiles = [t.resize((max(1, round(t.width * height / t.height)), height), Image.LANCZOS) for t in tiles]
    sheet = Image.new("RGB", (sum(t.width for t in tiles) + 8 * (len(tiles) - 1), height), (40, 40, 40))
    x = 0
    for t in tiles:
        sheet.paste(t, (x, 0))
        x += t.width + 8
    return np.asarray(sheet)


def _to_tensor(rgb):
    import torch
    return torch.from_numpy(rgb.astype(np.float32) / 255.0)[None]


def _to_rgb(t):
    return (t[0, :, :, :3].clamp(0, 1).cpu().numpy() * 255.0).round().astype(np.uint8)


class KleinEditor:
    """Full-picture edits with FLUX 3 Klein or Flux.2 Klein (the edit_full
    graph of tools/klein_workflows.py: the scaled picture as the reference
    latent, cfg 1, euler/simple). The two models differ only in their files,
    the text encoder type and the number of steps; they are loaded on the
    first edit."""

    def __init__(self, unet_name, text_encoder_name, vae_name, clip_type="flux3"):
        self.names = (unet_name, text_encoder_name, vae_name)
        self.clip_type = clip_type
        self.loaded = None

    def _load(self):
        import nodes
        if self.loaded is None:
            unet_name, te_name, vae_name = self.names
            model = nodes.UNETLoader().load_unet(unet_name, "default")[0]
            clip = nodes.CLIPLoader().load_clip(te_name, type=self.clip_type, device="default")[0]
            vae = nodes.VAELoader().load_vae(vae_name)[0]
            self.loaded = (model, clip, vae)
        return self.loaded

    def edit(self, image, prompt, seed=7, steps=16, megapixels=1.5):
        """image: IMAGE tensor [1, H, W, C]. Returns (edit at working size,
        edit scaled back to the picture's size)."""
        import comfy.utils
        import node_helpers
        import nodes

        model, clip, vae = self._load()
        H, W = image.shape[1], image.shape[2]
        s = math.sqrt(megapixels * 1024 * 1024 / (W * H))
        w, h = max(16, round(W * s / 16) * 16), max(16, round(H * s / 16) * 16)
        small = comfy.utils.common_upscale(image.movedim(-1, 1), w, h, "lanczos", "disabled").movedim(1, -1)
        cond = clip.encode_from_tokens_scheduled(clip.tokenize(prompt))
        latent = vae.encode(small[:, :, :, :3])
        pos = node_helpers.conditioning_set_values(cond, {"reference_latents": [latent]}, append=True)
        neg = nodes.ConditioningZeroOut().zero_out(cond)[0]
        neg = node_helpers.conditioning_set_values(neg, {"reference_latents": [latent]}, append=True)
        out = nodes.common_ksampler(model, seed, steps, 1.0, "euler", "simple", pos, neg,
                                    {"samples": latent * 0.0}, denoise=1.0)[0]
        img = vae.decode(out["samples"])
        if len(img.shape) == 5:
            img = img.reshape(-1, img.shape[-3], img.shape[-2], img.shape[-1])
        up = comfy.utils.common_upscale(img.movedim(-1, 1), W, H, "lanczos", "disabled").movedim(1, -1)
        return img, up


def peel_shapes(run, W, H):
    """{label: HxW bool} of a peel's split; {} when the split found nothing."""
    if not os.path.isfile(os.path.join(run, "parts_metadata.json")):
        return {}
    shapes = {}
    for p in load_pass(run, facial=False):
        shapes.setdefault(p.tag, np.zeros((H, W), bool))
        shapes[p.tag] |= p.full_mask(W, H)
    return shapes


def choose_attempts(attempts):
    """Per target, the attempt that showed it best.

    attempts  [(image path, run folder, peelcheck result)] in the order made
    Returns [(image, run, {tag: [labels]})]: one merge step per attempt that
    is the best for at least one target (a target no attempt showed is in
    none), earliest attempt first on a tie."""
    best = {}
    for k, (_, _, res) in enumerate(attempts):
        for tag, r in res["targets"].items():
            if r["ok"] and (tag not in best or r["quality"] > attempts[best[tag]][2]["targets"][tag]["quality"]):
                best[tag] = k
    steps = []
    for k, (image, run, res) in enumerate(attempts):
        parts = {t: res["targets"][t]["labels"] for t in res["targets"] if best.get(t) == k}
        if parts:
            steps.append((image, run, parts))
    return steps


def settled(attempts):
    """True when no further attempt is worth making: every target has an
    attempt that shows it without a complaint."""
    tags = attempts[0][2]["targets"].keys()
    return all(any(res["targets"][t]["ok"] and not res["targets"][t]["redo"] and not res["moved"]
                   for _, _, res in attempts) for t in tags)


class AutoSplitFillKlein:
    """Hidden-area fill for an Auto-Split run: checked peels + rigging rules."""

    @classmethod
    def INPUT_TYPES(cls):
        import folder_paths
        dm = folder_paths.get_filename_list("diffusion_models")
        te = folder_paths.get_filename_list("text_encoders")
        va = folder_paths.get_filename_list("vae")
        f3 = _pick(dm, "flux3", "klein") or "none"
        t3 = (_pick(te, "qwen3vl", "4b", "int8") or _pick(te, "qwen3vl", "4b") or "none")
        d4 = _pick(dm, "klein", "4b") or "none"
        t4 = _pick(te, "qwen_3_4b") or _pick(te, "qwen", "4b") or "none"
        vf = _pick(va, "flux2") or (va[0] if va else "")
        names = list(EDIT_MODELS)
        return {
            "required": {
                "image": ("IMAGE", {"tooltip": "The same picture the orchestrator split."}),
                "depth_map": ("IMAGE", {"tooltip": "The same depth map the body orchestrator used."}),
                "sam3_model": ("EASY_SAM3_MODEL",),
                "body_report": ("STRING", {"forceInput": True,
                                           "tooltip": "'report' from the body orchestrator."}),
                "edit_model": (names, {"default": names[0] if f3 != "none" or d4 == "none" else names[1],
                                       "tooltip": "The model that makes every edit of this run."}),
                "flux3_model": (["none"] + dm, {"default": f3, "tooltip": "FLUX 3 Klein (diffusion_models)."}),
                "flux3_text_encoder": (["none"] + te, {"default": t3,
                                                       "tooltip": "Qwen3-VL 4B, the FLUX 3 Klein text encoder."}),
                "klein_4b": (["none"] + dm, {"default": d4, "tooltip": "Flux.2 Klein 4B (diffusion_models)."}),
                "klein_4b_text_encoder": (["none"] + te, {"default": t4,
                                                          "tooltip": "Qwen 3 4B, the Flux.2 Klein 4B text encoder."}),
                "edit_vae": (va, {"default": vf, "tooltip": "The Flux.2 VAE (both models use it)."}),
                "base_layer": ("STRING", {"default": peel.BASE_LAYER,
                                          "tooltip": "What the base body wears (the rig's convention)."}),
                "edit_seed": ("INT", {"default": 7, "min": 0, "max": 2 ** 31 - 1,
                                      "tooltip": "Seed for every edit (kept fixed so a run repeats)."}),
                "steps": ("INT", {"default": 0, "min": 0, "max": 50,
                                  "tooltip": "0 = the model's own: 16 for FLUX 3 Klein, 4 for Flux.2 Klein 4B."}),
                "megapixels": ("FLOAT", {"default": 1.5, "min": 0.5, "max": 4.0, "step": 0.1,
                                         "tooltip": "Working size of the edits; they are scaled back."}),
                "retries": ("INT", {"default": 1, "min": 0, "max": 4,
                                    "tooltip": "How often an edit that fails its checks (part redrawn, layer "
                                               "still on, pose moved, part not found) is made again with "
                                               "the next seed; in other words too when a layer stayed on "
                                               "(the character in nothing but that garment, or the plain "
                                               "'remove X'). The best attempt per part is used."}),
                "build_torso": ("BOOLEAN", {"default": True,
                                            "tooltip": "Build the body parts the split has none of from "
                                                       "the base-body edit: a torso (the visible neck and "
                                                       "chest, continued under the clothes) and the bare "
                                                       "forearm under a bracer."}),
            },
            "optional": {
                "face_report": ("STRING", {"forceInput": True,
                                           "tooltip": "'report' from the facial orchestrator."}),
                "back_panels": ("STRING", {"default": "auto",
                                           "tooltip": "Which garments get a back panel behind the body (the "
                                                      "inside of a skirt or a jacket, seen when it swings): "
                                                      "auto = every garment that wraps round the body, none, "
                                                      "or the part names that get one, separated by commas."}),
            },
        }

    RETURN_TYPES = ("STRING", "IMAGE")
    RETURN_NAMES = ("report", "preview")
    FUNCTION = "run"
    CATEGORY = "2D Character Split"
    OUTPUT_NODE = True

    def run(self, image, depth_map, sam3_model, body_report, edit_model, flux3_model, flux3_text_encoder,
            klein_4b, klein_4b_text_encoder, edit_vae, base_layer, edit_seed, steps, megapixels,
            retries=1, build_torso=True, face_report=None, back_panels="auto"):
        import folder_paths
        from comfy.utils import ProgressBar
        from PIL import Image

        try:
            from .nodes_sam3 import AutoSplitOrchestratorSAM3
        except ImportError:  # pragma: no cover
            from nodes_sam3 import AutoSplitOrchestratorSAM3

        t0 = time.time()
        lines = []

        def log(msg):
            print("[AutoSplit-Fill] " + msg)
            lines.append(msg)

        if edit_model not in EDIT_MODELS:
            raise RuntimeError("Auto-Split Fill: unknown edit_model %r (choose one of: %s)"
                               % (edit_model, ", ".join(EDIT_MODELS)))
        spec = EDIT_MODELS[edit_model]
        unet_name, te_name = ((flux3_model, flux3_text_encoder) if spec["clip_type"] == "flux3"
                              else (klein_4b, klein_4b_text_encoder))
        if "none" in (unet_name, te_name) or not unet_name or not te_name:
            raise RuntimeError(
                "Auto-Split Fill: edit_model is '%s' but its %s is not chosen on the node. Pick the files "
                "for %s, or switch edit_model." % (
                    edit_model, "model" if unet_name in ("none", "") else "text encoder", edit_model))
        n_steps = int(steps) or spec["steps"]

        body_dir = run_dir_from_report(body_report)
        if not body_dir or not os.path.isfile(os.path.join(body_dir, "parts_metadata.json")):
            raise RuntimeError("Auto-Split Fill: no body pass found in body_report (connect the body "
                               "orchestrator's 'report' output). Got: %r" % body_dir)
        face_dir = run_dir_from_report(face_report)
        runs = [body_dir] + ([face_dir] if face_dir and os.path.isfile(
            os.path.join(face_dir, "parts_metadata.json")) else [])
        with open(os.path.join(body_dir, "parts_metadata.json"), encoding="utf-8") as f:
            body_meta = json.load(f)

        opaque = opaque_passes(runs)
        if opaque:
            raise RuntimeError(
                "Auto-Split Fill needs parts cut out with transparency: set output_mode to "
                "'alpha_mask' on the %s orchestrator%s (this run saved %s on a solid background) "
                "and run again." % (" and ".join(opaque), "s" if len(opaque) > 1 else "",
                                    "both passes" if len(opaque) > 1 else "its parts"))
        src = _to_rgb(image)
        H, W = src.shape[:2]
        if len(runs) > 1:
            # a facial pass that names an eye's white and its lids is made into
            # a face rig first (whole eyeballs and irises, lids, lips and nose
            # with their skin, the mouth's inside, teeth); the rest of the fill
            # then works with that face
            rigged = face_dir.rstrip("/\\") + "_filled"
            if facerig.rig_pass(face_dir, body_dir, src, rigged, log=log):
                runs[1] = rigged
        jobs = peel.plan_runs(runs, src, base_layer=base_layer or peel.BASE_LAYER, build_torso=build_torso,
                              back_panels=back_panels)
        edits = [j for j in jobs if not peel.is_rule(j)]
        rules = [j for j in jobs if peel.is_rule(j)]
        log("body pass: %s" % body_dir)
        log("planned %d edits + %d rules; edits by %s, %d steps, up to %d attempt%s each" % (
            len(edits), len(rules), edit_model, n_steps, retries + 1, "" if retries == 0 else "s"))

        # the split the edits are checked against
        split = []
        for r in runs:
            split += load_pass(r)
        btf = [(p.tag, p.full_mask(W, H)) for p in back_to_front(split)]
        owner, _ = ownership.owner_map(btf)
        silhouette = rigfill.picture_silhouette(src)

        work = body_dir.rstrip("/\\") + "_fill"
        out = body_dir.rstrip("/\\") + "_filled"
        os.makedirs(work, exist_ok=True)
        out_root = folder_paths.get_output_directory()
        work_rel = os.path.relpath(work, out_root)

        editor = KleinEditor(unet_name, te_name, edit_vae, spec["clip_type"])
        splitter = AutoSplitOrchestratorSAM3()
        pbar = ProgressBar(max(1, len(edits)) + 1)
        plan, thumbs, checked = [], [], []
        for j in edits:
            attempts = []
            ways, way = peel.variants(j), 0
            for k in range(int(retries) + 1):
                t = time.time()
                name = j["name"] if k == 0 else "%s_try%d" % (j["name"], k + 1)
                ja = ways[way]
                text = ja["prompt"]
                small, up = editor.edit(image, text, seed=edit_seed + k, steps=n_steps,
                                        megapixels=megapixels)
                up_rgb = _to_rgb(up)
                img_path = os.path.join(work, name + "_up.png")
                Image.fromarray(up_rgb).save(img_path)
                Image.fromarray(_to_rgb(small)).save(os.path.join(work, name + "_edit.png"))
                run_folder = os.path.join(work, name)
                try:
                    splitter.run_pipeline(
                        image=up, depth_map=depth_map, sam3_model=sam3_model,
                        part_labels="\n".join(j["sam_labels"]), character_name=name,
                        output_directory=work_rel, padding=20, confidence_threshold=0.3,
                        occlusion_threshold=0.15, mask_expand_pixels=15, mask_blur=1,
                        enable_inpainting=False, output_mode="alpha_mask", mask_output_mode="none",
                        auto_lr_split_parts="", lr_convention=body_meta.get("lr_convention", "anatomical"),
                        cluster_hair_front_back=False, passthrough_parts="", write_metadata_sidecar=True,
                        run_id=name, depth_near=body_meta.get("depth_near", "bright"),
                        character_facing=body_meta.get("character_facing", "front"), order_method="evidence",
                        list_check=False)
                    shapes = peel_shapes(run_folder, W, H)
                except Exception as e:  # a split that fails is an edit that showed nothing
                    log("%-22s the split of this edit failed (%s)" % (name, e))
                    shapes = {}
                res = peelcheck.check(ja, btf, owner, src, up_rgb, shapes, silhouette,
                                      new_parts=j.get("new_parts", {}))
                res["asked"] = text
                attempts.append((img_path, run_folder, res))
                log("%-22s seed %d  %4.0fs  %s" % (name, edit_seed + k, time.time() - t, text[:90]))
                for line in peelcheck.summary(res):
                    log(line)
                if settled(attempts):
                    break
                if k < retries:
                    # a layer left on: asked for in the job's other words; a part redrawn: in the same
                    if len(ways) > 1 and peelcheck.left_on(res):
                        way = 1 - way
                        log("    -> made again with seed %d, in other words" % (edit_seed + k + 1))
                    else:
                        log("    -> made again with seed %d" % (edit_seed + k + 1))
            used = choose_attempts(attempts)
            kept = {t for _, _, parts in used for t in parts}
            for t in j["parts"]:
                if t not in kept:
                    log("    '%s' is left out of the merge: no attempt showed it" % t)
            for img_path, run_folder, parts in used:
                res = next(a[2] for a in attempts if a[0] == img_path)
                plan.append(peel.peel_step(j, img_path, run_folder, parts,
                                           kept=peelcheck.kept_layers(res, parts)))
            thumbs.append(np.asarray(Image.open((used[0] if used else attempts[0])[0]).convert("RGB")))
            checked.append({"job": j["name"], "attempts": [
                {"image": os.path.basename(a[0]), "pose": a[2]["pose"], "score": round(a[2]["score"], 3),
                 "problems": a[2]["problems"], "asked": a[2].get("asked")} for a in attempts],
                "used": {t: os.path.basename(i) for i, _, parts in used for t in parts}})
            pbar.update(1)
        plan += rules
        with open(os.path.join(work, "plan.json"), "w", encoding="utf-8") as f:
            json.dump(plan, f, indent=1)
        with open(os.path.join(work, "checks.json"), "w", encoding="utf-8") as f:
            json.dump({"edit_model": edit_model, "steps": n_steps, "seed": edit_seed, "edits": checked}, f, indent=1)

        merge(runs, src, plan, out, plan_name="plan.json", log=log, depth=depth_map)
        pbar.update(1)
        log("done in %.0fs" % (time.time() - t0))
        log("  Output: %s" % out)
        if len(runs) > 1 and runs[1] != face_dir:
            log("  Face:   %s" % runs[1])

        # preview: the filled split pulled apart, beside the edits, all cropped
        # to the character
        filled = load_pass(out) + ([p for p in load_pass(runs[1])] if len(runs) > 1 else [])
        view = exploded(back_to_front(filled), W, H, 0.12).convert("RGB")
        sheet = _contact_sheet(view, thumbs, silhouette)
        report = "\n".join(lines)
        # "face": the facial pass that goes with the filled body: the face rig when
        # one was built ("face_rig"), else the facial pass as it was found, else None
        return {"ui": {"autosplit_fill": [{"folder": out, "work": work,
                                           "face": runs[1] if len(runs) > 1 else None,
                                           "face_rig": len(runs) > 1 and runs[1] != face_dir}]},
                "result": (report, _to_tensor(sheet))}


NODE_CLASS_MAPPINGS = {"AutoSplitFillKlein": AutoSplitFillKlein}
NODE_DISPLAY_NAME_MAPPINGS = {"AutoSplitFillKlein": "Auto-Split Fill (Klein peels)"}
