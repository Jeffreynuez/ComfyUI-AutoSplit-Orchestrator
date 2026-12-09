"""
Auto-Split Part List (Claude)
=============================

Writes the part list for a character with a vision model: Claude looks at the
picture and writes a list, the split checks it, Claude sees the check sheet
and rewrites the lines that found nothing or the wrong thing. After a few
rounds the best list comes out as text, ready for the body orchestrator's
part_labels (or for the user to read and edit first).

This node is optional and needs an Anthropic API key:
  * the ANTHROPIC_API_KEY environment variable, or
  * a file  ComfyUI/user/autosplit/anthropic_api_key.txt  holding only the key.
The key is not an input of the node on purpose: an input's value is saved in
every workflow and in every image ComfyUI writes.

What leaves the computer: the picture (scaled down) and the check sheets, to
Anthropic's API. Each round is one API call and one split.
"""
import json
import os
import time

import numpy as np

try:
    from .autosplit_core import partlist_agent as core_agent
except ImportError:  # pragma: no cover - tests import the module flat
    from autosplit_core import partlist_agent as core_agent


def _to_rgb(t):
    return (t[0, :, :, :3].cpu().numpy() * 255).clip(0, 255).astype(np.uint8)


def key_folders():
    """Where the key file may be: ComfyUI/user/autosplit, then ComfyUI/user."""
    import folder_paths
    try:
        user = folder_paths.get_user_directory()
    except Exception:
        user = os.path.join(getattr(folder_paths, "base_path", "."), "user")
    return [os.path.join(user, "autosplit"), user]


def _check_lines(report):
    """The PART LIST CHECK block of an orchestrator report."""
    lines, on = [], False
    for ln in (report or "").splitlines():
        if ln.strip() == "PART LIST CHECK":
            on = True
        elif on and not ln.strip():
            break
        if on:
            lines.append(ln)
    return lines


class AutoSplitPartListClaude:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "depth_map": ("IMAGE",),
                "sam3_model": ("EASY_SAM3_MODEL",),
                "model": ("STRING", {
                    "default": core_agent.MODEL,
                    "tooltip": "The Claude model that looks at the picture, by its API id."}),
                "rounds": ("INT", {
                    "default": core_agent.ROUNDS, "min": 1, "max": 8,
                    "tooltip": "How many lists to try. Each round is one API call and one split (about 15 s). It stops early when every line is found."}),
                "starting_list": ("STRING", {
                    "default": "", "multiline": True,
                    "tooltip": "A part list you already wrote, to start from. Leave empty to have one written from the picture alone."}),
                "notes": ("STRING", {
                    "default": "", "multiline": True,
                    "tooltip": "Anything the model should know about this character or how you want it cut, in plain words."}),
            },
            "optional": {
                "output_directory": ("STRING", {"default": "autosplit_partlist"}),
                "run_id": ("STRING", {"default": ""}),
                "confidence_threshold": ("FLOAT", {"default": 0.30, "min": 0.0, "max": 1.0, "step": 0.01}),
                "lr_convention": (["anatomical", "viewer"], {"default": "anatomical"}),
                "character_facing": (["front", "back"], {"default": "front"}),
                "depth_near": (["bright", "dark"], {"default": "bright"}),
                "cluster_hair_front_back": ("BOOLEAN", {"default": True}),
            },
        }

    RETURN_TYPES = ("STRING", "STRING", "IMAGE")
    RETURN_NAMES = ("part_list", "report", "check_sheet")
    FUNCTION = "run"
    CATEGORY = "AutoSplit"
    OUTPUT_NODE = True

    def run(self, image, depth_map, sam3_model, model, rounds, starting_list, notes,
            output_directory="autosplit_partlist", run_id="", confidence_threshold=0.30,
            lr_convention="anatomical", character_facing="front", depth_near="bright",
            cluster_hair_front_back=True):
        import folder_paths
        from PIL import Image

        try:
            from .nodes_sam3 import AutoSplitOrchestratorSAM3
        except ImportError:  # pragma: no cover
            from nodes_sam3 import AutoSplitOrchestratorSAM3

        key = core_agent.read_key(key_folders())
        run_id = run_id or time.strftime("%Y%m%d-%H%M%S")
        rel = os.path.join(output_directory, run_id)
        work = os.path.join(folder_paths.get_output_directory(), rel)
        os.makedirs(work, exist_ok=True)
        progress = os.path.join(work, "progress.log")
        lines = []

        def log(msg):
            print("[AutoSplit-PartList] " + msg)
            lines.append(msg)
            try:    # the Krita plugin shows these lines while the node runs
                with open(progress, "a", encoding="utf-8") as f:
                    f.write(msg + "\n")
            except OSError:
                pass

        splitter = AutoSplitOrchestratorSAM3()
        sheets, folders = [], []

        def check(list_text):
            k = len(folders) + 1
            res = splitter.run_pipeline(
                image=image, depth_map=depth_map, sam3_model=sam3_model, part_labels=list_text,
                character_name="check", output_directory=rel, padding=20,
                confidence_threshold=confidence_threshold, occlusion_threshold=0.15, mask_expand_pixels=15,
                mask_blur=1, enable_inpainting=False, output_mode="alpha_mask", mask_output_mode="none",
                auto_lr_split_parts="", lr_convention=lr_convention,
                cluster_hair_front_back=cluster_hair_front_back, passthrough_parts="",
                write_metadata_sidecar=True, run_id="round_%d" % k, depth_near=depth_near,
                character_facing=character_facing, order_method="evidence")
            folder = res["ui"]["autosplit"][0]["folder"]
            folders.append(folder)
            sheets.append(res["result"][2])
            rec = {}
            try:
                with open(os.path.join(folder, "check", "part_list_check.json"), encoding="utf-8") as f:
                    rec = json.load(f)
            except (OSError, ValueError):
                pass
            sheet = Image.fromarray(_to_rgb(res["result"][2]))
            return {"rows": rec.get("rows") or [], "left_over": float((rec.get("left_over") or {}).get("share") or 0.0),
                    "report": _check_lines(res["result"][0]), "sheet": sheet}

        log("asking %s for a part list (up to %d round%s)" % (model, rounds, "" if rounds == 1 else "s"))
        out = core_agent.detect(_to_rgb(image), check,
                                lambda system, messages: core_agent.ask(key, model, system, messages),
                                rounds=rounds, start=starting_list, notes=notes, log=log)
        best = out["best"]
        spent = core_agent.cost(model, out["usage"])
        log("kept the list of round %d of %d. Tokens: %d in, %d out%s" % (
            best + 1, len(out["rounds"]), out["usage"]["input_tokens"], out["usage"]["output_tokens"],
            (", about $%.2f" % spent) if spent is not None else ""))
        with open(os.path.join(work, "part_list.txt"), "w", encoding="utf-8") as f:
            f.write(out["part_list"] + "\n")
        record = {"model": model, "best": best, "part_list": out["part_list"], "usage": out["usage"],
                  "rounds": [{"list": r["list"], "note": r["note"], "bad": r["bad"], "low": r["low"],
                              "left_over": r["left_over"], "folder": folders[i]}
                             for i, r in enumerate(out["rounds"])]}
        with open(os.path.join(work, "agent.json"), "w", encoding="utf-8") as f:
            json.dump(record, f, indent=2)
        report = "\n".join(
            lines + [""] + ["ROUND %d%s\n%s\n%s\n" % (i + 1, "  (kept)" if i == best else "", r["note"], r["list"])
                            for i, r in enumerate(out["rounds"])])
        return {"ui": {"autosplit_partlist": [{"part_list": out["part_list"], "folder": work, "best": best,
                                               "rounds": len(out["rounds"]), "body": folders[best]}]},
                "result": (out["part_list"], report, sheets[best])}


NODE_CLASS_MAPPINGS = {"AutoSplitPartListClaude": AutoSplitPartListClaude}
NODE_DISPLAY_NAME_MAPPINGS = {"AutoSplitPartListClaude": "Auto-Split Part List (Claude)"}
