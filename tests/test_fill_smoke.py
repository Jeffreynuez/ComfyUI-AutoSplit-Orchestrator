"""
Smoke test for the fill node, start to finish, with a fake SAM 3 processor
and a fake edit model. Needs torch (CPU is fine); skipped when it is missing.

A clothed character whose split has no torso. The first edit comes back
unchanged (the model left the clothes on), the second is right: the node has
to notice, make the edit again, keep the second, build the torso from it and
give the picture back.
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
sys.path.insert(0, HERE)

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None


class FakeProcessor:
    """Finds, for a label, the shape the scene says the edit shows."""

    def __init__(self, shapes):
        self.shapes = shapes
        self.threshold = 0.5

    def set_image(self, pil, state=None):
        return {"backbone_out": {}}

    def reset_all_prompts(self, state):
        for k in ("masks", "scores"):
            state.pop(k, None)

    def set_confidence_threshold(self, t, state=None):
        self.threshold = t
        return state

    def set_text_prompt(self, prompt, state):
        if prompt in self.shapes:
            state["masks"] = torch.stack([torch.from_numpy(self.shapes[prompt])[None]])
            state["scores"] = torch.tensor([0.9])
        return state


def _install_fakes(outdir):
    fp = types.ModuleType("folder_paths")
    fp.get_output_directory = lambda: outdir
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


def test_fill_node_makes_a_failed_edit_again_and_builds_the_torso():
    if torch is None:
        print("torch missing - skipped")
        return
    import test_core
    out_root = tempfile.mkdtemp()
    _install_fakes(out_root)
    import nodes_fill
    from autosplit_core import checks
    from autosplit_core.parts import back_to_front, load_pass

    H, W, src, btf, edit, shapes = test_core._clothed()
    body = test_core._write_pass(os.path.join(out_root, "split", "body"), W, H, [(t, m, src) for t, m in btf])

    def tensor(rgb):
        return torch.from_numpy(rgb.astype(np.float32) / 255.0)[None]

    seeds = []

    class FakeEditor:
        def __init__(self, unet, te, vae, clip_type):
            self.args = (unet, te, vae, clip_type)

        def edit(self, image, prompt, seed=7, steps=16, megapixels=1.5):
            seeds.append((seed, steps, self.args))
            # the first try leaves the clothes on; the next one takes them off
            out = tensor(src if len(seeds) == 1 else edit)
            return out, out
    nodes_fill.KleinEditor = FakeEditor

    node = nodes_fill.AutoSplitFillKlein()
    model = {"processor": FakeProcessor(shapes), "model": None, "device": "cpu", "dtype": torch.float32}
    depth = torch.zeros((1, H, W, 3))
    args = dict(image=tensor(src), depth_map=depth, sam3_model=model, body_report="x\n  Output: %s" % body,
                edit_model="FLUX 3 Klein", flux3_model="flux3.safetensors", flux3_text_encoder="qwen3vl.safetensors",
                klein_4b="none", klein_4b_text_encoder="none", edit_vae="vae.safetensors",
                base_layer="", edit_seed=7, steps=0, megapixels=1.5, retries=1, build_torso=True)
    result = node.run(**args)
    report = result["result"][0]
    out = result["ui"]["autosplit_fill"][0]["folder"]
    work = result["ui"]["autosplit_fill"][0]["work"]

    # one model for every edit, with its own steps; the failed edit made again with the next seed
    assert all(a == ("flux3.safetensors", "qwen3vl.safetensors", "vae.safetensors", "flux3") for _, _, a in seeds)
    assert [(s, n) for s, n, _ in seeds][:2] == [(7, 16), (8, 16)], seeds
    assert "still there" in report and "made again with seed 8" in report, report
    with open(os.path.join(work, "plan.json")) as f:
        plan = json.load(f)
    base = [s for s in plan if s.get("job") == "base_body"]
    assert len(base) == 1 and base[0]["image"].endswith("base_body_try2_up.png"), base
    assert set(base[0]["parts"]) == {"left leg", "right leg", "torso"} and "torso" in base[0]["new_parts"]
    with open(os.path.join(work, "checks.json")) as f:
        chk = json.load(f)
    assert chk["edit_model"] == "FLUX 3 Klein" and len(chk["edits"][0]["attempts"]) == 2
    # the filled pass: a torso under the clothes, and the picture given back
    with open(os.path.join(out, "parts_metadata.json")) as f:
        meta = json.load(f)
    assert meta["fill"]["built_parts"] == ["torso"], meta["fill"]
    parts = load_pass(out)
    res = checks.rest_pose(back_to_front(parts), src)
    assert res["differs_px"] == 0 and res["missing_px"] == 0, res
    torso = next(p for p in parts if p.tag == "torso")
    assert torso.alpha[60:250, 20:140].min() == 255                 # whole under tunic, belt and shorts
    assert result["result"][1].shape[0] == 1                        # the preview sheet

    # Flux.2 Klein 4B on request: its own files, text encoder type and steps
    seeds.clear()
    args.update(edit_model="Flux.2 Klein 4B", klein_4b="k4b.safetensors", klein_4b_text_encoder="qwen3.safetensors",
                retries=0)
    result = node.run(**args)
    assert seeds[0] == (7, 4, ("k4b.safetensors", "qwen3.safetensors", "vae.safetensors", "flux2")), seeds[0]
    # with no second try the edit that left the clothes on is all there is: nothing of it is
    # merged (it would paint the tunic into the body), no torso is built, the picture still comes back
    assert "left out of the merge" in result["result"][0]
    with open(os.path.join(out, "parts_metadata.json")) as f:
        meta = json.load(f)
    assert meta["fill"]["built_parts"] == [] and meta["fill"]["rest_pose"]["differs_px"] == 0
    assert not any(p.get("fill", {}).get("added_px") for p in meta["parts"] if p["tag"].endswith("leg"))
    # the model that was picked has to have its files picked too
    args.update(klein_4b="none")
    try:
        node.run(**args)
    except RuntimeError as e:
        assert "Flux.2 Klein 4B" in str(e) and "not chosen" in str(e)
    else:
        raise AssertionError("no error for a model whose file is not chosen")


if __name__ == "__main__":
    test_fill_node_makes_a_failed_edit_again_and_builds_the_torso()
    print("fill smoke test passed")
