"""
Klein image-edit workflows (ComfyUI API format) for the hidden-area fill
("peeling"): the same character with some front layers taken away, in the
same pose.

    python tools/klein_workflows.py full  out.json '{"image": "...", "prompt": "...", "prefix": "..."}'
    python tools/klein_workflows.py masked out.json '{"image": "...", "mask_image": "...", ...}'

  full    edits the whole picture (the scaled picture as the reference
          latent, cfg 1). Used for every peel.
  masked  edits only inside a mask (Pixaroma crop + stitch), for local fixes.

Models (Jeffrey's install), both with the Flux.2 VAE:
  flux3   FLUX 3 Klein (int8) + Qwen3-VL 4B, 16 steps. The default: it keeps
          the drawing style and follows the "no arms" instruction.
  4b      Flux.2 Klein 4B fp8 + Qwen 3 4B, 4 steps. Faster, Apache 2.0.
(Flux.2 Klein 9B was dropped: its licence does not allow commercial use.)
"""
import json
import sys

MODELS = {   # diffusion model, text encoder, CLIPLoader type, steps
    "flux3": ("flux3\\flux3-image-klein-int8-convrot.safetensors", "qwen3vl_4b_int8_convrot.safetensors",
              "flux3", 16),
    "4b": ("Flux2\\flux-2-klein-4b-fp8.safetensors", "qwen_3_4b_fp8_mixed.safetensors", "flux2", 4),
}
DEFAULT_MODEL = "flux3"
VAE = "Flux2\\flux2-vae.safetensors"


def _loaders(size):
    unet, te, clip_type, _ = MODELS[size]
    return {
        "3": {"class_type": "UNETLoader", "inputs": {"unet_name": unet, "weight_dtype": "default"}},
        "4": {"class_type": "CLIPLoader", "inputs": {"clip_name": te, "type": clip_type, "device": "default"}},
        "5": {"class_type": "VAELoader", "inputs": {"vae_name": VAE}},
    }


def edit_full(image, prompt, prefix, size=DEFAULT_MODEL, mp=1.5, seed=7, steps=None):
    steps = steps or MODELS[size][3]
    wf = _loaders(size)
    wf.update({
        "1": {"class_type": "LoadImage", "inputs": {"image": image}},
        "2": {"class_type": "ImageScaleToTotalPixels", "inputs": {"image": ["1", 0], "upscale_method": "lanczos",
                                                                   "megapixels": mp, "resolution_steps": 16}},
        "6": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["4", 0], "text": prompt}},
        "7": {"class_type": "VAEEncode", "inputs": {"pixels": ["2", 0], "vae": ["5", 0]}},
        "8": {"class_type": "ReferenceLatent", "inputs": {"conditioning": ["6", 0], "latent": ["7", 0]}},
        "9": {"class_type": "ConditioningZeroOut", "inputs": {"conditioning": ["6", 0]}},
        "10": {"class_type": "ReferenceLatent", "inputs": {"conditioning": ["9", 0], "latent": ["7", 0]}},
        "11": {"class_type": "GetImageSize", "inputs": {"image": ["2", 0]}},
        "12": {"class_type": "EmptyFlux2LatentImage", "inputs": {"width": ["11", 0], "height": ["11", 1], "batch_size": 1}},
        "13": {"class_type": "KSampler", "inputs": {"model": ["3", 0], "positive": ["8", 0], "negative": ["10", 0],
                                                    "latent_image": ["12", 0], "seed": seed, "steps": steps, "cfg": 1.0,
                                                    "sampler_name": "euler", "scheduler": "simple", "denoise": 1.0}},
        "14": {"class_type": "VAEDecode", "inputs": {"samples": ["13", 0], "vae": ["5", 0]}},
        "15": {"class_type": "SaveImage", "inputs": {"images": ["14", 0], "filename_prefix": prefix}},
    })
    return wf


def edit_masked(image, mask_image, prompt, prefix, size=DEFAULT_MODEL, target=1024, context_px=48, seed=7,
                steps=None, grow=4, blur=4, softness=12):
    steps = steps or MODELS[size][3]
    wf = _loaders(size)
    wf.update({
        "1": {"class_type": "LoadImage", "inputs": {"image": image}},
        "20": {"class_type": "LoadImageMask", "inputs": {"image": mask_image, "channel": "red"}},
        "21": {"class_type": "PixaromaInpaintCrop", "inputs": {
            "image": ["1", 0], "mask": ["20", 0], "size_mode": "keep shape (long side)", "target": target,
            "multiple": 16, "context_px": context_px, "mask_grow": grow, "mask_blur": blur,
            "softness": softness, "blend_mode": "mask", "invert_mask": False}},
        "6": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["4", 0], "text": prompt}},
        "7": {"class_type": "VAEEncode", "inputs": {"pixels": ["21", 0], "vae": ["5", 0]}},
        "8": {"class_type": "ReferenceLatent", "inputs": {"conditioning": ["6", 0], "latent": ["7", 0]}},
        "9": {"class_type": "ConditioningZeroOut", "inputs": {"conditioning": ["6", 0]}},
        "10": {"class_type": "ReferenceLatent", "inputs": {"conditioning": ["9", 0], "latent": ["7", 0]}},
        "12": {"class_type": "EmptyFlux2LatentImage", "inputs": {"width": ["21", 3], "height": ["21", 4], "batch_size": 1}},
        "13": {"class_type": "KSampler", "inputs": {"model": ["3", 0], "positive": ["8", 0], "negative": ["10", 0],
                                                    "latent_image": ["12", 0], "seed": seed, "steps": steps, "cfg": 1.0,
                                                    "sampler_name": "euler", "scheduler": "simple", "denoise": 1.0}},
        "14": {"class_type": "VAEDecode", "inputs": {"samples": ["13", 0], "vae": ["5", 0]}},
        "22": {"class_type": "PixaromaInpaintStitch", "inputs": {"image": ["14", 0], "crop_info": ["21", 2], "softness": -1,
                                                                 "blend_mode": "from crop", "color_match": "off"}},
        "15": {"class_type": "SaveImage", "inputs": {"images": ["22", 0], "filename_prefix": prefix}},
    })
    return wf


if __name__ == "__main__":
    kind, out = sys.argv[1], sys.argv[2]
    kwargs = json.loads(sys.argv[3])
    wf = edit_full(**kwargs) if kind == "full" else edit_masked(**kwargs)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(wf, f, indent=1)
    print("wrote", out)
