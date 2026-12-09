# 2D AutoSplit Studio

Turn a flat 2D character illustration into named, z-ordered, anatomically labeled part PNGs and a Spine 4.3 project, with one click in Krita.

Before a rigger can start rigging, someone has to cut the character up: separate the arms from the torso, the hair from the face, the irises from the eyes, name every piece, and stack them in the right draw order. On a detailed character that is roughly **two hours of manual work in Photoshop**. This does the cut in one click and hands the result back three ways: as named layers inside Krita, as part PNGs on disk, and as a Spine project you can import and start rigging.

Built by [Jeffrey R. De La Nuez](https://jrdelanuez.com), a technical artist with 10+ years of production character rigging in Spine 2D. The problem is one I hit on every single character I have ever rigged.

![Exploded view of the tool's cut (top) and the hand-cut production rig (bottom)](docs/wiggle_salena.jpg)

*Top: the tool's cut of Salena, at rest and pulled apart. Bottom: the hand-cut production rig of the same character. At rest the two match. Pulled apart, the hand-cut parts carry painted-in hidden regions (the legs continue under the skirt, the torso under the jacket) and the tool's parts do not yet. That gap is the next milestone; see [Limitations](#limitations).*

---

## How good is it

Every change is measured against a real production rig: the layered PSD of the character above, cut by hand, used as ground truth (`tools/evaluate.py`). 27 parts, 17 body and 9 facial plus the sash.

| | Before Phase 1 | Now |
|---|---|---|
| Parts found | 26 of 27 | **27 of 27** |
| Mean mask IoU | 0.69 | **0.75** |
| Boundary F-score (3 px) | 0.71 | **0.76** |
| Left/right named correctly | 94% | **100%** |
| Draw order, overlapping pairs correct | 76% | **89%** |
| Draw order, weighted by overlap area | 64% | **97%** |

Exported to Spine and reassembled from the JSON alone, the parts land where they were cut from: mean colour error 0.07 / 255 against the source picture, with no manual nudging.

The parts that still score low swallow a neighbour. SAM 3's "jacket" includes both sleeves, which a rig keeps on the arm parts; "skirt" includes the sash lying on top of it; "face" keeps the eyelids, which this rig cuts as layers of their own. Most of the draw-order misses that remain are small contact areas (feet against legs, a lock of hair against a sleeve), plus one large one: the far arm is drawn in front of the torso.

---

## What it does

**The pipeline** (ComfyUI, custom nodes in this repo)

1. **Depth.** Depth Anything V2 estimates which parts of the picture are closer to the viewer.
2. **Body pass.** SAM 3 text-grounded segmentation, one text label per part. The picture is encoded once and every phrasing reuses it, every instance SAM 3 finds is kept, and a label that finds nothing gets one retry at a lower confidence (flagged `low_confidence` in the metadata, and refused if it only repeats a part already found).
3. **Left and right from geometry.** For "left arm" / "right arm" the instances from both labels are pooled and the sides are assigned by position, anatomically by default (the character's own left, which sits on the viewer's right). Back views flip it. SAM 3 alone is unreliable about "left".
   **One part from several labels.** A rigger's part is often several things a text prompt finds one at a time. A group line in the part list joins them: `waist wrap = red sash + leather belt`, `left leg armor = left leg armor + left knee wrap`. Each label on the right is found on its own (left/right pairs included) and the pieces become one part under the name on the left; a piece after ` - ` is cut away (`dress = loincloth + braided border - tan skirt`, when the prompt that finds the dress's front panel also takes the skirt under it). The report and `parts_metadata.json` say which pieces were found, and the fill splits its edits with the same lines. Each piece is taken on its own terms: noise is judged within the label that found it, so a tassel the braids' prompt found is kept even though it is a speck next to the whole dress. A cut leaves no rim: two masks never follow the same edge to the pixel, so the thin line the subtraction would leave along that edge (the skirt's fur hem, as a string in the dress) is dropped and goes back to the part it belongs to. A cut does not take what is the part's own either: the prompt for the skirt's cloth also takes streaks of the cream panel lying on it, and each separate patch both masks cover stays with the part when it is made of the part's colours and not of the cut's. And a hole filled in the part afterwards never gives back what a cut took. **Checking the part list.** The part list is the one thing the tool cannot write for you, and a wrong label is where a split goes wrong. The split's third output, `part_list_check`, is a sheet with one tile per line of the list: the picture with what the label found lit up, its score, and a verdict, which the report repeats as text (`ok`; `low`: found only at low confidence; `same`: the same pixels as another part, so one of the two labels is wrong; `none`: nothing found, try another word). A last tile lights up what no label found: the things the list has no line for yet. Run the split alone (bypass the fill), read the sheet, fix the list, and fill when every line is right. When a grouped part comes out wrong, turn on `save_group_pieces`: the split then also writes what every label found on its own, as a black and white mask in a `pieces` folder next to the parts.
4. **Hair** splits into `hair_front` and `hair_back` by connected pieces, or by depth when it comes back as one piece.
5. **Mask cleanup.** Morphological close, enclosed holes filled, stray islands dropped.
6. **Draw order from evidence.** For every overlapping pair: whose colours fill the shared pixels, whether one part encloses the other, and which side the depth map says is nearer at the contact. The usual rigger stacking (eyes over face, hair behind, and so on) only breaks ties. Contradictions are resolved without cycles.
7. **Facial detail.** The head is cropped and upscaled 2x, a second pass finds eyes, irises, eyebrows, nose and lips, and their positions are mapped back to the full picture. Facial parts slot in directly in front of the face, not on top of everything.
8. **Output.** Each run writes to its own folder, `<output_directory>/<run_id>/`, with part PNGs and `parts_metadata.json` (schema 2: full-image boxes, draw index, flags, what each part is in front of, and why).

**In Krita**, the docker holds the character's part list. **Check part list** runs the split alone (about 15 seconds) and lists a verdict for every line; clicking a line shows on the canvas what its label found, and the first row shows what no line found. **Split and fill** runs the whole workflow on a background thread and brings the filled parts in as named layers in draw order, the face rig in its own group directly in front of the face. **Export to Spine** writes a Spine 4.3.22 skeleton from those parts: root bone, one slot and region attachment per part, default skin, the same draw order.

A worked example is committed in [`examples/salena/`](examples/salena/): the 27 part PNGs and the Spine JSON from the run measured above.

---

## Repo contents

| Path | What it is |
|---|---|
| `ComfyUI-AutoSplit-Orchestrator/` | The custom ComfyUI nodes: `AutoSplitOrchestratorSAM3` (the main orchestrator), `HeadCropUpscale`, `AutoSplitFillKlein` (the hidden-area fill), `AsymmetricMaskExpand`, `SplitLeftRight`, and the legacy SAM 2 orchestrator. |
| `ComfyUI-AutoSplit-Orchestrator/autosplit_core/` | The logic the nodes use, free of ComfyUI so it can be tested on its own: mask cleanup, left/right assignment, evidence-based draw order, facial merge, pixel ownership (`ownership.py`, `gaps.py`, `extras.py`), fill planning (`peel.py`), rigging rules (`rigfill.py`), the fill merge (`fillmerge.py`) and the rest-pose check (`checks.py`). |
| `krita_plugin/autosplit_studio/` | The Krita plugin: a docker with the part list, **Auto-detect parts**, **Check part list**, **Edit shape**, **Split and fill**, **Export to Spine** and **Generate Skin**. Standard library and Krita's own Qt only, so it runs in Krita's bundled Python with nothing to install. `highlight.py` draws a line's find on the canvas; `picture.py` looks at the picture before it is sent (an empty one is not sent, one with no background gets a plain page). |
| `krita_plugin/autosplit_studio/comfy_client.py` | The ComfyUI client every entry point shares: upload, put the part list in, queue with a run id, wait, read the check and the run's parts, place them, order them. |
| `2D_Character_AutoSplit_SAM3.json` | The ComfyUI workflow in API format. |
| `2D_Character_AutoSplit_Rig.json` | The whole process in one workflow (API format): body split, head crop, facial split with the face-rig list, hidden-area fill and face rig. Its body list is a starter: the body's own parts, with a line to add for each thing the character wears. |
| `2D_Character_AutoSplit_PartList_Claude.json` | Optional: Claude writes the part list (look, check, fix). Needs an Anthropic API key; see "Auto-detect parts". |
| `comfy_autosplit_test.py` | Runs a split from a terminal, without Krita. |
| `spine_export.py` | Writes a Spine project from a run (`--run-id`, or `--body` / `--face` folders). |
| `tools/` | Ground truth from a layered PSD (`gt_from_psd.py`) or from a Spine rig (`spine_pose.js`, `gt_from_spine.py`), scoring (`evaluate.py`, `part_diff.py`), the exploded-view sheet above (`wiggle.py`), the fill from a terminal (`run_fill.py`, `peel_plan.py`, `peel_merge.py`), the rest-pose check (`rest_check.py`), adding the fill group to a workflow (`add_fill_group.py`), offline re-ordering of old runs (`reorder_run.py`), and `link_dev_install.cmd`. |
| `tests/` | Unit tests for `autosplit_core` and a smoke test of the node with a fake SAM 3. |
| `examples/salena/` | Sample output: part PNGs and the Spine skeleton JSON. |
| `restyle_test.py`, `Flux_Klein_Krita_Inpaint.json`, `NovaAnimeXL_Krita_Inpaint.json` | The restyle path behind **Generate Skin**. Being rebuilt; see Limitations. |

---

## Requirements

- **ComfyUI** running locally on port `8188` (tested on 0.38)
- ComfyUI custom nodes: [`comfyui-easy-sam3`](https://github.com/yolain/ComfyUI-Easy-Sam3) (SAM 3 loader) and `comfyui_controlnet_aux` (Depth Anything V2). The workflow's report display uses `ComfyUI-Easy-Use`, which is optional.
- **Krita 5.x** for the plugin (optional; the terminal driver works without it)
- **Spine 4.3+** to import the exported skeleton (tested against 4.3.22)
- Python: the plugin and `comfy_autosplit_test.py` need only the standard library. `spine_export.py` needs Pillow. The scripts in `tools/` need `pip install -r tools/requirements.txt`.

## Setup

1. Put the node package and the plugin where ComfyUI and Krita look for them. On Windows, the simplest way is to close ComfyUI and Krita and run

   ```
   tools\link_dev_install.cmd
   ```

   It links `ComfyUI\custom_nodes\ComfyUI-AutoSplit-Orchestrator` and Krita's `pykrita\autosplit_studio` to this repo with directory junctions (no admin rights needed), moving any older copies to a dated backup folder first. `tools\link_dev_install.cmd unlink` removes the links. It finds ComfyUI through `AUTOSPLIT_COMFY_ROOT`, or the Easy-Install layout beside the repo.

   Elsewhere, copy (or symlink) `ComfyUI-AutoSplit-Orchestrator/` into `ComfyUI/custom_nodes/`, and `krita_plugin/autosplit_studio/` plus `autosplit_studio.desktop` into Krita's `pykrita` folder.
2. Restart ComfyUI. To look at the graph, drag `2D_Character_AutoSplit_SAM3.json` onto the ComfyUI canvas.
3. In Krita, enable **AutoSplit Studio** in the Python Plugin Manager and restart Krita.
4. If ComfyUI is not in the default place, set the environment variables below. No source edits are needed.

### Configuration

| Variable | What it sets | Default |
|---|---|---|
| `AUTOSPLIT_PROJECT` | This repo's folder | found from the plugin's real location (follows the junction) |
| `AUTOSPLIT_COMFY_ROOT` | Your ComfyUI install root | `<repo>/../AI Work/ComfyUI-Easy-Install/ComfyUI`, then `<repo>/../ComfyUI-Easy-Install/ComfyUI` |
| `AUTOSPLIT_COMFY_URL` | ComfyUI server address | `http://127.0.0.1:8188` |
| `AUTOSPLIT_COMFY_OUTPUT` | ComfyUI output folder | `<COMFY_ROOT>/output` |
| `AUTOSPLIT_WORKFLOW` | Workflow the plugin runs | `<project>/2D_Character_AutoSplit_Rig.json` |
| `AUTOSPLIT_INPUT` | Image for the terminal driver | `<project>/input/character.png` |
| `AUTOSPLIT_OUT` | Where Spine output is written | `<project>/spine_export` (not committed) |
| `AUTOSPLIT_CHARACTER` | Skeleton name for `spine_export.py` | `character` |

## Use

Open a flat character image in Krita (8-bit RGB) and open the **AutoSplit Studio** docker.

1. **Write the part list.** The box starts with the body (face, hair, neck, arms, hands, legs, feet); add one line for each thing the character wears. `name = a + b` joins what two labels find into one part, ` - c` cuts something away. The list is kept with the document (inside a `.kra`; for other files it is remembered on this computer).
2. **Check part list.** About 15 seconds. Every line comes back with a verdict: `ok`; `low` (found only at low confidence, look at it); `same` (the same pixels as another part, so one of the two labels is wrong); `none` (nothing found, try another word). Click a line and the canvas shows what it found, on a layer called `part list check`; the first row shows what no line found, which is what the list still needs a line for. Change the words and check again until the list is right. **Hide highlight** takes the layer off.
   **Auto-detect parts** writes the list for you. Claude looks at the picture and writes a list, the split checks it, Claude sees the check sheet and rewrites the lines that found nothing or the wrong thing, up to three rounds (a minute or two); the best list lands in the box, with its verdicts, for you to edit. If you had already written a list it starts from yours, and yours is kept in the log. This is optional and needs an Anthropic API key (see "Auto-detect parts" below); the picture is sent to Anthropic.

   **Edit shape** is for a part no word gets right. Click a line, then **Edit shape**: what the line found comes in as a see-through coloured layer in a `part shapes` group. The brush grows it, the eraser shrinks it, and any Krita tool works on it; a line that found nothing gets an empty layer to paint the part by hand. The next check or run uses your shape for that line in place of what its label finds, and the check marks it `yours`. Hide the layer, or delete it, to go back to the label. The layers are saved in the `.kra`.
3. **Split and fill.** A few minutes. The parts arrive whole, hidden areas painted, as named layers in a `character_parts` group in draw order, with the face rig in a `face` group directly in front of the face. The log names each edit as it is drawn. A character whose face cannot be read as a rig (a beast) keeps its features on the head.
4. **Export to Spine**, import the JSON into Spine with **Import Data**, and point the images path at the `images/` folder beside it. The character arrives assembled and ready to rig.

Each run gets its own run id, so a new run never mixes with an old one, and a second run does not feed the first run's layers back in.

**What is sent** is the document as it shows, without the `character_parts` and `part shapes` groups. If you hide your original to look at the parts on their own, the next run shows it for the export and hides it again. With nothing of the character showing at all, nothing is sent and the docker names the layer to show. A document with no background layer is sent on a plain black page (light grey when the character has black line art or black clothes).

### Auto-detect parts

The node **Auto-Split Part List (Claude)** writes the part list with a vision model (Claude Opus 5.5 unless you name another). It is optional: nothing else in the tool uses the network.

- **The key.** Create an API key in the Claude Console and save it as the only text in `ComfyUI/user/autosplit/anthropic_api_key.txt`, or set the `ANTHROPIC_API_KEY` environment variable before starting ComfyUI. The key is deliberately not an input of the node: an input's value is saved in every workflow and in every image ComfyUI writes.
- **What is sent.** The picture, scaled down to 1568 px on its longer side, and each round's check sheet, to Anthropic's API.
- **What it costs.** Each round is one API call and one split. The node's report gives the tokens used and what they come to at the model's list price. A blank picture is refused before anything is sent, and the rounds stop when a whole list finds nothing, since words are not what is wrong then. One measured run, on Jorra from the picture alone: three rounds, 67 seconds, about $0.17, ending with 27 lines of which 25 were found and 2 found at low confidence. That list has been through the check, not yet through a fill or a score against her hand-cut rig.
- **In ComfyUI:** `2D_Character_AutoSplit_PartList_Claude.json` runs it alone and shows the list, what each round tried, and the check of the list it kept. Its `part_list` output can be wired into the body orchestrator's `part_labels`. `starting_list` takes a list of your own to build on; `notes` takes anything it should know, in plain words.
- **In Krita:** the **Auto-detect parts** button. The model and the number of rounds can be changed with `AUTOSPLIT_CLAUDE_MODEL` and `AUTOSPLIT_CLAUDE_ROUNDS`.

It writes the words; it does not judge the result. Read the list it returns as you would read your own.

### Shapes painted by hand, without Krita

The body orchestrator's `user_shapes` input takes the same thing the Krita plugin sends: `{"folder": "<a folder in ComfyUI's input folder>", "shapes": [{"label": "left arm", "file": "left_arm.png"}]}`. Each file is a picture the size of the character's picture whose alpha (or brightness) is the shape. A label that is a line of the part list gets that shape in place of what the label finds; any other label becomes a part of its own.

Without Krita:

```
python comfy_autosplit_test.py path\to\character.png
python spine_export.py --run-id <the run id it printed> --character MyCharacter
```

### Filling the hidden areas (ComfyUI)

The **Auto-Split Fill (Klein peels)** node fills what each part hides behind the others, so the parts hold up when they move. Put it in its own group above the split and wire it to the orchestrators:

```
python tools/add_fill_group.py "<ComfyUI>/user/default/workflows/<your workflow>.json"
```

That adds the node, a preview and a report in a bypassable group, with the image, depth map and SAM 3 model taken from the body orchestrator and both orchestrators' `report` outputs wired in (a `.bak` copy of the workflow is kept). The parts must be cut with `output_mode` = `alpha_mask`. A workflow saved with an older version of the node is brought up to date with `python tools/add_fill_group.py <workflow>.json --update`.

The edits are made by one model, chosen on the node (`edit_model`):

| Model | Files | Steps | Notes |
|---|---|---|---|
| **FLUX 3 Klein** (default) | `flux3-image-klein` + Qwen3-VL 4B | 16 | Keeps the drawing style, and follows the instructions Flux.2 Klein 4B ignores (taking the arms away from in front of a jacket). About 16 s an edit on an RTX 4080 Super. |
| **Flux.2 Klein 4B** | `flux-2-klein-4b` + Qwen 3 4B | 4 | Faster. |

Both use the Flux.2 VAE. Check the licence of the model you pick before commercial use (at the time of writing FLUX 3 Klein is under the FLUX Kommunity licence and Flux.2 Klein 4B under Apache 2.0; Flux.2 Klein 9B, which this node used to offer for the hard edits, is non-commercial and was dropped).

What the node does, with no per-character prompts:

1. plans "peels" from the part labels, draw order and colours (`autosplit_core/peel.py`), such as the base body in a plain bandeau and high-waisted briefs in the outfit's accent colour, the skirt without the sash, the jacket without the arms, and the head without the hair. A left and a right garment share one edit ("both brown boots ... both cream socks"), because an edit model reads "the right boot" as the one on the viewer's right. A part made of several labels is named by them ("the loincloth and the braided border": "the dark red dress" names nothing in the picture). A garment under several things is asked for **by itself on the base body** ("... so that the character wears only the tan skirt over the plain base body"): asked to take three things off a skirt an edit model takes off two, asked for the character in nothing but the skirt it draws the skirt whole;
2. makes each one with the edit model, splits it again with SAM 3, and **checks it before it is merged** (`autosplit_core/peelcheck.py`). For every part an edit was meant to uncover, the report says how well the peeled shape sits on the part, how much of the part's visible pixels the edit left alone, whether the layer in front really came off, and how much the peel uncovers:
   - a part is looked for under its own labels first and then **by position**: an edit may draw a garment the split knows by another name (an under shirt comes back as a tank top), so each peel is also split with a few plain names for that kind of garment, and the shape that lies on the part is taken whatever it is called;
   - an edit that redrew the part, left the layer on or moved the pose is **made again with the next seed and in other words** (`retries`, 1 by default: the plain "remove X that lies over Y" becomes the garment by itself on the base body, or the other way round), and each part is taken from the attempt that showed it best;
   - each thing an edit was asked to remove is looked at by itself. One it left on (the belt and the pouch went, the harness over the skirt stayed) is named in the report, and **nothing is taken from under it**: what the edit shows there is that thing, not the part behind it;
   - a part no attempt showed is left out, so a bad edit costs that part its fill and nothing else (a shape that runs on under a layer that is still there would paint that layer into the part behind it);
3. merges them back under one rule: **the parts, put back together, are the picture.** Every visible pixel goes to exactly one part and keeps the picture's own paint; an edit only ever paints what is out of sight (`autosplit_core/fillmerge.py`):
   - the thin strips a split leaves between parts are handed out: each part takes back its own rim, and the line drawn between two parts goes to the one in front, so the part behind continues underneath it;
   - what a loose mask left on the wrong part moves: strands of hair on a face, a jacket's outline and the shadow it casts on a shirt go to the part in front, which keeps them only as see-through as it takes to give the picture's pixel over the paint underneath. The shadow then travels with the part that casts it and the part behind is clean;
   - the hidden paint is brought onto the picture's colours and eased onto the visible pixels where the two meet, and the character's outer edge gets the picture's own soft alpha;
   - **a split with no torso gets one** (`build_torso`): no label finds a torso under a tunic, but the base-body edit shows it. It joins the draw order behind the clothes that cover it, takes the visible neck and the chest in a V neck (bare skin no part owns, inside its peeled shape), and continues under the clothes like any other part. It gets a rigger's outline (`rigfill.trunk`): it takes the body next to it that no label claimed, runs straight across under the neck (which is then drawn in front of it), holds the shoulder of an arm drawn in front of it, takes back chest and shoulder skin the split had given to an arm, and a strap that lies on it moves in front of it;
   - **the whole bare body comes from the same edit.** A split of the clothed picture cuts the body badly (a forearm is under its bracer, a "shoulder" label takes a strip of the chest), but the base-body edit shows the body with nothing on it, and a split of that cuts it cleanly at the joints. So the hand and the foot of a bare limb are filled from it too (the wrist under a bracer, the hand under a glove), **a forearm no label could find under its bracer is built from it** as a new part (`left lower arm`, placed directly under what it wears), bare skin the picture shows goes to the body part the edit's split says it is, and the pieces of one limb each run on past the joint they share with a **round end** (elbow, wrist, ankle: `rigfill.joint_ends`), so turning one of them opens no gap. Where a limb joins the trunk and is drawn behind it, it runs on under it: a ball at the hip, and the far arm, hanging along the body, as thick behind the torso as the near arm is in front of it. **What is out of sight is drawn like a rigger draws it:** a limb has one smooth outline (no step where its hidden paint meets what shows, no bite where the edit drew a fist in front of the thigh, no wobble under a strap; only out of sight, what shows keeps the picture's edge), the line two body parts are cut along through bare skin is one stroke (`fillmerge.even_seam`), and what a limb has under the trunk or under the next piece turns into the limb's own tone in shade (`rigfill.shade_tone`), in one coat. Stiff gear on a limb (an arm guard, a greave, leg armor) makes the edit's instruction say that the limb under it is as thick as the gear was; left to itself an edit draws a stick under a bracer. Name the gear as its own part (`left arm guard`) and the limb under it is bare; write a group line (`left lower arm = left lower arm + left arm guard`) and the gear is baked into the limb, as some rigs have it;
   - **a garment an edit showed whole has no bite where a hand hangs in front of it.** The edit that takes everything else off a skirt keeps the arms, so the fist in front of the skirt is cut out of the skirt's shape. The garment runs on behind the hand (`fillmerge.HAND_BITE`). Only behind a hand: an arm lies along the body, and what a jacket does under it is no bite; a notch with no hand over it (between a skirt's flaps) is the garment's own shape and stays;
   - a piece of the character no label asked for (a belt pouch) becomes a part of its own instead of a hole. It is named after the part it touches most (`belt extra 1`) and placed in the draw order by the depth map where the two meet; pieces under 0.2% of the character just join the part round them, and a small piece that touches a garment and is made of that garment's colours, and of no other neighbour's, joins it (the bead and tassel at the end of a strap, half behind a hand: a piece of the harness no label found). That holds for thin things too: an outline between two parts goes to the part in front, but a strip wider than a drawn line that looks like neither neighbour is a cord, a braid or a strap, and stays a piece. A body part claims bare skin only over areas, not pixel by pixel, so a brown braid on brown skin does not leave its pattern on the body, and skin has to be as strongly coloured as skin is: a grey-brown glove is as dark as skin in shadow, but dull, and stays a piece. A piece that is not skin and lies mostly against bare body is worn (a strap, a glove), and goes in front of every bare body part it touches;
   - the node's report ends with the rest-pose check: how much of the character differs from the picture when the parts are drawn back in place, and how much no part covers;
4. applies the rigging conventions (`autosplit_core/rigfill.py`): limbs continue under the part they join, open garments get their own back layer (`jacket back`, `skirt back`; `back_panels` on the node says which: `auto` for every garment that wraps round the body, `none`, or part names, since a rig has one where the garment's inside would show and a short skirt often has none), back hair and garment backs are painted in deep shadow, and the head is plain skin under the facial features (see the face rig below). Two things run on by rule, not by an edit, because nobody can know how far they go and an edit asked to show them invents it: **gear under other gear on the same limb** (an elbow wrap under a bracer; an edit draws the wrap down the whole forearm) and **what hangs from a belt** (the straps of a harness stop under it, each going on at its own slant). A belt that shows on both sides of a pouch does get an edit.

**The face as a rig has it** (`autosplit_core/facerig.py`). A face that blinks, looks round and speaks needs more than the picture shows. When the facial pass names an eye's white and its lids, the fill writes the pass again as a face rig, in `<facial pass>_filled/`:

```
left eye                               right eye
left eyeball = left white of the eye   right eyeball = right white of the eye
left upper eyelid                      right upper eyelid
left lower eyelid                      right lower eyelid
left iris                              right iris
left eyebrow                           right eyebrow
nose
upper lips = upper lip
lower lips = lower lip
```

(one line each in the facial pass's part list; "upper eyelid" finds the upper lash line, "lower eyelid" the liner). From those it makes, back to front as a face rig is stacked: `mouth` (the dark inside), `upper teeth` and `lower teeth` (the closed mouth in the picture shows none of them: simple shapes sized to the lips, out of sight behind them), `upper lips` and `lower lips` with the skin that moves with them, for each eye the `eyeball` (the whole white, in its shade tone under the lids and the iris), the `iris` (what is left of the eye without its white and lash lines, made round under the lid), the `lower eyelid` and the `upper eyelid` (lash line plus the skin that closes the eye and hides the rest of the eyeball), the `nose` (over the far eye's corner, under the near eye's lids) and the brows. Nose, lips and lids carry a margin of the skin round them that fades out, so they can move over the face without a cut edge showing. Text prompts find eyes well and sides badly (both "lower eyelid" finds may lie on one eye), so every white, iris and lid goes to the eye it lies on, whatever its label said; one eye found twice is one eye. An "eye" whose white is a sliver of what the label found is not an eye the rig can read (the markings round a beast's eye), and with no readable eye the facial pass is left as it was found. Put back together the parts give the picture exactly. Under them the head is plain skin: a smooth wash of the skin round each feature (`rigfill.wash`), whole under the feature, and the picture itself under a see-through margin.

It writes `<body pass>_filled/` (the filled parts, same layout as a split) and `<body pass>_fill/` (the edits, their splits, `plan.json` and `checks.json` with every attempt's verdict). With FLUX 3 Klein it takes about two minutes on an RTX 4080 Super for a character that needs five edits (about 16 s an edit, more when one is made again), and a little over a minute and a half with Flux.2 Klein 4B. `base_layer` is the rig's convention for what the base body wears; `{colour}` in it is filled with the outfit's accent colour (the red of a sash on leather and cloth), or dropped when the outfit has none. The same fill runs from a terminal with `python tools/run_fill.py --run <body run> --run <facial run> --source <picture>`, and `python tools/rest_check.py --source <picture> --run <body run> --run <facial run>` runs the rest-pose check on any pass. The facial pass is not rewritten by the fill, so the few pixels that still differ after it are the soft edges of the eyes, brows and lips.

### Measuring a change

```
python tools/gt_from_psd.py <layered.psd> --group <view group> --out <gt folder>
python tools/evaluate.py --gt <gt folder> --map tools/gt_maps/<map>.json --run <body run> --run <facial run>
python tools/wiggle.py --run <body run> --run <facial run> --gt <gt folder> --out sheet.png
python tools/part_diff.py --gt <gt folder> --map tools/gt_maps/<map>.json --run <body run> --run <facial run> --out diff.jpg
python tests/test_core.py && python tests/test_tools.py && python tests/test_node_smoke.py && python tests/test_fill_smoke.py && python tests/test_krita_plugin.py
```

The map file ties the tool's part names to the PSD's layer names (`tools/gt_maps/salena_fa.json` is the example). `--group /` takes the PSD's top level when the view is loose layers and not a group, `--skip "* side*"` leaves out layers by name (a second view kept on the same canvas), and `--crop 150` cuts the canvas down to the view. Check which side a PSD calls left before writing its map: some name sides as the viewer sees them, and the tool names the character's own (`tools/gt_maps/shiloh_34.json` is a map for one of those).

When the rig is a finished Spine project and not a rig-ready PSD, the ground truth comes from the rig itself:

```
npm install @esotericsoftware/spine-core@4.2      # once; match your Spine editor's version
node tools/spine_pose.js <skeleton.json> <skeleton.atlas> pose.json "default,<skin>"
python tools/gt_from_spine.py --pose pose.json --images <the rig's images folder> \
    --psd <turnaround.psd> --group <view group> --skip "Head *" --keep "Head blank" --out <gt folder>
```

`spine_pose.js` puts the skeleton in its setup pose with the official runtime and writes where every drawn part sits. `gt_from_spine.py` then finds each part on the artist's picture of that view (by its own paint where the rigger kept the artist's, by the rig where he repainted it) and writes the same folder `gt_from_psd.py` does: the picture, one full part per layer with its hidden paint, the draw order and each part's joint. Its last line says how much of the character the parts, put back together, differ from the picture; `check.jpg` shows where. `tools/gt_maps/jorra_fa2.json` is the map for such a rig. The Spine Runtimes need a Spine editor licence; nothing of the runtime is in this repository.

### Training pairs from a rig

A rig's layers are painted whole, so the rig can show every edit the fill asks an edit model for: leave the jacket's layers out and the picture shows what the rigger painted under it. `tools/make_pairs.py` turns one view of a rig (a folder made by `gt_from_psd.py` or `gt_from_spine.py`) into before/after pairs for training an edit LoRA, each with the instruction the fill node itself would give for that edit, in the `NAME_start.png` / `NAME_end.png` / `NAME.txt` layout hosted trainers take.

```
python tools/make_pairs.py sheet <rig folder> --out layers.jpg
python tools/make_pairs.py pairs <rig folder> --map tools/pair_maps/<rig>.json --out <pairs folder>
```

`sheet` shows every layer, numbered and named, so a map can be written: which layers make a part, whether it is body, hair, a garment or a prop, and how to name it ("the green skirt"). A map can also pick one figure out of a file that holds two views side by side (`within`), leave out a spare limb laid beside the body (`leave_out`), let in a gap the picture should have, such as the page between an arm and the waist once a blouse is off (`max_hole`), and name pairs that a look at the sheet showed to be wrong (`skip`). `pairs` writes the base body (everything worn left out), each garment left out, each garment alone on the base body, the hair left out, the arms left out and each part by itself, wherever that uncovers something, and a sheet of all of them to look over. A pair that would open a hole where the rigger painted nothing, or leave the character in pieces, is not written, and the run says so.

The maps in `tools/pair_maps/` are for the author's own rigs: sixteen views of ten designs give 323 pairs (9 base bodies, 80 garments left out, 24 garments alone on the base body, 6 with the hair left out, 12 with the arms left out, 192 parts by themselves). Four of the ten have a whole body painted under their clothes; the others paint the clothes into the limbs, or are animals, and give mostly parts by themselves. Nothing has been trained with these yet. Keep rigs that are used for scoring out of the training pairs, and keep the pairs out of git: they are the artist's artwork.

---

## Limitations

- **The hidden-area fill is close but not yet at the rigger's level.** With the fill node (above), Salena scores Rig Match 0.696 against the hand-cut rig with FLUX 3 Klein and 0.685 with Flux.2 Klein 4B (0.470 without fill; 0.624 with hand-written prompts). On a second, more turned view of her that none of the rules were tuned on, it scores 0.633 with FLUX 3 Klein (0.399 without fill; an October configuration reached 0.671). What is left is mostly the rig's own choices: the colour of the base layer, back hair longer than a front view shows, and the far arm behind the body. The old OpenCV fill is still in the orchestrator (`enable_inpainting`) but off by default, because it leaves grey smears.
- **A new character starts lower than a worked-over one, and the part list is why.** Five hand-cut rigs have been scored so far. Two were worked over while the rules were written: Salena (0.70 in her front view) and Jorra (0.68). Three were run with a part list written from the picture alone, one try: a villager in stone armour scored 0.62, a tribal beast 0.41, a goblin in a leaf cloak 0.31. One look at the part list check and a second list (other words for the lines it marked, a line for what it showed nobody found) took the villager to 0.63 and the goblin to 0.58 (the split alone takes about 15 seconds, so a list can be tried several times before anything is filled). What is left on those is the same on all of them: a part no word finds stays missing, and the base-body edit paints a person's skin where a creature has its own.
- **The page behind the character changes what the labels find.** The same part list on the same picture finds more on a black page than on a light grey one: Jorra 16 of 16 lines against 13, the villager 25 of 29 against 22, the goblin 17 of 25 against 15 (one line went the other way, a sandal). The Krita plugin therefore puts a document with no background layer on black. The Rig Match scores in this README were measured on grey pages; black has not been scored against the hand-cut rigs yet.
- **Parts that contain a neighbour** (jacket with sleeves, skirt with sash) are kept as SAM 3 returns them; deciding which part owns the shared pixels is not done yet.
- **The checks know what an edit was asked to do, not whether it is pretty.** They catch a part that was redrawn, a layer left on, a moved pose and a part that is not there; an edit that passes can still be drawn differently from how a rigger would paint it. A part that fails every attempt gets no fill from that edit (the report names it).
- **Generate Skin is being rebuilt.** Its checkpoints were retired; the restyle path will move to Flux Klein.
- Quality tracks the source art. Flat, clearly separated character art segments well. Heavy overlap, painterly rendering and busy backgrounds do not.
- Coordinates: image space is y-down from the top-left and Spine is y-up. The exporter puts the origin at the character's bounding-box bottom-centre so the feet land near y=0; facial parts, cut from the 2x crop, are scaled back by `1/scale` and offset by the crop origin.
- A first version was built in 2024 and **shelved**, because the segmentation models of that era could not cut the art cleanly enough to trust in production. Shipping something unreliable into an artist's daily workflow costs more trust than it saves time. It was picked back up in 2026 once the models had caught up.

## License

[MIT](LICENSE). The Salena artwork in `examples/` and `docs/` is the author's own and is included as sample data.
