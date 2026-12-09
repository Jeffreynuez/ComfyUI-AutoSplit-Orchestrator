"""
A part list written, checked and fixed by a vision model.

Writing the part list is the one thing the tool cannot do for the user, and
the words matter: a label SAM 3 does not understand finds nothing. The part
list check shows what every line found; this module closes the loop with a
model that can look:

  1. the model sees the character's picture and writes a part list;
  2. the split runs that list and the check says what every line found;
  3. the model sees the check sheet and the verdicts, and rewrites the lines
     that found nothing or the wrong thing, and adds lines for what no line
     found;
  4. again, for as many rounds as asked. The best list of all rounds is kept.

The model is Claude through the Anthropic Messages API (standard library
only, so there is nothing to install). The picture, scaled down, and each
check sheet are sent to Anthropic; nothing else is.

The API key is read from the ANTHROPIC_API_KEY environment variable or from a
text file (see read_key). It is never a node input, so it cannot end up in a
saved workflow, and it is never logged.

detect() takes the two things it needs as functions (ask the model, check a
list), so the loop is tested without a network and without ComfyUI.
"""
import base64
import io
import json
import os
import re
import time
import urllib.error
import urllib.request

import numpy as np
from PIL import Image

API_URL = "https://api.anthropic.com/v1/messages"
API_VERSION = "2023-06-01"
MODEL = "claude-opus-5-5"
ROUNDS = 3              # lists tried: one written from the picture, the rest rewritten from a check
MAX_TOKENS = 8000       # the answer and the model's own thinking together
PICTURE_SIDE = 1568     # the picture's longer side as it is sent
SHEET_SIDE = 2000       # a check sheet's longer side as it is sent
DONE_LEFT_OVER = 0.03   # with no line failing and less than this in no part, the list is done
BLANK_SPREAD = 6        # a picture whose channels each vary by no more than this is one flat colour
KEY_ENV = "ANTHROPIC_API_KEY"
KEY_FILE = "anthropic_api_key.txt"
# dollars per million tokens (input, output), for the note of what a run cost; other models: no estimate
PRICES = {"claude-opus-5-5": (4.0, 20.0), "claude-sonnet-5-5": (2.0, 10.0), "claude-fable-5-2": (8.0, 40.0),
          "claude-haiku-5-5": (0.1, 0.5)}

SYSTEM = """You write the part list for AutoSplit, a tool that cuts a flat 2D character illustration into the parts a rigger needs for a cut-out puppet rig. The part list is the only thing the user controls. Each line is a text label that a segmentation model (SAM 3) looks for in the picture, and what the label finds becomes one part.

How lines work
- One part per line. A plain line is both the part's name and the label SAM 3 looks for.
- "name = label a + label b" joins what several labels find into one part called name. "name = label a - label c" cuts what c finds out of it. Use a group line to keep a clear part name while trying words SAM 3 understands, or when one part is several things (a belt with its buckle).
- SAM 3 understands short, common, concrete noun phrases: cape, belt, skirt, backpack, shoulder armor, red sash, fur anklet. A colour or a material in front of the noun often helps. Invented or unusual compound names (leaf cloak, knee wrap, loincloth) often find nothing: say what is drawn (cape, leaves, leather wraps, white cloth).
- Things that come in pairs get two lines, "left X" and "right X". Left and right are the CHARACTER'S OWN left and right. The tool sorts the two sides itself, so name both and do not worry about which is which.
- The tool makes the facial features (eyes, brows, nose, lips) and paints hidden areas itself. Do not list facial features. Do not list a torso or a chest: the body under the clothes is built by the tool.

What a good list has
- The body first: face (or head, for a creature whose head is not a human face), hair when there is any, neck, left arm, right arm, left hand, right hand, left leg, right leg, left foot, right foot. Ears, tail, wings or horns when the character has them and they would move on their own.
- Then one line for each thing the character wears or carries that a rigger would move on its own: each garment, each piece of armour, belts, sashes, straps, bags, jewellery big enough to matter, weapons, and props drawn beside the character.
- Rigid things that always move together are one part. Things that overlap and move separately are separate parts.
- Usually 15 to 35 lines.

The check
After each list the tool runs it and sends you a sheet: one tile per line with what the label found lit up, and a last tile for what no label found. It also sends a verdict per line:
- ok: found. Keep the line exactly as it is, unless its tile shows the wrong thing.
- low: found only at low confidence. Look at its tile. Keep the line if it found the right thing; reword it if not.
- same: it found the same pixels as another line. One of the two is wrong, or is not visible on its own: reword it or remove it. An arm that is almost entirely under clothing often comes back as its hand; that is fine, keep both lines.
- none: nothing found. Try other words: a simpler noun, colour plus noun, the material, or a group line with two candidates ("name = word one + word two"). If a thing has found nothing twice it is probably too small or too hidden: drop its line.
- The tile "no label found this" lights up what no line found. Add a line for each real thing in it. Thin slivers along edges are not things.

Your answer
A short note of what you wrote or changed and why (a few lines), then the complete part list between <part_list> and </part_list>, one part per line and nothing else inside the tags."""


class AgentError(RuntimeError):
    """Something the user can act on: no key, a refused key, an unreachable API, an answer with no list."""


def read_key(folders=()):
    """The Anthropic API key: the ANTHROPIC_API_KEY environment variable, else
    the first anthropic_api_key.txt found in `folders`. Raises AgentError
    saying where to put one."""
    key = (os.environ.get(KEY_ENV) or "").strip()
    if key:
        return key
    for folder in folders:
        path = os.path.join(folder, KEY_FILE)
        try:
            with open(path, encoding="utf-8-sig") as f:
                key = "".join(f.read().split())
        except OSError:
            continue
        if key:
            return key
    where = os.path.join(folders[0], KEY_FILE) if folders else KEY_FILE
    raise AgentError(
        "No Anthropic API key. Save your key (from the Claude Console) as the only text in\n  %s\n"
        "or set the %s environment variable before starting ComfyUI. The key is never put in a workflow."
        % (where, KEY_ENV))


def ask(key, model, system, messages, max_tokens=MAX_TOKENS, timeout=300, retries=2):
    """One Messages API call. Returns the response as a dict (its "content"
    is a list of blocks: the model's thinking, and text). Raises AgentError
    with the API's own message."""
    body = json.dumps({"model": model, "max_tokens": max_tokens, "system": system, "messages": messages}).encode("utf-8")
    req = urllib.request.Request(API_URL, data=body, headers={
        "x-api-key": key, "anthropic-version": API_VERSION, "content-type": "application/json"})
    for attempt in range(retries + 1):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.loads(r.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            try:
                msg = json.loads(e.read().decode("utf-8", "replace")).get("error", {}).get("message", "")
            except Exception:
                msg = ""
            if e.code in (429, 500, 502, 503, 529) and attempt < retries:    # busy: wait and try again
                time.sleep(5 * (attempt + 1) ** 2)
                continue
            if e.code == 401:
                raise AgentError("The Anthropic API refused the key (401). Check the key in %s or %s." % (KEY_FILE, KEY_ENV))
            raise AgentError("Claude API error %d: %s" % (e.code, msg or e.reason))
        except (urllib.error.URLError, OSError) as e:
            if attempt < retries:
                time.sleep(5 * (attempt + 1) ** 2)
                continue
            raise AgentError("Could not reach api.anthropic.com (%s)." % getattr(e, "reason", e))


def image_block(picture, side):
    """A picture as a Messages API image block: scaled so its longer side is
    at most `side`, as JPEG. picture: HxWx3 uint8 or a PIL image."""
    im = picture if isinstance(picture, Image.Image) else Image.fromarray(np.asarray(picture, np.uint8))
    im = im.convert("RGB")
    s = float(side) / max(im.size)
    if s < 1:
        im = im.resize((max(1, int(round(im.width * s))), max(1, int(round(im.height * s)))), Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=88)
    return {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg",
                                        "data": base64.b64encode(buf.getvalue()).decode("ascii")}}


def answer_text(response):
    """The text of a response, without the model's thinking."""
    return "\n".join(b.get("text", "") for b in (response.get("content") or []) if b.get("type") == "text").strip()


def parse_list(text):
    """The part list in an answer: what stands between <part_list> and
    </part_list>, one part per line. Bullets, numbering, code fences, comment
    lines and repeated names are dropped. Returns [] when there is none."""
    m = re.search(r"<part_list>(.*?)</part_list>", text or "", flags=re.S | re.I)
    if not m:
        return []
    out, seen = [], set()
    for line in m.group(1).splitlines():
        line = re.sub(r"^\s*(?:[-*•]|\d+[.)])\s+", "", line).strip().strip("`").strip()
        if not line or line.startswith("#") or line.startswith("```"):
            continue
        line = re.sub(r"\s+", " ", line).rstrip(".,;:")
        name = line.split("=")[0].strip().lower()
        if not name or name in seen:
            continue
        seen.add(name)
        out.append(line)
    return out[:80]


def tally(check):
    """How a checked list did, lower is better: (lines that found nothing or
    the same as another, share of the character in no part, lines found at
    low confidence)."""
    rows = check.get("rows") or []
    bad = sum(1 for r in rows if r.get("status") in ("none", "same"))
    low = sum(1 for r in rows if r.get("status") == "low")
    return bad, round(float(check.get("left_over") or 0.0), 3), low


def done(check):
    """True when nothing is left that words could fix: no line found nothing,
    and next to nothing of the character is in no part. (Lines marked "same"
    do not hold it up: an arm under clothing comes back as its hand.)"""
    rows = check.get("rows") or []
    return (bool(rows) and not any(r.get("status") == "none" for r in rows)
            and float(check.get("left_over") or 0.0) < DONE_LEFT_OVER)


def blank(picture):
    """True when a picture is one flat colour: there is nothing in it to
    look at. picture: HxW or HxWxC uint8."""
    a = np.asarray(picture)
    if a.size == 0:
        return True
    a = a.reshape(-1, a.shape[-1] if a.ndim == 3 else 1)[:, :3].astype(np.int16)
    return int((a.max(axis=0) - a.min(axis=0)).max()) <= BLANK_SPREAD


def nothing_found(check):
    """True when every line of a checked list found nothing at all. Words do
    not fail all at once: the picture or the split is at fault."""
    rows = check.get("rows") or []
    return bool(rows) and all(r.get("status") == "none" for r in rows)


def detect(picture, check, ask_model, rounds=ROUNDS, start="", notes="", log=print):
    """Write a part list for `picture`, check it, fix it.

    A blank picture is refused before the model is asked anything (an
    AgentError), and the rounds stop early when a whole list finds nothing:
    neither is worth paying for.

    picture     HxWx3 uint8.
    check       check(list_text) -> {"rows": [{"label", "status", ...}],
                "left_over": share, "report": [text lines], "sheet": PIL image
                or None}: the split run with that list.
    ask_model   ask_model(system, messages) -> a Messages API response dict.
    rounds      how many lists to try (each is one model call and one check).
    start       a list the user already wrote, to start from ("" for none).
    notes       anything the user wants the model to know.

    Returns {"part_list": text, "best": index, "rounds": [{"list", "note",
    "bad", "low", "left_over", "check"}], "usage": {"input_tokens",
    "output_tokens"}}. The list returned is the best of all rounds."""
    if blank(picture):
        raise AgentError("The picture is one flat colour: there is no character in it to look at, so nothing was "
                         "sent to the model. Check the picture that was loaded (in Krita: is the character's own "
                         "layer showing?).")
    first = [image_block(picture, PICTURE_SIDE),
             {"type": "text", "text": "Here is the character. Write its part list."
              + ("\n\nThe user already wrote this list. Start from it and keep their names where they work:\n" + start.strip()
                 if start.strip() else "")
              + ("\n\nNotes from the user:\n" + notes.strip() if notes.strip() else "")}]
    messages = [{"role": "user", "content": first}]
    usage = {"input_tokens": 0, "output_tokens": 0}
    tried = []

    def one_answer():
        for attempt in (0, 1):
            res = ask_model(SYSTEM, messages)
            for k in usage:
                usage[k] += int((res.get("usage") or {}).get(k) or 0)
            text = answer_text(res)
            lines = parse_list(text)
            # the turn goes back as it came, the model's thinking included
            messages.append({"role": "assistant", "content": res.get("content") or [{"type": "text", "text": text}]})
            if lines:
                note = re.sub(r"<part_list>.*?</part_list>", "", text, flags=re.S | re.I).strip()
                return lines, note
            messages.append({"role": "user", "content": [{"type": "text", "text":
                             "I could not find the list. Send the complete part list between <part_list> and "
                             "</part_list>, one part per line."}]})
        raise AgentError("The model's answer had no part list in it (asked twice).")

    for k in range(max(1, int(rounds))):
        lines, note = one_answer()
        text = "\n".join(lines)
        res = check(text)
        bad, left, low = tally(res)
        tried.append({"list": text, "note": note, "bad": bad, "low": low, "left_over": left, "check": res})
        log("round %d: %d lines; %d found nothing or the same as another, %d at low confidence, %.1f%% of the character in no part"
            % (k + 1, len(lines), bad, low, 100.0 * left))
        if nothing_found(res):
            log("every line found nothing, so the fault is in the picture or the split and not in the words: "
                "stopped after round %d" % (k + 1))
            break
        if done(res) or k == max(1, int(rounds)) - 1:
            break
        content = []
        if res.get("sheet") is not None:
            content.append(image_block(res["sheet"], SHEET_SIDE))
        content.append({"type": "text", "text": "The check of that list:\n" + "\n".join(res.get("report") or [])
                        + "\n\nRewrite the list. Keep every line that is ok exactly as it is."})
        messages.append({"role": "user", "content": content})

    best = min(range(len(tried)), key=lambda i: (tried[i]["bad"], tried[i]["left_over"], tried[i]["low"], i))
    return {"part_list": tried[best]["list"], "best": best, "rounds": tried, "usage": usage}


def cost(model, usage):
    """About what a run cost in dollars, or None for a model whose price is
    not in the table."""
    p = PRICES.get(model)
    if not p:
        return None
    return (usage.get("input_tokens", 0) * p[0] + usage.get("output_tokens", 0) * p[1]) / 1e6
