#!/usr/bin/env python3
"""
Makes a 1080x1920 vertical YouTube Short from a story text file.

Story file format: each paragraph (separated by a blank line) is one scene.
Optional extra lines inside a paragraph (these are NOT spoken):
    VISUAL: description for the AI picture of this scene
    CLIP:   search words for a real moving clip from Pixabay (free)
    STAMP:  a red stamped label that slams in, e.g.  STAMP: 1943
    BLOCK:  a yellow callout block that slams in, e.g.  BLOCK: 20,000+ LIVES
    RATE:   voice speed for just this line, for example  RATE: +10%
    PITCH:  voice pitch for just this line, for example PITCH: +3Hz
    VOICE:  a different voice for just this line

Pictures for each scene, in this order:
    1) your own images in scenes/
    2) a Pixabay video clip (if the paragraph has a CLIP: line)
    3) a picture drawn by Cloudflare's free AI
    4) artwork drawn by this script (always works)

Run:  python scripts/make_short.py scripts/story_stones.txt
Output: output/short.mp4
"""

import asyncio
import base64
import hashlib
import io
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
import wave
from pathlib import Path

import edge_tts
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

# =====================================================================
# SETTINGS (you can change these numbers/words safely)
# =====================================================================
VOICE = "en-US-GuyNeural"      # other good ones: en-US-AndrewNeural, en-US-ChristopherNeural
VOICE_RATE = "+20%"            # base speed. Faster = more energetic (+0% to +30%)
VOICE_PITCH = "+0Hz"

TARGET_SECONDS = 60            # the script speeds narration up to land near this
MAX_SPEEDUP = 1.25             # never speed narration up more than this

WIDTH, HEIGHT, FPS = 1080, 1920, 30
SR = 44100                     # audio sample rate

SCENE_PAD = 0.05               # quick breath after each line (seconds)
END_PAD = 0.8                  # silence at the very end (seconds)
TRIM_THRESHOLD = 0.01          # how quiet counts as silence when trimming

MUSIC_LEVEL = 0.08             # background music loudness (higher = louder)
DUCK_FACTOR = 0.35             # music level while narrator talks (0.35 = 35%)
WHOOSH_LEVEL = 0.22            # loudness of transition whoosh
WHOOSH_LEAD = 0.34             # whoosh starts this many seconds before the cut
WHOOSH_EVERY = 3               # 1 = whoosh on every cut, 3 = every third cut

# --- Hook (the first scene) ---
HOOK_CAPTION_SCALE = 1.25      # first scene captions are this much bigger
HOOK_PUNCH_IN = 0.16           # stronger zoom-in at the very start
HOOK_FLASH = 0.5               # white flash on the first frames (0 = none, 1 = full white)
IMPACT_AT_START = True         # deep boom sound at the very start
IMPACT_LEVEL = 0.45

# --- Captions ---
CAPTION_MAX_WORDS = 3
CAPTION_MAX_CHARS = 16
CAPTION_FONT_SIZE = 140
CAPTION_COLORS = [(255, 255, 255), (255, 221, 0)]   # white, yellow (alternate)
CAPTION_Y = 0.62               # 0.5 = exact middle. Bigger number = lower on screen
CAPTION_POP = True             # captions pop in with a little bounce
POP_TIME = 0.16                # how long the pop lasts (seconds)

# --- Stamps and blocks ---
STAMP_Y = 0.17                 # vertical position of stamps (fraction of screen height)
BLOCK_Y = 0.27                 # vertical position of blocks
BADGE_ANIM = 0.25              # how long the slam-in lasts (seconds)
STAMP_LEVEL = 0.45             # loudness of the thud sound

ZOOM = 1.20                    # how far the camera zooms/pans on still pictures
SRC_W, SRC_H = 1296, 2304      # internal working size of each scene image

# --- Pictures and clips ---
USE_PIXABAY_CLIPS = True       # real moving clips for scenes that have a CLIP: line
USE_CLOUDFLARE_AI = True       # AI pictures from Cloudflare
AI_STEPS = 6                   # picture quality steps (4 = fastest, 8 = best)
IMAGE_STYLE = ("cinematic, dramatic lighting, rich detail, painterly realism, "
               "subject centered in frame, no text, no watermark, no captions")

# --- Motion effects on still pictures ---
EFFECTS_ON = True              # set to False for a plain zoom/pan only
PUNCH_IN = 0.07                # quick zoom-in at the start of each scene
SHAKE_PIXELS = 5               # tiny camera shake (0 = none)
FLICKER = 0.035                # light flicker strength (0 = none)
FOG_STRENGTH = 0.28            # fog thickness (0 = none)
FOG_SPEED = 40                 # how fast fog drifts sideways
PARTICLE_COUNT = 60            # dust/ember specks (0 = none)
PARTICLE_BRIGHT = 0.85

# =====================================================================
# Paths
# =====================================================================
ROOT = Path(__file__).resolve().parent.parent
SCENES_DIR = ROOT / "scenes"
MUSIC_DIR = ROOT / "music"
SFX_DIR = ROOT / "sfx"
OUTPUT_DIR = ROOT / "output"
FONTS_DIR = ROOT / "fonts"
GENERATED_DIR = ROOT / "generated"
CLIPS_DIR = GENERATED_DIR / "clips"
VOICE_DIR = GENERATED_DIR / "voice"

IMAGE_EXT = {".jpg", ".jpeg", ".png", ".webp"}
AUDIO_EXT = {".mp3", ".wav", ".m4a", ".ogg", ".flac"}

FONT_CANDIDATES = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation2/LiberationSans-Bold.ttf",
    "/usr/share/fonts/truetype/noto/NotoSans-Bold.ttf",
    "/usr/share/fonts/truetype/roboto/Roboto-Bold.ttf",
]

PALETTES = [
    ((15, 23, 60), (214, 98, 52)),
    ((10, 40, 50), (230, 180, 70)),
    ((45, 15, 60), (240, 110, 120)),
    ((12, 12, 16), (120, 140, 170)),
    ((60, 20, 15), (235, 170, 90)),
    ((8, 35, 25), (160, 210, 150)),
]

FOG_COLOR = np.array([215, 220, 230], np.float32)
PARTICLE_COLOR = np.array([255, 225, 170], np.float32)
FRAME_BYTES = WIDTH * HEIGHT * 3
CF_DISABLED = False
PX_DISABLED = False


# =====================================================================
# Voiceover with word timestamps (each line is saved and reused)
# =====================================================================
async def _tts(text, mp3_path, voice, rate, pitch):
    try:
        comm = edge_tts.Communicate(text, voice, rate=rate, pitch=pitch, boundary="WordBoundary")
    except TypeError:
        comm = edge_tts.Communicate(text, voice, rate=rate, pitch=pitch)
    words = []
    with open(mp3_path, "wb") as f:
        async for chunk in comm.stream():
            kind = chunk["type"]
            if kind == "audio":
                f.write(chunk["data"])
            elif kind == "WordBoundary":
                start = chunk["offset"] / 1e7
                dur = chunk["duration"] / 1e7
                words.append((chunk["text"], start, start + dur))
    return words


def synthesize(text, mp3_path, voice, rate, pitch):
    last_error = None
    for attempt in range(1, 4):
        try:
            words = asyncio.run(_tts(text, mp3_path, voice, rate, pitch))
            if mp3_path.exists() and mp3_path.stat().st_size > 0:
                return words
        except Exception as err:  # noqa
            last_error = err
            print(f"   voice attempt {attempt} failed: {err}")
            time.sleep(2)
    raise RuntimeError(f"Could not create voiceover. Last error: {last_error}")


def synth_cached(text, voice, rate, pitch):
    VOICE_DIR.mkdir(parents=True, exist_ok=True)
    key = hashlib.md5(f"{voice}|{rate}|{pitch}|{text}".encode("utf-8")).hexdigest()[:16]
    mp3 = VOICE_DIR / f"{key}.mp3"
    js = VOICE_DIR / f"{key}.json"
    if mp3.exists() and mp3.stat().st_size > 0 and js.exists():
        try:
            words = [(w, float(s), float(e)) for w, s, e in json.loads(js.read_text(encoding="utf-8"))]
            return mp3, words, True
        except Exception:  # noqa
            pass
    words = synthesize(text, mp3, voice, rate, pitch)
    js.write_text(json.dumps(words), encoding="utf-8")
    return mp3, words, False


def estimate_words(text, seconds):
    """Backup plan if no word timings come back: spread words by length."""
    tokens = text.split()
    weights = [len(t) + 2 for t in tokens]
    total = sum(weights) or 1
    out, cur = [], 0.0
    for tok, w in zip(tokens, weights):
        d = seconds * w / total
        out.append((tok, cur, cur + d))
        cur += d
    return out


def load_audio(path, tempo=1.0):
    cmd = ["ffmpeg", "-v", "error", "-i", str(path)]
    if abs(tempo - 1.0) > 1e-4:
        cmd += ["-filter:a", f"atempo={tempo:.4f}"]
    cmd += ["-f", "f32le", "-ac", "1", "-ar", str(SR), "-"]
    out = subprocess.run(cmd, stdout=subprocess.PIPE, check=True).stdout
    return np.frombuffer(out, dtype=np.float32).copy()


def trim_voice(voice):
    """Cut silence at the start and end so lines follow each other quickly."""
    idx = np.nonzero(np.abs(voice) > TRIM_THRESHOLD)[0]
    if len(idx) == 0:
        return voice, 0.0
    start = max(0, int(idx[0]) - int(0.03 * SR))
    end = min(len(voice), int(idx[-1]) + int(0.12 * SR))
    out = voice[start:end].copy()
    fade = min(len(out) // 2, int(0.02 * SR))
    if fade > 1:
        out[:fade] *= np.linspace(0, 1, fade, dtype=np.float32)
        out[-fade:] *= np.linspace(1, 0, fade, dtype=np.float32)
    return out, start / SR


def build_voice(mp3, words_raw, text, tempo):
    voice = load_audio(mp3, tempo)
    words = [(w, s / tempo, e / tempo) for (w, s, e) in words_raw]
    voice, lead = trim_voice(voice)
    if words:
        words = [(w, max(0.0, s - lead), max(0.0, e - lead)) for (w, s, e) in words]
    else:
        words = estimate_words(text, len(voice) / SR)
    return voice, words


# =====================================================================
# Captions (with pop-in animation)
# =====================================================================
def load_font(size):
    if FONTS_DIR.exists():
        for p in sorted(FONTS_DIR.glob("*.ttf")) + sorted(FONTS_DIR.glob("*.otf")):
            try:
                return ImageFont.truetype(str(p), size)
            except Exception:  # noqa
                pass
    for p in FONT_CANDIDATES:
        if Path(p).exists():
            return ImageFont.truetype(p, size)
    for p in sorted(Path("/usr/share/fonts").rglob("*Bold*.ttf")):
        try:
            return ImageFont.truetype(str(p), size)
        except Exception:  # noqa
            pass
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def make_groups(words):
    """Turn words into 1-3 word caption chunks: (text, start, end)."""
    groups, current = [], []
    for raw, start, end in words:
        shown = re.sub(r"[^\w'\-?!]", "", raw).upper()
        if not shown:
            continue
        item = (shown, start, end)
        candidate = current + [item]
        too_long = len(" ".join(x[0] for x in candidate)) > CAPTION_MAX_CHARS
        if current and (len(candidate) > CAPTION_MAX_WORDS or too_long):
            groups.append(current)
            current = [item]
        else:
            current = candidate
        if raw[-1:] in ".,!?;:":
            groups.append(current)
            current = []
    if current:
        groups.append(current)
    return [(" ".join(x[0] for x in g), g[0][1], g[-1][2]) for g in groups]


def render_caption(text, color, size_mult=1.0):
    scratch = ImageDraw.Draw(Image.new("RGBA", (10, 10)))
    size = int(CAPTION_FONT_SIZE * size_mult)
    while True:
        font = load_font(size)
        stroke = max(6, size // 11)
        bbox = scratch.textbbox((0, 0), text, font=font, stroke_width=stroke)
        w, h = bbox[2] - bbox[0], bbox[3] - bbox[1]
        if w <= WIDTH - 120 or size <= 50:
            break
        size -= 8
    pad = stroke + 6
    shadow = max(6, size // 14)
    overlay = Image.new("RGBA", (w + pad * 2, h + pad * 2 + shadow), (0, 0, 0, 0))
    d = ImageDraw.Draw(overlay)
    d.text((pad - bbox[0], pad - bbox[1] + shadow), text, font=font, fill=(0, 0, 0, 150),
           stroke_width=stroke, stroke_fill=(0, 0, 0, 150))
    d.text((pad - bbox[0], pad - bbox[1]), text, font=font, fill=color,
           stroke_width=stroke, stroke_fill=(0, 0, 0, 255))
    center = (WIDTH // 2, int(HEIGHT * CAPTION_Y))
    return overlay, center


def build_captions(words, scene_duration, size_mult=1.0):
    groups = make_groups(words)
    captions = []
    for i, (text, start, end) in enumerate(groups):
        stop = groups[i + 1][1] if i + 1 < len(groups) else min(scene_duration, end + 0.3)
        overlay, center = render_caption(text, CAPTION_COLORS[i % len(CAPTION_COLORS)], size_mult)
        captions.append((start, stop, overlay, center))
    return captions


def paste_caption(frame, overlay, center, dt):
    ov = overlay
    if CAPTION_POP and dt < POP_TIME:
        x = max(0.0, dt) / POP_TIME
        c1 = 1.70158
        c3 = c1 + 1
        s = 1 + c3 * (x - 1) ** 3 + c1 * (x - 1) ** 2   # eases out with a small bounce
        scale = 0.55 + 0.45 * s
        ov = overlay.resize((max(1, int(overlay.width * scale)),
                             max(1, int(overlay.height * scale))), Image.BICUBIC)
    frame.paste(ov, (center[0] - ov.width // 2, center[1] - ov.height // 2), ov)


# =====================================================================
# Stamps and blocks (popping labels)
# =====================================================================
def render_badge(text, kind):
    scratch = ImageDraw.Draw(Image.new("RGBA", (10, 10)))
    size = 112 if kind == "stamp" else 100
    max_w = WIDTH - 220
    while True:
        font = load_font(size)
        bbox = scratch.textbbox((0, 0), text, font=font)
        w, h = bbox[2] - bbox[0], bbox[3] - bbox[1]
        if w <= max_w or size <= 40:
            break
        size -= 6
    padx, pady = 46, 30
    cw, ch = w + padx * 2, h + pady * 2
    if kind == "stamp":
        img = Image.new("RGBA", (cw + 8, ch + 8), (0, 0, 0, 0))
        d = ImageDraw.Draw(img)
        red = (178, 28, 28, 255)
        d.rounded_rectangle((4, 4, cw + 3, ch + 3), radius=18, fill=(252, 243, 222, 238),
                            outline=red, width=10)
        d.rounded_rectangle((20, 20, cw - 13, ch - 13), radius=10, outline=red, width=3)
        d.text((4 + padx - bbox[0], 4 + pady - bbox[1]), text, font=font, fill=red)
    else:
        img = Image.new("RGBA", (cw + 20, ch + 20), (0, 0, 0, 0))
        d = ImageDraw.Draw(img)
        d.rounded_rectangle((14, 14, cw + 13, ch + 13), radius=16, fill=(0, 0, 0, 140))
        d.rounded_rectangle((0, 0, cw - 1, ch - 1), radius=16, fill=(255, 214, 0, 255),
                            outline=(0, 0, 0, 255), width=8)
        d.text((padx - bbox[0], pady - bbox[1]), text, font=font, fill=(0, 0, 0, 255))
    return img


def badge_time(text, words):
    """Pop when the first matching word is spoken, otherwise shortly after the line starts."""
    for tok in text.split():
        key = re.sub(r"\W", "", tok).lower()
        if not key:
            continue
        for w, s, e in words:
            if re.sub(r"\W", "", w).lower() == key:
                return s
    return 0.3


def build_badges(sc, words, duration):
    badges = []
    for kind, y_frac, angle in (("stamp", STAMP_Y, -6), ("block", BLOCK_Y, 2)):
        text = (sc.get(kind) or "").strip()
        if not text:
            continue
        t0 = min(badge_time(text, words), max(0.0, duration - 0.5))
        img = render_badge(text.upper(), kind)
        final = img.rotate(angle, expand=True, resample=Image.BICUBIC) if angle else img
        badges.append({"img": img, "final": final, "angle": angle,
                       "t0": t0, "cy": int(HEIGHT * y_frac)})
    return badges


def fade_image(img, alpha):
    out = img.copy()
    a = out.getchannel("A").point(lambda v: int(v * alpha))
    out.putalpha(a)
    return out


def paint_badges(frame, badges, t_local):
    for b in badges:
        dt = t_local - b["t0"]
        if dt < 0:
            continue
        if dt >= BADGE_ANIM:
            ov = b["final"]
        else:
            x = dt / BADGE_ANIM
            scale = 1 + 0.6 * (1 - x) ** 3           # slams in from big to normal size
            base = b["img"]
            ov = base.resize((max(1, int(base.width * scale)),
                              max(1, int(base.height * scale))), Image.BICUBIC)
            if b["angle"]:
                extra = (1 - x) * (-10 if b["angle"] < 0 else 6)
                ov = ov.rotate(b["angle"] + extra, expand=True, resample=Image.BICUBIC)
            alpha = min(1.0, dt / 0.06)
            if alpha < 1.0:
                ov = fade_image(ov, alpha)
        frame.paste(ov, (int(WIDTH / 2 - ov.width / 2), int(b["cy"] - ov.height / 2)), ov)


# =====================================================================
# Scene pictures
# =====================================================================
def cover_crop(img):
    """Crop to 9:16 from the center and resize to the working size."""
    w, h = img.size
    target = SRC_W / SRC_H
    if w / h > target:
        new_w = int(h * target)
        left = (w - new_w) // 2
        img = img.crop((left, 0, left + new_w, h))
    else:
        new_h = int(w / target)
        top = (h - new_h) // 2
        img = img.crop((0, top, w, top + new_h))
    return img.resize((SRC_W, SRC_H), Image.LANCZOS)


def prepare_image(img, mode="auto"):
    """mode 'cover': always fill the screen. mode 'auto': wide photos are shown
    whole over a blurred, darkened copy of themselves."""
    img = img.convert("RGB")
    w, h = img.size
    if mode == "cover" or w / h <= 0.8:
        return cover_crop(img)
    bg = cover_crop(img).filter(ImageFilter.GaussianBlur(40))
    bg = Image.blend(bg, Image.new("RGB", bg.size, (0, 0, 0)), 0.45)
    fg_h = max(1, int(SRC_W * h / w))
    fg = img.resize((SRC_W, fg_h), Image.LANCZOS)
    bg.paste(fg, (0, (SRC_H - fg_h) // 2))
    return bg


def make_procedural_image(idx):
    """Draws a stylized landscape: sky, stars, sun/moon, layered mountains, mist."""
    rng = np.random.default_rng(1000 + idx)
    W, H = SRC_W, SRC_H
    top, bot = PALETTES[idx % len(PALETTES)]
    top_c = np.array(top, np.float32)
    bot_c = np.array(bot, np.float32)

    t = np.linspace(0, 1, H, dtype=np.float32)[:, None, None]
    sky = top_c * (1 - t) + bot_c * t
    img = np.repeat(sky, W, axis=1)

    yy = np.arange(H, dtype=np.float32)[:, None]
    xx = np.arange(W, dtype=np.float32)[None, :]

    for _ in range(260):
        x = int(rng.integers(0, W - 3))
        y = int(rng.integers(0, int(H * 0.45)))
        b = float(rng.uniform(150, 255))
        img[y:y + 2, x:x + 2] = np.maximum(img[y:y + 2, x:x + 2], b)

    sx = rng.uniform(0.25, 0.75) * W
    sy = rng.uniform(0.22, 0.42) * H
    sr = rng.uniform(110, 190)
    dist = np.sqrt((xx - sx) ** 2 + (yy - sy) ** 2)
    glow = np.exp(-(dist / (sr * 3.2)) ** 2)[:, :, None]
    disk = np.clip((sr - dist) / 6 + 0.5, 0, 1)[:, :, None]
    sun_col = np.array([255, 240, 210], np.float32)
    img = img * (1 - 0.45 * glow) + sun_col * 0.45 * glow
    img = img * (1 - disk) + sun_col * disk

    x = np.arange(W, dtype=np.float32)
    horizon = top_c * 0.5 + bot_c * 0.5
    for k in range(5):
        ridge = np.full(W, H * (0.48 + 0.085 * k), np.float32)
        for _ in range(3):
            freq = rng.uniform(1.0, 4.0) * (1 + 0.5 * k)
            amp = rng.uniform(30, 95) * (1 + 0.2 * k)
            ridge += amp * np.sin(2 * np.pi * freq * x / W + rng.uniform(0, 6.28))
        mask = yy > ridge[None, :]
        img[mask] = horizon * (0.85 - 0.16 * k) * 0.8
        mist = 0.22 * np.exp(-((yy - (ridge[None, :] - 25)) / 75.0) ** 2)
        img = img * (1 - mist[:, :, None]) + (bot_c * 1.1) * mist[:, :, None]

    r = np.sqrt(((xx - W / 2) / (W / 2)) ** 2 + ((yy - H / 2) / (H / 2)) ** 2)
    img *= (1 - 0.5 * np.clip(r - 0.35, 0, 1))[:, :, None]
    img += rng.normal(0, 3, img.shape).astype(np.float32)
    return Image.fromarray(np.clip(img, 0, 255).astype(np.uint8))


# ---------- Cloudflare Workers AI (free plan) ----------
def cloudflare_image(prompt, index):
    """Ask Cloudflare's free FLUX model to draw a picture. Returns a PIL image or None."""
    global CF_DISABLED
    if CF_DISABLED:
        return None
    account = os.environ.get("CLOUDFLARE_ACCOUNT_ID", "").strip()
    token = os.environ.get("CLOUDFLARE_API_TOKEN", "").strip()
    if not account or not token:
        print("   Cloudflare secrets not found in this session, skipping AI pictures")
        CF_DISABLED = True
        return None

    GENERATED_DIR.mkdir(parents=True, exist_ok=True)
    full_prompt = f"{prompt[:600]}, {IMAGE_STYLE}"
    key = hashlib.md5(full_prompt.encode("utf-8")).hexdigest()[:12]
    cache = GENERATED_DIR / f"ai_{index + 1:02d}_{key}.jpg"
    if cache.exists():
        try:
            img = Image.open(cache)
            img.load()
            print(f"   scene {index + 1}: reusing saved AI picture")
            return img.convert("RGB")
        except Exception:  # noqa
            pass

    url = (f"https://api.cloudflare.com/client/v4/accounts/{account}"
           f"/ai/run/@cf/black-forest-labs/flux-1-schnell")
    body = json.dumps({"prompt": full_prompt, "steps": AI_STEPS}).encode("utf-8")
    headers = {
        "Authorization": f"Bearer {token}",
        "Content-Type": "application/json",
        "User-Agent": "Mozilla/5.0 (short-maker)",
    }

    for attempt in range(1, 4):
        try:
            req = urllib.request.Request(url, data=body, headers=headers, method="POST")
            with urllib.request.urlopen(req, timeout=120) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            b64 = (data.get("result") or {}).get("image")
            if not b64:
                raise RuntimeError(f"no picture in the answer: {str(data)[:200]}")
            img = Image.open(io.BytesIO(base64.b64decode(b64)))
            img.load()
            img = img.convert("RGB")
            img.save(cache, "JPEG", quality=92)
            time.sleep(1)
            return img
        except urllib.error.HTTPError as err:
            detail = err.read().decode("utf-8", "ignore")[:250]
            print(f"   Cloudflare attempt {attempt} failed: HTTP {err.code} {detail}")
            if err.code in (401, 402, 403):
                print("   Cloudflare says the token/account is not allowed. Skipping AI pictures.")
                CF_DISABLED = True
                return None
            if err.code == 400:
                return None
            if attempt < 3:
                time.sleep(10 * attempt)
            elif err.code == 429:
                print("   Cloudflare free allowance may be used up for today. Skipping AI pictures.")
                CF_DISABLED = True
        except Exception as err:  # noqa
            print(f"   Cloudflare attempt {attempt} failed: {err}")
            if attempt < 3:
                time.sleep(5)
    return None


# ---------- Pixabay video clips (free key) ----------
def http_get(url, timeout=60):
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (short-maker)"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def validate_clip(path):
    result = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(path), "-t", "0.5", "-f", "null", "-"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    return result.returncode == 0


def pixabay_clip(query, index):
    """Find and download a free Pixabay video clip. Returns a file path or None."""
    global PX_DISABLED
    if PX_DISABLED:
        return None
    key = os.environ.get("PIXABAY_API_KEY", "").strip()
    if not key:
        print("   Pixabay key not found in this session, skipping video clips")
        PX_DISABLED = True
        return None

    CLIPS_DIR.mkdir(parents=True, exist_ok=True)
    digest = hashlib.md5(query.encode("utf-8")).hexdigest()[:12]
    cache = CLIPS_DIR / f"clip_{index + 1:02d}_{digest}.mp4"
    if cache.exists() and cache.stat().st_size > 0 and validate_clip(cache):
        print(f"   scene {index + 1}: reusing saved clip")
        return cache

    queries = [query]
    short = " ".join(query.split()[:2])
    if short and short != query:
        queries.append(short)

    for q in queries:
        params = urllib.parse.urlencode({
            "key": key, "q": q, "per_page": 20,
            "safesearch": "true", "video_type": "film",
        })
        try:
            data = json.loads(http_get("https://pixabay.com/api/videos/?" + params).decode("utf-8"))
        except urllib.error.HTTPError as err:
            print(f"   Pixabay search failed: HTTP {err.code}")
            if err.code in (400, 401, 403):
                print("   Pixabay says the key is not accepted. Skipping video clips.")
                PX_DISABLED = True
                return None
            continue
        except Exception as err:  # noqa
            print(f"   Pixabay search failed: {err}")
            continue

        candidates = []
        for hit in data.get("hits", []):
            if float(hit.get("duration", 0) or 0) < 3:
                continue
            vids = hit.get("videos") or {}
            pick = None
            for size_name in ("medium", "large", "small"):
                v = vids.get(size_name)
                if v and v.get("url") and max(v.get("width", 0), v.get("height", 0)) >= 1280:
                    pick = v
                    break
            if not pick:
                continue
            if pick.get("size", 0) and pick["size"] > 80_000_000:
                continue
            vertical_first = 0 if pick.get("height", 0) >= pick.get("width", 0) else 1
            candidates.append((vertical_first, len(candidates), pick["url"]))
        candidates.sort()

        for _, _, url in candidates[:3]:
            try:
                part = cache.with_suffix(".part")
                part.write_bytes(http_get(url, timeout=240))
                part.replace(cache)
                if validate_clip(cache):
                    print(f"   scene {index + 1}: found a video clip for '{q}'")
                    time.sleep(1)
                    return cache
                cache.unlink()
            except Exception as err:  # noqa
                print(f"   could not download a clip: {err}")
        time.sleep(1)
    return None


def open_clip_decoder(path, seconds):
    """Starts ffmpeg decoding a clip into raw frames, looped, filling the screen."""
    vf = (f"scale={WIDTH}:{HEIGHT}:force_original_aspect_ratio=increase,"
          f"crop={WIDTH}:{HEIGHT},fps={FPS},setsar=1")
    cmd = ["ffmpeg", "-v", "error", "-stream_loop", "-1", "-i", str(path), "-an",
           "-vf", vf, "-t", f"{seconds:.3f}", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    return subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)


def get_scene_visual(index, files, sc):
    """Returns ('image', PIL image) or ('clip', path)."""
    # 1) your own pictures in scenes/ come first
    if files:
        path = files[index % len(files)]
        try:
            return ("image", prepare_image(Image.open(path)))
        except Exception as err:  # noqa
            print(f"   could not open {path.name} ({err})")
    # 2) a real moving clip from Pixabay
    if USE_PIXABAY_CLIPS and sc.get("clip"):
        print(f"   scene {index + 1}: looking for a video clip: '{sc['clip']}'...")
        clip = pixabay_clip(sc["clip"], index)
        if clip is not None:
            return ("clip", clip)
        print(f"   scene {index + 1}: no clip found, using a picture instead")
    # 3) Cloudflare free AI
    if USE_CLOUDFLARE_AI:
        print(f"   scene {index + 1}: asking Cloudflare AI to draw a picture...")
        img = cloudflare_image(sc["visual"], index)
        if img is not None:
            return ("image", prepare_image(img, mode="cover"))
        print(f"   scene {index + 1}: no AI picture, drawing artwork instead")
    # 4) backup: artwork drawn by this script
    return ("image", make_procedural_image(index))


def camera(style, p):
    e = p * p * (3 - 2 * p)  # smooth start and stop
    if style == 0:    # slow zoom in
        return 1 + (ZOOM - 1) * e, 0.5, 0.42 + 0.16 * e
    if style == 1:    # zoom out
        return ZOOM - (ZOOM - 1) * e, 0.5, 0.58 - 0.16 * e
    if style == 2:    # pan left to right
        return ZOOM, e, 0.5
    return ZOOM, 1 - e, 0.5   # pan right to left


# =====================================================================
# Motion effects on still pictures: fog, dust/embers, flicker
# =====================================================================
def make_fog_texture():
    """Soft cloud texture that loops sideways. Values are the fog opacity."""
    rng = np.random.default_rng(11)
    grid = rng.random((10, 6)).astype(np.float32)
    grid = np.tile(grid, (1, 2))
    small = Image.fromarray((grid * 255).astype(np.uint8))
    big = small.resize((WIDTH * 2, HEIGHT), Image.BICUBIC)
    tex = np.asarray(big, dtype=np.float32) / 255.0
    tex = np.clip((tex - 0.35) / 0.65, 0, 1)
    ybias = np.linspace(0.35, 1.0, HEIGHT, dtype=np.float32)[:, None]
    return (tex * ybias * FOG_STRENGTH).astype(np.float32)


def make_sprites():
    sprites = {}
    for r in (2, 3, 4):
        size = r * 4 + 1
        c = size // 2
        yy, xx = np.mgrid[0:size, 0:size]
        d2 = (xx - c) ** 2 + (yy - c) ** 2
        sprites[r] = np.exp(-d2 / (2 * (r / 1.6) ** 2)).astype(np.float32)
    return sprites


def make_particles(rng):
    particles = []
    for _ in range(PARTICLE_COUNT):
        particles.append({
            "x": float(rng.uniform(0, WIDTH)),
            "y": float(rng.uniform(0, HEIGHT)),
            "vx": float(rng.uniform(-15, 15)),
            "vy": float(rng.uniform(-55, -12)),
            "r": int(rng.choice([2, 3, 4])),
            "ph": float(rng.uniform(0, 6.28)),
        })
    return particles


def draw_particles(arr, particles, sprites, t):
    for p in particles:
        x = (p["x"] + p["vx"] * t + 25 * math.sin(p["ph"] + t * 1.1)) % WIDTH
        y = (p["y"] + p["vy"] * t) % HEIGHT
        twinkle = 0.55 + 0.45 * math.sin(p["ph"] * 3 + t * 2.2)
        sp = sprites[p["r"]]
        h = sp.shape[0] // 2
        x0, y0 = int(x) - h, int(y) - h
        xs0, ys0 = max(0, x0), max(0, y0)
        xs1, ys1 = min(WIDTH, x0 + sp.shape[1]), min(HEIGHT, y0 + sp.shape[0])
        if xs1 <= xs0 or ys1 <= ys0:
            continue
        piece = sp[ys0 - y0: ys1 - y0, xs0 - x0: xs1 - x0] * (twinkle * PARTICLE_BRIGHT)
        arr[ys0:ys1, xs0:xs1] += piece[:, :, None] * PARTICLE_COLOR


# =====================================================================
# Audio: music, sound effects, ducking, mix
# =====================================================================
def note(midi):
    return 440.0 * 2 ** ((midi - 69) / 12)


def add_at(out, start_sec, wave_data, gain=1.0):
    """Adds a short sound into a longer track at a given time."""
    i0 = int(round(start_sec * SR))
    if i0 >= len(out) or i0 < -len(wave_data):
        return
    skip = max(0, -i0)
    i0 = max(0, i0)
    w = wave_data[skip:]
    i1 = min(len(out), i0 + len(w))
    if i1 <= i0:
        return
    out[i0:i1] += (w[: i1 - i0] * gain).astype(np.float32)


def make_kick():
    n = int(0.3 * SR)
    t = np.arange(n) / SR
    freq = 45 + 95 * np.exp(-t * 28)
    phase = 2 * np.pi * np.cumsum(freq) / SR
    return (np.sin(phase) * np.exp(-t * 9)).astype(np.float32)


def make_hat():
    n = int(0.06 * SR)
    t = np.arange(n) / SR
    rng = np.random.default_rng(5)
    x = np.diff(rng.standard_normal(n), prepend=0.0)
    return (x * np.exp(-t * 80)).astype(np.float32)


def make_bass(f):
    n = int(0.55 * SR)
    t = np.arange(n) / SR
    w = np.sin(2 * np.pi * f * t) * np.exp(-t * 3.2) + 0.25 * np.sin(4 * np.pi * f * t) * np.exp(-t * 6)
    return w.astype(np.float32)


def make_pad(chord, dur):
    n = int(dur * SR)
    t = np.arange(n) / SR
    env = np.clip(np.minimum(t / 1.5, (dur - t) / 1.5), 0, 1)
    w = np.zeros(n, np.float32)
    for m in chord:
        f = note(m)
        for det in (-0.004, 0.0, 0.004):
            w += np.sin(2 * np.pi * f * (1 + det) * t)
    return (w * env * 0.03).astype(np.float32)


def make_pluck(f):
    n = int(0.5 * SR)
    t = np.arange(n) / SR
    w = np.sin(2 * np.pi * f * t) * np.exp(-t * 7) + 0.4 * np.sin(4 * np.pi * f * t) * np.exp(-t * 10)
    return w.astype(np.float32)


def make_procedural_music(seconds):
    """A moody documentary-style loop: soft pulse, bass, pad, echoing plucks (Am F Dm E)."""
    n = int(seconds * SR) + SR
    out = np.zeros(n, np.float32)
    arp = np.zeros(n, np.float32)
    beat = 60.0 / 100.0
    chords = [[57, 60, 64], [53, 57, 60], [50, 53, 57], [52, 56, 59]]
    roots = [45, 41, 38, 40]
    chord_len = 8 * beat

    kick, hat = make_kick(), make_hat()
    kick_gain = [0.50, 0.20, 0.34, 0.20]
    for b in range(int(seconds / beat) + 8):
        add_at(out, b * beat, kick, kick_gain[b % 4])
        add_at(out, b * beat + beat / 2, hat, 0.05)

    pos, k = 0.0, 0
    while pos < seconds + 1:
        chord = chords[k % 4]
        add_at(out, pos, make_pad(chord, chord_len + 1.2), 1.0)
        bass = make_bass(note(roots[k % 4]))
        for b in range(8):
            add_at(out, pos + b * beat, bass, 0.35 if b % 2 == 0 else 0.20)
        pattern = [chord[0] + 12, chord[1] + 12, chord[2] + 12, chord[1] + 12]
        for s in range(16):
            add_at(arp, pos + s * beat / 2, make_pluck(note(pattern[s % 4])), 0.10)
        pos += chord_len
        k += 1

    delay = int(beat * 0.75 * SR)
    echo = np.zeros_like(arp)
    echo[delay:] = arp[:-delay]
    out += arp + 0.4 * echo
    return out


def get_music(n):
    files = sorted(p for p in MUSIC_DIR.glob("*") if p.suffix.lower() in AUDIO_EXT) if MUSIC_DIR.exists() else []
    music = None
    if files:
        try:
            print(f"   using your music file: {files[0].name}")
            music = load_audio(files[0])
        except Exception as err:  # noqa
            print(f"   could not read music file ({err}), using generated music")
    if music is None or len(music) == 0:
        print("   no music file found, generating background music")
        music = make_procedural_music(n / SR)
    music = np.tile(music, int(math.ceil(n / len(music))))[:n].astype(np.float32)
    fade_in, fade_out = int(1.0 * SR), int(2.0 * SR)
    music[:fade_in] *= np.linspace(0, 1, fade_in, dtype=np.float32)
    music[-fade_out:] *= np.linspace(1, 0, fade_out, dtype=np.float32)
    rms = float(np.sqrt(np.mean(music ** 2))) + 1e-9
    return music * (MUSIC_LEVEL / rms)


def make_whoosh():
    n = int(0.8 * SR)
    rng = np.random.default_rng(7)
    noise = rng.standard_normal(n).astype(np.float32)
    t = np.linspace(0, 1, n, dtype=np.float32)
    alpha = 0.02 + 0.6 * t ** 2
    y = np.zeros(n, np.float32)
    prev = 0.0
    for i in range(n):
        prev += alpha[i] * (noise[i] - prev)
        y[i] = prev
    y *= np.sin(np.pi * t ** 0.8) ** 2
    return y / (np.max(np.abs(y)) + 1e-9)


def get_whoosh():
    files = sorted(p for p in SFX_DIR.glob("*") if p.suffix.lower() in AUDIO_EXT) if SFX_DIR.exists() else []
    if files:
        try:
            print(f"   using your sound effect: {files[0].name}")
            w = load_audio(files[0])[: int(1.5 * SR)]
            if len(w) > 0:
                return w / (np.max(np.abs(w)) + 1e-9)
        except Exception as err:  # noqa
            print(f"   could not read sfx file ({err}), using generated whoosh")
    print("   no sfx file found, generating whoosh")
    return make_whoosh()


def make_thud():
    """Heavy stamp-slam sound."""
    n = int(0.45 * SR)
    t = np.arange(n) / SR
    freq = 40 + 110 * np.exp(-t * 30)
    phase = 2 * np.pi * np.cumsum(freq) / SR
    body = np.sin(phase) * np.exp(-t * 10)
    rng = np.random.default_rng(3)
    click = rng.standard_normal(n) * np.exp(-t * 160) * 0.35
    out = body + click
    return (out / (np.max(np.abs(out)) + 1e-9)).astype(np.float32)


def make_impact():
    """Deep cinematic boom for the opening hit."""
    n = int(1.4 * SR)
    t = np.arange(n) / SR
    freq = 30 + 90 * np.exp(-t * 14)
    phase = 2 * np.pi * np.cumsum(freq) / SR
    boom = np.sin(phase) * np.exp(-t * 2.6)
    rng = np.random.default_rng(9)
    rumble = np.convolve(rng.standard_normal(n), np.ones(6) / 6, mode="same") * np.exp(-t * 9) * 0.6
    out = boom + rumble
    return (out / (np.max(np.abs(out)) + 1e-9)).astype(np.float32)


def duck_curve(speech_spans, total_seconds, n):
    rate = 100
    m = int(total_seconds * rate) + 2
    mask = np.zeros(m, np.float32)
    for s, e in speech_spans:
        mask[int(s * rate): int(e * rate) + 1] = 1.0
    target = 1.0 - mask * (1.0 - DUCK_FACTOR)
    a_down = 1 - math.exp(-1 / rate / 0.06)   # quick duck
    a_up = 1 - math.exp(-1 / rate / 0.45)     # slow recovery
    env = np.empty(m, np.float32)
    cur = 1.0
    for i in range(m):
        tv = float(target[i])
        cur += (a_down if tv < cur else a_up) * (tv - cur)
        env[i] = cur
    return np.interp(np.arange(n) / SR, np.arange(m) / rate, env).astype(np.float32)


def mix_audio(scenes, total_seconds, out_wav):
    n = int(math.ceil(total_seconds * SR))

    voice = np.zeros(n, np.float32)
    for sc in scenes:
        o = int(round(sc["offset"] * SR))
        seg = sc["voice"][: max(0, n - o)]
        voice[o:o + len(seg)] = seg

    sfx = np.zeros(n, np.float32)
    whoosh = get_whoosh()
    for k in range(1, len(scenes)):
        if k % WHOOSH_EVERY == 0:
            add_at(sfx, scenes[k]["offset"] - WHOOSH_LEAD, whoosh, WHOOSH_LEVEL)

    thud = make_thud()
    for sc in scenes:
        for b in sc["badges"]:
            add_at(sfx, sc["offset"] + b["t0"], thud, STAMP_LEVEL)
    if IMPACT_AT_START:
        add_at(sfx, 0.0, make_impact(), IMPACT_LEVEL)

    spans = []
    for sc in scenes:
        for _, s, e in sc["words"]:
            spans.append((sc["offset"] + s, sc["offset"] + e))
    music = get_music(n) * duck_curve(spans, total_seconds, n)

    mix = voice + music + sfx
    peak = float(np.max(np.abs(mix)))
    if peak > 0:
        mix *= 0.9 / peak
    pcm = (np.clip(mix, -1, 1) * 32767).astype(np.int16)
    stereo = np.repeat(pcm[:, None], 2, axis=1)
    with wave.open(str(out_wav), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        wf.writeframes(stereo.tobytes())


# =====================================================================
# Video rendering
# =====================================================================
def write_frame(proc, frame, sc, t_local):
    # opening flash on the very first frames
    if sc["index"] == 0 and HOOK_FLASH > 0 and t_local < 0.16:
        k = HOOK_FLASH * (1 - max(0.0, t_local) / 0.16)
        frame = Image.blend(frame, Image.new("RGB", frame.size, (255, 255, 255)), k)
    paint_badges(frame, sc["badges"], t_local)
    for c_start, c_stop, overlay, center in sc["captions"]:
        if c_start <= t_local < c_stop:
            paste_caption(frame, overlay, center, t_local - c_start)
            break
    proc.stdin.write(frame.tobytes())


def render_clip_scene(proc, sc, clip_path, start_f, end_f):
    """Plays a real video clip for this scene. Returns False if it could not be read."""
    dec = open_clip_decoder(clip_path, (end_f - start_f) / FPS + 0.5)
    last = None
    try:
        for f in range(start_f, end_f):
            data = dec.stdout.read(FRAME_BYTES)
            if len(data) == FRAME_BYTES:
                last = data
            elif last is None:
                return False
            else:
                data = last
            frame = Image.frombytes("RGB", (WIDTH, HEIGHT), data)
            write_frame(proc, frame, sc, f / FPS - sc["offset"])
        return True
    finally:
        try:
            dec.stdout.close()
        except Exception:  # noqa
            pass
        dec.kill()
        dec.wait()


def render_image_scene(proc, sc, src, si, start_f, end_f, fog_tex, sprites):
    erng = np.random.default_rng(500 + si)
    particles = make_particles(erng) if EFFECTS_ON else []
    ph = [float(erng.uniform(0, 6.28)) for _ in range(3)]
    fog_start = int(erng.integers(0, WIDTH))
    count = max(1, end_f - start_f)
    style = si % 4

    for f in range(start_f, end_f):
        tg = f / FPS
        t_local = tg - sc["offset"]
        p = (f - start_f) / max(1, count - 1)
        z, px, py = camera(style, p)
        if EFFECTS_ON:
            if si == 0:
                z *= 1 + HOOK_PUNCH_IN * math.exp(-t_local / 0.35)
            else:
                z *= 1 + PUNCH_IN * math.exp(-t_local / 0.22)
        bw, bh = SRC_W / z, SRC_H / z
        x0, y0 = (SRC_W - bw) * px, (SRC_H - bh) * py
        if EFFECTS_ON and SHAKE_PIXELS > 0:
            x0 += SHAKE_PIXELS * (0.6 * math.sin(tg * 9.1 + ph[2]) + 0.4 * math.sin(tg * 15.7))
            y0 += SHAKE_PIXELS * (0.6 * math.sin(tg * 8.3 + 1.3) + 0.4 * math.sin(tg * 13.1 + 0.4))
            x0 = min(max(x0, 0.0), SRC_W - bw)
            y0 = min(max(y0, 0.0), SRC_H - bh)
        frame = src.resize((WIDTH, HEIGHT), Image.BICUBIC, box=(x0, y0, x0 + bw, y0 + bh))

        if EFFECTS_ON:
            arr = np.array(frame, dtype=np.float32)
            if FLICKER > 0:
                arr *= 1 + FLICKER * (
                    0.6 * math.sin(2 * math.pi * 5.3 * tg + ph[0])
                    + 0.4 * math.sin(2 * math.pi * 11.7 * tg + ph[1])
                )
            if fog_tex is not None:
                off = int(fog_start + FOG_SPEED * tg) % WIDTH
                arr += (FOG_COLOR - arr) * fog_tex[:, off:off + WIDTH, None]
            if particles:
                draw_particles(arr, particles, sprites, tg)
            frame = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))

        write_frame(proc, frame, sc, t_local)


def render_video(scenes, audio_wav, out_path):
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{WIDTH}x{HEIGHT}", "-r", str(FPS), "-i", "-",
        "-i", str(audio_wav),
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "192k", "-shortest", "-movflags", "+faststart",
        str(out_path),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    image_files = sorted(p for p in SCENES_DIR.glob("*") if p.suffix.lower() in IMAGE_EXT) if SCENES_DIR.exists() else []
    if image_files:
        print(f"   found {len(image_files)} image(s) in scenes/ (these are used instead of clips and AI)")

    fog_tex = make_fog_texture() if (EFFECTS_ON and FOG_STRENGTH > 0) else None
    sprites = make_sprites()

    try:
        for si, sc in enumerate(scenes):
            start_f = int(round(sc["offset"] * FPS))
            end_f = int(round((sc["offset"] + sc["duration"]) * FPS))
            kind, payload = get_scene_visual(si, image_files, sc)
            if kind == "clip":
                if not render_clip_scene(proc, sc, payload, start_f, end_f):
                    print(f"   scene {si + 1}: the clip could not be played, drawing artwork instead")
                    kind, payload = "image", make_procedural_image(si)
            if kind == "image":
                render_image_scene(proc, sc, payload, si, start_f, end_f, fog_tex, sprites)
            print(f"   scene {si + 1}/{len(scenes)} done")
        proc.stdin.close()
    except BrokenPipeError:
        pass
    code = proc.wait()
    if code != 0:
        raise RuntimeError("ffmpeg failed. Scroll up to read its error message.")


# =====================================================================
# Story file
# =====================================================================
TAG_RE = re.compile(r"^(visual|clip|stamp|block|rate|pitch|voice)\s*:\s*(.*)$", re.IGNORECASE)


def read_story(text):
    scenes = []
    for block in re.split(r"\n\s*\n", text):
        if not block.strip():
            continue
        tags, lines = {}, []
        for line in block.splitlines():
            clean = line.strip()
            m = TAG_RE.match(clean)
            if m:
                tags[m.group(1).lower()] = m.group(2).strip()
            elif clean:
                lines.append(clean)
        narration = re.sub(r"\s+", " ", " ".join(lines)).strip()
        if not narration:
            continue
        rate = tags.get("rate", "")
        if rate and not re.fullmatch(r"[+-]\d+%", rate):
            print(f"   ignoring RATE: {rate} (use a form like +10% or -5%)")
            rate = ""
        pitch = tags.get("pitch", "")
        if pitch:
            if re.fullmatch(r"[+-]\d+hz", pitch, re.IGNORECASE):
                pitch = pitch[:-2] + "Hz"
            else:
                print(f"   ignoring PITCH: {pitch} (use a form like +3Hz or -2Hz)")
                pitch = ""
        scenes.append({
            "text": narration,
            "visual": tags.get("visual") or narration,
            "clip": tags.get("clip", ""),
            "stamp": tags.get("stamp", ""),
            "block": tags.get("block", ""),
            "rate": rate,
            "pitch": pitch,
            "voice": tags.get("voice", ""),
        })
    return scenes


# =====================================================================
# Main
# =====================================================================
def main():
    story_arg = sys.argv[1] if len(sys.argv) > 1 else "scripts/story.txt"
    story_path = Path(story_arg)
    if not story_path.is_absolute():
        story_path = ROOT / story_path
    if not story_path.exists():
        sys.exit(f"Story file not found: {story_path}")

    for folder in (SCENES_DIR, MUSIC_DIR, SFX_DIR, OUTPUT_DIR, GENERATED_DIR, CLIPS_DIR, VOICE_DIR):
        folder.mkdir(parents=True, exist_ok=True)

    story = read_story(story_path.read_text(encoding="utf-8").strip())
    if not story:
        sys.exit("The story file is empty.")
    n = len(story)
    print(f"Story has {n} scenes.")

    cf_ok = bool(os.environ.get("CLOUDFLARE_ACCOUNT_ID") and os.environ.get("CLOUDFLARE_API_TOKEN"))
    px_ok = bool(os.environ.get("PIXABAY_API_KEY"))
    print("Cloudflare AI pictures: " + ("keys found" if cf_ok else "keys NOT found (artwork will be used)"))
    print("Pixabay video clips:    " + ("key found" if px_ok else "key NOT found (clips will be skipped)"))

    scenes = []
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)

        print("[1/4] Creating voiceover and word timings...")
        raw = []
        for i, sc in enumerate(story):
            mp3, words, cached = synth_cached(
                sc["text"], sc["voice"] or VOICE, sc["rate"] or VOICE_RATE, sc["pitch"] or VOICE_PITCH)
            print(f"   line {i + 1}/{n}: " + ("saved voice reused" if cached else "new voice created"))
            raw.append({"mp3": mp3, "words": words, "text": sc["text"]})

        voices, wordlists = [], []
        for r in raw:
            v, w = build_voice(r["mp3"], r["words"], r["text"], 1.0)
            voices.append(v)
            wordlists.append(w)

        speech = sum(len(v) for v in voices) / SR
        pads = SCENE_PAD * n + END_PAD
        total_words = sum(len(s["text"].split()) for s in story)
        tempo = 1.0
        room = TARGET_SECONDS - pads
        if room > 5:
            need = speech / room
            if need > 1.03:
                tempo = min(MAX_SPEEDUP, need)
        if tempo != 1.0:
            print(f"   speeding narration up {tempo:.2f}x to fit about {TARGET_SECONDS} seconds")
            voices, wordlists = [], []
            for r in raw:
                v, w = build_voice(r["mp3"], r["words"], r["text"], tempo)
                voices.append(v)
                wordlists.append(w)
            speech = sum(len(v) for v in voices) / SR

        offset = 0.0
        for i, sc in enumerate(story):
            duration = len(voices[i]) / SR + SCENE_PAD + (END_PAD if i == n - 1 else 0.0)
            caps = build_captions(wordlists[i], duration, HOOK_CAPTION_SCALE if i == 0 else 1.0)
            badges = build_badges(sc, wordlists[i], duration)
            scenes.append({
                "index": i, "offset": offset, "duration": duration, "voice": voices[i],
                "words": wordlists[i], "captions": caps, "badges": badges,
                "visual": sc["visual"], "clip": sc["clip"],
            })
            offset += duration
        total = offset

        print(f"   {total_words} words, {total_words / speech:.1f} words per second, "
              f"total length {total:.1f} seconds")
        if total > TARGET_SECONDS + 2:
            print(f"   NOTE: longer than 62 seconds. Remove about {int((total - TARGET_SECONDS) * 3)} words.")
        elif total < TARGET_SECONDS - 2:
            print(f"   NOTE: shorter than 58 seconds. Add about {int((TARGET_SECONDS - total) * 3)} words.")
        else:
            print("   Length is in the 58 to 62 second range.")

        print("[2/4] Mixing audio (music ducking, sound effects)...")
        audio_wav = tmp / "mix.wav"
        mix_audio(scenes, total, audio_wav)

        print("[3/4] Finding clips and pictures, then rendering video (several minutes)...")
        out_path = OUTPUT_DIR / "short.mp4"
        render_video(scenes, audio_wav, out_path)

    print("[4/4] Done!")
    print(f"Your video is here: {out_path}")


if __name__ == "__main__":
    main()