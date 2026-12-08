"""GhostCoat engine: bakes a PNG logo into a Ghostty custom shader.

The shader draws a vertical gradient background with a faint pixelated logo
and keeps the terminal text on top. Ghostty shaders cannot load image files,
so the logo is embedded as a packed `const uint LOGO_BITS[]` array. No GUI code here:
the Qt app (ghostcoat_qt.py) and the Tk app (ghostty_shader_gui.py) share it.

Requires: Pillow, numpy.
"""

import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
from PIL import Image

if getattr(sys, "frozen", False):  # inside GhostCoat.app, whose bundle is read-only
    SETTINGS_PATH = Path.home() / "Library/Application Support/GhostCoat/ghostty_shader_gui.json"
else:
    SETTINGS_PATH = Path(__file__).with_name("ghostty_shader_gui.json")
# Ghostty reads ~/.config/ghostty on both macOS and Linux.
DEFAULT_OUTPUT = Path.home() / ".config/ghostty/shaders/ghostcoat.glsl"

LOGO_COLOR = (0.85, 0.9, 1.0)
PREVIEW_W, PREVIEW_H = 560, 350  # 16:10
GLITCH_TIME = 0.3  # seconds a broken pixel stays off
LIT_THRESHOLD = 0.1  # cells above this coverage can glitch
LOGO_LEVELS = 15  # coverage is stored in 4 bits (0..15), 8 cells per uint
GLITCH_PICK_TRIES = 24  # random cells tried to find a lit one to switch off
# Reaction envelopes ("lag"): the shader only knows the time since the last event,
# so each reaction is a small instant step (low attack), a flat hold so steady
# typing does not pulse, then a long smooth release.
# Typing erosion: every cursor change (typing, pasting) hides `erode_amount` of
# the logo pixels. Each pixel has a fixed random rank, and each change re-rolls
# the rank of an `erode_move` share of them, so the hidden set shifts a little
# with every key while the amount stays steady. The shader has no memory between
# frames (it only knows the time of the last change), so the fixed-rank pixels
# hide at once: a fade-in would restart, and flash the whole logo, on every key.
# The re-rolled pixels start from their fixed-rank state and switch to their new
# one at random moments within ERODE_CHURN, each with a short fade, so every key
# makes a few pixels sparkle on and off instead of jumping together. After the
# last change the pixels stay hidden for ERODE_HOLD, then come back one by one
# in random order over `erode_release` seconds.
ERODE_HOLD = 1.5  # seconds the eroded logo stays after the last change
ERODE_SOFT = 0.15  # how much the pixels' return overlaps (0 = one after another)
ERODE_CHURN = 0.35  # seconds over which a key's re-rolled pixels switch
ERODE_FADE = 0.08  # seconds one re-rolled pixel takes to fade
FOCUS_DIP = 0.45  # how much the logo dims on a flicker (0..1)
FOCUS_HOLD = 0.1
FOCUS_RELEASE = 1.2
FOCUS_RATE = 8.0  # flickers per second
GLOW_BOOST = 0.6  # extra opacity while typing (0.6 = up to 1.6x)
GLOW_HOLD = 0.4
GLOW_RELEASE = 3.5

DEFAULTS = {
    "png_path": "",
    "grid": 32,
    "opacity": 0.15,
    "size": 0.5,
    "boost": 1.6,
    "offset_x": 0.0,  # logo center offset, fraction of window width (+ = right)
    "offset_y": 0.0,  # logo center offset, fraction of window height (+ = up)
    "bottom": "#061430",
    "top": "#1d4f9a",
    "glitch": True,  # broken-display effect: random logo pixels blink off
    "glitch_every": 3.0,  # seconds per glitch cycle (each slot)
    "glitch_max": 2,  # max broken pixels at the same time (one per slot)
    "react_type_glitch": True,  # typing erodes the logo, pixel by pixel
    "erode_amount": 0.7,  # share of the logo hidden while typing
    "erode_move": 0.25,  # share of pixels re-rolled on each key (movement)
    "erode_release": 5.0,  # seconds for all hidden pixels to come back
    "react_focus": True,  # click/focus window: logo flickers
    "react_type_glow": True,  # typing: logo brightens, then fades
    "gloss": False,  # glass reflection over the whole terminal
    "gloss_strength": 0.08,  # how white the reflection gets (0..1)
    "window_opacity": 1.0,  # Ghostty background-opacity (written to its config)
    "window_blur": 0,  # Ghostty background-blur radius, 0 = off (written to its config)
    "flip_y": True,  # Ghostty on macOS: fragCoord origin is top-left
    "output": str(DEFAULT_OUTPUT),
}


# ---------------------------------------------------------------- settings

def load_settings():
    settings = dict(DEFAULTS)
    try:
        stored = json.loads(SETTINGS_PATH.read_text())
        settings.update({k: v for k, v in stored.items() if k in DEFAULTS})
    except (OSError, ValueError):
        pass
    return settings


def save_settings(settings):
    try:
        SETTINGS_PATH.parent.mkdir(parents=True, exist_ok=True)
        SETTINGS_PATH.write_text(json.dumps(settings, indent=2))
    except OSError:
        pass  # Remembering settings is a convenience; never block on it.


# ---------------------------------------------------------------- logo / shader

def hex_to_rgb01(hex_color):
    h = hex_color.lstrip("#")
    return tuple(int(h[i:i + 2], 16) / 255 for i in (0, 2, 4))


def logo_grid(png_path, n, boost):
    """Alpha coverage of the PNG as an n x n array in 0..1 (row 0 = top)."""
    alpha = Image.open(png_path).convert("RGBA").getchannel("A")
    bbox = alpha.getbbox()
    if bbox is None:
        raise ValueError("The PNG is fully transparent.")
    alpha = alpha.crop(bbox)
    side = max(alpha.size)
    square = Image.new("L", (side, side), 0)
    square.paste(alpha, ((side - alpha.width) // 2, (side - alpha.height) // 2))
    square = square.resize((n, n), Image.BOX)
    grid = np.clip(np.asarray(square, dtype=np.float32) / 255.0 * boost, 0.0, 1.0)
    return np.round(grid * LOGO_LEVELS) / LOGO_LEVELS  # what the shader can store


def pack_logo(grid):
    """Coverage as uints holding 8 cells of 4 bits each (cell i in bits 4*(i%8)).
    Few array elements keep shader compiles fast: GPU drivers slow down sharply
    with long constant arrays (64x64 floats took over 5 s on macOS)."""
    q = np.round(grid.ravel() * LOGO_LEVELS).astype(np.uint64)
    q = np.concatenate([q, np.zeros((-len(q)) % 8, np.uint64)]).reshape(-1, 8)
    return (q << (np.arange(8, dtype=np.uint64) * 4)).sum(axis=1).astype(np.uint32)


def lit_cells(grid):
    """Flat indices (row-major, row 0 = top) of visible logo cells."""
    return np.flatnonzero(grid > LIT_THRESHOLD)


def glitch_hash(k, s):
    """Same pseudo-random hash as glitchHash() in the shader."""
    return (math.sin(k * 12.9898 + s * 78.233) * 43758.5453) % 1.0


def pick_lit(flat, k, s):
    """A random lit cell for glitch slot `s` in cycle `k`, or -1. Mirrors pickLit()."""
    for i in range(GLITCH_PICK_TRIES):
        c = min(int(glitch_hash(k, s + 100.0 + i * 13.0) * len(flat)), len(flat) - 1)
        if flat[c] > LIT_THRESHOLD:
            return c
    return -1


def dead_cells(grid, every, slots, t):
    """Logo cells switched off at time t. Mirrors isDead() in the shader."""
    dead = set()
    flat = grid.ravel()
    if not (flat > LIT_THRESHOLD).any():
        return dead
    for s in range(slots):
        phase = t / every + s / slots
        k = math.floor(phase)
        local = (phase - k) * every
        start = glitch_hash(k, s) * (every - GLITCH_TIME)
        if start <= local < start + GLITCH_TIME:
            c = pick_lit(flat, k, s)
            if c >= 0:
                dead.add(c)
    return dead


def smoothstep(e0, e1, x):
    t = min(max((x - e0) / (e1 - e0), 0.0), 1.0)
    return t * t * (3 - 2 * t)


def release(age, hold, rel):
    """1 for `hold` seconds after an event, then a smooth fade to 0 over `rel`.
    Mirrors release() in the shader."""
    return 1.0 - smoothstep(hold, hold + rel, age)


def cell_hash(seed):
    """glitchHash(idx, seed) for every cell index, as an array."""
    return lambda size: (np.sin(np.arange(size) * 12.9898 + seed * 78.233) * 43758.5453) % 1.0


def erode_seed(change_time):
    """Seed of the hidden-pixel set; mod keeps sin() precise. Mirrors the shader."""
    return change_time % 1000.0


def erode_gone(size, amount, move, rel, seed, age):
    """How much each cell is hidden (0..1), `age` seconds after a cursor change.
    Mirrors erodeGone() in the shader."""
    base = cell_hash(300.0)(size)
    moved = cell_hash(seed + 31.0)(size) < move
    rank = np.where(moved, cell_hash(seed)(size), base)
    delay = cell_hash(seed + 57.0)(size) * ERODE_CHURN
    switch = np.clip((age - delay) / ERODE_FADE, 0.0, 1.0)
    switch = switch * switch * (3 - 2 * switch)  # smoothstep(delay, delay + FADE, age)
    to = (rank < amount).astype(float)
    gone = np.where(moved, (base < amount) + (to - (base < amount)) * switch, to)
    u = np.minimum(rank / max(amount, 1e-6), 1.0)  # the pixel's place in the return order
    back = np.clip((release(age, ERODE_HOLD, rel) - u * (1 - ERODE_SOFT)) / ERODE_SOFT, 0.0, 1.0)
    return gone * back


def effective_grid(grid, s, t, type_age, focus_age, change_time=-100.0):
    """Logo coverage after all effects at time t. Mirrors cellFactor() + isDead()
    in the shader. type_age / focus_age: seconds since last keystroke / focus;
    change_time: the last change's time (iTimeCursorChange)."""
    g = grid.copy()
    if s["glitch"]:
        g.flat[list(dead_cells(grid, s["glitch_every"], s["glitch_max"], t))] = 0.0
    if s["react_type_glitch"]:
        if type_age < ERODE_HOLD + s["erode_release"]:
            gone = erode_gone(g.size, s["erode_amount"], s["erode_move"], s["erode_release"],
                              erode_seed(change_time), type_age)
            g *= 1.0 - gone.reshape(g.shape)
    if s["react_focus"]:
        k = release(focus_age, FOCUS_HOLD, FOCUS_RELEASE)
        if k > 0 and glitch_hash(math.floor(t * FOCUS_RATE), 7.0) < 0.5:
            g *= 1.0 - FOCUS_DIP * k
    if s["react_type_glow"]:
        g *= 1.0 + GLOW_BOOST * release(type_age, GLOW_HOLD, GLOW_RELEASE)
    return g


def vec3(rgb):
    return "vec3({:.4f}, {:.4f}, {:.4f})".format(*rgb)


def build_shader(grid, s):
    n = grid.shape[0]
    words = pack_logo(grid)
    rows = ",\n".join("    " + ", ".join(f"0x{w:08x}u" for w in words[i:i + 8])
                       for i in range(0, len(words), 8))
    glitch = bool(s["glitch"]) and len(lit_cells(grid)) > 0
    return f"""// Generated by GhostCoat (ghostcoat_engine.py)
// Blue gradient background with a faint pixelated logo.

const int N = {n};
const float LOGO_OPACITY = {s["opacity"]:.3f};
const float LOGO_SIZE = {s["size"]:.3f};   // fraction of window height
const vec2 LOGO_OFFSET = vec2({s["offset_x"]:.3f}, {s["offset_y"]:.3f});  // fraction of window, +y = up
const bool FLIP_Y = {"true" if s["flip_y"] else "false"};    // true if fragCoord origin is top-left
const vec3 BOTTOM_COLOR = {vec3(hex_to_rgb01(s["bottom"]))};
const vec3 TOP_COLOR = {vec3(hex_to_rgb01(s["top"]))};
const vec3 LOGO_COLOR = {vec3(LOGO_COLOR)};

// Logo coverage, 4 bits per cell, 8 cells per uint (cell i in bits 4*(i%8)).
const uint LOGO_BITS[{len(words)}] = uint[{len(words)}](
{rows}
);

float logoAt(int idx) {{
    uint word = LOGO_BITS[idx >> 3];
    return float((word >> uint((idx & 7) * 4)) & 15u) / {float(LOGO_LEVELS):.1f};
}}

// Broken-display effect: lit logo pixels blink off at random moments.
const bool GLITCH = {"true" if glitch else "false"};
const float GLITCH_EVERY = {max(s["glitch_every"], GLITCH_TIME + 0.1):.2f};  // seconds per cycle, per slot
const float GLITCH_TIME = {GLITCH_TIME:.2f};   // seconds a pixel stays off
const int GLITCH_SLOTS = {int(s["glitch_max"])};  // max pixels off at the same time
const float LIT_THRESHOLD = {LIT_THRESHOLD:.2f};  // cells above this coverage can glitch
const int PICK_TRIES = {GLITCH_PICK_TRIES};

float glitchHash(float k, float s) {{
    return fract(sin(k * 12.9898 + s * 78.233) * 43758.5453);
}}

// A random lit cell for slot fs in cycle k (tries random cells), or -1.
int pickLit(float k, float fs) {{
    for (int i = 0; i < PICK_TRIES; i++) {{
        int c = min(int(glitchHash(k, fs + 100.0 + float(i) * 13.0) * float(N * N)), N * N - 1);
        if (logoAt(c) > LIT_THRESHOLD) return c;
    }}
    return -1;
}}

// GLITCH_SLOTS independent slots, each kills one random lit pixel once per
// cycle, so at most GLITCH_SLOTS pixels are off at the same time.
bool isDead(int idx) {{
    for (int s = 0; s < GLITCH_SLOTS; s++) {{
        float fs = float(s);
        float phase = iTime / GLITCH_EVERY + fs / float(GLITCH_SLOTS);
        float k = floor(phase);
        float local = (phase - k) * GLITCH_EVERY;
        float start = glitchHash(k, fs) * (GLITCH_EVERY - GLITCH_TIME);
        if (local >= start && local < start + GLITCH_TIME) {{
            if (pickLit(k, fs) == idx) return true;
        }}
    }}
    return false;
}}

// Reactions. Ghostty sets iTimeCursorChange when the cursor moves (typing, or
// program output) and iTimeFocus when the window gains or loses focus.
const bool REACT_TYPE_GLITCH = {"true" if s["react_type_glitch"] else "false"};
const bool REACT_FOCUS = {"true" if s["react_focus"] else "false"};
const bool REACT_TYPE_GLOW = {"true" if s["react_type_glow"] else "false"};
const float ERODE_AMOUNT = {s["erode_amount"]:.2f};  // share of the logo hidden while typing
const float ERODE_MOVE = {s["erode_move"]:.2f};  // share of pixels re-rolled on each key
const float ERODE_HOLD = {ERODE_HOLD:.2f};
const float ERODE_RELEASE = {max(s["erode_release"], 0.1):.2f};
const float ERODE_SOFT = {ERODE_SOFT:.2f};
const float ERODE_CHURN = {ERODE_CHURN:.2f};
const float ERODE_FADE = {ERODE_FADE:.2f};
const float FOCUS_DIP = {FOCUS_DIP:.2f};
const float FOCUS_HOLD = {FOCUS_HOLD:.2f};
const float FOCUS_RELEASE = {FOCUS_RELEASE:.2f};
const float FOCUS_RATE = {FOCUS_RATE:.2f};
const float GLOW_BOOST = {GLOW_BOOST:.2f};
const float GLOW_HOLD = {GLOW_HOLD:.2f};
const float GLOW_RELEASE = {GLOW_RELEASE:.2f};

// Envelope: 1 for `hold` seconds after an event, then a smooth fade over `rel`.
float release(float age, float hold, float rel) {{
    return 1.0 - smoothstep(hold, hold + rel, age);
}}

// How much cell `idx` is hidden (0..1) `age` s after the last cursor change.
// Each pixel has a fixed rank; each change re-rolls ERODE_MOVE of them, so the
// hidden set shifts with every key. Fixed pixels hide at once; re-rolled ones
// leave their fixed state at a random moment within ERODE_CHURN, with a short
// fade, so each key sparkles. Then all come back one by one, in random order.
float erodeGone(int idx, float seed, float age) {{
    float fi = float(idx);
    float base = glitchHash(fi, 300.0);
    bool moved = glitchHash(fi, seed + 31.0) < ERODE_MOVE;
    float rank = moved ? glitchHash(fi, seed) : base;
    float gone = rank < ERODE_AMOUNT ? 1.0 : 0.0;
    if (moved) {{
        float from = base < ERODE_AMOUNT ? 1.0 : 0.0;
        float delay = glitchHash(fi, seed + 57.0) * ERODE_CHURN;
        gone = mix(from, gone, smoothstep(delay, delay + ERODE_FADE, age));
    }}
    if (gone <= 0.0) return 0.0;
    float u = min(rank / ERODE_AMOUNT, 1.0);  // the pixel's place in the return order
    return gone * clamp((release(age, ERODE_HOLD, ERODE_RELEASE) - u * (1.0 - ERODE_SOFT)) / ERODE_SOFT, 0.0, 1.0);
}}

// Multiplier for one logo cell's coverage.
float cellFactor(int idx) {{
    float f = 1.0;
    float typeAge = iTime - iTimeCursorChange;
    if (REACT_TYPE_GLITCH) {{
        if (typeAge < ERODE_HOLD + ERODE_RELEASE) {{
            f *= 1.0 - erodeGone(idx, mod(iTimeCursorChange, 1000.0), typeAge);
        }}
    }}
    if (REACT_FOCUS) {{
        float k = release(iTime - iTimeFocus, FOCUS_HOLD, FOCUS_RELEASE);
        if (glitchHash(floor(iTime * FOCUS_RATE), 7.0) < 0.5) f *= 1.0 - FOCUS_DIP * k;
    }}
    if (REACT_TYPE_GLOW) {{
        f *= 1.0 + GLOW_BOOST * release(typeAge, GLOW_HOLD, GLOW_RELEASE);
    }}
    return f;
}}

// Glass reflection: a curved highlight over the upper left, like light on a
// screen, brighter toward the top. Drawn over everything, text included.
const bool GLOSS = {"true" if s["gloss"] else "false"};
const float GLOSS_STRENGTH = {s["gloss_strength"]:.3f};

float glassGloss(vec2 pos) {{  // pos: pixels, y up
    vec2 u = vec2(pos.x / iResolution.x, 1.0 - pos.y / iResolution.y);  // 0,0 = top left
    float e = pow((u.x - 0.12) / 1.25, 2.0) + pow((u.y + 0.95) / 1.42, 2.0);
    float inside = clamp((1.0 - e) * 40.0, 0.0, 1.0);  // soft edge of the curve
    return inside * (0.35 + 0.65 * clamp(1.0 - u.y / 0.5, 0.0, 1.0));
}}

void mainImage(out vec4 fragColor, in vec2 fragCoord) {{
    vec2 uv = fragCoord / iResolution.xy;
    vec4 t = texture(iChannel0, uv);  // terminal: sample with raw coordinates

    // pos: pixel position with y pointing up, whatever the platform origin.
    vec2 pos = FLIP_Y ? vec2(fragCoord.x, iResolution.y - fragCoord.y) : fragCoord;
    vec3 grad = mix(BOTTOM_COLOR, TOP_COLOR, pos.y / iResolution.y);

    float side = iResolution.y * LOGO_SIZE;
    vec2 p = (pos - (0.5 + LOGO_OFFSET) * iResolution.xy) / side + 0.5;
    if (all(greaterThanEqual(p, vec2(0.0))) && all(lessThan(p, vec2(1.0)))) {{
        ivec2 cell = ivec2(p * float(N));
        cell.y = N - 1 - cell.y;  // LOGO row 0 is the top of the image
        int idx = cell.y * N + cell.x;
        float cover = (GLITCH && isDead(idx)) ? 0.0 : logoAt(idx) * cellFactor(idx);
        grad = mix(grad, LOGO_COLOR, min(cover * LOGO_OPACITY, 1.0));
    }}

    float lum = dot(t.rgb, vec3(0.299, 0.587, 0.114));
    fragColor = vec4(mix(grad, t.rgb, smoothstep(0.05, 0.4, lum)), t.a);
    if (GLOSS) fragColor.rgb = mix(fragColor.rgb, vec3(1.0), GLOSS_STRENGTH * glassGloss(pos));
}}
"""


SHADER_TAG = "// Generated by GhostCoat"
# Shader constant -> setting, with a parser for the constant's GLSL text.
_FLOAT = float
_BOOL = lambda v: v == "true"
_ARGS = lambda v: [float(x) for x in re.findall(r"-?[\d.]+", v[v.find("("):])]  # vecN(...) values
_COLOR = lambda v: "#" + "".join(f"{round(c * 255):02x}" for c in _ARGS(v))
SHADER_SETTINGS = {
    "LOGO_OPACITY": ("opacity", _FLOAT),
    "LOGO_SIZE": ("size", _FLOAT),
    "FLIP_Y": ("flip_y", _BOOL),
    "BOTTOM_COLOR": ("bottom", _COLOR),
    "TOP_COLOR": ("top", _COLOR),
    "GLITCH": ("glitch", _BOOL),
    "GLITCH_EVERY": ("glitch_every", _FLOAT),
    "GLITCH_SLOTS": ("glitch_max", int),
    "REACT_TYPE_GLITCH": ("react_type_glitch", _BOOL),
    "REACT_FOCUS": ("react_focus", _BOOL),
    "REACT_TYPE_GLOW": ("react_type_glow", _BOOL),
    "ERODE_AMOUNT": ("erode_amount", _FLOAT),
    "ERODE_MOVE": ("erode_move", _FLOAT),
    "ERODE_RELEASE": ("erode_release", _FLOAT),
    "GLOSS": ("gloss", _BOOL),
    "GLOSS_STRENGTH": ("gloss_strength", _FLOAT),
}


def read_shader(path):
    """Settings and logo grid baked into a shader GhostCoat generated, so the app
    can start from what Ghostty shows. None if the file is not one of ours.
    Shaders from older versions lack some constants: those settings are left out."""
    try:
        source = Path(path).read_text()
    except (OSError, UnicodeDecodeError):
        return None
    if not source.startswith(SHADER_TAG):
        return None
    consts = dict(re.findall(r"^const \w+ (\w+) = ([^;]+);", source, re.M))
    settings = {}
    for name, (key, parse) in SHADER_SETTINGS.items():
        if name in consts:
            try:
                settings[key] = parse(consts[name].strip())
            except ValueError:
                pass
    offset = _ARGS(consts.get("LOGO_OFFSET", ""))
    if len(offset) == 2:
        settings["offset_x"], settings["offset_y"] = offset
    grid = None
    bits = re.search(r"LOGO_BITS\[\d+\] = uint\[\d+\]\(([^)]*)\)", source)
    n = int(consts.get("N", "0"))
    if bits and n:
        words = np.array([int(w, 16) for w in re.findall(r"0x([0-9a-fA-F]+)u", bits.group(1))], np.uint64)
        cells = (words[:, None] >> (np.arange(8, dtype=np.uint64) * 4)) & 15
        if cells.size >= n * n:
            grid = (cells.ravel()[:n * n] / LOGO_LEVELS).reshape(n, n).astype(np.float32)
            settings["grid"] = n
    return settings, grid


def validate_shader(source):
    """Compile with glslangValidator. Returns None if unavailable, else (ok, log)."""
    # Apps opened from Finder get a minimal PATH, so also look where Homebrew installs.
    path = os.pathsep.join([os.environ.get("PATH", ""), "/opt/homebrew/bin", "/usr/local/bin"])
    exe = shutil.which("glslangValidator", path=path)
    if exe is None:
        return None
    wrapped = (
        "#version 430 core\n"
        "uniform vec3 iResolution;\n"
        "uniform float iTime;\n"
        "uniform float iTimeCursorChange;\n"
        "uniform float iTimeFocus;\n"
        "uniform sampler2D iChannel0;\n"
        "layout(location = 0) out vec4 _fragColor;\n"
        f"{source}\n"
        "void main() { mainImage(_fragColor, gl_FragCoord.xy); }\n"
    )
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "shader.frag"
        path.write_text(wrapped)
        result = subprocess.run([exe, str(path)], capture_output=True, text=True)
    return result.returncode == 0, (result.stdout + result.stderr).strip()


def gradient_pixels(s, w=PREVIEW_W, h=PREVIEW_H):
    """The shader's background gradient as an (h, w, 3) float array in 0..1."""
    bottom = np.array(hex_to_rgb01(s["bottom"]), np.float32)
    top = np.array(hex_to_rgb01(s["top"]), np.float32)
    uv_y = (h - 0.5 - np.arange(h, dtype=np.float32)) / h  # image row 0 is the top of the window
    return np.ascontiguousarray(np.broadcast_to((bottom + (top - bottom) * uv_y[:, None])[:, None, :], (h, w, 3)))


def logo_region(grid, s, w=PREVIEW_W, h=PREVIEW_H):
    """Where the logo lands, with the same math as the shader: (row mask, column
    mask, coverage array for that block) or None."""
    if grid is None:
        return None
    n = grid.shape[0]
    side = h * s["size"]
    px = (np.arange(w) + 0.5 - w * (0.5 + s["offset_x"])) / side + 0.5
    py = (h * (0.5 - s["offset_y"]) - (np.arange(h) + 0.5)) / side + 0.5  # bottom-up, like fragCoord
    vx = (px >= 0) & (px < 1)
    vy = (py >= 0) & (py < 1)
    if not vx.any() or not vy.any():
        return None
    cx = (px[vx] * n).astype(int)
    rows = n - 1 - (py[vy] * n).astype(int)
    amount = np.minimum(grid[np.ix_(rows, cx)] * s["opacity"], 1.0).astype(np.float32)
    return vy, vx, amount


def blend_logo(region, amount):
    """Mix LOGO_COLOR into a block of pixels by `amount` (the shader's mix())."""
    return region + (np.array(LOGO_COLOR, np.float32) - region) * amount[..., None]


# ---------------------------------------------------------------- ghostty config

def ghostty_config_path():
    """The Ghostty config file to edit. Ghostty loads these in order and later
    files override earlier ones, so edit the last that exists, else the XDG one."""
    xdg = Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config") / "ghostty"
    candidates = [xdg / "config.ghostty", xdg / "config"]
    if sys.platform == "darwin":
        app = Path.home() / "Library/Application Support/com.mitchellh.ghostty"
        candidates += [app / "config.ghostty", app / "config"]
    existing = [p for p in candidates if p.is_file()]
    return existing[-1] if existing else xdg / "config"


def _config_key(line):
    """The key of an active `key = value` line, else None."""
    text = line.strip()
    if not text or text.startswith("#") or "=" not in text:
        return None
    return text.split("=", 1)[0].strip()


def ghostty_shaders(path):
    """Paths of the custom-shader lines in the config, in order."""
    shaders = []
    try:
        for line in Path(path).read_text().splitlines():
            if _config_key(line) == "custom-shader" and line.split("=", 1)[1].strip():
                shaders.append(ghostty_shaders_line(line, path))
    except OSError:
        pass
    return shaders


def ghostty_shaders_line(line, path):
    """The shader path of one custom-shader line, resolved like ghostty_shaders()."""
    value = line.split("=", 1)[1].strip().strip('"').lstrip("?")
    p = Path(value).expanduser()
    return p if p.is_absolute() else Path(path).parent / p


def ghostty_shader(path):
    """The GhostCoat shader the config uses, or None."""
    return next((p for p in ghostty_shaders(path) if read_shader(p) is not None), None)


def sync_with_ghostty(settings):
    """Start from what Ghostty shows: if its config uses a GhostCoat shader that is
    not the one these settings save to, or that was written after they were saved,
    take the settings and baked logo from it and save to it. Returns that shader or None."""
    shader = ghostty_shader(ghostty_config_path())
    if shader is None:
        return None
    try:
        stored = SETTINGS_PATH.stat().st_mtime
    except OSError:
        stored = 0.0
    output = Path(settings["output"] or DEFAULT_OUTPUT).expanduser()
    if output == shader and shader.stat().st_mtime <= stored:
        return None
    imported, _grid = read_shader(shader)
    settings.update(imported)
    settings["output"] = str(shader)
    settings["png_path"] = ""  # the logo is the one baked into the shader
    return shader


def read_ghostty_window(path):
    """(opacity, blur radius) set in the config, each None if not set."""
    values = {}
    try:
        for line in Path(path).read_text().splitlines():
            key = _config_key(line)
            if key:
                values[key] = line.split("=", 1)[1].strip().strip('"')
    except OSError:
        return None, None
    opacity = blur = None
    try:
        opacity = min(max(float(values["background-opacity"]), 0.0), 1.0)
    except (KeyError, ValueError):
        pass
    raw = values.get("background-blur", values.get("background-blur-radius"))
    if raw is not None:
        blur = {"true": 20, "false": 0}.get(raw.lower())
        if blur is None:
            try:
                blur = max(int(raw), 0)
            except ValueError:
                pass
    return opacity, blur


def write_ghostty_window(path, opacity, blur, shader=None):
    """Set background-opacity and background-blur in the Ghostty config, and point
    it at `shader`, keeping every other line. Existing lines are replaced in place,
    missing ones appended; a custom-shader line for another GhostCoat shader is
    replaced, other shaders are kept. The previous file is kept as <name>.bak."""
    path = Path(path)
    shader_line = None
    if shader is not None:
        shader = Path(shader).expanduser()
        current = ghostty_shaders(path)
        if shader not in current:
            ours = next((p for p in current if read_shader(p) is not None), None)
            shader_line = (ours, f"custom-shader = {shader}")
    new = {"background-opacity": f"{opacity:.2f}",
           "background-blur": str(int(blur)) if blur > 0 else "false",
           "background-blur-radius": str(int(blur))}  # Ghostty before 1.1
    try:
        old = path.read_text()
    except FileNotFoundError:
        old = ""
    lines = old.splitlines()
    seen = set()
    for i, line in enumerate(lines):
        key = _config_key(line)
        if key in new:
            lines[i] = f"{key} = {new[key]}"
            seen.add(key)
        elif key == "custom-shader" and shader_line and shader_line[0] is not None \
                and ghostty_shaders_line(line, path) == shader_line[0]:
            lines[i], shader_line = shader_line[1], None
    missing = [f"{k} = {new[k]}" for k in ("background-opacity", "background-blur") if k not in seen]
    if shader_line:
        missing.append(shader_line[1])
    if missing:
        if lines and lines[-1].strip():
            lines.append("")
        lines += missing
    path.parent.mkdir(parents=True, exist_ok=True)
    if old:
        path.with_name(path.name + ".bak").write_text(old)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text("\n".join(lines) + "\n")
    os.replace(tmp, path)


def config_line(path):
    p = Path(path).expanduser()
    try:
        shown = "~/" + str(p.relative_to(Path.home()))
    except ValueError:
        shown = str(p)
    return f"custom-shader = {shown}"
