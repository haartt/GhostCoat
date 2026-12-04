#!/usr/bin/env python3
"""Tk GUI for GhostCoat (the older app; see ghostcoat_qt.py for the new one).

Requires: Python 3 with tkinter, Pillow, numpy.
"""

import math
import time
import tkinter as tk
from pathlib import Path
from tkinter import colorchooser, filedialog, messagebox, ttk
from tkinter import font as tkfont

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageFont, ImageTk

from ghostcoat_engine import *  # noqa: F401,F403  (settings, logo, shader, preview math)


# ---------------------------------------------------------------- preview device
# The preview screen sits in a metal bezel, like the Ghostty icon: an LED dot
# matrix behind the text, a curved glass gloss, and a fake shell session that
# echoes what you type. Everything is drawn at the size shown on screen (never
# stretched), and the static layers are cached per size.

BEZEL = 34  # bezel thickness around the screen at scale 1, px
SHADOW = 18  # room around the device for its drop shadow at scale 1
CANVAS_W = PREVIEW_W + 2 * (BEZEL + SHADOW)  # whole device image at scale 1
CANVAS_H = PREVIEW_H + 2 * (BEZEL + SHADOW)
MONO_FONT_PATH = "/System/Library/Fonts/Menlo.ttc"
TERM_FONT_SIZE = 13  # at scale 1
TERM_LINE_H = 17
TERM_PAD = 12
TERM_FG = np.array((0.91, 0.93, 1.0), dtype=np.float32)
PROMPT = "ghost ~ % "
DOT_PITCH = 4.0  # LED dot spacing at scale 1, px
DOT_GAP_LEVEL = 0.5  # brightness between the dots


def _vgradient(size, top, bottom):
    w, h = size
    t = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None, None]
    rows = np.array(top, np.float32) + (np.array(bottom, np.float32) - np.array(top, np.float32)) * t
    return Image.fromarray(np.broadcast_to(rows, (h, w, 3)).astype(np.uint8))


class DeviceRenderer:
    """Draws the preview device at one scale. Make a new one when the scale changes."""

    def __init__(self, scale):
        self.scale = scale
        self.sw, self.sh = round(PREVIEW_W * scale), round(PREVIEW_H * scale)  # screen
        self.margin = round((BEZEL + SHADOW) * scale)  # screen origin in the image
        self.size = (self.sw + 2 * self.margin, self.sh + 2 * self.margin)
        self.frame = self._build_frame()
        self.dots, self.shade, self.gloss = self._build_screen_layers()
        try:
            self.font = ImageFont.truetype(MONO_FONT_PATH, max(round(TERM_FONT_SIZE * scale), 8))
        except OSError:
            self.font = ImageFont.load_default()
        self.line_h = TERM_LINE_H * scale
        self.pad = TERM_PAD * scale
        self._text_key = None
        self._text = None  # (M, C): screen = pixels * M + C, see render()
        self._base_key = None
        self._grad = self._base = None

    def _build_frame(self):
        """RGBA layer: drop shadow and metal bezel, transparent around it and in
        the screen hole. Drawn 2x larger, then scaled down for smooth edges."""
        k, ss = self.scale, 2
        size = (self.size[0] * ss, self.size[1] * ss)
        sh = SHADOW * k

        def box(inset, dy=0.0):
            return ((sh + inset * k) * ss, (sh + (inset + dy) * k) * ss,
                    size[0] - (sh + inset * k) * ss, size[1] - (sh + (inset - dy) * k) * ss)

        def mask(inset, radius, dy=0.0, sz=size, f=ss):
            m = Image.new("L", sz, 0)
            b = box(inset, dy)
            ImageDraw.Draw(m).rounded_rectangle(tuple(v * f / ss for v in b),
                                                radius=radius * k * f, fill=255)
            return m

        frame = Image.new("RGBA", size, (0, 0, 0, 0))
        # Shadow blurred at 1x (cheap), then scaled up.
        shadow = mask(2, 46, dy=7, sz=self.size, f=1).filter(ImageFilter.GaussianBlur(11 * k))
        frame.paste((0, 0, 0, 255), (0, 0), shadow.resize(size).point(lambda v: int(v * 0.55)))
        # (inset, corner radius, top color, bottom color): outer metal, bevel,
        # face, black bezel, dark lip around the glass.
        for inset, radius, top, bottom in (
                (0, 46, (238, 240, 243), (128, 133, 140)),
                (3, 43, (112, 117, 124), (226, 229, 233)),
                (6, 40, (214, 218, 223), (156, 161, 168)),
                (14, 32, (4, 5, 8), (22, 24, 30)),
                (BEZEL - 5, 22, (0, 0, 0), (10, 12, 18))):
            frame.paste(_vgradient(size, top, bottom), (0, 0), mask(inset, radius))
        rim = Image.new("RGBA", size, (0, 0, 0, 0))
        ImageDraw.Draw(rim).rounded_rectangle(box(0), radius=46 * k * ss,
                                              outline=(255, 255, 255, 150), width=ss)
        frame.alpha_composite(rim)
        frame.putalpha(ImageChops.subtract(frame.getchannel("A"), mask(BEZEL, 18)))
        return frame.resize(self.size, Image.LANCZOS)

    def _build_screen_layers(self):
        """Static screen layers: LED dot multiplier, shade (vignette + top inner
        shadow) and additive glass gloss, as float arrays."""
        w, h = self.sw, self.sh
        y, x = np.mgrid[0:h, 0:w].astype(np.float32)
        pitch = max(DOT_PITCH * self.scale, 3.0)
        dx = (x + 0.5) % pitch - pitch / 2
        dy = (y + 0.5) % pitch - pitch / 2
        r = np.hypot(dx, dy) / (pitch * 0.42)  # 1 at the dot's edge
        dot = np.clip((1.0 - r) * pitch * 0.6, 0.0, 1.0)  # soft 1-2 px edge
        dots = DOT_GAP_LEVEL + (1.0 - DOT_GAP_LEVEL) * dot

        u, v = x / w, y / h
        vig = np.clip((np.hypot((u - 0.5) * 2, (v - 0.5) * 2) - 0.75) / 0.7, 0, 1)
        top_shadow = np.clip(1.0 - v / 0.10, 0, 1) ** 2 * 0.45
        shade = 1.0 - (1.0 - 0.35 * vig ** 2) * (1.0 - top_shadow)

        # Gloss: inside a big ellipse over the top-left, brighter toward the top.
        e = ((u - 0.12) / 1.25) ** 2 + ((v + 0.95) / 1.42) ** 2
        inside = np.clip((1.0 - e) * 40.0, 0, 1)  # soft edge
        gloss = inside * (0.05 + 0.10 * np.clip(1.0 - v / 0.5, 0, 1))
        return dots[..., None], shade[..., None], gloss[..., None]

    def _text_layers(self, lines, cursor_on):
        """Everything drawn over the LED pixels, folded into two arrays so a frame
        is one multiply-add: screen = pixels * M + C. Cached until the text changes."""
        cols = max(int((self.sw - 2 * self.pad) // self.font.getlength("M")), 10)
        rows = []
        for line in lines:
            rows += [line[i:i + cols] for i in range(0, max(len(line), 1), cols)] or [""]
        rows = rows[-int((self.sh - 2 * self.pad) // self.line_h):]
        key = (tuple(rows), cursor_on)
        if key == self._text_key:
            return self._text
        text = Image.new("L", (self.sw, self.sh), 0)
        d = ImageDraw.Draw(text)
        for i, row in enumerate(rows):
            d.text((self.pad, self.pad + i * self.line_h), row, font=self.font, fill=255)
        if cursor_on:
            cx = self.pad + d.textlength(rows[-1], font=self.font)
            cy = self.pad + (len(rows) - 1) * self.line_h
            d.rectangle((cx + 1, cy, cx + max(round(self.scale * 1.5), 2), cy + self.line_h - 3), fill=255)
        a = np.asarray(text, np.float32)[..., None] / 255.0
        glow = np.asarray(text.filter(ImageFilter.GaussianBlur(3 * self.scale)), np.float32)[..., None] / 255.0
        # ((P + glow) * (1 - a) + FG * a) * (1 - shade) + gloss
        keep = 1.0 - self.shade
        m = (1.0 - a) * keep
        c = ((glow * (0.35 * TERM_FG)) * (1.0 - a) + TERM_FG * a) * keep + self.gloss
        self._text_key, self._text = key, (m, c)
        return self._text

    def render(self, grid, s, lines, cursor_on):
        """The whole device as an RGBA image of `self.size`."""
        base_key = (s["top"], s["bottom"])
        if base_key != self._base_key:  # gradient, and gradient seen through the dots
            self._grad = gradient_pixels(s, self.sw, self.sh)
            self._base = self._grad * self.dots
            self._base_key = base_key
        img = self._base.copy()
        logo = logo_region(grid, s, self.sw, self.sh)
        if logo is not None:
            vy, vx = np.flatnonzero(logo[0]), np.flatnonzero(logo[1])
            block = np.s_[vy[0]:vy[-1] + 1, vx[0]:vx[-1] + 1]
            img[block] = blend_logo(self._grad[block], logo[2]) * self.dots[block]
        m, c = self._text_layers(lines, cursor_on)
        img *= m
        img += c
        screen = Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8))
        out = Image.new("RGBA", self.size, (0, 0, 0, 0))
        m = self.margin  # black behind the glass edge, so no background shows through
        out.paste((0, 0, 0, 255), (m - 2, m - 2, m + self.sw + 2, m + self.sh + 2))
        out.paste(screen, (m, m))
        out.alpha_composite(self.frame)
        return out

    def screen_fraction(self, x, y):
        """Image position as a fraction of the screen (0..1 inside it)."""
        return (x - self.margin) / self.sw, (y - self.margin) / self.sh


# ---------------------------------------------------------------- GUI
# Native macOS look: Tk's "aqua" theme draws real AppKit controls and the system
# color names follow light/dark mode and the accent color. Layout: preview on
# the left (scales with the window), inspector on the right (scrolls), action
# bar at the bottom, standard menu bar with keyboard shortcuts.

INSPECTOR_W = 300
SECONDARY = "systemSecondaryLabelColor"
WINDOW_BG = "systemWindowBackgroundColor"
COMMAND_MASK, CONTROL_MASK = 0x8, 0x4  # event.state bits for ⌘ and ⌃ on aqua
MAX_PREVIEW_SCALE = 1.6


class ScrollFrame(ttk.Frame):
    """Vertically scrolling container; put children in `.body`."""

    def __init__(self, parent, width):
        super().__init__(parent)
        self.canvas = tk.Canvas(self, width=width, highlightthickness=0, bd=0,
                                bg=WINDOW_BG, yscrollincrement=1)
        bar = ttk.Scrollbar(self, orient="vertical", command=self.canvas.yview)
        self.canvas.configure(yscrollcommand=bar.set)
        self.canvas.grid(row=0, column=0, sticky="ns")
        bar.grid(row=0, column=1, sticky="ns")
        self.rowconfigure(0, weight=1)
        self.body = ttk.Frame(self.canvas, padding=(16, 12, 14, 16))
        win = self.canvas.create_window(0, 0, anchor="nw", window=self.body)
        self.body.bind("<Configure>", lambda _e: self.canvas.configure(
            scrollregion=self.canvas.bbox("all")))
        self.canvas.bind("<Configure>", lambda e: self.canvas.itemconfigure(win, width=e.width))
        # Bound once for the whole app; scrolls only when the pointer is over this
        # frame (Enter/Leave would fire on every child widget and drop events).
        self.bind_all("<MouseWheel>", self._on_wheel, add="+")
        self.bind_all("<TouchpadScroll>", self._on_touchpad, add="+")

    def _under_pointer(self, event):
        w = self.winfo_containing(event.x_root, event.y_root)
        while w is not None:
            if w is self:
                return True
            w = w.master
        return False

    def _on_wheel(self, event):
        if not self._under_pointer(event):
            return
        self.canvas.yview_scroll(int(-event.delta / 120 * 40) or (-1 if event.delta > 0 else 1), "units")

    def _on_touchpad(self, event):
        if not self._under_pointer(event):
            return
        _dx, dy = self.tk.splitlist(self.tk.call("tk::PreciseScrollDeltas", event.delta))
        self.canvas.yview_scroll(-int(float(dy)), "units")


class App:
    def __init__(self, root):
        self.root = root
        self.s = load_settings()
        self._grid_key = None
        self._grid = None
        self._pending = None
        self._dragging = False
        self._t0 = time.monotonic()  # preview clock, like iTime
        self._t_type = self._t_focus = self._t0 - 100.0  # like iTimeCursorChange / iTimeFocus
        self._history = []  # finished lines of the fake shell session
        self._text = ""  # characters typed on the current preview line
        self._renderer = None  # DeviceRenderer for the current preview scale
        self._resize_job = None  # pending rebuild after the window stops resizing
        self._last_frame = None  # what the canvas shows, to skip identical redraws
        self._photo = None
        self._place = (0, 0)  # device image position on the canvas
        self._thumb = None
        self.vars = {}

        root.title("GhostCoat")
        root.protocol("WM_DELETE_WINDOW", self.on_close)
        root.createcommand("tk::mac::Quit", self.on_close)  # ⌘Q saves settings too
        root.minsize(760, 520)
        sw, sh = root.winfo_screenwidth(), root.winfo_screenheight()
        root.geometry(f"{min(1180, sw - 80)}x{min(760, sh - 140)}")
        root.columnconfigure(0, weight=1)
        root.rowconfigure(0, weight=1)
        self.fonts = {
            "header": tkfont.Font(font="TkHeadingFont"),
            "small": tkfont.Font(font="TkSmallCaptionFont"),
        }
        self.fonts["header"].configure(weight="bold")

        main = ttk.Frame(root)
        main.grid(sticky="nsew")
        main.columnconfigure(0, weight=1)
        main.rowconfigure(0, weight=1)

        # Preview (left, grows with the window)
        stage = ttk.Frame(main, padding=(20, 16, 20, 8))
        stage.grid(row=0, column=0, sticky="nsew")
        stage.columnconfigure(0, weight=1)
        stage.rowconfigure(0, weight=1)
        self.canvas = tk.Canvas(stage, bg=WINDOW_BG, highlightthickness=0, bd=0,
                                width=CANVAS_W, height=CANVAS_H, takefocus=1)
        self.canvas.grid(row=0, column=0, sticky="nsew")
        self._img_id = self.canvas.create_image(0, 0, anchor="nw")
        self.canvas.bind("<Configure>", self.on_resize)
        self.canvas.bind("<Button-1>", self.start_drag)
        self.canvas.bind("<B1-Motion>", self.drag_logo)
        self.canvas.bind("<ButtonRelease-1>", lambda _e: setattr(self, "_dragging", False))
        self.canvas.bind("<Key>", self.on_key)
        self.canvas.bind("<Command-v>", self.on_paste)
        self.canvas.bind("<FocusIn>", lambda _e: self.update_hint())
        self.canvas.bind("<FocusOut>", lambda _e: self.update_hint())
        self.hint = ttk.Label(stage, foreground=SECONDARY, font=self.fonts["small"],
                              anchor="center")
        self.hint.grid(row=1, column=0, pady=(6, 0))

        ttk.Separator(main, orient="vertical").grid(row=0, column=1, rowspan=3, sticky="ns")

        # Inspector (right, scrolls)
        scroll = ScrollFrame(main, INSPECTOR_W)
        scroll.grid(row=0, column=2, rowspan=3, sticky="ns")
        self.build_inspector(scroll.body)

        # Action bar (bottom of the preview side)
        ttk.Separator(main, orient="horizontal").grid(row=1, column=0, sticky="ew")
        bar = ttk.Frame(main, padding=(20, 10, 20, 12))
        bar.grid(row=2, column=0, sticky="ew")
        bar.columnconfigure(1, weight=1)
        ttk.Label(bar, text="Ghostty config:").grid(row=0, column=0, padx=(0, 6))
        self.cfg_var = tk.StringVar()
        ttk.Entry(bar, textvariable=self.cfg_var, state="readonly").grid(row=0, column=1, sticky="ew")
        ttk.Button(bar, text="Copy", command=self.copy_config).grid(row=0, column=2, padx=(6, 16))
        ttk.Button(bar, text="Save Shader", default="active",
                   command=self.save_shader).grid(row=0, column=3)
        self.status = ttk.Label(bar, foreground=SECONDARY, font=self.fonts["small"])
        self.status.grid(row=1, column=0, columnspan=4, sticky="w", pady=(6, 0))

        self.build_menu()
        root.bind("<Activate>", self.on_focus, add="+")  # window becomes active
        root.bind("<Return>", lambda e: None if e.widget is self.canvas else self.save_shader())

        self.out_var.trace_add("write", lambda *_: self.update_output())
        self.update_output()
        self.update_hint()
        self.canvas.focus_set()
        self.redraw()
        self.animate()

    # -- layout helpers

    def build_inspector(self, body):
        body.columnconfigure(0, weight=1)

        self.section(body, "Logo", first=True)
        row = ttk.Frame(body)
        row.grid(sticky="ew", pady=(2, 4))
        row.columnconfigure(1, weight=1)
        self.thumb = tk.Canvas(row, width=36, height=36, bg=WINDOW_BG, highlightthickness=0)
        self.thumb.grid(row=0, column=0, rowspan=2, padx=(0, 8))
        self.png_var = tk.StringVar(value=self.s["png_path"])
        self.png_name = ttk.Label(row, width=18)
        self.png_name.grid(row=0, column=1, sticky="w")
        self.png_size = ttk.Label(row, foreground=SECONDARY, font=self.fonts["small"])
        self.png_size.grid(row=1, column=1, sticky="w")
        ttk.Button(row, text="Choose…", command=self.choose_png).grid(row=0, column=2, rowspan=2)
        self.png_var.trace_add("write", lambda *_: self.update_png())
        self.add_slider(body, "grid", "Pixel grid", 8, 64, 1, lambda v: f"{v:.0f} × {v:.0f}")
        self.add_slider(body, "boost", "Stroke boost", 1.0, 3.0, 0.05, "{:.2f}×".format)
        self.add_slider(body, "opacity", "Opacity", 0.0, 1.0, 0.01, "{:.0%}".format)
        self.add_slider(body, "size", "Size", 0.2, 1.0, 0.01, "{:.0%} of height".format)

        self.section(body, "Position")
        self.add_slider(body, "offset_x", "Horizontal", -0.5, 0.5, 0.01, "{:+.0%}".format)
        self.add_slider(body, "offset_y", "Vertical", -0.5, 0.5, 0.01, "{:+.0%}".format)
        row = ttk.Frame(body)
        row.grid(sticky="ew", pady=(6, 0))
        ttk.Button(row, text="Center", command=self.center_logo).pack(side="left")
        ttk.Label(row, text="or drag the logo in the preview", foreground=SECONDARY,
                  font=self.fonts["small"]).pack(side="left", padx=8)

        self.section(body, "Background")
        self.wells = {}
        for key, label in (("top", "Top color"), ("bottom", "Bottom color")):
            row = ttk.Frame(body)
            row.grid(sticky="ew", pady=3)
            ttk.Label(row, text=label).pack(side="left")
            well = tk.Canvas(row, width=52, height=22, highlightthickness=0, bg=WINDOW_BG,
                             cursor="pointinghand")
            well.pack(side="right")
            well.bind("<Button-1>", lambda _e, k=key: self.choose_color(k))
            hex_label = ttk.Label(row, foreground=SECONDARY, font=self.fonts["small"])
            hex_label.pack(side="right", padx=8)
            self.wells[key] = (well, hex_label)
        self.update_wells()

        self.section(body, "Broken Pixels")
        self.glitch_var = tk.BooleanVar(value=self.s["glitch"])
        self.check(body, "Randomly switch pixels off", self.glitch_var)
        self.add_slider(body, "glitch_max", "At the same time", 1, 10, 1, "{:.0f} max".format)
        self.add_slider(body, "glitch_every", "Cycle", 0.5, 10.0, 0.1, "{:.1f} s".format)

        self.section(body, "Typing Reactions")
        self.react_vars = {}
        self.react_vars["react_type_glitch"] = self.check(body, "Hide pixels while typing", key="react_type_glitch")
        self.add_slider(body, "erode_amount", "Hidden", 0.0, 0.95, 0.01, "{:.0%}".format)
        self.add_slider(body, "erode_move", "Movement per key", 0.0, 1.0, 0.01, "{:.0%}".format)
        self.react_vars["react_type_glow"] = self.check(body, "Glow while typing", key="react_type_glow")
        self.react_vars["react_focus"] = self.check(body, "Flicker when the window is focused", key="react_focus")

        self.section(body, "Output")
        row = ttk.Frame(body)
        row.grid(sticky="ew", pady=(2, 4))
        self.out_var = tk.StringVar(value=self.s["output"])
        self.out_name = ttk.Label(row, width=22)
        self.out_name.pack(side="left")
        ttk.Button(row, text="Change…", command=self.choose_output).pack(side="right")
        self.out_dir = ttk.Label(body, foreground=SECONDARY, font=self.fonts["small"],
                                 wraplength=INSPECTOR_W - 30)
        self.out_dir.grid(sticky="w")
        self.flip_var = tk.BooleanVar(value=self.s["flip_y"])
        self.check(body, "Flip vertically", self.flip_var)
        ttk.Label(body, text="Turn on if the logo or gradient is upside down in Ghostty.",
                  foreground=SECONDARY, font=self.fonts["small"],
                  wraplength=INSPECTOR_W - 30).grid(sticky="w")

        self.update_png()

    def section(self, parent, title, first=False):
        if not first:
            ttk.Separator(parent).grid(sticky="ew", pady=(14, 10))
        ttk.Label(parent, text=title, font=self.fonts["header"]).grid(sticky="w", pady=(0, 4))

    def check(self, parent, text, var=None, key=None):
        """Checkbox row. Pass `var`, or `key` to make one from the settings."""
        if var is None:
            var = tk.BooleanVar(value=self.s[key])
        cb = ttk.Checkbutton(parent, text=text, variable=var, command=self.on_change)
        cb.grid(sticky="w", pady=(4, 0))
        return var

    def add_slider(self, parent, key, label, lo, hi, step, fmt):
        head = ttk.Frame(parent)
        head.grid(sticky="ew", pady=(8, 0))
        ttk.Label(head, text=label).pack(side="left")
        value = ttk.Label(head, foreground=SECONDARY)
        value.pack(side="right")
        var = tk.DoubleVar(value=self.s[key])

        def moved(raw):
            v = round(float(raw) / step) * step
            v = int(round(v)) if step == 1 else round(v, 4)
            if var.get() != v:
                var.set(v)
            self.on_change()

        def show(*_):
            try:
                value.config(text=fmt(var.get()))
            except tk.TclError:
                pass
        var.trace_add("write", show)
        show()
        ttk.Scale(parent, from_=lo, to=hi, variable=var, command=moved).grid(sticky="ew")
        self.vars[key] = var

    def build_menu(self):
        root = self.root
        menubar = tk.Menu(root)
        app_menu = tk.Menu(menubar, name="apple")
        app_menu.add_command(label="About GhostCoat", command=self.about)
        menubar.add_cascade(menu=app_menu)

        file_menu = tk.Menu(menubar)
        file_menu.add_command(label="Choose Logo…", accelerator="Command-O", command=self.choose_png)
        file_menu.add_separator()
        file_menu.add_command(label="Save Shader", accelerator="Command-S", command=self.save_shader)
        file_menu.add_command(label="Save Shader As…", accelerator="Shift-Command-S",
                              command=self.save_shader_as)
        file_menu.add_separator()
        file_menu.add_command(label="Copy Config Line", command=self.copy_config)
        menubar.add_cascade(label="File", menu=file_menu)

        view_menu = tk.Menu(menubar)
        view_menu.add_command(label="Center Logo", command=self.center_logo)
        view_menu.add_command(label="Clear Preview Terminal", accelerator="Command-K",
                              command=self.clear_terminal)
        menubar.add_cascade(label="View", menu=view_menu)

        menubar.add_cascade(menu=tk.Menu(menubar, name="window"), label="Window")
        root.config(menu=menubar)
        root.bind("<Command-o>", lambda _e: self.choose_png())
        root.bind("<Command-s>", lambda _e: self.save_shader())
        root.bind("<Command-S>", lambda _e: self.save_shader_as())
        root.bind("<Command-k>", lambda _e: self.clear_terminal())

    # -- display updates

    def update_hint(self):
        if self.canvas.focus_get() is self.canvas:
            text = "Type or paste (⌘V) to try the reactions · Drag the logo to move it"
        else:
            text = "Click the preview to type into it · Drag the logo to move it"
        self.hint.config(text=text)

    def update_png(self):
        p = self.png_var.get()
        self.thumb.delete("all")
        self._thumb = None
        if not p:
            self.png_name.config(text="No logo", foreground=SECONDARY)
            self.png_size.config(text="Choose a PNG with transparency")
            return
        self.png_name.config(text=Path(p).name, foreground="systemTextColor")
        try:
            with Image.open(p) as im:
                self.png_size.config(text=f"{im.width} × {im.height} px")
                im = im.convert("RGBA")
                im.thumbnail((36, 36))
                self._thumb = ImageTk.PhotoImage(im)
            self.thumb.create_image(18, 18, image=self._thumb)
        except OSError:
            self.png_size.config(text="Cannot read this file")

    def update_wells(self):
        for key, (well, hex_label) in self.wells.items():
            well.delete("all")
            well.create_rectangle(1, 1, 51, 21, fill=self.s[key], outline="systemSeparatorColor")
            hex_label.config(text=self.s[key].upper())

    def update_output(self):
        p = Path(self.out_var.get() or DEFAULT_OUTPUT).expanduser()
        self.out_name.config(text=p.name)
        try:
            shown = "~/" + str(p.parent.relative_to(Path.home()))
        except ValueError:
            shown = str(p.parent)
        self.out_dir.config(text=shown)
        self.cfg_var.set(config_line(p))

    # -- events

    def animate(self):
        """Redraw ~12 times per second (effects and the blinking cursor)."""
        self.on_change()
        self.root.after(80, self.animate)

    def on_key(self, event):
        if event.state & (COMMAND_MASK | CONTROL_MASK):
            return  # shortcuts, not typing
        if event.keysym in ("Return", "KP_Enter"):
            self._history.append(PROMPT + self._text)
            if self._text.strip():
                self._history.append(f"zsh: command not found: {self._text.split()[0]}")
            self._history = self._history[-50:]
            self._text = ""
        elif event.keysym == "BackSpace":
            self._text = self._text[:-1]
        elif event.char and event.char.isprintable():
            self._text += event.char
        else:
            return
        self._t_type = time.monotonic()
        return "break"

    def on_paste(self, _event):
        """Paste into the preview shell in one go, like a terminal paste."""
        try:
            clip = self.root.clipboard_get()
        except tk.TclError:
            return "break"
        *done, last = (self._text + clip).split("\n")
        for line in done:
            self._history.append(PROMPT + line)
        self._history = self._history[-50:]
        self._text = "".join(ch for ch in last if ch.isprintable())
        self._t_type = time.monotonic()
        return "break"

    def clear_terminal(self):
        self._history, self._text = [], ""

    def on_focus(self, event):
        if event.widget is self.root:
            self._t_focus = time.monotonic()

    # -- state

    def collect(self):
        for key, var in self.vars.items():
            v = var.get()
            self.s[key] = int(round(v)) if isinstance(DEFAULTS[key], int) else v
        self.s["flip_y"] = self.flip_var.get()
        self.s["glitch"] = self.glitch_var.get()
        for key, var in self.react_vars.items():
            self.s[key] = var.get()
        self.s["png_path"] = self.png_var.get()
        self.s["output"] = self.out_var.get()
        return self.s

    def current_grid(self):
        """Logo grid for the current PNG/N/boost, cached; None if no usable PNG."""
        s = self.s
        key = (s["png_path"], s["grid"], s["boost"])
        if key != self._grid_key:
            self._grid_key, self._grid = key, None
            if s["png_path"]:
                try:
                    self._grid = logo_grid(s["png_path"], s["grid"], s["boost"])
                except (OSError, ValueError) as e:
                    self.status.config(text=f"Cannot read the logo: {e}")
        return self._grid

    def on_change(self):
        if self._pending is None:
            self._pending = self.root.after(30, self.redraw)

    def redraw(self):
        self._pending = None
        s = self.collect()
        now = time.monotonic()
        grid = self.current_grid()
        if grid is not None:
            grid = effective_grid(grid, s, now - self._t0,
                                  now - self._t_type, now - self._t_focus,
                                  self._t_type - self._t0)
        cursor_on = self.canvas.focus_get() is self.canvas and (
            now - self._t_type < 0.8 or (now - self._t0) % 1.2 < 0.7)
        lines = (self._history + [PROMPT + self._text])[-40:]

        cw, ch = max(self.canvas.winfo_width(), 1), max(self.canvas.winfo_height(), 1)
        if self._renderer is None:
            self._renderer = DeviceRenderer(self.fit_scale())
        r = self._renderer
        key = (None if grid is None else grid.tobytes(), tuple(lines), cursor_on, r.scale, cw, ch,
               s["top"], s["bottom"], s["size"], s["opacity"], s["offset_x"], s["offset_y"])
        if key == self._last_frame:
            return  # nothing visible changed
        self._last_frame = key

        out = r.render(grid, s, lines, cursor_on)
        x, y = (cw - out.width) // 2, (ch - out.height) // 2
        self._place = (x, y)
        if self._photo is None or (self._photo.width(), self._photo.height()) != out.size:
            self._photo = ImageTk.PhotoImage(out)
            self.canvas.itemconfigure(self._img_id, image=self._photo)
        else:
            self._photo.paste(out)
        self.canvas.coords(self._img_id, x, y)

    def fit_scale(self):
        """Largest device scale that fits the canvas, in steps of 0.02."""
        cw, ch = max(self.canvas.winfo_width(), 1), max(self.canvas.winfo_height(), 1)
        scale = min(cw / CANVAS_W, ch / CANVAS_H, MAX_PREVIEW_SCALE)
        return max(math.floor(scale * 50) / 50, 0.3)

    def on_resize(self, _event):
        """Keep the current image centered while resizing; rebuild it at the new
        size once the window has been still for a moment."""
        self.on_change()
        if self._resize_job is not None:
            self.root.after_cancel(self._resize_job)
        self._resize_job = self.root.after(150, self.rebuild_renderer)

    def rebuild_renderer(self):
        self._resize_job = None
        if self._renderer is None or self._renderer.scale != self.fit_scale():
            self._renderer = DeviceRenderer(self.fit_scale())
            self.on_change()

    # -- actions

    def screen_point(self, event):
        """Canvas event position as a fraction of the preview screen (0..1)."""
        if self._renderer is None:
            return -1.0, -1.0
        x, y = self._place
        return self._renderer.screen_fraction(event.x - x, event.y - y)

    def start_drag(self, event):
        self.canvas.focus_set()
        fx, fy = self.screen_point(event)
        self._dragging = 0 <= fx < 1 and 0 <= fy < 1
        self.drag_logo(event)

    def drag_logo(self, event):
        if not self._dragging:
            return
        fx, fy = self.screen_point(event)
        clamp = lambda v: round(min(0.5, max(-0.5, v)), 2)
        self.vars["offset_x"].set(clamp(fx - 0.5))
        self.vars["offset_y"].set(clamp(0.5 - fy))
        self.on_change()

    def center_logo(self):
        self.vars["offset_x"].set(0.0)
        self.vars["offset_y"].set(0.0)
        self.on_change()

    def choose_png(self):
        path = filedialog.askopenfilename(parent=self.root, title="Choose Logo",
                                          filetypes=[("PNG images", "*.png")])
        if path:
            self.png_var.set(path)
            self.on_change()

    def choose_color(self, key):
        title = "Top Color" if key == "top" else "Bottom Color"
        _, hex_color = colorchooser.askcolor(color=self.s[key], title=title, parent=self.root)
        if hex_color:
            self.s[key] = hex_color
            self.update_wells()
            self.on_change()

    def choose_output(self):
        current = Path(self.out_var.get() or DEFAULT_OUTPUT).expanduser()
        path = filedialog.asksaveasfilename(
            parent=self.root, title="Save Shader As", initialdir=str(current.parent),
            initialfile=current.name, defaultextension=".glsl",
            filetypes=[("GLSL shader", "*.glsl"), ("All files", "*")])
        if path:
            self.out_var.set(path)
        return bool(path)

    def save_shader_as(self):
        if self.choose_output():
            self.save_shader()

    def copy_config(self):
        self.root.clipboard_clear()
        self.root.clipboard_append(self.cfg_var.get())
        self.status.config(text="Config line copied to the clipboard.")

    def about(self):
        messagebox.showinfo("About GhostCoat", "GhostCoat",
                            detail="Bakes a gradient and a pixel logo into a Ghostty custom shader.",
                            parent=self.root)

    def save_shader(self):
        s = self.collect()
        grid = self.current_grid()
        if grid is None:
            messagebox.showerror("No logo", "Choose a PNG logo before saving the shader.",
                                 parent=self.root)
            return
        source = build_shader(grid, s)

        check = validate_shader(source)
        if check is not None and not check[0]:
            if not messagebox.askyesno(
                    "The shader has errors",
                    "glslangValidator reported errors. Save anyway?",
                    detail=check[1][:2000], icon="warning", parent=self.root):
                return

        out = Path(s["output"] or DEFAULT_OUTPUT).expanduser()
        try:
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(source)
        except OSError as e:
            messagebox.showerror("Could not save the shader", str(e), parent=self.root)
            return
        save_settings(s)
        validated = "checked" if check else "not checked: glslangValidator is not installed"
        self.status.config(text=f"Saved {out.name} at {time.strftime('%H:%M')} ({validated}). "
                                "Reload Ghostty with ⌘⇧, to see it.")

    def on_close(self):
        save_settings(self.collect())
        self.root.destroy()


def main():
    root = tk.Tk()
    App(root)
    root.mainloop()


if __name__ == "__main__":
    main()
