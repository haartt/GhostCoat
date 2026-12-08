#!/usr/bin/env python3
"""GhostCoat: bake a gradient and a pixel logo into a Ghostty custom shader.

Qt app for macOS and Linux. The preview runs the exact shader that gets saved,
on the GPU, with the inputs Ghostty gives it (time, cursor changes, focus) and a
fake terminal as its iChannel0, so what you see here is what Ghostty shows.

Requires: PySide6, Pillow, numpy.  Run: .venv/bin/python ghostcoat_qt.py
"""

import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from PySide6.QtCore import QEvent, QPointF, QRectF, QSize, Qt, QTimer, Signal
from PySide6.QtGui import (QAction, QColor, QFont, QFontDatabase, QFontMetricsF, QIcon,
                           QImage, QKeySequence, QLinearGradient, QPainter, QPalette, QPen,
                           QPixmap, QRadialGradient, QSurfaceFormat, QVector3D, QVector4D)
from PySide6.QtOpenGL import (QOpenGLShader, QOpenGLShaderProgram, QOpenGLTexture,
                              QOpenGLVertexArrayObject)
from PySide6.QtOpenGLWidgets import QOpenGLWidget
from PySide6.QtWidgets import (QApplication, QCheckBox, QColorDialog, QFileDialog, QFrame,
                               QHBoxLayout, QLabel, QLineEdit, QMainWindow, QMessageBox,
                               QPushButton, QScrollArea, QSlider, QVBoxLayout, QWidget)

import ghostcoat_engine as eng

MAC = sys.platform == "darwin"
MOD = "⌘" if MAC else "ctrl+"

# Look: monospace, hairlines, one accent. Light or dark follows the system
# setting, the accent follows the system accent color; C holds the colors in use.
THEMES = {
    "dark": {"bg": "#0b0c0f", "line": "#1f232b", "text": "#c9ced8", "dim": "#646b78",
             "error": "#ff8080", "accent": "#8ab4ff"},
    "light": {"bg": "#f3f4f6", "line": "#dadde3", "text": "#1e2228", "dim": "#7b828e",
              "error": "#c62828", "accent": "#2f6fd6"},
}
C = dict(THEMES["dark"], dark=True)
PANEL_W = 330
FONT_SIZE = 12

TERM_BG = QColor("#000000")  # Ghostty's iChannel0: the terminal with its own background
TERM_FG = QColor("#e6e8ee")
TERM_FONT_PT = 13
BEHIND = (0.30, 0.32, 0.36)  # stand-in for the blurred desktop behind a translucent window
PROMPT = "ghost ~ % "

# Preview device, in units of the 560 x 350 screen (scaled with the window).
BEZEL = 34  # frame thickness around the screen
SHADOW = 18  # room around the frame for its drop shadow
SCREEN_RADIUS = 18
# Frame layers, outside in: (inset, corner radius, top color, bottom color):
# outer metal, bevel, face, black bezel, dark lip around the glass.
FRAME = {
    "light": ((0, 46, (238, 240, 243), (128, 133, 140)),
              (3, 43, (112, 117, 124), (226, 229, 233)),
              (6, 40, (214, 218, 223), (156, 161, 168)),
              (14, 32, (4, 5, 8), (22, 24, 30)),
              (BEZEL - 5, 22, (0, 0, 0), (0, 0, 0))),
    "dark": ((0, 46, (112, 116, 124), (40, 42, 48)),
             (3, 43, (32, 34, 39), (104, 108, 116)),
             (6, 40, (78, 82, 90), (48, 51, 57)),
             (14, 32, (4, 5, 8), (16, 18, 22)),
             (BEZEL - 5, 22, (0, 0, 0), (0, 0, 0))),
}


def mono_family():
    """A good monospace font that exists here (SF Mono ships inside Terminal.app)."""
    sf = Path("/System/Applications/Utilities/Terminal.app/Contents/Resources/Fonts/SF-Mono-Regular.otf")
    if sf.exists():
        QFontDatabase.addApplicationFont(str(sf))
    families = set(QFontDatabase.families())
    for name in ("JetBrains Mono", "SF Mono", "Menlo", "DejaVu Sans Mono", "Liberation Mono"):
        if name in families:
            return name
    return QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont).family()


def system_theme(app):
    """The colors the system asks for: light or dark, and its accent color."""
    scheme = app.styleHints().colorScheme()
    if scheme == Qt.ColorScheme.Unknown:  # e.g. some Linux desktops: judge by the palette
        dark = app.palette().color(QPalette.ColorRole.Window).lightness() < 128
    else:
        dark = scheme == Qt.ColorScheme.Dark
    theme = dict(THEMES["dark" if dark else "light"], dark=dark)
    accent = app.palette().color(QPalette.ColorRole.Accent)
    if accent.isValid() and accent.saturation() > 40:  # a gray accent means "none set"
        if dark and accent.lightness() < 140:
            accent = accent.lighter(135)
        theme["accent"] = accent.name()
    return theme


def stylesheet(family):
    BG, LINE, TEXT, DIM, ACCENT, ERROR = (C[k] for k in ("bg", "line", "text", "dim", "accent", "error"))
    return f"""
    * {{ font-family: "{family}"; font-size: {FONT_SIZE}px; color: {TEXT}; }}
    QMainWindow, QWidget#root, QScrollArea, QWidget#panel {{ background: {BG}; }}
    QScrollArea {{ border: none; }}
    QFrame#hline, QFrame#vline {{ background: {LINE}; border: none; }}
    QLabel[dim="true"] {{ color: {DIM}; }}
    QLabel#error {{ color: {ERROR}; }}
    QSlider {{ min-height: 18px; }}
    QSlider::groove:horizontal {{ height: 2px; background: {LINE}; }}
    QSlider::sub-page:horizontal {{ height: 2px; background: {ACCENT}; }}
    QSlider::handle:horizontal {{ background: {TEXT}; width: 6px; height: 14px; margin: -6px 0; }}
    QSlider::handle:horizontal:hover {{ background: {ACCENT}; }}
    QCheckBox {{ spacing: 8px; min-height: 24px; }}
    QCheckBox::indicator {{ width: 9px; height: 9px; border: 1px solid {DIM}; background: transparent; }}
    QCheckBox::indicator:hover {{ border-color: {TEXT}; }}
    QCheckBox::indicator:checked {{ background: {ACCENT}; border-color: {ACCENT}; }}
    QPushButton {{ background: transparent; border: 1px solid {LINE}; padding: 4px 10px; }}
    QPushButton:hover {{ border-color: {DIM}; }}
    QPushButton:pressed {{ background: {LINE}; }}
    QPushButton#primary {{ border-color: {ACCENT}; color: {ACCENT}; padding: 5px 16px; }}
    QPushButton#primary:hover {{ background: {ACCENT}; color: {BG}; }}
    QLineEdit {{ background: transparent; border: none; border-bottom: 1px solid {LINE};
                 padding: 2px 0; selection-background-color: {ACCENT}; selection-color: {BG}; }}
    QLineEdit:focus {{ border-bottom-color: {ACCENT}; }}
    QLineEdit[readOnly="true"] {{ color: {DIM}; border-bottom-color: transparent; }}
    QScrollBar:vertical {{ width: 6px; background: transparent; margin: 0; }}
    QScrollBar::handle:vertical {{ background: {LINE}; min-height: 30px; }}
    QScrollBar::handle:vertical:hover {{ background: {DIM}; }}
    QScrollBar::add-line, QScrollBar::sub-line, QScrollBar::add-page, QScrollBar::sub-page
        {{ height: 0; background: none; }}
    QMenuBar {{ background: {BG}; }}
    QMenuBar::item:selected, QMenu::item:selected {{ background: {LINE}; }}
    QMenu {{ background: {BG}; border: 1px solid {LINE}; }}
    QToolTip {{ background: {BG}; color: {TEXT}; border: 1px solid {LINE}; }}
    """


def hline():
    f = QFrame()
    f.setObjectName("hline")
    f.setFixedHeight(1)
    return f


def vline():
    f = QFrame()
    f.setObjectName("vline")
    f.setFixedWidth(1)
    return f


def dim_label(text=""):
    lab = QLabel(text)
    lab.setProperty("dim", True)
    return lab


# ---------------------------------------------------------------- preview

VERTEX_SHADER = """#version 330 core
void main() {
    vec2 p = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2);  // one full-screen triangle
    gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);
}
"""

# Ghostty's uniforms and macros, then the generated shader, then a main() that
# also rounds the screen's corners into the black lip of the bezel.
FRAGMENT_HEAD = """#version 330 core
uniform vec3 iResolution;
uniform float iTime;
uniform float iTimeDelta;
uniform float iFrameRate;
uniform int iFrame;
uniform vec4 iMouse;
uniform vec4 iDate;
uniform sampler2D iChannel0;
uniform vec3 iChannelResolution[4];
uniform vec4 iCurrentCursor;
uniform vec4 iPreviousCursor;
uniform vec4 iCurrentCursorColor;
uniform vec4 iPreviousCursorColor;
uniform int iCurrentCursorStyle;
uniform int iPreviousCursorStyle;
uniform int iCursorVisible;
uniform float iTimeCursorChange;
uniform float iTimeFocus;
uniform int iFocus;
#define CURSORSTYLE_BLOCK 0
#define CURSORSTYLE_BLOCK_HOLLOW 1
#define CURSORSTYLE_BAR 2
#define CURSORSTYLE_UNDERLINE 3
#define CURSORSTYLE_LOCK 4
uniform vec3 uBg;        // bezel lip, outside the rounded corners
uniform vec3 uBehind;    // what shows through a translucent window (blurred desktop)
uniform float uRadius;   // corner radius, device px
uniform int uTopLeft;    // 1: fragCoord origin top-left (Ghostty on macOS)
out vec4 ghostcoatOut;
"""

FRAGMENT_TAIL = """
void main() {
    vec2 fc = gl_FragCoord.xy;  // OpenGL: bottom-left origin
    if (uTopLeft == 1) fc.y = iResolution.y - fc.y;
    vec4 c;
    mainImage(c, fc);
    vec2 half_ = iResolution.xy * 0.5;
    vec2 q = abs(gl_FragCoord.xy - half_) - (half_ - vec2(uRadius));
    float d = length(max(q, 0.0)) + min(max(q.x, q.y), 0.0) - uRadius;  // < 0 inside
    float inside = clamp(0.5 - d, 0.0, 1.0);
    c.rgb = mix(uBehind, c.rgb, clamp(c.a, 0.0, 1.0));  // the window over the desktop
    ghostcoatOut = vec4(mix(uBg, c.rgb, inside), 1.0);
}
"""


class Terminal:
    """Fake shell session: typed text, history, and its rendering as the
    shader's iChannel0 (terminal pixels on Ghostty's background)."""

    def __init__(self, family):
        self.history = []
        self.text = ""
        self.font = QFont(family)
        self.font.setPointSizeF(TERM_FONT_PT)
        self.opacity = 1.0  # Ghostty's background-opacity: alpha of the background

    def type(self, s):
        *done, last = (self.text + s).split("\n")
        for line in done:
            self.history.append(PROMPT + line)
            if line.strip():
                self.history.append(f"zsh: command not found: {line.split()[0]}")
        self.history = self.history[-80:]
        self.text = "".join(ch for ch in last if ch.isprintable())

    def backspace(self):
        self.text = self.text[:-1]

    def clear(self):
        self.history, self.text = [], ""

    def render(self, w, h, dpr, cursor_on):
        """(QImage w x h, cursor rect (x, y, w, h) in px, top-left origin)."""
        img = QImage(w, h, QImage.Format.Format_RGBA8888)
        bg = QColor(TERM_BG)
        bg.setAlphaF(self.opacity)
        img.fill(bg)
        p = QPainter(img)
        p.setRenderHint(QPainter.RenderHint.TextAntialiasing)
        font = QFont(self.font)
        font.setPointSizeF(TERM_FONT_PT * dpr)
        p.setFont(font)
        fm = QFontMetricsF(font)
        pad, lh, cw = 12 * dpr, fm.height() * 1.15, fm.horizontalAdvance("M")
        cols = max(int((w - 2 * pad) // cw), 10)
        rows = []
        for line in self.history + [PROMPT + self.text]:
            rows += [line[i:i + cols] for i in range(0, max(len(line), 1), cols)] or [""]
        rows = rows[-max(int((h - 2 * pad) // lh), 1):]
        p.setPen(TERM_FG)
        for i, row in enumerate(rows):
            p.drawText(QPointF(pad, pad + i * lh + fm.ascent()), row)
        cx = pad + fm.horizontalAdvance(rows[-1])
        cy = pad + (len(rows) - 1) * lh
        cursor = (cx, cy, max(2 * dpr, 2), lh)  # bar cursor, like shell integration
        if cursor_on:
            p.fillRect(QRectF(cx + dpr, cy, cursor[2], lh - 2 * dpr), TERM_FG)
        p.end()
        return img, cursor


class ShaderView(QOpenGLWidget):
    """Runs the generated Ghostty shader. Also the terminal you type into and
    the surface you drag the logo on."""

    compiled = Signal(str)  # "" when the shader compiled, else the error log
    focus_changed = Signal()
    dragged = Signal(float, float)  # logo center as a fraction of the view (0..1, top-left)

    def __init__(self, terminal):
        super().__init__()
        self.term = terminal
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.radius = 10.0  # screen corner radius, logical px (set by Device)
        self.t0 = time.monotonic()
        self.t_change = self.t_focus = -100.0  # like iTimeCursorChange / iTimeFocus
        self.top_left = True
        self._source = None
        self._compile = False
        self._program = None
        self._vao = None
        self._tex = None
        self._tex_key = None
        self._cursor = (0, 0, 2, 16)
        self._prev_cursor = self._cursor
        self._frame = 0
        self._grab = None  # press point minus logo center (logical px) while dragging
        self.logo = (0.0, 0.0, 0.5)  # offset_x, offset_y, size: where the logo is drawn
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.update)
        self.timer.start(16)

    def now(self):
        return time.monotonic() - self.t0

    def set_shader(self, source):
        self._source = source
        self._compile = True
        self.update()

    def changed(self):
        """The terminal changed (typing, paste): like a cursor change in Ghostty."""
        self.t_change = self.now()
        self._prev_cursor = self._cursor

    # -- GL

    def initializeGL(self):
        self._vao = QOpenGLVertexArrayObject(self)
        self._vao.create()
        self.context().aboutToBeDestroyed.connect(self._release_gl)

    def _release_gl(self):
        """Free GL objects while their context still exists."""
        self.makeCurrent()
        if self._tex is not None:
            self._tex.destroy()
            self._tex = None
        self.doneCurrent()

    def _build(self):
        self._compile = False
        prog = QOpenGLShaderProgram(self)
        ok = prog.addShaderFromSourceCode(QOpenGLShader.ShaderTypeBit.Vertex, VERTEX_SHADER)
        ok = ok and prog.addShaderFromSourceCode(
            QOpenGLShader.ShaderTypeBit.Fragment, FRAGMENT_HEAD + self._source + FRAGMENT_TAIL)
        ok = ok and prog.link()
        if not ok:
            self.compiled.emit(prog.log().strip() or "shader failed to compile")
            return
        if self._program is not None:
            self._program.deleteLater()
        self._program = prog
        self.compiled.emit("")

    def _texture(self, w, h, dpr):
        t = self.now()
        cursor_on = self.hasFocus() and (t - self.t_change < 0.8 or t % 1.2 < 0.7)
        key = (w, h, len(self.term.history), self.term.text, cursor_on, self.top_left,
               self.term.opacity)
        if key != self._tex_key:
            img, self._cursor = self.term.render(w, h, dpr, cursor_on)
            if not self.top_left:  # bottom-left origin: Ghostty's texture is upright for it
                img = img.flipped(Qt.Orientation.Vertical)
            if self._tex is not None:
                self._tex.destroy()
            self._tex = QOpenGLTexture(img, QOpenGLTexture.MipMapGeneration.DontGenerateMipMaps)
            self._tex.setMinificationFilter(QOpenGLTexture.Filter.Linear)
            self._tex.setMagnificationFilter(QOpenGLTexture.Filter.Linear)
            self._tex.setWrapMode(QOpenGLTexture.WrapMode.ClampToEdge)
            self._tex_key = key
        return self._tex

    def paintGL(self):
        if self._compile and self._source:
            self._build()
        f = self.context().functions()
        if self._program is None:
            f.glClearColor(0.0, 0.0, 0.0, 1.0)
            f.glClear(0x4000)  # GL_COLOR_BUFFER_BIT
            return
        dpr = self.devicePixelRatioF()
        w, h = round(self.width() * dpr), round(self.height() * dpr)
        f.glViewport(0, 0, w, h)
        tex = self._texture(w, h, dpr)
        p = self._program
        p.bind()
        t = self.now()
        active = QApplication.applicationState() == Qt.ApplicationState.ApplicationActive
        p.setUniformValue("iResolution", QVector3D(w, h, 1.0))
        p.setUniformValue1f("iTime", t)
        p.setUniformValue1f("iTimeDelta", 1 / 60)
        p.setUniformValue1f("iFrameRate", 60.0)
        p.setUniformValue1i("iFrame", self._frame)
        p.setUniformValue1f("iTimeCursorChange", self.t_change)
        p.setUniformValue1f("iTimeFocus", self.t_focus)
        p.setUniformValue1i("iFocus", 1 if active else 0)
        for name, (cx, cy, cw, ch) in (("iCurrentCursor", self._cursor),
                                       ("iPreviousCursor", self._prev_cursor)):
            y = cy if self.top_left else h - cy
            p.setUniformValue(name, QVector4D(cx, y, cw, ch))
        p.setUniformValue(f"iCurrentCursorColor", QVector4D(0.9, 0.9, 0.93, 1.0))
        p.setUniformValue1i("iCurrentCursorStyle", 2)
        p.setUniformValue1i("iPreviousCursorStyle", 2)
        p.setUniformValue1i("iCursorVisible", 1)
        p.setUniformValue1i("uTopLeft", 1 if self.top_left else 0)
        p.setUniformValue("uBg", QVector3D(0.0, 0.0, 0.0))
        p.setUniformValue("uBehind", QVector3D(*BEHIND))
        p.setUniformValue1f("uRadius", self.radius * dpr)
        tex.bind(0)
        p.setUniformValue1i("iChannel0", 0)
        self._vao.bind()
        f.glDrawArrays(0x0004, 0, 3)  # GL_TRIANGLES
        self._vao.release()
        tex.release()
        p.release()
        self._frame += 1

    # -- input

    def keyPressEvent(self, e):
        if e.matches(QKeySequence.StandardKey.Paste):
            self.term.type(QApplication.clipboard().text())
        elif e.modifiers() & (Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.MetaModifier):
            return super().keyPressEvent(e)
        elif e.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            self.term.type("\n")
        elif e.key() == Qt.Key.Key_Backspace:
            self.term.backspace()
        elif e.text() and e.text().isprintable():
            self.term.type(e.text())
        else:
            return super().keyPressEvent(e)
        self.changed()

    def _logo_center(self):
        ox, oy, _size = self.logo
        return QPointF((0.5 + ox) * self.width(), (0.5 - oy) * self.height())

    def mousePressEvent(self, e):
        """Start a drag only on the logo, and keep the point grabbed under the
        mouse, so a click elsewhere just focuses the terminal."""
        self.setFocus()
        self._grab = None
        if e.button() != Qt.MouseButton.LeftButton:
            return
        grab = e.position() - self._logo_center()
        half = self.logo[2] * self.height() / 2
        if abs(grab.x()) <= half and abs(grab.y()) <= half:
            self._grab = grab
            self.setCursor(Qt.CursorShape.ClosedHandCursor)

    def mouseMoveEvent(self, e):
        if self._grab is not None:
            c = e.position() - self._grab
            self.dragged.emit(c.x() / self.width(), c.y() / self.height())

    def mouseReleaseEvent(self, _e):
        if self._grab is not None:
            self._grab = None
            self.unsetCursor()

    def focusInEvent(self, e):
        super().focusInEvent(e)
        self.focus_changed.emit()

    def focusOutEvent(self, e):
        super().focusOutEvent(e)
        self.focus_changed.emit()


class Device(QWidget):
    """The preview as a little display: drop shadow, metal frame, black bezel
    with a power LED that lights while the preview has focus, and the shader
    view as its screen. Keeps the screen at 16:10 and scales with the widget."""

    def __init__(self, view):
        super().__init__()
        self.view = view
        view.setParent(self)
        self.k = 1.0
        self.outer = QRectF()
        self._shadow_key = self._shadow = None

    def resizeEvent(self, _e):
        uw = eng.PREVIEW_W + 2 * (BEZEL + SHADOW)
        uh = eng.PREVIEW_H + 2 * (BEZEL + SHADOW)
        self.k = k = min(self.width() / uw, self.height() / uh)
        sw, sh, m = round(eng.PREVIEW_W * k), round(eng.PREVIEW_H * k), round((BEZEL + SHADOW) * k)
        x, y = (self.width() - sw - 2 * m) // 2, (self.height() - sh - 2 * m) // 2
        self.outer = QRectF(x, y, sw + 2 * m, sh + 2 * m)
        self.view.radius = SCREEN_RADIUS * k
        self.view.setGeometry(x + m, y + m, sw, sh)

    def box(self, inset, dy=0.0):
        """The frame's rect `inset` units inside its outer edge."""
        k, s = self.k, SHADOW * self.k
        return self.outer.adjusted(s + inset * k, s + (inset + dy) * k,
                                   -(s + inset * k), -(s + (inset - dy) * k))

    def shadow_rect(self):
        """Where the shadow image goes: self.outer plus room for the blur to fade out."""
        pad = 3 * 11 * self.k  # 3 sigma
        return self.outer.adjusted(-pad, -pad, pad, pad)

    def shadow(self):
        """Soft drop shadow image for shadow_rect(), blurred at quarter size (it is blurry anyway)."""
        rect = self.shadow_rect()
        key = (rect.width(), rect.height(), C["dark"])
        if key != self._shadow_key:
            q = 0.25
            w, h = max(round(rect.width() * q), 1), max(round(rect.height() * q), 1)
            b = self.box(2, dy=7).translated(-rect.topLeft())
            mask = Image.new("L", (w, h), 0)
            ImageDraw.Draw(mask).rounded_rectangle(
                (b.left() * q, b.top() * q, b.right() * q, b.bottom() * q), radius=46 * self.k * q, fill=255)
            mask = mask.filter(ImageFilter.GaussianBlur(11 * self.k * q))
            alpha = 0.7 if C["dark"] else 0.5
            rgba = np.zeros((h, w, 4), np.uint8)
            rgba[..., 3] = (np.asarray(mask, np.float32) * alpha).astype(np.uint8)
            img = QImage(rgba.data, w, h, 4 * w, QImage.Format.Format_RGBA8888)
            self._shadow, self._shadow_key = img.copy(), key
        return self._shadow

    def paintEvent(self, _e):
        k = self.k
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        p.drawImage(self.shadow_rect(), self.shadow())
        p.setPen(Qt.PenStyle.NoPen)
        for inset, radius, top, bottom in FRAME["dark" if C["dark"] else "light"]:
            r = self.box(inset)
            g = QLinearGradient(r.topLeft(), r.bottomLeft())
            g.setColorAt(0, QColor(*top))
            g.setColorAt(1, QColor(*bottom))
            p.setBrush(g)
            p.drawRoundedRect(r, radius * k, radius * k)
        # Light catching the top edge of the metal.
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.setPen(QPen(QColor(255, 255, 255, 70 if C["dark"] else 150), 1))
        p.drawRoundedRect(self.box(0).adjusted(0.5, 0.5, -0.5, -0.5), 46 * k, 46 * k)
        # Power LED, centered in the bezel under the screen.
        c = QPointF(self.outer.center().x(), self.box(14).bottom() - (BEZEL - 14) / 2 * k + 1.5 * k)
        r = max(2.2 * k, 1.5)
        p.setPen(Qt.PenStyle.NoPen)
        if self.view.hasFocus():
            on = QColor(C["accent"])
            glow = QRadialGradient(c, r * 5)
            glow.setColorAt(0, QColor(on.red(), on.green(), on.blue(), 110))
            glow.setColorAt(1, QColor(on.red(), on.green(), on.blue(), 0))
            p.setBrush(glow)
            p.drawEllipse(c, r * 5, r * 5)
            p.setBrush(on.lighter(120))
        else:
            p.setBrush(QColor(38, 40, 46))
        p.drawEllipse(c, r, r)


# ---------------------------------------------------------------- panel widgets

class Section(QWidget):
    """Section title followed by a hairline: `logo ─────────`."""

    def __init__(self, title):
        super().__init__()
        self.title = title
        self.setFixedHeight(34)

    def paintEvent(self, _e):
        p = QPainter(self)
        p.setPen(QColor(C["dim"]))
        fm = p.fontMetrics()
        y = self.height() - 8
        p.drawText(0, y, self.title)
        x = fm.horizontalAdvance(self.title) + 8
        p.setPen(QPen(QColor(C["line"]), 1))
        mid = y - fm.ascent() // 2 + 1
        p.drawLine(x, mid, self.width(), mid)


class SliderRow(QWidget):
    """Label, value and a slider over a float range."""

    def __init__(self, label, lo, hi, step, fmt, value, on_change):
        super().__init__()
        self.lo, self.step, self.fmt, self.on_change = lo, step, fmt, on_change
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 6, 0, 0)
        lay.setSpacing(2)
        head = QHBoxLayout()
        head.addWidget(QLabel(label))
        head.addStretch(1)
        self.value_label = dim_label()
        head.addWidget(self.value_label)
        lay.addLayout(head)
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setRange(0, round((hi - lo) / step))
        self.slider.setValue(round((value - lo) / step))
        self.slider.valueChanged.connect(self._moved)
        lay.addWidget(self.slider)
        self._show()

    def value(self):
        v = self.lo + self.slider.value() * self.step
        return int(round(v)) if self.step == 1 else round(v, 4)

    def set_value(self, v):
        self.slider.setValue(round((v - self.lo) / self.step))

    def _show(self):
        self.value_label.setText(self.fmt(self.value()))

    def _moved(self, _v):
        self._show()
        self.on_change()


class ColorRow(QWidget):
    """Label, editable hex and a swatch that opens the color picker."""

    def __init__(self, label, color, on_change):
        super().__init__()
        self.on_change = on_change
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 4, 0, 0)
        lay.addWidget(QLabel(label))
        lay.addStretch(1)
        self.hex = QLineEdit(color)
        self.hex.setFixedWidth(76)
        self.hex.setInputMask(r"\#HHHHHH")
        self.hex.editingFinished.connect(self._typed)
        lay.addWidget(self.hex)
        self.swatch = QPushButton()
        self.swatch.setFixedSize(22, 22)
        self.swatch.setCursor(Qt.CursorShape.PointingHandCursor)
        self.swatch.clicked.connect(self._pick)
        lay.addWidget(self.swatch)
        self.color = color
        self._paint()

    def _paint(self):
        self.hex.setText(self.color)
        self.swatch.setStyleSheet(f"background: {self.color}; border: 1px solid {C['line']};")

    def _typed(self):
        c = QColor(self.hex.text())
        if c.isValid() and len(self.hex.text()) == 7:
            self.color = c.name()
            self._paint()
            self.on_change()

    def _pick(self):
        c = QColorDialog.getColor(QColor(self.color), self, "color")
        if c.isValid():
            self.color = c.name()
            self._paint()
            self.on_change()


# ---------------------------------------------------------------- window

class Window(QMainWindow):
    def __init__(self, family):
        super().__init__()
        self.family = family
        self.s = eng.load_settings()
        self._synced = eng.sync_with_ghostty(self.s)
        # Without a PNG, the logo is the one baked into the shader we save to.
        baked = None if self.s["png_path"] else eng.read_shader(
            Path(self.s["output"] or eng.DEFAULT_OUTPUT).expanduser())
        self._baked = baked[1] if baked else None
        self._grid_key = self._grid = None
        self.sliders, self.checks = {}, {}
        self._themed = False
        self.setWindowTitle("ghostcoat")
        self.setAcceptDrops(True)
        self.setMinimumSize(780, 520)
        screen = QApplication.primaryScreen().availableGeometry()
        self.resize(min(1200, screen.width() - 80), min(780, screen.height() - 80))

        self.term = Terminal(family)
        self.view = ShaderView(self.term)
        self.view.compiled.connect(self.on_compiled)
        self.view.dragged.connect(self.on_drag)
        self.view.focus_changed.connect(self.update_hint)
        self.device = Device(self.view)
        self.view.focus_changed.connect(self.device.update)

        root = QWidget(objectName="root")
        self.setCentralWidget(root)
        outer = QVBoxLayout(root)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        body = QHBoxLayout()
        body.setSpacing(0)
        outer.addLayout(body, 1)

        stage = QVBoxLayout()
        stage.setContentsMargins(16, 12, 16, 14)
        stage.setSpacing(4)
        stage.addWidget(self.device, 1)
        self.hint = dim_label()
        self.hint.setAlignment(Qt.AlignmentFlag.AlignCenter)
        stage.addWidget(self.hint)
        body.addLayout(stage, 1)
        body.addWidget(vline())

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFixedWidth(PANEL_W)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        panel = QWidget(objectName="panel")
        self.panel = QVBoxLayout(panel)
        self.panel.setContentsMargins(20, 6, 22, 24)
        self.panel.setSpacing(2)
        self.build_panel()
        self.panel.addStretch(1)
        scroll.setWidget(panel)
        body.addWidget(scroll)

        outer.addWidget(hline())
        outer.addWidget(self.build_bar())
        self.build_menu()

        self._rebuild = QTimer(self, singleShot=True, interval=40)
        self._rebuild.timeout.connect(self.rebuild_shader)
        self._retheme = QTimer(self, singleShot=True, interval=0)
        self._retheme.timeout.connect(self.apply_theme)
        QApplication.styleHints().colorSchemeChanged.connect(self._retheme.start)
        self.apply_theme()
        QApplication.instance().applicationStateChanged.connect(self.on_app_state)
        self.update_output()
        self.load_ghostty()
        if self._synced:
            self.set_status(f"loaded {self._synced.name}, the shader ghostty uses")
        self.update_logo_info()
        self.update_hint()
        self.rebuild_shader()
        self.view.setFocus()

    # -- building

    def add(self, w):
        self.panel.addWidget(w)
        return w

    def slider(self, key, label, lo, hi, step, fmt):
        self.sliders[key] = self.add(SliderRow(label, lo, hi, step, fmt, self.s[key], self.changed))

    def check(self, key, label):
        cb = self.add(QCheckBox(label))
        cb.setChecked(bool(self.s[key]))
        cb.toggled.connect(self.changed)
        self.checks[key] = cb

    def build_panel(self):
        self.add(Section("logo"))
        row = QWidget()
        lay = QHBoxLayout(row)
        lay.setContentsMargins(0, 4, 0, 4)
        self.thumb = QLabel()
        self.thumb.setFixedSize(40, 40)
        self.thumb.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lay.addWidget(self.thumb)
        info = QVBoxLayout()
        info.setSpacing(0)
        self.logo_name = QLabel()
        self.logo_size = dim_label()
        info.addWidget(self.logo_name)
        info.addWidget(self.logo_size)
        lay.addLayout(info, 1)
        open_btn = QPushButton("open")
        open_btn.clicked.connect(self.choose_png)
        lay.addWidget(open_btn)
        self.add(row)
        self.slider("grid", "pixels", 8, 64, 1, lambda v: f"{v}×{v}")
        self.slider("boost", "stroke", 1.0, 3.0, 0.05, "{:.2f}×".format)
        self.slider("opacity", "opacity", 0.0, 1.0, 0.01, "{:.0%}".format)
        self.slider("size", "size", 0.2, 1.0, 0.01, "{:.0%}".format)
        self.slider("offset_x", "x", -0.5, 0.5, 0.002, "{:+.2f}".format)
        self.slider("offset_y", "y", -0.5, 0.5, 0.002, "{:+.2f}".format)

        self.add(Section("background"))
        self.colors = {
            "top": self.add(ColorRow("top", self.s["top"], self.changed)),
            "bottom": self.add(ColorRow("bottom", self.s["bottom"], self.changed)),
        }

        self.add(Section("broken pixels"))
        self.check("glitch", "random pixels switch off")
        self.slider("glitch_max", "at once", 1, 10, 1, "{} max".format)
        self.slider("glitch_every", "cycle", 0.5, 10.0, 0.1, "{:.1f}s".format)

        self.add(Section("typing"))
        self.check("react_type_glitch", "hide pixels while typing")
        self.slider("erode_amount", "hidden", 0.0, 0.95, 0.01, "{:.0%}".format)
        self.slider("erode_move", "movement per key", 0.0, 1.0, 0.01, "{:.0%}".format)
        self.slider("erode_release", "return", 1.0, 15.0, 0.5, "{:.1f}s".format)
        self.check("react_type_glow", "glow while typing")
        self.check("react_focus", "flicker on focus")

        self.add(Section("glass"))
        self.check("gloss", "reflection")
        self.slider("gloss_strength", "strength", 0.0, 0.3, 0.01, "{:.0%}".format)

        self.add(Section("ghostty window"))
        self.slider("window_opacity", "opacity", 0.0, 1.0, 0.01, "{:.0%}".format)
        self.slider("window_blur", "blur", 0, 200, 1, "{}".format)
        row = QWidget()
        lay = QHBoxLayout(row)
        lay.setContentsMargins(0, 4, 0, 0)
        self.ghostty_cfg = dim_label()
        lay.addWidget(self.ghostty_cfg, 1)
        write = QPushButton("write")
        write.clicked.connect(self.write_ghostty)
        lay.addWidget(write)
        self.add(row)

        self.add(Section("output"))
        row = QWidget()
        lay = QHBoxLayout(row)
        lay.setContentsMargins(0, 4, 0, 0)
        info = QVBoxLayout()
        info.setSpacing(0)
        self.out_name = QLabel()
        self.out_dir = dim_label()
        info.addWidget(self.out_name)
        info.addWidget(self.out_dir)
        lay.addLayout(info, 1)
        change = QPushButton("change")
        change.clicked.connect(self.choose_output)
        lay.addWidget(change)
        self.add(row)
        self.check("flip_y", "flip y (if upside down in ghostty)")

    def build_bar(self):
        bar = QWidget()
        lay = QHBoxLayout(bar)
        lay.setContentsMargins(28, 10, 22, 10)
        lay.setSpacing(10)
        self.cfg = dim_label()  # selectable, sizes itself to the text
        self.cfg.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        lay.addWidget(self.cfg)
        copy = QPushButton("copy")
        copy.clicked.connect(self.copy_config)
        lay.addWidget(copy)
        self.status = dim_label()
        self.status.setMinimumWidth(240)
        self.status.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        lay.addWidget(self.status, 1)
        save = QPushButton("save", objectName="primary")
        save.clicked.connect(self.save)
        lay.addWidget(save)
        return bar

    def build_menu(self):
        mb = self.menuBar()
        file_menu = mb.addMenu("File")
        for label, keys, slot in (
                ("Open Logo…", QKeySequence.StandardKey.Open, self.choose_png),
                ("Save Shader", QKeySequence.StandardKey.Save, self.save),
                ("Save Shader As…", QKeySequence.StandardKey.SaveAs, self.save_as),
                ("Copy Config Line", None, self.copy_config),
                ("Quit", QKeySequence.StandardKey.Quit, self.close)):
            act = QAction(label, self)
            if keys is not None:
                act.setShortcut(keys)
            act.triggered.connect(slot)
            file_menu.addAction(act)
        view_menu = mb.addMenu("View")
        for label, keys, slot in (("Center Logo", None, self.center_logo),
                                  ("Clear Terminal", "Ctrl+K", self.term.clear)):
            act = QAction(label, self)
            if keys:
                act.setShortcut(QKeySequence(keys))
            act.triggered.connect(slot)
            view_menu.addAction(act)

    # -- state

    def collect(self):
        for key, row in self.sliders.items():
            self.s[key] = row.value()
        for key, cb in self.checks.items():
            self.s[key] = cb.isChecked()
        for key, row in self.colors.items():
            self.s[key] = row.color
        return self.s

    def output_path(self):
        return Path(self.s["output"] or eng.DEFAULT_OUTPUT).expanduser()

    def grid(self):
        s = self.s
        key = (s["png_path"], s["grid"], s["boost"])
        if key != self._grid_key:
            self._grid_key, self._grid = key, None
            if s["png_path"]:
                try:
                    self._grid = eng.logo_grid(s["png_path"], s["grid"], s["boost"])
                except (OSError, ValueError) as e:
                    self.set_status(f"cannot read logo: {e}", error=True)
            else:
                self._grid = self._baked
        return self._grid

    def changed(self):
        self._rebuild.start()

    def rebuild_shader(self):
        s = self.collect()
        grid = self.grid()
        self.view.top_left = bool(s["flip_y"])
        self.term.opacity = s["window_opacity"]
        self.view.logo = (s["offset_x"], s["offset_y"], s["size"])
        self.view.set_shader(eng.build_shader(grid if grid is not None else np.zeros((8, 8)), s))

    # -- events

    def on_compiled(self, log):
        if log:
            self.set_status("shader error: " + log.splitlines()[0], error=True)
        elif self.status.property("error"):
            self.set_status("")

    def on_drag(self, fx, fy):
        clamp = lambda v: min(0.5, max(-0.5, v))
        self.sliders["offset_x"].set_value(clamp(fx - 0.5))
        self.sliders["offset_y"].set_value(clamp(0.5 - fy))
        self.view.logo = (self.sliders["offset_x"].value(), self.sliders["offset_y"].value(),
                          self.view.logo[2])

    def on_app_state(self, state):
        if state == Qt.ApplicationState.ApplicationActive:
            self.view.t_focus = self.view.now()

    def changeEvent(self, e):
        # The system theme or accent color changed. Deferred, so the palette has settled.
        if e.type() in (QEvent.Type.ThemeChange, QEvent.Type.ApplicationPaletteChange):
            self._retheme.start()
        super().changeEvent(e)

    def apply_theme(self):
        app = QApplication.instance()
        theme = system_theme(app)
        if theme == C and self._themed:
            return
        self._themed = True
        C.update(theme)
        app.setStyleSheet(stylesheet(self.family))
        self.thumb.setStyleSheet(f"border: 1px solid {C['line']};")
        for row in self.colors.values():
            row._paint()
        self.set_status(self.status.text(), bool(self.status.property("error")))
        self.update()
        self.device.update()

    def dragEnterEvent(self, e):
        if any(u.toLocalFile().lower().endswith(".png") for u in e.mimeData().urls()):
            e.acceptProposedAction()

    def dropEvent(self, e):
        for u in e.mimeData().urls():
            if u.toLocalFile().lower().endswith(".png"):
                self.set_png(u.toLocalFile())
                break

    def closeEvent(self, e):
        eng.save_settings(self.collect())
        self.view._release_gl()
        super().closeEvent(e)

    # -- display

    def set_status(self, text, error=False):
        self.status.setText(text)
        self.status.setProperty("error", error)
        self.status.setStyleSheet(f"color: {C['error']};" if error else "")

    def update_hint(self):
        if self.view.hasFocus():
            self.hint.setText(f"type or paste ({MOD}v) to try the reactions · drag to move the logo")
        else:
            self.hint.setText("click the preview to type into it · drag to move the logo")

    def update_logo_info(self):
        p = self.s["png_path"]
        if not p:
            baked = self.grid() is not None
            self.logo_name.setText(self.elide(self.output_path().name, 22) if baked else "no logo")
            self.logo_size.setText("logo baked in shader" if baked else "open or drop a png")
            self.thumb.clear()
            return
        self.logo_name.setText(self.elide(Path(p).name, 22))
        pix = QPixmap(p)
        if pix.isNull():
            self.logo_size.setText("cannot read this file")
            self.thumb.clear()
            return
        self.logo_size.setText(f"{pix.width()}×{pix.height()}px")
        dpr = self.devicePixelRatioF()
        thumb = pix.scaled(QSize(34, 34) * dpr, Qt.AspectRatioMode.KeepAspectRatio,
                           Qt.TransformationMode.SmoothTransformation)
        thumb.setDevicePixelRatio(dpr)
        self.thumb.setPixmap(thumb)

    def update_output(self):
        p = Path(self.s["output"] or eng.DEFAULT_OUTPUT).expanduser()
        self.out_name.setText(self.elide(p.name, 24))
        try:
            folder = "~/" + str(p.parent.relative_to(Path.home()))
        except ValueError:
            folder = str(p.parent)
        self.out_dir.setText(self.elide(folder, 30, left=True))
        self.cfg.setText(eng.config_line(p))

    @staticmethod
    def elide(text, n, left=False):
        if len(text) <= n:
            return text
        return "…" + text[-(n - 1):] if left else text[:n - 1] + "…"

    # -- actions

    def set_png(self, path):
        self.s["png_path"] = path
        self.update_logo_info()
        self.changed()

    def choose_png(self):
        path, _ = QFileDialog.getOpenFileName(self, "open logo", str(Path(self.s["png_path"] or Path.home()).parent),
                                              "PNG images (*.png)")
        if path:
            self.set_png(path)

    def choose_output(self):
        current = Path(self.s["output"] or eng.DEFAULT_OUTPUT).expanduser()
        path, _ = QFileDialog.getSaveFileName(self, "save shader as", str(current),
                                              "GLSL shader (*.glsl);;All files (*)")
        if path:
            self.s["output"] = path
            self.update_output()
        return bool(path)

    def center_logo(self):
        self.sliders["offset_x"].set_value(0.0)
        self.sliders["offset_y"].set_value(0.0)

    def copy_config(self):
        QApplication.clipboard().setText(self.cfg.text())
        self.set_status("config line copied")

    def load_ghostty(self):
        """Start the window sliders from what the Ghostty config holds."""
        path = eng.ghostty_config_path()
        try:
            folder = "~/" + str(path.relative_to(Path.home()))
        except ValueError:
            folder = str(path)
        self.ghostty_cfg.setText(self.elide(folder, 30, left=True))
        self.ghostty_cfg.setToolTip(str(path))
        opacity, blur = eng.read_ghostty_window(path)
        if opacity is not None:
            self.sliders["window_opacity"].set_value(opacity)
        if blur is not None:
            self.sliders["window_blur"].set_value(min(blur, 200))

    def write_ghostty(self):
        s = self.collect()
        path = eng.ghostty_config_path()
        out = self.output_path()
        try:
            eng.write_ghostty_window(path, s["window_opacity"], s["window_blur"],
                                     out if out.is_file() else None)
        except OSError as e:
            QMessageBox.critical(self, "cannot write ghostty config", str(e))
            return
        eng.save_settings(s)
        reload = "⌘⇧," if MAC else "ctrl+shift+,"
        hint = "restart ghostty for opacity" if MAC else f"reload ghostty: {reload}"
        self.set_status(f"wrote {path.name} {time.strftime('%H:%M')} · {hint}")

    def save_as(self):
        if self.choose_output():
            self.save()

    def save(self):
        s = self.collect()
        grid = self.grid()
        if grid is None:
            QMessageBox.warning(self, "no logo", "Open a PNG logo before saving the shader.")
            return
        source = eng.build_shader(grid, s)
        check = eng.validate_shader(source)
        if check is not None and not check[0]:
            answer = QMessageBox.question(self, "shader errors",
                                          "glslangValidator reported errors. Save anyway?\n\n" + check[1][:1500])
            if answer != QMessageBox.StandardButton.Yes:
                return
        out = Path(s["output"] or eng.DEFAULT_OUTPUT).expanduser()
        try:
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(source)
        except OSError as e:
            QMessageBox.critical(self, "save failed", str(e))
            return
        eng.save_settings(s)
        reload = "⌘⇧," if MAC else "ctrl+shift+,"
        self.set_status(f"saved {out.name} {time.strftime('%H:%M')} · reload ghostty: {reload}")


def main():
    fmt = QSurfaceFormat()
    fmt.setVersion(4, 1) if MAC else fmt.setVersion(3, 3)
    fmt.setProfile(QSurfaceFormat.OpenGLContextProfile.CoreProfile)
    fmt.setSwapInterval(1)
    QSurfaceFormat.setDefaultFormat(fmt)
    app = QApplication(sys.argv)
    app.setApplicationName("ghostcoat")
    app.setWindowIcon(QIcon(str(Path(__file__).parent / "icon" / "ghostcoat_icon.png")))
    family = mono_family()
    win = Window(family)  # applies the system theme
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
