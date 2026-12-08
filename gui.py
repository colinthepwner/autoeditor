import json
import math
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

if sys.stdout is None:
    sys.stdout = open(os.devnull, "w", encoding="utf-8")
if sys.stderr is None:
    sys.stderr = open(os.devnull, "w", encoding="utf-8")

import numpy as np
from PySide6.QtCore import (QEasingCurve, QEvent, QObject, QPointF, QRectF, QSize, Qt, QThread, QTimer,
                            QUrl, QVariantAnimation, Signal)
from PySide6.QtGui import (QBrush, QColor, QDesktopServices, QFont, QFontDatabase, QIcon, QKeySequence,
                           QLinearGradient, QPainter, QPainterPath, QPen, QPixmap, QShortcut)
from PySide6.QtWidgets import (QAbstractButton, QApplication, QButtonGroup, QComboBox,
                               QDoubleSpinBox, QFileDialog, QFrame, QGridLayout, QHBoxLayout,
                               QLabel, QMainWindow, QMessageBox, QPlainTextEdit, QProgressBar,
                               QPushButton, QScrollArea, QSizePolicy, QSpinBox, QStackedWidget,
                               QVBoxLayout, QWidget)

import calibrate

HERE = Path(__file__).resolve().parent
FROZEN = getattr(sys, "frozen", False)
EDITOR = HERE / "editor.py"
SETTINGS = calibrate.DATA / "gui_settings.json"
VID_EXT = {".mp4", ".mkv", ".mov", ".flv", ".avi", ".webm", ".m4v"}
WIN = sys.platform == "win32"
NO_WIN = 0x08000000 if WIN else 0
if FROZEN and (Path(sys.executable).parent / "ffmpeg").is_dir():
    os.environ["PATH"] = str(Path(sys.executable).parent / "ffmpeg") + os.pathsep + os.environ.get("PATH", "")

BG, SIDE, CARD, CARD2, LINE = "#111318", "#0c0e12", "#181b22", "#1f232c", "#272c38"
TXT, MUTED, DIM = "#e7eaf0", "#8d96a8", "#5d6576"
ACC, ACC2 = "#5fb33f", "#8fd16a"
WARN, BAD, INFO = "#fbbf24", "#f87171", "#60a5fa"

DEFAULT_OPTS = dict(music=False, captions=True, censor=True, tighten=True,
                    breaths=True, fx=True, rider=True, profile=True, mono=False, fade=True,
                    lufs=-16.0, peak=-1.5, gate_mode="auto", gate=-50.0, workers=3)
DEFAULT_SETTINGS = dict(folder=str(Path.home() / "Videos"), reveal=False, ding=True,
                        mic="", opts=DEFAULT_OPTS, geo=None)

QSS = f"""
* {{ font-family: "Segoe UI Variable Text", "Segoe UI"; font-size: 10pt; color: {TXT}; }}
QMainWindow, #root {{ background: {BG}; }}
QToolTip {{ background: {CARD2}; color: {TXT}; border: 1px solid {LINE}; padding: 6px; }}
#sidebar {{ background: {SIDE}; border-right: 1px solid #1b1f28; }}
#brandsub {{ color: {DIM}; font-size: 8.5pt; }}
QPushButton#nav {{ text-align: left; padding: 8px 10px; border-radius: 4px; color: {MUTED};
    background: transparent; border: none; font-size: 10.5pt; }}
QPushButton#nav:hover {{ background: #161a22; color: {TXT}; }}
QPushButton#nav:checked {{ background: #1b2130; color: white; }}
#card {{ background: {CARD}; border: 1px solid #232833; border-radius: 6px; }}
#card2 {{ background: {CARD2}; border: 1px solid {LINE}; border-radius: 6px; }}
#h1, #brand {{ font-family: "AE Blocky"; font-size: 20px; color: white; }}
#h2 {{ font-size: 13pt; font-weight: 600; }}
#sub {{ color: {MUTED}; }}
#dim {{ color: {DIM}; }}
#small {{ color: {MUTED}; font-size: 8.8pt; }}
#section {{ color: {DIM}; font-size: 8pt; font-weight: 700; letter-spacing: 0.5px; }}
#say {{ font-size: 15pt; color: white; }}
#big {{ font-size: 40pt; font-weight: 700; color: white; }}
QPushButton {{ background: #252a35; border: 1px solid #2f3542; border-radius: 4px; padding: 7px 14px; }}
QPushButton:hover {{ background: #2c3240; }}
QPushButton:pressed {{ background: #20242e; }}
QPushButton:disabled {{ color: {DIM}; background: #1a1d24; border-color: #22262f; }}
QPushButton#primary {{ background: {ACC}; border: none; border-bottom: 3px solid #3f7f28; color: #0d1f06;
    font-weight: 700; padding: 8px 22px 6px 22px; }}
QPushButton#primary:hover {{ background: #6cc24a; }}
QPushButton#primary:pressed {{ background: #4f9a33; border-bottom-width: 1px; padding-top: 10px; }}
QPushButton#primary:disabled {{ background: #22301d; color: #50643f; border-bottom-color: #1b2617; }}
QPushButton#danger {{ background: #3b1d22; border: 1px solid #5c2a31; color: #fca5a5; font-weight: 600; padding: 8px 22px; }}
QPushButton#danger:hover {{ background: #4a232a; }}
QPushButton#rec {{ background: #c92a2a; border: none; border-bottom: 3px solid #8a1c1c; color: white;
    font-weight: 700; padding: 8px 22px 6px 22px; }}
QPushButton#rec:hover {{ background: #dc3b3b; }}
QPushButton#rec:disabled {{ background: #3a1c1c; color: #7d5050; }}
QPushButton#ghost {{ background: transparent; border: none; color: {MUTED}; padding: 4px 8px; }}
QPushButton#ghost:hover {{ color: {TXT}; background: #222631; }}
QPushButton#link {{ background: transparent; border: none; color: {ACC2}; padding: 0; text-align: left; }}
QPushButton#link:hover {{ color: #86efac; text-decoration: underline; }}
QPushButton#icon {{ background: transparent; border: none; padding: 4px; }}
QPushButton#icon:hover {{ background: #232833; }}
QProgressBar {{ background: #242934; border: none; border-radius: 3px; max-height: 6px; min-height: 6px; }}
QProgressBar::chunk {{ background: {ACC}; border-radius: 3px; }}
QProgressBar#fail::chunk {{ background: {BAD}; }}
QProgressBar#stop::chunk {{ background: {DIM}; }}
QComboBox, QSpinBox, QDoubleSpinBox {{ background: {CARD2}; border: 1px solid #2f3542; border-radius: 4px;
    padding: 5px 8px; min-height: 18px; }}
QComboBox:hover, QSpinBox:hover, QDoubleSpinBox:hover {{ border-color: #3b4252; }}
QComboBox:disabled, QSpinBox:disabled, QDoubleSpinBox:disabled {{ color: {DIM}; background: #1a1d24; }}
QComboBox QAbstractItemView {{ background: {CARD2}; border: 1px solid #2f3542; selection-background-color: #2a3242;
    outline: none; padding: 4px; }}
QScrollArea {{ background: transparent; border: none; }}
#clear {{ background: transparent; }}
QScrollBar:vertical {{ background: transparent; width: 10px; margin: 2px; }}
QScrollBar::handle:vertical {{ background: #2c3240; border-radius: 3px; min-height: 30px; }}
QScrollBar::handle:vertical:hover {{ background: #3a4152; }}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{ height: 0; }}
QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {{ background: none; }}
QPlainTextEdit#log {{ background: #0b0d11; border: 1px solid #1d212b; border-radius: 8px;
    font-family: "Cascadia Mono", Consolas; font-size: 8.8pt; color: #aeb6c3; padding: 6px; }}
#chip {{ border-radius: 3px; padding: 2px 8px; font-size: 8.5pt; font-weight: 600; }}
#banner {{ background: #2a2113; border: 1px solid #5a4417; border-radius: 4px; color: #fcd34d; padding: 8px 10px; }}
QMessageBox {{ background: {CARD}; }}
"""


def fmt_t(s):
    if s is None:
        return "--:--"
    s = int(round(s))
    h, m, sec = s // 3600, s % 3600 // 60, s % 60
    return f"{h}:{m:02d}:{sec:02d}" if h else f"{m}:{sec:02d}"


def fmt_size(n):
    for u in ("B", "KB", "MB", "GB"):
        if n < 1024 or u == "GB":
            return f"{n:.0f} {u}" if u in ("B", "KB") else f"{n:.1f} {u}"
        n /= 1024


def python_exe():
    p = Path(sys.executable)
    if p.name.lower() == "pythonw.exe" and (p.parent / "python.exe").exists():
        return str(p.parent / "python.exe")
    return str(p)


def reveal(path):
    p = Path(path)
    if WIN:
        subprocess.Popen(["explorer", "/select,", str(p)], creationflags=NO_WIN)
    elif sys.platform == "darwin":
        subprocess.Popen(["open", "-R", str(p)])
    else:
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(p.parent if p.is_file() else p)))


def editor_cmd():
    if FROZEN:
        exe = Path(sys.executable).parent / ("autoeditor-cli.exe" if WIN else "autoeditor-cli")
        return [str(exe)]
    return [python_exe(), "-u", str(EDITOR)]


PIX = {
    "edit": ["X.......X", "X.......X", ".X.....X.", "..X...X..", "...X.X...", "....X....",
             "...X.X...", ".XXX.XXX.", "X..X.X..X", "X..X.X..X", ".XX...XX."],
    "mic": ["...XXX...", "..XXXXX..", "..XXXXX..", "..XXXXX..", "X.XXXXX.X", "X..XXX..X",
            ".X.....X.", "..XXXXX..", "....X....", "....X....", "..XXXXX.."],
    "gear": ["....XXX....", ".X..XXX..X.", ".XXXXXXXXX.", "..XXX.XXX..", "XXXX...XXXX", "XXX.....XXX",
             "XXXX...XXXX", "..XXX.XXX..", ".XXXXXXXXX.", ".X..XXX..X.", "....XXX...."],
    "x": ["X...X", ".X.X.", "..X..", ".X.X.", "X...X"],
    "refresh": ["..XXX.X", ".X...XX", "X...XXX", "X......", "X.....X", ".X...X.", "..XXX.."],
    "play": ["X....", "XXX..", "XXXXX", "XXX..", "X...."],
    "rec": [".XXX.", "XXXXX", "XXXXX", "XXXXX", ".XXX."],
}


def pix_map(name, col, cell=2, pad=0):
    rows = PIX[name]
    w, h = max(len(r) for r in rows), len(rows)
    dpr = QApplication.primaryScreen().devicePixelRatio() if QApplication.instance() else 1.0
    pm = QPixmap(int((w * cell + 2 * pad) * dpr), int((h * cell + 2 * pad) * dpr))
    pm.setDevicePixelRatio(dpr)
    pm.fill(Qt.transparent)
    p = QPainter(pm)
    p.setPen(Qt.NoPen)
    p.setBrush(QColor(col))
    for y, r in enumerate(rows):
        for x, c in enumerate(r):
            if c == "X":
                p.drawRect(QRectF(pad + x * cell, pad + y * cell, cell, cell))
    p.end()
    return pm


def pix_icon(name, col=MUTED, on=None, cell=2):
    ic = QIcon()
    ic.addPixmap(pix_map(name, col, cell), QIcon.Normal, QIcon.Off)
    ic.addPixmap(pix_map(name, on or col, cell), QIcon.Normal, QIcon.On)
    ic.addPixmap(pix_map(name, DIM, cell), QIcon.Disabled, QIcon.Off)
    return ic


def icon_btn(name, cb, tip, col=MUTED):
    b = btn("", "icon", cb, tip)
    b.setIcon(pix_icon(name, col))
    rows = PIX[name]
    b.setIconSize(QSize(max(len(r) for r in rows) * 2, len(rows) * 2))
    return b


BLOCKY = None


def blocky_font(px=20):
    global BLOCKY
    if BLOCKY is None:
        BLOCKY = ""
        try:
            import captions
            f = captions.ensure_font(calibrate.DATA)
            i = QFontDatabase.addApplicationFont(str(f))
            fams = QFontDatabase.applicationFontFamilies(i) if i >= 0 else []
            BLOCKY = fams[0] if fams else ""
        except Exception:
            pass
    f = QFont(BLOCKY or "Segoe UI")
    f.setPixelSize(px if BLOCKY else int(px * 1.1))
    if BLOCKY:
        f.setStyleStrategy(QFont.NoAntialias)
        f.setHintingPreference(QFont.PreferNoHinting)
    else:
        f.setWeight(QFont.DemiBold)
    return f


def title(text):
    l = QLabel(text)
    l.setObjectName("h1")
    l.setFont(blocky_font(20))
    return l


def label(text, name=None, wrap=False):
    l = QLabel(text)
    if name:
        l.setObjectName(name)
    if wrap:
        l.setWordWrap(True)
    return l


def card(name="card"):
    f = QFrame()
    f.setObjectName(name)
    return f


def btn(text, name=None, cb=None, tip=None):
    b = QPushButton(text)
    if name:
        b.setObjectName(name)
    if cb:
        b.clicked.connect(cb)
    if tip:
        b.setToolTip(tip)
    b.setCursor(Qt.PointingHandCursor)
    return b


def load_settings():
    s = json.loads(json.dumps(DEFAULT_SETTINGS))
    try:
        got = json.loads(SETTINGS.read_text(encoding="utf-8"))
        s.update({k: v for k, v in got.items() if k in s})
        s["opts"] = {**DEFAULT_OPTS, **{k: v for k, v in got.get("opts", {}).items() if k in DEFAULT_OPTS}}
    except Exception:
        pass
    return s


def save_settings(s):
    try:
        SETTINGS.write_text(json.dumps(s, indent=2), encoding="utf-8")
    except Exception:
        pass


def logo_map(size):
    pm = QPixmap(size, size)
    pm.fill(Qt.transparent)
    p = QPainter(pm)
    p.setPen(Qt.NoPen)
    cell = size / 15
    p.setBrush(QColor("#243b1c"))
    p.drawRect(QRectF(0, 0, size, size))
    p.setBrush(QColor("#2e4a23"))
    p.drawRect(QRectF(0, 0, size, cell * 2))
    rows = PIX["edit"]
    ox, oy = (15 - 9) / 2, (15 - 11) / 2 + 0.5
    p.setBrush(QColor(ACC2))
    for y, r in enumerate(rows):
        for x, c in enumerate(r):
            if c == "X":
                p.drawRect(QRectF((ox + x) * cell, (oy + y) * cell, cell + 0.5, cell + 0.5))
    p.end()
    return pm


def save_ico(path):
    from PIL import Image
    import io
    from PySide6.QtCore import QBuffer
    ims = []
    for n in (16, 24, 32, 48, 64, 128, 256):
        buf = QBuffer()
        buf.open(QBuffer.ReadWrite)
        logo_map(n).save(buf, "PNG")
        ims.append(Image.open(io.BytesIO(bytes(buf.data()))).convert("RGBA"))
    ims[-1].save(path, sizes=[im.size for im in ims], append_images=ims[:-1])


def app_icon():
    ic = QIcon()
    for n in (16, 24, 32, 48, 64, 128, 256):
        ic.addPixmap(logo_map(n))
    return ic


class Bg(QThread):
    ok = Signal(object)
    bad = Signal(str)

    def __init__(self, fn, *a):
        super().__init__()
        self.fn, self.a = fn, a

    def run(self):
        try:
            self.ok.emit(self.fn(*self.a))
        except Exception as e:
            self.bad.emit(f"{type(e).__name__}: {e}")


class Switch(QAbstractButton):
    def __init__(self, on=False):
        super().__init__()
        self.setCheckable(True)
        self.setChecked(on)
        self.setCursor(Qt.PointingHandCursor)
        self.setFixedSize(38, 22)
        self._x = 1.0 if on else 0.0
        self.anim = QVariantAnimation(self, duration=140, easingCurve=QEasingCurve.OutCubic)
        self.anim.valueChanged.connect(self._move)
        self.toggled.connect(self._go)

    def _go(self, on):
        self.anim.stop()
        self.anim.setStartValue(self._x)
        self.anim.setEndValue(1.0 if on else 0.0)
        self.anim.start()

    def _move(self, v):
        self._x = float(v)
        self.update()

    def setChecked(self, on):
        super().setChecked(on)
        self._x = 1.0 if on else 0.0
        self.update()

    def sizeHint(self):
        return QSize(38, 22)

    def paintEvent(self, e):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        off, on = QColor("#3a4150"), QColor(ACC)
        c = QColor(int(off.red() + (on.red() - off.red()) * self._x),
                   int(off.green() + (on.green() - off.green()) * self._x),
                   int(off.blue() + (on.blue() - off.blue()) * self._x))
        if not self.isEnabled():
            c.setAlpha(90)
        p.setPen(Qt.NoPen)
        p.setBrush(c)
        p.drawRoundedRect(QRectF(0, 0, 38, 22), 4, 4)
        p.setBrush(QColor(255, 255, 255, 255 if self.isEnabled() else 120))
        p.drawRoundedRect(QRectF(3 + 16 * self._x, 3, 16, 16), 2, 2)


class OptRow(QWidget):
    changed = Signal(bool)

    def __init__(self, title, sub, on=False):
        super().__init__()
        self.sw = Switch(on)
        self.t = label(title)
        self.s = label(sub, "small", wrap=True)
        v = QVBoxLayout()
        v.setSpacing(1)
        v.addWidget(self.t)
        v.addWidget(self.s)
        h = QHBoxLayout(self)
        h.setContentsMargins(0, 6, 0, 6)
        h.addLayout(v, 1)
        h.addWidget(self.sw, 0, Qt.AlignVCenter)
        self.sw.toggled.connect(self.changed)
        self.setCursor(Qt.PointingHandCursor)

    def mouseReleaseEvent(self, e):
        if self.isEnabled() and e.button() == Qt.LeftButton:
            self.sw.toggle()

    def on(self):
        return self.sw.isChecked()

    def set(self, v):
        self.sw.setChecked(bool(v))

    def changeEvent(self, e):
        super().changeEvent(e)
        if e.type() == QEvent.EnabledChange:
            self.t.setStyleSheet("" if self.isEnabled() else f"color: {DIM};")
            self.s.setStyleSheet("" if self.isEnabled() else f"color: #4a5160;")


class Meter(QWidget):
    LO = -70.0

    def __init__(self, tall=False):
        super().__init__()
        self.rms = self.pk = self.hold = self.LO
        self.hold_t = 0.0
        self.tall = tall
        self.setMinimumHeight(46 if tall else 14)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)

    def set(self, rms, pk):
        self.rms = max(rms, self.rms - 1.5)
        self.pk = pk
        now = time.time()
        if pk >= self.hold:
            self.hold, self.hold_t = pk, now
        elif now - self.hold_t > 1.2:
            self.hold = max(pk, self.hold - 0.8)
        self.update()

    def _x(self, db, w):
        return w * (min(0.0, max(self.LO, db)) - self.LO) / -self.LO

    def paintEvent(self, e):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        w = self.width()
        bh = 14 if self.tall else self.height()
        r = QRectF(0, 0, w, bh)
        p.setPen(Qt.NoPen)
        p.setBrush(QColor("#242934"))
        p.drawRoundedRect(r, 4, 4)
        g = QLinearGradient(0, 0, w, 0)
        g.setColorAt(0.0, QColor("#16a34a"))
        g.setColorAt(self._x(-18, w) / w, QColor(ACC2))
        g.setColorAt(self._x(-9, w) / w, QColor(WARN))
        g.setColorAt(self._x(-2, w) / w, QColor("#ef4444"))
        g.setColorAt(1.0, QColor("#ef4444"))
        p.setBrush(g)
        p.save()
        p.setClipRect(QRectF(0, 0, self._x(self.rms, w), bh))
        p.drawRoundedRect(r, 4, 4)
        p.restore()
        p.setBrush(QColor(255, 255, 255, 60))
        p.save()
        p.setClipRect(QRectF(self._x(self.rms, w), 0, max(0, self._x(self.pk, w) - self._x(self.rms, w)), bh))
        p.drawRoundedRect(r, 4, 4)
        p.restore()
        hx = self._x(self.hold, w)
        if self.hold > self.LO + 1:
            p.setBrush(QColor("#ef4444") if self.hold > -1 else QColor("white"))
            p.drawRect(QRectF(max(0, hx - 2), 0, 2, bh))
        if self.tall:
            p.setPen(QColor(DIM))
            f = p.font()
            f.setPointSizeF(7.5)
            p.setFont(f)
            for db in (-60, -48, -36, -24, -12, -6, 0):
                x = self._x(db, w)
                p.drawLine(QPointF(x, bh + 2), QPointF(x, bh + 6))
                t = f"{db}"
                tw = p.fontMetrics().horizontalAdvance(t)
                p.drawText(QPointF(min(w - tw, max(0, x - tw / 2)), bh + 19), t)


class Wave(QWidget):

    def __init__(self):
        super().__init__()
        self.env = None
        self.col = QColor(ACC2)
        self.setFixedHeight(54)

    def set(self, x, col=ACC2):
        self.col = QColor(col)
        if x is None or not len(x):
            self.env = None
        else:
            n = 160
            k = max(1, len(x) // n)
            a = np.abs(np.asarray(x[:k * n], dtype=np.float32)).reshape(-1, k).max(1)
            db = 20 * np.log10(a + 1e-6)
            self.env = np.clip((db + 60) / 60, 0.02, 1.0)
        self.update()

    def paintEvent(self, e):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        w, h = self.width(), self.height()
        p.setPen(Qt.NoPen)
        p.setBrush(QColor("#1b1f28"))
        p.drawRoundedRect(QRectF(0, 0, w, h), 8, 8)
        if self.env is None:
            return
        n = len(self.env)
        bw = (w - 16) / n
        p.setBrush(self.col)
        for i, v in enumerate(self.env):
            bh = max(2.0, v * (h - 12))
            p.drawRoundedRect(QRectF(8 + i * bw, h / 2 - bh / 2, max(1.2, bw * 0.62), bh), 1, 1)


class Ladder(QWidget):

    PINS = [("room", "Room", "#64748b"), ("keys", "Keys", "#a78bfa"), ("breath", "Breaths", "#38bdf8"),
            ("soft", "Quiet", "#2dd4bf"), ("far", "Leaning back", "#a3e635"), ("normal", "Normal", ACC2),
            ("loud", "Loud", "#fb923c")]

    def __init__(self):
        super().__init__()
        self.prof = None
        self.setMinimumHeight(190)

    def set(self, prof):
        self.prof = prof
        self.update()

    def paintEvent(self, e):
        if not self.prof:
            return
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        r = self.prof["rel"]
        s = self.prof["set"]
        vals = {k: r.get(k) for k, _, _ in self.PINS}
        vals["normal"] = 0.0
        lo = min([-70.0] + [v - 5 for v in vals.values() if v is not None])
        hi = max([15.0] + [v + 5 for v in vals.values() if v is not None])
        w, h = self.width(), self.height()
        L, R = 18, w - 18
        y0 = h * 0.58

        def X(db):
            return L + (R - L) * (db - lo) / (hi - lo)

        f = p.font()
        f.setPointSizeF(8)
        p.setFont(f)
        fm = p.fontMetrics()
        lines = [(-s["QUIET_UNDER_VOICE_DB"], "silence below", "#475569"),
                 (-s["BREATH_LOUD"], "breaths below", "#38bdf8")]
        if s.get("SPEECH_FLOOR_REL") is not None:
            lines.append((s["SPEECH_FLOOR_REL"], "talking above", ACC2))
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(255, 255, 255, 8))
        p.drawRoundedRect(QRectF(L, y0 - 4, R - L, 8), 4, 4)
        g = QLinearGradient(L, 0, R, 0)
        g.setColorAt(0, QColor("#1e293b"))
        g.setColorAt(max(0.0, min(1.0, (X(0) - L) / (R - L))), QColor("#166534"))
        g.setColorAt(1, QColor("#7c2d12"))
        p.setBrush(g)
        p.drawRoundedRect(QRectF(L, y0 - 3, R - L, 6), 3, 3)
        ly = y0 + 22
        used = []
        for db, t, col in sorted(lines):
            x = X(db)
            p.setPen(QPen(QColor(col), 1, Qt.DashLine))
            p.drawLine(QPointF(x, y0 - 30), QPointF(x, y0 + 12))
            txt = f"{t} {db:.0f}"
            tw = fm.horizontalAdvance(txt)
            row = 0
            while any(abs(u - x) < (tw / 2 + uw / 2 + 6) and ur == row for u, uw, ur in used):
                row += 1
            used.append((x, tw, row))
            p.setPen(QColor(col))
            p.drawText(QPointF(min(R - tw, max(L, x - tw / 2)), ly + 14 * row), txt)
        p.setPen(QColor(DIM))
        for db in range(int(math.ceil(lo / 10) * 10), int(hi) + 1, 10):
            x = X(db)
            p.drawLine(QPointF(x, y0 + 5), QPointF(x, y0 + 9))
        rows, tags = [], []
        for k, name, col in sorted(self.PINS, key=lambda t: vals[t[0]] if vals[t[0]] is not None else 99):
            v = vals[k]
            if v is None:
                continue
            x = X(v)
            txt = f"{name}  {v:+.0f}" if k != "normal" else "Normal  0"
            tw = fm.horizontalAdvance(txt) + 14
            row = 0
            while any(abs(u - x) < (tw / 2 + uw / 2 + 4) and ur == row for u, uw, ur in rows):
                row += 1
            rows.append((x, tw, row))
            top = y0 - 30 - 26 * row - 22
            p.setPen(QPen(QColor(col), 1.5))
            p.drawLine(QPointF(x, top + 20), QPointF(x, y0))
            p.setPen(Qt.NoPen)
            p.setBrush(QColor(col))
            p.drawRect(QRectF(x - 4, y0 - 4, 8, 8))
            tags.append((min(R - tw, max(L, x - tw / 2)), top, tw, txt, col))
        for bx, top, tw, txt, col in tags:
            p.setPen(Qt.NoPen)
            p.setBrush(QColor(col).darker(320))
            p.drawRoundedRect(QRectF(bx, top, tw, 20), 3, 3)
            p.setPen(QColor(col).lighter(130))
            p.drawText(QRectF(bx, top, tw, 20), Qt.AlignCenter, txt)
        p.setPen(QColor(DIM))
        p.drawText(QPointF(L, h - 4), "dB against your normal voice")


class DropZone(QFrame):
    files = Signal(list)

    def __init__(self):
        super().__init__()
        self.setAcceptDrops(True)
        self.setCursor(Qt.PointingHandCursor)
        self.hot = False
        self.compact = False
        self.t = label("Drop recordings here", "h2")
        self.s = label("or click to pick files", "sub")
        v = QVBoxLayout(self)
        v.setAlignment(Qt.AlignCenter)
        v.addWidget(self.t, 0, Qt.AlignCenter)
        v.addWidget(self.s, 0, Qt.AlignCenter)
        self.set_compact(False)

    def set_compact(self, c):
        self.compact = c
        self.setFixedHeight(56 if c else 132)
        self.t.setText("Add more recordings" if c else "Drop recordings here")
        self.t.setObjectName("sub" if c else "h2")
        self.t.setStyleSheet("")
        self.s.setVisible(not c)

    def paintEvent(self, e):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        r = QRectF(self.rect()).adjusted(1, 1, -1, -1)
        p.setBrush(QColor("#15241b") if self.hot else QColor("#14171d"))
        p.setPen(QPen(QColor(ACC if self.hot else "#343a48"), 1.5, Qt.DashLine))
        p.drawRoundedRect(r, 6, 6)

    def _vids(self, e):
        return [u.toLocalFile() for u in e.mimeData().urls()
                if Path(u.toLocalFile()).suffix.lower() in VID_EXT]

    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls() and self._vids(e):
            e.acceptProposedAction()
            self.hot = True
            self.update()

    def dragLeaveEvent(self, e):
        self.hot = False
        self.update()

    def dropEvent(self, e):
        self.hot = False
        self.update()
        self.files.emit(self._vids(e))

    def mouseReleaseEvent(self, e):
        fs, _ = QFileDialog.getOpenFileNames(self, "Pick recordings", self.window().cfg["folder"],
                                             "Videos (" + " ".join("*" + x for x in sorted(VID_EXT)) + ")")
        if fs:
            self.files.emit(fs)


STAGES = [("prep", "Getting ready", 2), ("audio", "Reading the audio", 4), ("voice", "Finding your voice", 4),
          ("motion", "Scanning the quiet parts", 6), ("model", "Downloading the speech model (first run only)", 0),
          ("words", "Transcribing", 28),
          ("tighten", "Tightening the pacing", 18), ("extras", "Captions, music and levels", 6),
          ("render", "Rendering", 32)]
ST_NAME = {k: n for k, n, _ in STAGES}
BAR_STAGE = {"Audio Extract": "audio", "Voice Detect": "voice", "Motion Scan": "motion", "Editing": "render"}
ANSI = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")
TQDM = re.compile(r"^\s*(.*?):\s+(\d{1,3})%\|")


class Runner(QThread):
    line = Signal(str, bool)
    done = Signal(int)

    def __init__(self, cmd, env):
        super().__init__()
        self.cmd, self.env = cmd, env
        self.proc = None
        self.kids = set()

    def run(self):
        try:
            self.proc = subprocess.Popen(self.cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                         stdin=subprocess.DEVNULL, env=self.env, cwd=str(HERE),
                                         creationflags=NO_WIN)
        except Exception as e:
            self.line.emit(f"❌ Couldn't start the editor: {e}", False)
            self.done.emit(1)
            return
        buf = b""
        out = self.proc.stdout
        while True:
            chunk = out.read1(65536)
            if not chunk:
                break
            buf += chunk
            while True:
                i, j = buf.find(b"\r"), buf.find(b"\n")
                if i < 0 and j < 0:
                    break
                if j >= 0 and (i < 0 or j < i or (i == j - 1)):
                    k, prog = j, False
                else:
                    k, prog = i, True
                txt = buf[:k].decode("utf-8", "replace").rstrip("\r")
                buf = buf[k + 1:]
                txt = ANSI.sub("", txt)
                if txt.strip():
                    self.line.emit(txt, prog)
        if buf.strip():
            self.line.emit(ANSI.sub("", buf.decode("utf-8", "replace")), False)
        self.done.emit(self.proc.wait())

    def snapshot_kids(self):
        try:
            import psutil
            if self.proc and self.proc.poll() is None:
                self.kids |= {c.pid for c in psutil.Process(self.proc.pid).children(recursive=True)}
        except Exception:
            pass

    def hard_kill(self):
        import psutil
        pids = set(self.kids)
        if self.proc:
            pids.add(self.proc.pid)
            try:
                pids |= {c.pid for c in psutil.Process(self.proc.pid).children(recursive=True)}
            except Exception:
                pass
        for pid in pids:
            try:
                psutil.Process(pid).kill()
            except Exception:
                pass


class Job:
    def __init__(self, path):
        self.path = Path(path)
        self.status = "wait"
        self.dur = None
        self.size = self.path.stat().st_size if self.path.exists() else 0
        self.log = []
        self.stage = None
        self.stage_t = 0.0
        self.bar = None
        self.done_w = 0.0
        self.seen = []
        self.t0 = None
        self.t1 = None
        self.result = None
        self.err = ""
        self.warns = []
        self.card = None
        self.cancel = None
        self.opts = dict(DEFAULT_OPTS)

    def weights(self, opts):
        skip = set() if (opts["captions"] or opts["tighten"]) else {"words", "tighten"}
        if not opts["tighten"]:
            skip.add("tighten")
        return {k: w for k, _, w in STAGES if k not in skip}

    def overall(self, opts):
        W = self.weights(opts)
        tot = sum(W.values())
        if self.status == "done":
            return 1.0
        if not self.stage:
            return 0.0
        cur = W.get(self.stage, 0)
        if self.bar is not None:
            f = self.bar / 100
        else:
            tau = max(8.0, (self.dur or 600) / (30 if self.stage == "words" else 45))
            f = 0.92 * (1 - math.exp(-(time.time() - self.stage_t) / tau))
        return min(0.995, (self.done_w + cur * f) / tot)

    def enter(self, st, opts):
        if st == self.stage:
            return
        W = self.weights(opts)
        if self.stage:
            self.done_w += W.get(self.stage, 0)
        keys = [k for k, _, _ in STAGES]
        if self.stage in keys and st in keys:
            for k in keys[keys.index(self.stage) + 1:keys.index(st)]:
                self.done_w += W.get(k, 0)
        self.stage, self.stage_t, self.bar = st, time.time(), None


class JobCard(QFrame):
    def __init__(self, job, page):
        super().__init__()
        self.job, self.page = job, page
        self.setObjectName("card")
        g = QGridLayout(self)
        g.setContentsMargins(14, 12, 12, 12)
        g.setHorizontalSpacing(10)
        g.setVerticalSpacing(4)
        self.name = label(job.path.name)
        self.name.setStyleSheet("font-weight: 600;")
        self.name.setToolTip(str(job.path))
        self.meta = label("", "small")
        self.chip = label("", "chip")
        self.x = icon_btn("x", lambda: page.remove(job), "Remove from the queue")
        self.stage = label("", "small")
        self.pct = label("", "small")
        self.pct.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        self.bar = QProgressBar()
        self.bar.setTextVisible(False)
        self.bar.setRange(0, 1000)
        self.sbar = QProgressBar()
        self.sbar.setTextVisible(False)
        self.sbar.setFixedHeight(3)
        self.sbar.setStyleSheet(f"QProgressBar {{ max-height: 3px; min-height: 3px; background: #1d212a; }}"
                                f"QProgressBar::chunk {{ background: #3f8f5e; }}")
        self.open_b = btn("Open video", None, self.open_vid)
        self.dir_b = btn("Show in folder", None, lambda: reveal(self.job.result[2] if self.job.result else job.path))
        self.log_b = btn("Log", "ghost", lambda: page.show_log(job))
        acts = QHBoxLayout()
        acts.setSpacing(6)
        acts.addWidget(self.open_b)
        acts.addWidget(self.dir_b)
        acts.addStretch(1)
        acts.addWidget(self.log_b)
        g.addWidget(self.name, 0, 0)
        g.addWidget(self.chip, 0, 1, Qt.AlignRight)
        g.addWidget(self.x, 0, 2)
        g.addWidget(self.meta, 1, 0, 1, 3)
        sl = QHBoxLayout()
        sl.addWidget(self.stage, 1)
        sl.addWidget(self.pct)
        g.addLayout(sl, 2, 0, 1, 3)
        g.addWidget(self.bar, 3, 0, 1, 3)
        g.addWidget(self.sbar, 4, 0, 1, 3)
        g.addLayout(acts, 5, 0, 1, 3)
        g.setColumnStretch(0, 1)
        self.refresh()

    def open_vid(self):
        if self.job.result:
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.job.result[2])))

    def refresh(self):
        j = self.job
        bits = [fmt_t(j.dur) if j.dur else "…", fmt_size(j.size)]
        chip = {"wait": ("Waiting", "#2a2f3b", MUTED), "run": ("Editing", "#163a25", ACC2),
                "done": ("Done", "#163a25", ACC2), "fail": ("Failed", "#3b1d22", "#fca5a5"),
                "stop": ("Stopped", "#2a2f3b", MUTED)}[j.status]
        self.chip.setText(chip[0])
        self.chip.setStyleSheet(f"background: {chip[1]}; color: {chip[2]};")
        run = j.status == "run"
        self.x.setVisible(j.status != "run")
        self.stage.setVisible(run or j.status in ("fail", "stop", "done"))
        self.pct.setVisible(run)
        self.bar.setVisible(run)
        self.sbar.setVisible(run)
        self.open_b.setVisible(j.status == "done")
        self.dir_b.setVisible(j.status == "done")
        self.log_b.setVisible(bool(j.log))
        if j.status == "done" and j.result:
            d, k, _ = j.result
            cut = 100 * (1 - k / d) if d else 0
            self.stage.setText(f"{fmt_t(d)} down to {fmt_t(k)}, {cut:.0f}% cut. Took {fmt_t(j.t1 - j.t0)}.")
            self.stage.setStyleSheet(f"color: {ACC2};")
        elif j.status == "fail":
            self.stage.setText(j.err or "Something went wrong, check the log.")
            self.stage.setStyleSheet(f"color: {BAD};")
            self.stage.setWordWrap(True)
        elif j.status == "stop":
            self.stage.setText("Stopped. Nothing was saved.")
            self.stage.setStyleSheet(f"color: {MUTED};")
        elif run:
            self.stage.setStyleSheet("")
            o = j.overall(j.opts)
            el = time.time() - j.t0
            left = ""
            if o > 0.12 and el > 20:
                rem = el * (1 - o) / o
                left = f", about {fmt_t(rem)} left" if rem >= 60 else ", under a minute left"
            name = ST_NAME.get(j.stage, "Starting")
            sub = f" {j.bar}%" if j.bar is not None else "…"
            self.stage.setText(f"{name}{sub}")
            pt = f"{o * 100:.0f}%, {fmt_t(el)} in{left}"
            self.pct.setText(pt)
            self.pct.setMinimumWidth(self.pct.fontMetrics().horizontalAdvance(pt) + 6)
            self.bar.setValue(int(o * 1000))
            if j.bar is None:
                self.sbar.setRange(0, 0)
            else:
                self.sbar.setRange(0, 100)
                self.sbar.setValue(j.bar)
        self.meta.setText(", ".join(bits))


class RecentRow(QFrame):
    def __init__(self, path, page):
        super().__init__()
        self.path = path
        st = path.stat()
        h = QHBoxLayout(self)
        h.setContentsMargins(10, 6, 8, 6)
        v = QVBoxLayout()
        v.setSpacing(0)
        n = label(path.name)
        v.addWidget(n)
        edited = path.with_name(f"{path.stem}_edited.mp4").exists()
        when = time.strftime("%b %d, %I:%M %p", time.localtime(st.st_mtime)).replace(" 0", " ")
        v.addWidget(label(f"{when}, {fmt_size(st.st_size)}" + (", already edited" if edited else ""),
                          "small"))
        h.addLayout(v, 1)
        h.addWidget(btn("Add", None, lambda: page.add([path])))
        self.setAttribute(Qt.WA_Hover)
        self.setAttribute(Qt.WA_StyledBackground)
        self.setStyleSheet("RecentRow { border-radius: 8px; } RecentRow:hover { background: #1d2129; }")
        self.page = page

    def mouseDoubleClickEvent(self, e):
        self.page.add([self.path])


class EditPage(QWidget):
    probed = Signal(object, object)

    def __init__(self, win):
        super().__init__()
        self.win = win
        self.cfg = win.cfg
        self.jobs = []
        self.cur = None
        self.runner = None
        self.going = False
        self.log_job = None
        self.pool = ThreadPoolExecutor(max_workers=2)
        self.probed.connect(self._probed)

        root = QHBoxLayout(self)
        root.setContentsMargins(28, 24, 28, 24)
        root.setSpacing(22)

        left = QVBoxLayout()
        left.setSpacing(12)
        left.addWidget(title("Edit"))
        left.addWidget(label("Drop recordings in, set the options, start. Each edit is saved next to "
                             "the original as name_edited.mp4.", "sub", wrap=True))
        self.drop = DropZone()
        self.drop.files.connect(self.add)
        left.addWidget(self.drop)

        self.qhead = QHBoxLayout()
        self.qtitle = label("QUEUE", "section")
        self.qhead.addWidget(self.qtitle)
        self.qhead.addStretch(1)
        self.clear_b = btn("Clear finished", "ghost", self.clear_done)
        self.qhead.addWidget(self.clear_b)
        left.addLayout(self.qhead)
        self.qbox = QVBoxLayout()
        self.qbox.setSpacing(8)
        qw = self.qw = QWidget()
        qw.setObjectName("clear")
        qv = QVBoxLayout(qw)
        qv.setContentsMargins(0, 0, 6, 0)
        qv.addLayout(self.qbox)
        qv.addStretch(1)
        self.qscroll = QScrollArea()
        self.qscroll.setWidgetResizable(True)
        self.qscroll.setWidget(qw)
        self.qscroll.viewport().setObjectName("clear")
        left.addWidget(self.qscroll, 3)

        self.recent_card = card()
        rv = QVBoxLayout(self.recent_card)
        rv.setContentsMargins(12, 10, 12, 10)
        rh = QHBoxLayout()
        self.recent_title = label("RECENT RECORDINGS", "section")
        rh.addWidget(self.recent_title)
        rh.addStretch(1)
        rh.addWidget(icon_btn("refresh", self.load_recent, "Look again"))
        rv.addLayout(rh)
        self.recent_box = QVBoxLayout()
        self.recent_box.setSpacing(2)
        rw = QWidget()
        rw.setObjectName("clear")
        rwv = QVBoxLayout(rw)
        rwv.setContentsMargins(0, 0, 4, 0)
        rwv.addLayout(self.recent_box)
        rwv.addStretch(1)
        self.rscroll = QScrollArea()
        self.rscroll.setWidgetResizable(True)
        self.rscroll.setWidget(rw)
        self.rscroll.viewport().setObjectName("clear")
        rv.addWidget(self.rscroll)
        left.addWidget(self.recent_card, 2)

        self.log_card = card()
        lv = QVBoxLayout(self.log_card)
        lv.setContentsMargins(12, 8, 8, 10)
        lh = QHBoxLayout()
        self.log_title = label("LOG", "section")
        lh.addWidget(self.log_title)
        lh.addStretch(1)
        lh.addWidget(btn("Copy", "ghost", self.copy_log))
        lh.addWidget(icon_btn("x", lambda: self.log_card.hide(), "Hide the log"))
        lv.addLayout(lh)
        self.log = QPlainTextEdit()
        self.log.setObjectName("log")
        self.log.setReadOnly(True)
        self.log.setMaximumBlockCount(5000)
        lv.addWidget(self.log)
        self.log_card.hide()
        left.addWidget(self.log_card, 2)

        bar = QHBoxLayout()
        self.status = label("", "sub")
        bar.addWidget(self.status, 1)
        self.go_b = btn("Start editing", "primary", self.start)
        self.stop_b = btn("Stop", "danger", self.stop)
        self.stop_b.hide()
        bar.addWidget(self.go_b)
        bar.addWidget(self.stop_b)
        left.addLayout(bar)
        root.addLayout(left, 1)

        root.addWidget(self.build_opts())

        self.tick = QTimer(self)
        self.tick.timeout.connect(self._tick)
        self.tick.start(250)
        self.load_recent()
        self.sync()

    def build_opts(self):
        o = self.cfg["opts"]
        box = QWidget()
        box.setObjectName("clear")
        v = QVBoxLayout(box)
        v.setContentsMargins(0, 0, 8, 0)
        v.setSpacing(10)

        def sect(title, rows):
            c = card()
            cv = QVBoxLayout(c)
            cv.setContentsMargins(16, 12, 16, 10)
            cv.setSpacing(0)
            cv.addWidget(label(title, "section"))
            for r in rows:
                cv.addWidget(r) if isinstance(r, QWidget) else cv.addLayout(r)
            v.addWidget(c)
            return c

        self.o_music = OptRow("Background music", "A score that follows the mood of the video", o["music"])
        self.o_caps = OptRow("Captions", "Burned in, yells go red and shake", o["captions"])
        self.o_censor = OptRow("Scramble swears", "Swearing in the captions gets scrambled", o["censor"])
        sect("EXTRAS", [self.o_music, self.o_caps, self.o_censor])

        self.o_tight = OptRow("Tighten pacing", "Cuts ums, stutters and long pauses", o["tighten"])
        self.o_breath = OptRow("Turn down breaths", "Breaths between words get quieter", o["breaths"])
        sect("CLEANUP", [self.o_tight, self.o_breath])

        self.o_fx = OptRow("Voice polish", "Levelling, noise gate and loudness", o["fx"])
        self.o_rider = OptRow("Even out mic distance", "Leaning in and out ends up the same level", o["rider"])
        self.o_prof = OptRow("Use mic calibration", "", o["profile"])
        self.prof_link = btn("Calibrate your mic", "link", lambda: self.win.go(1))
        self.o_mono = OptRow("Mono audio", "One channel, a single mic rarely needs two", o["mono"])
        sect("SOUND", [self.o_fx, self.o_rider, self.o_prof, self.prof_link, self.o_mono])

        self.o_fade = OptRow("Fade in and out", "From black at the start, to black at the end", o["fade"])
        sect("PICTURE", [self.o_fade])

        adv = card()
        av = QVBoxLayout(adv)
        av.setContentsMargins(16, 10, 16, 12)
        self.adv_b = btn("ADVANCED  +", "ghost", self.toggle_adv)
        self.adv_b.setStyleSheet(f"color: {DIM}; font-size: 8pt; font-weight: 700; letter-spacing: 1px;"
                                 f"text-align: left; padding: 2px 0;")
        av.addWidget(self.adv_b)
        self.adv = QWidget()
        g = QGridLayout(self.adv)
        g.setContentsMargins(0, 6, 0, 0)
        g.setVerticalSpacing(8)

        def dspin(lo, hi, val, step, suf):
            s = QDoubleSpinBox()
            s.setRange(lo, hi)
            s.setSingleStep(step)
            s.setDecimals(1)
            s.setValue(val)
            s.setSuffix(suf)
            return s

        self.s_lufs = dspin(-30, -9, o["lufs"], 0.5, " LUFS")
        self.s_peak = dspin(-6, 0, o["peak"], 0.1, " dB")
        self.c_gate = QComboBox()
        self.c_gate.addItems(["Auto", "Off", "Custom"])
        self.c_gate.setCurrentIndex({"auto": 0, "off": 1, "custom": 2}[o["gate_mode"]])
        self.s_gate = dspin(-80, -20, o["gate"], 1, " dB")
        self.s_work = QSpinBox()
        self.s_work.setRange(1, 8)
        self.s_work.setValue(int(o["workers"]))
        g.addWidget(label("Loudness"), 0, 0)
        g.addWidget(self.s_lufs, 0, 1, 1, 2)
        g.addWidget(label("Peak ceiling"), 1, 0)
        g.addWidget(self.s_peak, 1, 1, 1, 2)
        g.addWidget(label("Noise gate"), 2, 0)
        g.addWidget(self.c_gate, 2, 1)
        g.addWidget(self.s_gate, 2, 2)
        g.addWidget(label("Encoders"), 3, 0)
        g.addWidget(self.s_work, 3, 1, 1, 2)
        self.adv_note = label("Auto uses your calibration, or -50 dB without one. Encoders: NVENC "
                              "sessions at once, drop it if renders fail.", "small", wrap=True)
        g.addWidget(self.adv_note, 4, 0, 1, 3)
        g.addWidget(btn("Reset all options", "ghost", self.reset_opts), 5, 0, 1, 3, Qt.AlignLeft)
        g.setColumnStretch(1, 1)
        av.addWidget(self.adv)
        self.adv.hide()
        v.addWidget(adv)
        v.addStretch(1)

        for w in (self.o_music, self.o_caps, self.o_censor, self.o_tight, self.o_breath, self.o_fx,
                  self.o_rider, self.o_prof, self.o_mono, self.o_fade):
            w.changed.connect(self.sync)
        for s in (self.s_lufs, self.s_peak, self.s_gate):
            s.valueChanged.connect(self.sync)
        self.s_work.valueChanged.connect(self.sync)
        self.c_gate.currentIndexChanged.connect(self.sync)

        sc = QScrollArea()
        sc.setWidgetResizable(True)
        sc.setWidget(box)
        sc.viewport().setObjectName("clear")
        sc.setFixedWidth(372)
        return sc

    def toggle_adv(self):
        self.adv.setVisible(not self.adv.isVisible())
        self.adv_b.setText("ADVANCED  -" if self.adv.isVisible() else "ADVANCED  +")

    def reset_opts(self):
        d = DEFAULT_OPTS
        for w, k in ((self.o_music, "music"), (self.o_caps, "captions"), (self.o_censor, "censor"),
                     (self.o_tight, "tighten"), (self.o_breath, "breaths"), (self.o_fx, "fx"),
                     (self.o_rider, "rider"), (self.o_prof, "profile"), (self.o_mono, "mono"),
                     (self.o_fade, "fade")):
            w.set(d[k])
        self.s_lufs.setValue(d["lufs"])
        self.s_peak.setValue(d["peak"])
        self.c_gate.setCurrentIndex(0)
        self.s_gate.setValue(d["gate"])
        self.s_work.setValue(d["workers"])
        self.sync()

    def opts(self):
        return dict(music=self.o_music.on(), captions=self.o_caps.on(), censor=self.o_censor.on(),
                    tighten=self.o_tight.on(), breaths=self.o_breath.on(), fx=self.o_fx.on(),
                    rider=self.o_rider.on(), profile=self.o_prof.on(), mono=self.o_mono.on(),
                    fade=self.o_fade.on(), lufs=self.s_lufs.value(), peak=self.s_peak.value(),
                    gate_mode=["auto", "off", "custom"][self.c_gate.currentIndex()],
                    gate=self.s_gate.value(), workers=self.s_work.value())

    def sync(self, *_):
        o = self.opts()
        self.o_censor.setEnabled(o["captions"])
        self.o_rider.setEnabled(o["fx"])
        self.o_breath.setEnabled(o["fx"])
        prof = calibrate.load()
        self.o_prof.setEnabled(bool(prof))
        if not prof and self.o_prof.on():
            self.o_prof.sw.blockSignals(True)
            self.o_prof.set(False)
            self.o_prof.sw.blockSignals(False)
            o["profile"] = False
        if prof:
            dev = prof.get("device") or "your mic"
            self.o_prof.s.setText(f"Measured {self._when(prof['made'])} on {dev}")
            self.prof_link.hide()
        else:
            self.o_prof.s.setText("Not calibrated yet, so it runs on the defaults")
            self.prof_link.show()
        self.s_gate.setEnabled(o["gate_mode"] == "custom")
        for w in (self.s_lufs, self.s_peak, self.c_gate, self.s_gate):
            w.setEnabled(o["fx"] and (w is not self.s_gate or o["gate_mode"] == "custom"))
        self.cfg["opts"] = o
        self.win.save()
        self.refresh_bar()

    @staticmethod
    def _when(made):
        try:
            t = time.strptime(made, "%Y-%m-%d %H:%M")
            return time.strftime("%b %d", t).replace(" 0", " ")
        except Exception:
            return made

    def cmd(self, job, o):
        c = [*editor_cmd(), str(job.path),
             "--music" if o["music"] else "--no-music",
             "--captions" if o["captions"] else "--no-captions",
             "--workers", str(o["workers"])]
        if o["captions"]:
            c += ["--font", "blocky"]
            if not o["censor"]:
                c.append("--no-censor")
        if not o["tighten"]:
            c.append("--no-tighten")
        if not o["fx"]:
            c.append("--no-audio-fx")
        else:
            if not o["rider"]:
                c.append("--no-rider")
            if not o["breaths"]:
                c.append("--no-breaths")
            c += ["--lufs", f"{o['lufs']:.1f}", "--peak", f"{o['peak']:.1f}"]
            if o["gate_mode"] == "off":
                c += ["--gate", "off"]
            elif o["gate_mode"] == "custom":
                c += ["--gate", f"{o['gate']:.1f}"]
        if o["mono"]:
            c.append("--mono")
        if not o["fade"]:
            c.append("--no-fade")
        if o["profile"] and calibrate.load():
            c += ["--profile", str(calibrate.PROFILE)]
        else:
            c.append("--no-profile")
        c += ["--cancel-file", str(job.cancel)]
        return c

    def add(self, paths):
        have = {j.path.resolve() for j in self.jobs if j.status in ("wait", "run")}
        added = 0
        for p in paths:
            p = Path(p)
            if not p.exists() or p.suffix.lower() not in VID_EXT or p.resolve() in have:
                continue
            if p.stem.endswith("_edited"):
                QMessageBox.information(self, "Already edited",
                                        f"{p.name} looks like an edit already, so it was left out.")
                continue
            j = Job(p)
            j.card = JobCard(j, self)
            self.jobs.append(j)
            self.qbox.addWidget(j.card)
            have.add(p.resolve())
            self.pool.submit(self._probe, j)
            added += 1
        if added:
            self.sync()

    def _probe(self, j):
        try:
            out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                                  "-of", "csv=p=0", str(j.path)], capture_output=True, text=True,
                                 timeout=30, creationflags=NO_WIN).stdout.strip()
            self.probed.emit(j, float(out))
        except Exception:
            self.probed.emit(j, None)

    def _probed(self, j, d):
        j.dur = d
        if j.card:
            j.card.refresh()

    def remove(self, j):
        if j.status == "run":
            return
        self.jobs.remove(j)
        j.card.setParent(None)
        j.card.deleteLater()
        if self.log_job is j:
            self.log_card.hide()
        self.refresh_bar()

    def clear_done(self):
        for j in [j for j in self.jobs if j.status in ("done", "fail", "stop")]:
            self.remove(j)

    def refresh_bar(self):
        wait = sum(j.status == "wait" for j in self.jobs)
        done = sum(j.status == "done" for j in self.jobs)
        self.drop.set_compact(bool(self.jobs))
        QTimer.singleShot(0, self._fit_queue)
        self.qtitle.setVisible(bool(self.jobs))
        self.qscroll.setVisible(bool(self.jobs))
        self.clear_b.setVisible(any(j.status in ("done", "fail", "stop") for j in self.jobs))
        self.go_b.setVisible(not self.going)
        self.stop_b.setVisible(self.going)
        self.go_b.setEnabled(wait > 0)
        self.go_b.setText(f"Start editing ({wait})" if wait > 1 else "Start editing")
        if self.going and self.cur:
            self.status.setText(f"Editing {self.cur.path.name}" + (f" ({wait} more waiting)" if wait else ""))
        elif not self.jobs:
            self.status.setText("Nothing queued yet.")
        else:
            bits = []
            if wait:
                bits.append(f"{wait} waiting")
            if done:
                bits.append(f"{done} done")
            self.status.setText(", ".join(bits))

    def _fit_queue(self):
        h = sum(j.card.sizeHint().height() + 8 for j in self.jobs)
        self.qscroll.setMaximumHeight(max(60, h + 4))

    def start(self):
        if self.going or not any(j.status == "wait" for j in self.jobs):
            return
        self.going = True
        self.next_job()

    def next_job(self):
        j = next((j for j in self.jobs if j.status == "wait"), None)
        if not j or not self.going:
            self.going = False
            self.cur = None
            self.refresh_bar()
            return
        self.cur = j
        j.status, j.t0 = "run", time.time()
        j.log, j.stage, j.done_w, j.bar, j.result, j.err, j.warns = [], None, 0.0, None, None, "", []
        j.cancel = Path(tempfile.gettempdir()) / f"autoeditor_cancel_{os.getpid()}_{id(j)}"
        j.cancel.unlink(missing_ok=True)
        j.opts = self.opts()
        env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8", AUTOEDITOR_GUI="1")
        cmd = self.cmd(j, j.opts)
        j.log.append("$ " + " ".join(f'"{c}"' if " " in c else c for c in cmd[1:]))
        self.runner = Runner(cmd, env)
        self.runner.line.connect(self._line)
        self.runner.done.connect(self._done)
        self.runner.start()
        j.card.refresh()
        if self.log_card.isVisible():
            self.show_log(j)
        self.refresh_bar()

    def _line(self, txt, prog):
        j = self.cur
        if not j:
            return
        k = txt.find("@@")
        if k > 0:
            txt = txt[k:]
        if txt.startswith("@@stage "):
            j.enter(txt[8:].strip(), j.opts)
            return
        if txt.startswith("@@done "):
            d, k, out = txt[7:].split(" ", 2)
            j.result = (float(d), float(k), Path(out.strip()))
            return
        m = TQDM.match(txt)
        if m:
            desc = m.group(1)
            st = next((v for k, v in BAR_STAGE.items() if k in desc), None)
            if st:
                if st != j.stage:
                    j.enter(st, j.opts)
                j.bar = int(m.group(2))
            if prog:
                return
        if "❌" in txt:
            j.err = txt.split("❌", 1)[1].strip()
        elif "⚠️" in txt:
            j.warns.append(txt.split("⚠️", 1)[1].strip())
        j.log.append(txt)
        if self.log_job is j and self.log_card.isVisible():
            self.log.appendPlainText(txt)

    def _done(self, rc):
        j = self.cur
        if not j:
            return
        j.t1 = time.time()
        if j.cancel:
            j.cancel.unlink(missing_ok=True)
        if getattr(j, "stopping", False) or rc == 2:
            j.status = "stop"
        elif rc == 0 and j.result and j.result[2].exists():
            j.status = "done"
        else:
            j.status = "fail"
            if not j.err:
                j.err = f"The editor quit (code {rc}). The log has the details."
        j.log.append(f"[exit {rc}]")
        j.card.refresh()
        self.runner = None
        self.load_recent()
        if j.status == "done" and self.cfg.get("reveal"):
            reveal(j.result[2])
        if j.status != "stop" and self.going and any(x.status == "wait" for x in self.jobs):
            self.next_job()
            return
        was = self.going
        self.going = False
        self.cur = None
        self.refresh_bar()
        if was and j.status != "stop":
            self.win.finished_all()

    def stop(self):
        j = self.cur
        if not j or not self.runner:
            self.going = False
            self.refresh_bar()
            return
        j.stopping = True
        self.going = False
        self.stop_b.setEnabled(False)
        self.stop_b.setText("Stopping…")
        try:
            j.cancel.write_text("stop")
        except Exception:
            pass
        r = self.runner

        def force():
            if self.runner is r and r.isRunning():
                r.hard_kill()
        QTimer.singleShot(25000, force)

    def _tick(self):
        if self.runner:
            self.runner.snapshot_kids()
        if self.cur and self.cur.status == "run":
            self.cur.card.refresh()
        if not self.going and not self.runner:
            self.stop_b.setEnabled(True)
            self.stop_b.setText("Stop")

    def show_log(self, j):
        self.log_job = j
        self.log_title.setText(f"LOG: {j.path.name}")
        self.log.setPlainText("\n".join(j.log))
        self.log.verticalScrollBar().setValue(self.log.verticalScrollBar().maximum())
        self.log_card.show()

    def copy_log(self):
        QApplication.clipboard().setText(self.log.toPlainText())

    def load_recent(self):
        while self.recent_box.count():
            w = self.recent_box.takeAt(0).widget()
            if w:
                w.deleteLater()
        d = Path(self.cfg["folder"])
        vids = []
        try:
            vids = [p for p in d.iterdir() if p.suffix.lower() in VID_EXT and p.is_file()
                    and not p.stem.endswith("_edited")]
        except Exception:
            pass
        vids.sort(key=lambda p: p.stat().st_mtime, reverse=True)
        self.recent_title.setText(f"RECENT RECORDINGS ({d.name or d})")
        for p in vids[:40]:
            self.recent_box.addWidget(RecentRow(p, self))
        if not vids:
            self.recent_box.addWidget(label("No recordings in that folder. Pick a different one in "
                                            "Settings.", "small", wrap=True))

    def busy(self):
        return self.runner is not None


def mic_list():
    import sounddevice as sd
    apis = sd.query_hostapis()
    devs = sd.query_devices()
    pick = next((i for i, a in enumerate(apis) if "WASAPI" in a["name"]), None)
    if pick is None:
        pick = sd.default.hostapi if hasattr(sd.default, "hostapi") else 0
    out = []
    for i, d in enumerate(devs):
        if d["hostapi"] == pick and d["max_input_channels"] > 0:
            out.append((d["name"], i))
    dflt = apis[pick].get("default_input_device", -1)
    out.sort(key=lambda t: (t[1] != dflt, t[0].lower()))
    return out


class Mic:

    def __init__(self):
        self.stream = None
        self.rms = self.pk = -120.0
        self.sr = 48000
        self.blocks = None
        self.name = ""
        self.err = ""

    def open(self, dev, name=""):
        import sounddevice as sd
        self.close()
        self.err = ""
        info = sd.query_devices(dev)
        self.sr = int(info["default_samplerate"])
        ch = max(1, min(2, int(info["max_input_channels"])))
        self.name = name or info["name"]
        try:
            self.stream = sd.InputStream(device=dev, samplerate=self.sr, channels=ch, dtype="float32",
                                         blocksize=int(self.sr * 0.02), callback=self._cb)
        except Exception:
            mme = next((i for i, d in enumerate(sd.query_devices()) if d["hostapi"] == 0
                        and d["max_input_channels"] > 0 and self.name.startswith(d["name"].strip())), None)
            if mme is None:
                raise
            info = sd.query_devices(mme)
            self.sr = int(info["default_samplerate"])
            self.stream = sd.InputStream(device=mme, samplerate=self.sr, channels=1, dtype="float32",
                                         blocksize=int(self.sr * 0.02), callback=self._cb)
        self.stream.start()

    def _cb(self, data, frames, t, status):
        x = data.copy()
        self.rms = float(20 * np.log10(np.sqrt(np.mean(x ** 2)) + 1e-9))
        self.pk = float(20 * np.log10(np.abs(x).max() + 1e-9))
        b = self.blocks
        if b is not None:
            b.append(x)

    def start_rec(self):
        self.blocks = []

    def stop_rec(self):
        b, self.blocks = self.blocks or [], None
        if not b:
            return np.zeros(0, np.float32), np.zeros(0, np.float32), self.sr
        x = np.concatenate(b)
        x = x[:, int(np.argmax((x ** 2).mean(0)))]
        from math import gcd
        from scipy.signal import resample_poly
        g = gcd(calibrate.SR, self.sr)
        y = resample_poly(x, calibrate.SR // g, self.sr // g).astype(np.float32)
        return y, x, self.sr

    def close(self):
        if self.stream:
            try:
                self.stream.stop()
                self.stream.close()
            except Exception:
                pass
        self.stream = None
        self.rms = self.pk = -120.0


class CalPage(QWidget):
    def __init__(self, win):
        super().__init__()
        self.win = win
        self.cfg = win.cfg
        self.mic = Mic()
        self.stats = {}
        self.takes = {}
        self.i = 0
        self.mode = "idle"
        self.count_t = 0.0
        self.rec_t = 0.0
        self.bg = None
        self.prof = None

        self.stack = QStackedWidget()
        root = QVBoxLayout(self)
        root.setContentsMargins(28, 24, 28, 24)
        root.addWidget(self.stack)
        self.stack.addWidget(self.build_intro())
        self.stack.addWidget(self.build_step())
        self.stack.addWidget(self.build_results())

        self.tick = QTimer(self)
        self.tick.timeout.connect(self._tick)
        QShortcut(QKeySequence(Qt.Key_Space), self, self._space)

    def build_intro(self):
        w = QWidget()
        v = QVBoxLayout(w)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(14)
        v.addWidget(title("Calibrate"))
        v.addWidget(label("Seven short takes, about a minute all in. It measures your room, your voice at a few "
                          "distances, your breathing and your keyboard, and tunes the editor to them.",
                          "sub", wrap=True))
        self.cur_card = card()
        cl = QHBoxLayout(self.cur_card)
        cl.setContentsMargins(16, 12, 12, 12)
        self.cur_lbl = label("", wrap=True)
        cl.addWidget(self.cur_lbl, 1)
        cl.addWidget(btn("See results", None, self.show_saved))
        v.addWidget(self.cur_card)

        mc = card()
        mv = QVBoxLayout(mc)
        mv.setContentsMargins(16, 14, 16, 14)
        mv.setSpacing(10)
        mv.addWidget(label("MICROPHONE", "section"))
        mh = QHBoxLayout()
        self.mic_box = QComboBox()
        self.mic_box.setMinimumWidth(320)
        self.mic_box.currentIndexChanged.connect(self.pick_mic)
        mh.addWidget(self.mic_box, 1)
        mh.addWidget(icon_btn("refresh", self.fill_mics, "Look for mics again"))
        mv.addLayout(mh)
        self.meter = Meter(tall=True)
        mv.addWidget(self.meter)
        self.mic_hint = label("Use the mic you record with in OBS. Normal talking should land around -24 to -12.",
                              "small", wrap=True)
        mv.addWidget(self.mic_hint)
        self.mic_err = label("", "banner", wrap=True)
        self.mic_err.hide()
        mv.addWidget(self.mic_err)
        v.addWidget(mc)

        sc = card()
        sv = QGridLayout(sc)
        sv.setContentsMargins(16, 14, 16, 14)
        sv.setVerticalSpacing(8)
        sv.addWidget(label("STEPS", "section"), 0, 0, 1, 3)
        for n, s in enumerate(calibrate.STEPS):
            num = label(str(n + 1))
            num.setFixedSize(24, 24)
            num.setAlignment(Qt.AlignCenter)
            num.setStyleSheet(f"background: {CARD2}; border-radius: 3px; color: {MUTED}; font-weight: 600;")
            sv.addWidget(num, n + 1, 0)
            sv.addWidget(label(s["title"]), n + 1, 1)
            sv.addWidget(label(f"{s['secs']}s" + ("" if s["key"] in ("room", "normal") else ", optional"),
                               "small"), n + 1, 2)
        sv.setColumnStretch(1, 1)
        v.addWidget(sc)
        v.addStretch(1)
        h = QHBoxLayout()
        h.addWidget(label("Wear the headphones you play with so game sound doesn't get into the mic.",
                          "small", wrap=True), 1)
        self.start_b = btn("Start", "primary", self.begin)
        h.addWidget(self.start_b)
        v.addLayout(h)
        return w

    def fill_mics(self):
        self.mic_box.blockSignals(True)
        self.mic_box.clear()
        err = ""
        try:
            mics = mic_list()
        except Exception as e:
            mics = []
            err = f"Couldn't get at the mics: {e}."
            if "PortAudio" in str(e) and sys.platform.startswith("linux"):
                err += " Install it with: sudo apt install libportaudio2"
        for n, i in mics:
            self.mic_box.addItem(n, i)
        want = self.cfg.get("mic")
        k = next((n for n in range(self.mic_box.count()) if self.mic_box.itemText(n) == want), 0)
        self.mic_box.setCurrentIndex(k)
        self.mic_box.blockSignals(False)
        self.start_b.setEnabled(bool(mics))
        if not mics:
            self.show_err(err or "No microphones found. Plug one in and refresh the list.")
        self.pick_mic()

    def pick_mic(self, *_):
        if self.mic_box.count() == 0:
            self.mic.close()
            return
        dev, name = self.mic_box.currentData(), self.mic_box.currentText()
        try:
            self.mic.open(dev, name)
            self.mic_err.hide()
            self.step_err.hide()
            self.cfg["mic"] = name
            self.win.save()
        except Exception as e:
            self.mic.close()
            self.show_err(f"Couldn't open {name}: {e}")

    def show_err(self, t):
        self.mic_err.setText(t)
        self.mic_err.show()
        self.step_err.setText(t)
        self.step_err.show()

    def refresh_intro(self):
        p = calibrate.load()
        self.cur_card.setVisible(bool(p))
        if p:
            self.cur_lbl.setText(f"<b>Calibrated</b> <span style='color:{MUTED}'>{p['made']} on "
                                 f"{p.get('device') or 'your mic'}. Redo it if you change mics, move it, "
                                 f"or move rooms.</span>")
        self.start_b.setText("Calibrate again" if p else "Start")

    def build_step(self):
        w = QWidget()
        h = QHBoxLayout(w)
        h.setContentsMargins(0, 0, 0, 0)
        h.setSpacing(22)
        rail = card()
        rail.setFixedWidth(220)
        rv = QVBoxLayout(rail)
        rv.setContentsMargins(12, 14, 12, 14)
        rv.setSpacing(4)
        rv.addWidget(label("CALIBRATION", "section"))
        self.rail = []
        for n, s in enumerate(calibrate.STEPS):
            b = btn(s["title"], "nav", lambda _=False, n=n: self.jump(n))
            b.setCheckable(True)
            rv.addWidget(b)
            self.rail.append(b)
        rv.addStretch(1)
        rv.addWidget(btn("Cancel", "ghost", self.quit_steps))
        h.addWidget(rail)

        main = QVBoxLayout()
        main.setSpacing(12)
        self.s_num = label("", "section")
        self.s_title = label("", "h1")
        self.s_do = label("", "sub", wrap=True)
        self.s_do.setStyleSheet(f"color: {TXT}; font-size: 11pt;")
        main.addWidget(self.s_num)
        main.addWidget(self.s_title)
        main.addWidget(self.s_do)
        self.say_card = card("card2")
        sv = QVBoxLayout(self.say_card)
        sv.setContentsMargins(22, 18, 22, 18)
        self.s_say = label("", "say", wrap=True)
        sv.addWidget(self.s_say)
        main.addWidget(self.say_card)

        rc = card()
        rv2 = QVBoxLayout(rc)
        rv2.setContentsMargins(18, 16, 18, 16)
        rv2.setSpacing(10)
        top = QHBoxLayout()
        self.s_state = label("", "h2")
        top.addWidget(self.s_state, 1)
        self.s_big = label("", "big")
        top.addWidget(self.s_big)
        rv2.addLayout(top)
        self.s_meter = Meter(tall=True)
        rv2.addWidget(self.s_meter)
        self.s_prog = QProgressBar()
        self.s_prog.setTextVisible(False)
        self.s_prog.setRange(0, 1000)
        self.s_prog.setStyleSheet("QProgressBar::chunk { background: #dc2626; }")
        rv2.addWidget(self.s_prog)
        self.s_wave = Wave()
        rv2.addWidget(self.s_wave)
        self.s_verdict = label("", wrap=True)
        rv2.addWidget(self.s_verdict)
        self.step_err = label("", "banner", wrap=True)
        self.step_err.hide()
        rv2.addWidget(self.step_err)
        main.addWidget(rc)
        main.addStretch(1)

        bh = QHBoxLayout()
        self.back_b = btn("Back", None, self.back)
        self.play_b = btn(" Play it back", None, self.play)
        self.play_b.setIcon(pix_icon("play", TXT))
        self.play_b.setIconSize(QSize(10, 10))
        self.skip_b = btn("Skip", "ghost", self.skip)
        self.rec_b = btn(" Record", "rec", self.record)
        self.rec_b.setIcon(pix_icon("rec", "white"))
        self.rec_b.setIconSize(QSize(10, 10))
        self.next_b = btn("Next", "primary", self.next)
        bh.addWidget(self.back_b)
        bh.addWidget(self.play_b)
        bh.addStretch(1)
        bh.addWidget(self.skip_b)
        bh.addWidget(self.rec_b)
        bh.addWidget(self.next_b)
        main.addLayout(bh)
        h.addLayout(main, 1)
        return w

    def begin(self):
        if not self.mic.stream:
            self.pick_mic()
            if not self.mic.stream:
                return
        self.stats, self.takes = {}, {}
        self.i = 0
        self.stack.setCurrentIndex(1)
        self.show_step()

    def jump(self, n):
        if self.mode in ("count", "rec", "check"):
            self.rail[self.i].setChecked(True)
            return
        reach = max([k for k, s in enumerate(calibrate.STEPS) if s["key"] in self.stats] + [0]) + 1
        if n <= reach:
            self.i = n
            self.show_step()
        else:
            self.rail[self.i].setChecked(True)

    def show_step(self):
        s = calibrate.STEPS[self.i]
        self.mode = "idle"
        for n, b in enumerate(self.rail):
            k = calibrate.STEPS[n]["key"]
            st = self.stats.get(k)
            col = (ACC2 if st and st.get("ok") else DIM if k in self.stats and st is None else
                   BAD if st else "#3a4150")
            b.setIcon(QIcon(self._dot(col, n == self.i)))
            b.setText(calibrate.STEPS[n]["title"] + ("  (skipped)" if k in self.stats and st is None else ""))
            b.setChecked(n == self.i)
        self.s_num.setText(f"STEP {self.i + 1} OF {len(calibrate.STEPS)}")
        self.s_title.setText(s["title"])
        self.s_do.setText(s["do"])
        self.say_card.setVisible(bool(s["say"]))
        self.s_say.setText(s["say"] or "")
        self.s_prog.setValue(0)
        st = self.stats.get(s["key"])
        if st:
            self._verdict(st)
        else:
            self.s_wave.set(None)
            self.s_verdict.setText("")
            self.s_state.setText("Hit Record (or space) when you're ready")
            self.s_big.setText("")
        self._buttons()

    @staticmethod
    def _dot(col, cur):
        pm = QPixmap(12, 12)
        pm.fill(Qt.transparent)
        p = QPainter(pm)
        p.setPen(QPen(QColor("white"), 1) if cur else Qt.NoPen)
        p.setBrush(QColor(col))
        p.drawRect(QRectF(2.5, 2.5, 7, 7))
        p.end()
        return pm

    def _buttons(self):
        s = calibrate.STEPS[self.i]
        busy = self.mode in ("count", "rec", "check")
        st = self.stats.get(s["key"])
        self.back_b.setEnabled(not busy and self.i > 0)
        self.rec_b.setEnabled(not busy and self.mic.stream is not None)
        self.rec_b.setText(" Record again" if st is not None else " Record")
        self.play_b.setVisible(s["key"] in self.takes and not busy)
        self.skip_b.setVisible(s["key"] not in ("room", "normal") and not busy)
        self.next_b.setEnabled(not busy and bool(st and st.get("ok")))
        self.next_b.setText("Results" if self.i == len(calibrate.STEPS) - 1 else "Next")

    def _space(self):
        if self.stack.currentIndex() == 1 and self.rec_b.isEnabled() and self.isVisible():
            self.record()

    def record(self):
        if self.mode in ("count", "rec", "check") or not self.mic.stream:
            return
        self.step_err.hide()
        self.mode, self.count_t = "count", time.time()
        self.s_wave.set(None)
        self.s_verdict.setText("")
        self._buttons()

    def _tick(self):
        if self.mic.stream and not self.mic.stream.active and self.mode != "check":
            self.mic.close()
            self.show_err("Lost the mic. Plug it back in, then pick it again on the first page.")
            self.mode = "idle"
            self._buttons()
        rms, pk = self.mic.rms, self.mic.pk
        self.meter.set(rms, pk)
        self.s_meter.set(rms, pk)
        s = calibrate.STEPS[self.i]
        if self.mode == "count":
            left = 3 - (time.time() - self.count_t)
            if left <= 0:
                self.mode, self.rec_t = "rec", time.time()
                self.mic.start_rec()
            else:
                self.s_state.setText("Get ready" if not s["talk"] else "Get ready to read it out")
                self.s_big.setText(str(int(math.ceil(left))))
        if self.mode == "rec":
            el = time.time() - self.rec_t
            self.s_prog.setValue(int(1000 * min(1.0, el / s["secs"])))
            self.s_state.setText("Recording, stay quiet" if s["key"] == "room" else "Recording")
            self.s_big.setText(f"{max(0, math.ceil(s['secs'] - el))}")
            self.s_big.setStyleSheet("color: #f87171;")
            if el >= s["secs"]:
                self.finish_rec()

    def finish_rec(self):
        s = calibrate.STEPS[self.i]
        y, nat, sr = self.mic.stop_rec()
        self.mode = "check"
        self.s_big.setText("")
        self.s_big.setStyleSheet("")
        self.s_state.setText("Checking")
        self._buttons()
        self.takes[s["key"]] = (y, nat, sr)
        floor = self.stats.get("room", {}).get("floor") if s["key"] != "room" else None
        self.bg = Bg(calibrate.take_stats, s["key"], y, floor)
        self.bg.ok.connect(self._checked)
        self.bg.bad.connect(lambda e: self._checked(dict(key=s["key"], ok=False, why=f"Couldn't check it: {e}")))
        self.bg.start()

    def _checked(self, st):
        self.bg = None
        key = st["key"]
        self.stats[key] = st
        self.mode = "idle"
        if calibrate.STEPS[self.i]["key"] == key:
            self.show_step()

    def _verdict(self, st):
        key = st["key"]
        y = self.takes.get(key, (None,))[0]
        self.s_wave.set(y, ACC2 if st.get("ok") else BAD)
        self.s_big.setText("")
        if not st.get("ok"):
            self.s_state.setText("Redo this one")
            self.s_verdict.setText(f"<span style='color:{BAD}'>{st.get('why')}</span>")
            return
        self.s_state.setText("Good take")
        v = self.stats.get("normal", {}).get("p90")
        t = ""
        if key == "room":
            f = st["floor"]
            t = "Dead silence, looks like noise suppression is on." if f <= -99 else f"Room noise at {f:.0f} dB."
        elif key in ("normal", "far", "soft", "loud"):
            t = f"{st['talk_s']:.1f}s of talking, peaking around {st['p90']:.0f} dB"
            if v is not None and key != "normal":
                t += f" ({st['p90'] - v:+.0f} dB against your normal voice)"
            t += "."
            if st.get("clip"):
                t += f"  <span style='color:{WARN}'>It clipped, your mic gain is a bit high.</span>"
        elif key == "breath":
            n = len(st["breaths"])
            t = (f"Heard {n} breath{'s' if n != 1 else ''}." if n else
                 "Didn't hear any breaths. That's fine, they're already quiet.")
        elif key == "keys":
            t = f"{st['hits']} clicks and taps, loudest around {st['p95']:.0f} dB."
        self.s_verdict.setText(t)

    def back(self):
        if self.i > 0:
            self.i -= 1
            self.show_step()

    def next(self):
        if self.i < len(calibrate.STEPS) - 1:
            self.i += 1
            self.show_step()
        else:
            self.show_results()

    def skip(self):
        key = calibrate.STEPS[self.i]["key"]
        self.stats[key] = None
        self.takes.pop(key, None)
        self.next()

    def play(self):
        key = calibrate.STEPS[self.i]["key"]
        if key not in self.takes:
            return
        try:
            import sounddevice as sd
            _, nat, sr = self.takes[key]
            sd.stop()
            sd.play(nat, sr)
        except Exception as e:
            self.show_err(f"Couldn't play it back: {e}")

    def quit_steps(self):
        if self.mode in ("count", "rec"):
            self.mic.stop_rec()
        self.mode = "idle"
        self.stack.setCurrentIndex(0)
        self.refresh_intro()

    def build_results(self):
        w = QWidget()
        outer = QVBoxLayout(w)
        outer.setContentsMargins(0, 0, 0, 0)
        sc = QScrollArea()
        sc.setWidgetResizable(True)
        sc.viewport().setObjectName("clear")
        body = QWidget()
        body.setObjectName("clear")
        v = QVBoxLayout(body)
        v.setContentsMargins(0, 0, 8, 0)
        v.setSpacing(14)
        v.addWidget(title("Results"))
        self.r_sub = label("", "sub", wrap=True)
        v.addWidget(self.r_sub)
        lc = card()
        lv = QVBoxLayout(lc)
        lv.setContentsMargins(16, 12, 16, 12)
        lv.addWidget(label("LEVELS AGAINST YOUR NORMAL VOICE", "section"))
        self.ladder = Ladder()
        lv.addWidget(self.ladder)
        v.addWidget(lc)
        self.notes_card = card()
        self.notes_box = QVBoxLayout(self.notes_card)
        self.notes_box.setContentsMargins(16, 12, 16, 12)
        self.notes_box.setSpacing(8)
        v.addWidget(self.notes_card)
        tc = card()
        self.table = QGridLayout(tc)
        self.table.setContentsMargins(16, 12, 16, 14)
        self.table.setHorizontalSpacing(18)
        self.table.setVerticalSpacing(7)
        v.addWidget(tc)
        v.addStretch(1)
        sc.setWidget(body)
        outer.addWidget(sc, 1)
        bh = QHBoxLayout()
        self.r_redo = btn("Redo a step", None, self.redo)
        bh.addWidget(self.r_redo)
        bh.addWidget(btn("Start over", "ghost", self.begin))
        bh.addStretch(1)
        self.r_saved = label("", "small")
        bh.addWidget(self.r_saved)
        self.r_fresh = True
        self.r_discard = btn("Discard", None, lambda: self.discard() if self.r_fresh else self.quit_steps())
        self.save_b = btn("Save", "primary", self.save_prof)
        bh.addWidget(self.r_discard)
        bh.addWidget(self.save_b)
        outer.addLayout(bh)
        return w

    def show_results(self):
        try:
            self.prof = calibrate.build({k: v for k, v in self.stats.items() if v}, self.mic.name)
        except Exception as e:
            self.show_err(f"Couldn't work it out: {e}")
            return
        self.fill_results(self.prof, fresh=True)

    def show_saved(self):
        p = calibrate.load()
        if p:
            self.prof = p
            self.fill_results(p, fresh=False)

    def fill_results(self, p, fresh):
        self.stack.setCurrentIndex(2)
        self.r_sub.setText((f"{p.get('device') or 'Your mic'}, {p['made']}. " if not fresh else "")
                           + "Measured against your normal voice, so it still holds if your OBS gain is a "
                             "bit different.")
        self.ladder.set(p)
        while self.notes_box.count():
            it = self.notes_box.takeAt(0)
            if it.widget():
                it.widget().deleteLater()
        self.notes_box.addWidget(label("NOTES", "section"))
        col = {"good": ACC2, "info": INFO, "warn": WARN, "bad": BAD}
        for lvl, t in [tuple(n) for n in p["notes"]] or [("good", "Nothing to fix.")]:
            row = QHBoxLayout()
            row.setSpacing(10)
            b = QFrame()
            b.setFixedWidth(3)
            b.setStyleSheet(f"background: {col.get(lvl, INFO)};")
            row.addWidget(b)
            row.addWidget(label(t, wrap=True), 1)
            self.notes_box.addLayout(row)
        while self.table.count():
            it = self.table.takeAt(0)
            if it.widget():
                it.widget().deleteLater()
        self.table.addWidget(label("WHAT IT CHANGES", "section"), 0, 0, 1, 4)
        for c, t in enumerate(("", "Default", "Yours", "")):
            self.table.addWidget(label(t, "small"), 1, c)
        s, d, why = p["set"], calibrate.DEFAULTS, p.get("why", {})
        rows = [("RIDER_MAX_BOOST_DB", "Most it lifts a quiet stretch", "+{:.0f} dB"),
                ("RIDER_MAX_CUT_DB", "Most it pulls a yell down", "-{:.0f} dB"),
                ("RIDER_SPEECH_FLOOR_DB", "Counts as talking above", "{:.0f} dB"),
                ("GATE_THRESHOLD_DB", "Noise gate", "{:.0f} dB"),
                ("QUIET_UNDER_VOICE_DB", "Silence is this far under you", "{:.0f} dB"),
                ("BREATH_LOUD", "Breaths are this far under you", "{:.0f} dB"),
                ("BREATH_CEN", "Breath sound range", None),
                ("YELL_LOUD_DB", "Yell captions start at", "+{:.0f} dB"),
                ("YELL_FULL_DB", "Full red yell at", "+{:.0f} dB")]
        r = 2
        for k, name, f in rows:
            a, b = d[k], s[k]
            if f is None:
                fa, fb = f"{a[0]:.0f}-{a[1]:.0f} Hz", f"{b[0]:.0f}-{b[1]:.0f} Hz"
            elif k == "RIDER_SPEECH_FLOOR_DB" and "SPEECH_FLOOR_REL" in s:
                fa, fb = f.format(a), f"{-s['SPEECH_FLOOR_REL']:.0f} dB under you"
            else:
                fa, fb = f.format(a), f.format(b)
            same = fa == fb
            self.table.addWidget(label(name), r, 0)
            self.table.addWidget(label(fa, "dim"), r, 1)
            yl = label(fb)
            yl.setStyleSheet("" if same else f"color: {ACC2}; font-weight: 600;")
            self.table.addWidget(yl, r, 2)
            self.table.addWidget(label("same" if same else why.get(k, ""), "small", wrap=True), r, 3)
            r += 1
        self.table.setColumnStretch(3, 1)
        self.r_redo.setVisible(fresh)
        self.r_discard.setVisible(fresh)
        self.save_b.setVisible(fresh)
        self.r_saved.setText("" if fresh else "In use.")
        self.r_saved.setStyleSheet("")
        self.r_fresh = fresh
        self.r_discard.setText("Discard" if fresh else "Back")
        self.r_discard.show()

    def redo(self):
        self.stack.setCurrentIndex(1)
        self.show_step()

    def discard(self):
        self.prof = None
        self.quit_steps()

    def save_prof(self):
        if not self.prof:
            return
        calibrate.save(self.prof)
        try:
            import soundfile as sf
            calibrate.TAKES.mkdir(exist_ok=True)
            for k, (y, _, _) in self.takes.items():
                sf.write(str(calibrate.TAKES / f"{k}.wav"), y, calibrate.SR)
        except Exception:
            pass
        self.win.edit.o_prof.set(True)
        self.win.edit.sync()
        self.win.side()
        self.fill_results(self.prof, fresh=False)
        self.r_saved.setText("Saved. Edits use it while Use mic calibration is on.")
        self.r_saved.setStyleSheet(f"color: {ACC2};")

    def enter(self):
        self.refresh_intro()
        if self.stack.currentIndex() == 2 and not self.r_fresh:
            self.stack.setCurrentIndex(0)
        if self.mic_box.count() == 0:
            self.fill_mics()
        else:
            self.pick_mic()
        self.tick.start(33)

    def leave(self):
        if self.mode in ("count", "rec"):
            self.mic.stop_rec()
            self.mode = "idle"
            if self.stack.currentIndex() == 1:
                self.show_step()
        self.tick.stop()
        self.mic.close()


class SetPage(QWidget):
    def __init__(self, win):
        super().__init__()
        self.win = win
        self.cfg = win.cfg
        v = QVBoxLayout(self)
        v.setContentsMargins(28, 24, 28, 24)
        v.setSpacing(14)
        v.addWidget(title("Settings"))

        c = card()
        cv = QVBoxLayout(c)
        cv.setContentsMargins(16, 12, 16, 12)
        cv.addWidget(label("RECORDINGS FOLDER", "section"))
        h = QHBoxLayout()
        self.folder = label(self.cfg["folder"])
        self.folder.setTextInteractionFlags(Qt.TextSelectableByMouse)
        h.addWidget(self.folder, 1)
        h.addWidget(btn("Change…", None, self.pick_folder))
        h.addWidget(btn("Open", None, lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(self.cfg["folder"]))))
        cv.addLayout(h)
        cv.addWidget(label("Where OBS saves. Its videos show up under Recent recordings.", "small", wrap=True))
        v.addWidget(c)

        c2 = card()
        c2v = QVBoxLayout(c2)
        c2v.setContentsMargins(16, 12, 16, 8)
        c2v.addWidget(label("WHEN AN EDIT FINISHES", "section"))
        fm = "Explorer" if WIN else "Finder" if sys.platform == "darwin" else "the file manager"
        self.o_reveal = OptRow(f"Show it in {fm}", "Opens the folder the new video is in", self.cfg["reveal"])
        self.o_ding = OptRow("Play a sound", "When the whole queue's done", self.cfg["ding"])
        self.o_reveal.changed.connect(lambda on: self._set("reveal", on))
        self.o_ding.changed.connect(lambda on: self._set("ding", on))
        c2v.addWidget(self.o_reveal)
        c2v.addWidget(self.o_ding)
        v.addWidget(c2)

        c3 = card()
        g = QGridLayout(c3)
        g.setContentsMargins(16, 12, 16, 14)
        g.setVerticalSpacing(8)
        g.addWidget(label("SYSTEM CHECK", "section"), 0, 0, 1, 2)
        self.checks = {}
        for n, (k, name) in enumerate((("ffmpeg", "ffmpeg"), ("gpu", "GPU (CUDA)"), ("whisper", "Whisper"),
                                       ("mic", "Microphones"), ("cal", "Mic calibration"), ("data", "Settings live in"))):
            g.addWidget(label(name), n + 1, 0)
            l = label("checking…", "small")
            g.addWidget(l, n + 1, 1)
            self.checks[k] = l
        g.setColumnStretch(1, 1)
        g.addWidget(btn("Check again", "ghost", self.run_checks), 7, 0, 1, 2, Qt.AlignLeft)
        v.addWidget(c3)
        v.addStretch(1)
        self.bg = None

    def _set(self, k, on):
        self.cfg[k] = on
        self.win.save()

    def pick_folder(self):
        d = QFileDialog.getExistingDirectory(self, "Recordings folder", self.cfg["folder"])
        if d:
            self.cfg["folder"] = d
            self.folder.setText(d)
            self.win.save()
            self.win.edit.load_recent()

    def run_checks(self):
        for l in self.checks.values():
            l.setText("checking…")
            l.setStyleSheet("")
        if self.bg and self.bg.isRunning():
            return
        self.bg = Bg(system_check)
        self.bg.ok.connect(self._checked)
        self.bg.start()

    def _checked(self, res):
        for k, (good, t) in res.items():
            self.checks[k].setText(t)
            self.checks[k].setStyleSheet(f"color: {ACC2 if good else WARN};")


def system_check():
    out = {}
    try:
        v = subprocess.run(["ffmpeg", "-version"], capture_output=True, text=True, timeout=10,
                           creationflags=NO_WIN).stdout.split("\n")[0]
        out["ffmpeg"] = (True, v.replace("ffmpeg version ", "").split(" Copyright")[0][:60])
    except Exception:
        out["ffmpeg"] = (False, "not found. Install it and put it on PATH, the editor can't run without it")
    try:
        name = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True,
                              text=True, timeout=10, creationflags=NO_WIN).stdout.strip().splitlines()[0]
    except Exception:
        name = ""
    try:
        import ctranslate2
        wg = ctranslate2.get_cuda_device_count() > 0
    except Exception:
        wg = False
    if name:
        out["gpu"] = (True, f"{name}, " + ("Whisper and NVENC on it" if wg else "NVENC only, Whisper's on the CPU"))
    else:
        out["gpu"] = (False, "no NVIDIA card found, renders fall back to the CPU (slow)")
    try:
        import faster_whisper
        out["whisper"] = (True, "faster-whisper installed")
    except Exception:
        out["whisper"] = (False, "faster-whisper missing, no captions or tightening")
    try:
        n = len(mic_list())
        out["mic"] = (n > 0, f"{n} found" if n else "none found")
    except Exception as e:
        out["mic"] = (False, str(e))
    p = calibrate.load()
    out["cal"] = (bool(p), f"{p['made']} on {p.get('device') or 'your mic'}" if p else "not done yet")
    out["data"] = (True, str(calibrate.DATA))
    return out


class Win(QMainWindow):
    def __init__(self):
        super().__init__()
        self.cfg = load_settings()
        self.setWindowTitle("Auto Editor")
        self.setWindowIcon(app_icon())
        self.setMinimumSize(1060, 700)
        self.setAcceptDrops(True)

        root = QWidget()
        root.setObjectName("root")
        h = QHBoxLayout(root)
        h.setContentsMargins(0, 0, 0, 0)
        h.setSpacing(0)
        side = QFrame()
        side.setObjectName("sidebar")
        side.setFixedWidth(196)
        sv = QVBoxLayout(side)
        sv.setContentsMargins(14, 18, 14, 14)
        sv.setSpacing(4)
        bh = QHBoxLayout()
        bh.setContentsMargins(10, 0, 0, 0)
        brand = QLabel("Auto Editor")
        brand.setObjectName("brand")
        brand.setFont(blocky_font(20))
        bh.addWidget(brand, 1)
        sv.addLayout(bh)
        sv.addSpacing(18)
        self.navs = []
        for n, (t, ic) in enumerate((("Edit", "edit"), ("Calibrate", "mic"), ("Settings", "gear"))):
            b = btn("  " + t, "nav", lambda _=False, n=n: self.go(n))
            b.setCheckable(True)
            b.setIcon(pix_icon(ic, MUTED, on=ACC2))
            b.setIconSize(QSize(22, 22))
            sv.addWidget(b)
            self.navs.append(b)
        sv.addStretch(1)
        self.side_cal = label("", "small", wrap=True)
        sv.addWidget(self.side_cal)
        h.addWidget(side)

        self.pages = QStackedWidget()
        self.edit = EditPage(self)
        self.cal = CalPage(self)
        self.sets = SetPage(self)
        for p in (self.edit, self.cal, self.sets):
            self.pages.addWidget(p)
        h.addWidget(self.pages, 1)
        self.setCentralWidget(root)
        if self.cfg.get("geo"):
            try:
                self.restoreGeometry(bytes.fromhex(self.cfg["geo"]))
            except Exception:
                pass
        else:
            self.resize(1180, 780)
        self.go(0)
        self.sets.run_checks()

    def go(self, n):
        old = self.pages.currentIndex()
        if old == 1 and n != 1:
            self.cal.leave()
        self.pages.setCurrentIndex(n)
        for k, b in enumerate(self.navs):
            b.setChecked(k == n)
        if n == 1 and (old != 1 or not self.cal.tick.isActive()):
            self.cal.enter()
        if n == 0:
            self.edit.sync()
        self.side()

    def side(self):
        p = calibrate.load()
        self.side_cal.setText(f"Mic calibrated {EditPage._when(p['made'])}" if p else "Mic not calibrated")

    def save(self):
        save_settings(self.cfg)

    def finished_all(self):
        if self.cfg.get("ding"):
            try:
                import winsound
                winsound.MessageBeep(winsound.MB_ICONASTERISK)
            except Exception:
                QApplication.beep()
            QApplication.alert(self, 0)

    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls():
            e.acceptProposedAction()

    def dropEvent(self, e):
        fs = [u.toLocalFile() for u in e.mimeData().urls() if Path(u.toLocalFile()).suffix.lower() in VID_EXT]
        if fs:
            self.go(0)
            self.edit.add(fs)

    def closeEvent(self, e):
        if self.edit.busy():
            r = QMessageBox.question(self, "Still editing",
                                     "An edit is still running. Stop it and quit?",
                                     QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
            if r != QMessageBox.Yes:
                e.ignore()
                return
            self.edit.stop()
            r = self.edit.runner
            if r:
                r.wait(20000)
                if r.isRunning():
                    r.hard_kill()
                    r.wait(5000)
        self.cal.leave()
        self.cfg["geo"] = bytes(self.saveGeometry()).hex()
        self.save()
        e.accept()


def main():
    if WIN:
        try:
            import ctypes
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("autoeditor.gui")
        except Exception:
            pass
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    app.setStyleSheet(QSS)
    app.setWindowIcon(app_icon())
    w = Win()
    w.show()
    for a in sys.argv[1:]:
        if Path(a).exists():
            w.edit.add([a])
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
