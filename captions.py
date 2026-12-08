
import re
from pathlib import Path

import numpy as np

FONT_NAME = "AE Blocky"
FONT_FILE = "aeblocky.ttf"
MOJ_NAME = "Mojangles"
MOJ_FILE = "mojangles.otf"
MOJ_ROWS = 9
_moj = None


def use_mojangles(src):
    global _moj
    try:
        from fontTools.ttLib import TTFont
        f = TTFont(str(src))
        px = f["head"].unitsPerEm / MOJ_ROWS
        _moj = {cp: f["hmtx"][g][0] / px for cp, g in f.getBestCmap().items()}
        return True
    except Exception:
        _moj = None
        return False


def use_blocky():
    global _moj
    _moj = None
PX = 100
CAP = 7
DESC = 2

WHISPER_MODEL = "large-v3-turbo"
PROMPT = "Okay, so. This is a video, and I'm talking normally, with full sentences."
FILLERS = {"um", "uh", "uhh", "umm", "erm", "er", "hmm", "mm", "ah"}

SCALE_PER_1080 = 4
LINE_MAX_W = 0.62
BOTTOM = 0.12
GAP_SPLIT_S = 0.6
MAX_CAP_S = 3.6
LINGER_S = 0.35

WHITE, DIMWHITE, GOLD = "FFFFFF", "E8E8E8", "5CE4FF"
RED = "3C46FF"
YELL_LOUD_DB = 12.0
YELL_FULL_DB = 17.0
YELL_NORM_S = 15.0
YELL_RUN = 2
YELL_RUN_Z = 2.0
HOT_QUIET_DB = 10.0
HOT_MIN = 0.35
EMPH_RATE = 0.05
EMPH_FLOOR = 2.5
AMBER = "44D2FF"
HOT_WINDOW_S = 3.0
SHAKE_HZ = 24
SHADOW = "202020"

_U = {
    "A": [".XXX.", "X...X", "X...X", "XXXXX", "X...X", "X...X", "X...X"],
    "B": ["XXXX.", "X...X", "X...X", "XXXX.", "X...X", "X...X", "XXXX."],
    "C": [".XXX.", "X...X", "X....", "X....", "X....", "X...X", ".XXX."],
    "D": ["XXXX.", "X...X", "X...X", "X...X", "X...X", "X...X", "XXXX."],
    "E": ["XXXXX", "X....", "X....", "XXXX.", "X....", "X....", "XXXXX"],
    "F": ["XXXXX", "X....", "X....", "XXXX.", "X....", "X....", "X...."],
    "G": [".XXXX", "X....", "X....", "X..XX", "X...X", "X...X", ".XXX."],
    "H": ["X...X", "X...X", "X...X", "XXXXX", "X...X", "X...X", "X...X"],
    "I": ["XXX", ".X.", ".X.", ".X.", ".X.", ".X.", "XXX"],
    "J": ["....X", "....X", "....X", "....X", "X...X", "X...X", ".XXX."],
    "K": ["X...X", "X..X.", "X.X..", "XX...", "X.X..", "X..X.", "X...X"],
    "L": ["X....", "X....", "X....", "X....", "X....", "X....", "XXXXX"],
    "M": ["X...X", "XX.XX", "X.X.X", "X...X", "X...X", "X...X", "X...X"],
    "N": ["X...X", "XX..X", "X.X.X", "X..XX", "X...X", "X...X", "X...X"],
    "O": [".XXX.", "X...X", "X...X", "X...X", "X...X", "X...X", ".XXX."],
    "P": ["XXXX.", "X...X", "X...X", "XXXX.", "X....", "X....", "X...."],
    "Q": [".XXX.", "X...X", "X...X", "X...X", "X.X.X", "X..X.", ".XX.X"],
    "R": ["XXXX.", "X...X", "X...X", "XXXX.", "X.X..", "X..X.", "X...X"],
    "S": [".XXXX", "X....", "X....", ".XXX.", "....X", "....X", "XXXX."],
    "T": ["XXXXX", "..X..", "..X..", "..X..", "..X..", "..X..", "..X.."],
    "U": ["X...X", "X...X", "X...X", "X...X", "X...X", "X...X", ".XXX."],
    "V": ["X...X", "X...X", "X...X", "X...X", "X...X", ".X.X.", "..X.."],
    "W": ["X...X", "X...X", "X...X", "X...X", "X.X.X", "XX.XX", "X...X"],
    "X": ["X...X", "X...X", ".X.X.", "..X..", ".X.X.", "X...X", "X...X"],
    "Y": ["X...X", "X...X", ".X.X.", "..X..", "..X..", "..X..", "..X.."],
    "Z": ["XXXXX", "....X", "...X.", "..X..", ".X...", "X....", "XXXXX"],
}
_L = {
    "a": (2, [".XXX.", "....X", ".XXXX", "X...X", ".XXXX"]),
    "b": (0, ["X....", "X....", "X.XX.", "XX..X", "X...X", "X...X", "XXXX."]),
    "c": (2, [".XXX.", "X...X", "X....", "X...X", ".XXX."]),
    "d": (0, ["....X", "....X", ".XX.X", "X..XX", "X...X", "X...X", ".XXXX"]),
    "e": (2, [".XXX.", "X...X", "XXXXX", "X....", ".XXXX"]),
    "f": (0, ["..XX", ".X..", "XXXX", ".X..", ".X..", ".X..", ".X.."]),
    "g": (2, [".XXXX", "X...X", "X...X", "X...X", ".XXXX", "....X", "XXXX."]),
    "h": (0, ["X....", "X....", "X.XX.", "XX..X", "X...X", "X...X", "X...X"]),
    "i": (0, ["X", ".", "X", "X", "X", "X", "X"]),
    "j": (0, ["....X", ".....", "....X", "....X", "....X", "....X", "....X", "X...X", ".XXX."]),
    "k": (0, ["X...", "X...", "X..X", "X.X.", "XX..", "X.X.", "X..X"]),
    "l": (0, ["X.", "X.", "X.", "X.", "X.", "X.", ".X"]),
    "m": (2, ["XX.X.", "X.X.X", "X.X.X", "X...X", "X...X"]),
    "n": (2, ["XXXX.", "X...X", "X...X", "X...X", "X...X"]),
    "o": (2, [".XXX.", "X...X", "X...X", "X...X", ".XXX."]),
    "p": (2, ["X.XX.", "XX..X", "X...X", "X...X", "XXXX.", "X....", "X...."]),
    "q": (2, [".XX.X", "X..XX", "X...X", "X...X", ".XXXX", "....X", "....X"]),
    "r": (2, ["X.XX.", "XX..X", "X....", "X....", "X...."]),
    "s": (2, [".XXXX", "X....", ".XXX.", "....X", "XXXX."]),
    "t": (0, [".X.", ".X.", "XXX", ".X.", ".X.", ".X.", "..X"]),
    "u": (2, ["X...X", "X...X", "X...X", "X...X", ".XXXX"]),
    "v": (2, ["X...X", "X...X", "X...X", ".X.X.", "..X.."]),
    "w": (2, ["X...X", "X...X", "X.X.X", "X.X.X", ".X.X."]),
    "x": (2, ["X...X", ".X.X.", "..X..", ".X.X.", "X...X"]),
    "y": (2, ["X...X", "X...X", "X...X", "X...X", ".XXXX", "....X", "XXXX."]),
    "z": (2, ["XXXXX", "...X.", "..X..", ".X...", "XXXXX"]),
}
_D = {
    "0": [".XXX.", "X...X", "X..XX", "X.X.X", "XX..X", "X...X", ".XXX."],
    "1": ["..X..", ".XX..", "..X..", "..X..", "..X..", "..X..", "XXXXX"],
    "2": [".XXX.", "X...X", "....X", "..XX.", ".X...", "X....", "XXXXX"],
    "3": [".XXX.", "X...X", "....X", "..XX.", "....X", "X...X", ".XXX."],
    "4": ["...XX", "..X.X", ".X..X", "X...X", "XXXXX", "....X", "....X"],
    "5": ["XXXXX", "X....", "XXXX.", "....X", "....X", "X...X", ".XXX."],
    "6": ["..XX.", ".X...", "X....", "XXXX.", "X...X", "X...X", ".XXX."],
    "7": ["XXXXX", "X...X", "....X", "...X.", "..X..", "..X..", "..X.."],
    "8": [".XXX.", "X...X", "X...X", ".XXX.", "X...X", "X...X", ".XXX."],
    "9": [".XXX.", "X...X", "X...X", ".XXXX", "....X", "...X.", ".XX.."],
}
_P = {
    "!": (0, ["X", "X", "X", "X", "X", ".", "X"]),
    "?": (0, [".XXX.", "X...X", "....X", "...X.", "..X..", ".....", "..X.."]),
    "'": (0, ["X", "X"]),
    '"': (0, ["X.X", "X.X"]),
    ",": (6, ["X", "X"]),
    ".": (6, ["X"]),
    "-": (4, ["XXXX"]),
    ":": (2, ["X", ".", ".", ".", "X"]),
    ";": (2, ["X", ".", ".", ".", "X", "X"]),
    "(": (0, ["..X", ".X.", "X..", "X..", "X..", ".X.", "..X"]),
    ")": (0, ["X..", ".X.", "..X", "..X", "..X", ".X.", "X.."]),
    "/": (0, ["....X", "...X.", "...X.", "..X..", ".X...", ".X...", "X...."]),
    "%": (0, ["XX..X", "XX.X.", "...X.", "..X..", ".X...", ".X.XX", "X..XX"]),
    "$": (0, ["..X..", ".XXXX", "X.X..", ".XXX.", "..X.X", "XXXX.", "..X.."]),
    "&": (0, [".XX..", "X..X.", "X..X.", ".XX..", "X..XX", "X..X.", ".XX.X"]),
    "+": (2, ["..X..", "..X..", "XXXXX", "..X..", "..X.."]),
    "=": (3, ["XXXXX", ".....", "XXXXX"]),
    "#": (0, [".X.X.", ".X.X.", "XXXXX", ".X.X.", "XXXXX", ".X.X.", ".X.X."]),
}
SPACE_W = 3


def _glyph_table():
    out = {}
    for c, rows in {**_U, **_D}.items():
        out[c] = (0, rows, len(rows[0]))
    for c, (top, rows) in {**_L, **_P}.items():
        out[c] = (top, rows, max(len(r) for r in rows))
    return out


GLYPHS = _glyph_table()


def text_px(text):
    w = 0.0
    for c in text:
        if _moj is not None and ord(c) in _moj:
            w += _moj[ord(c)]
        else:
            w += (SPACE_W if c == " " else GLYPHS[c][2]) + 1
    return max(0.0, w - 1)


def _markup(text, scale):
    if _moj is None:
        return text
    out = []
    for c in text:
        if ord(c) in _moj:
            out.append(c)
        else:
            out.append(f"{{\\fn{FONT_NAME}\\fs{(CAP + 1 + DESC) * scale}}}{c}"
                       f"{{\\fn{MOJ_NAME}\\fs{MOJ_ROWS * scale}}}")
    return "".join(out)


def build_font(path):
    from fontTools.fontBuilder import FontBuilder
    from fontTools.pens.ttGlyphPen import TTGlyphPen

    order = [".notdef", "space"] + [f"g{ord(c)}" for c in GLYPHS]
    cmap = {32: "space", **{ord(c): f"g{ord(c)}" for c in GLYPHS}}
    glyphs, metrics = {}, {}

    def box(pen, x0, y0, x1, y1):
        pen.moveTo((x0, y0)); pen.lineTo((x0, y1)); pen.lineTo((x1, y1)); pen.lineTo((x1, y0))
        pen.closePath()

    pen = TTGlyphPen(None)
    box(pen, 0, 0, 4 * PX, CAP * PX)
    glyphs[".notdef"], metrics[".notdef"] = pen.glyph(), (5 * PX, 0)
    glyphs["space"], metrics["space"] = TTGlyphPen(None).glyph(), ((SPACE_W + 1) * PX, 0)
    for c, (top, rows, w) in GLYPHS.items():
        pen = TTGlyphPen(None)
        for r, row in enumerate(rows):
            y1 = (CAP - (top + r)) * PX
            x = 0
            while x < len(row):
                if row[x] == "X":
                    s = x
                    while x < len(row) and row[x] == "X":
                        x += 1
                    box(pen, s * PX, y1 - PX, x * PX, y1)
                else:
                    x += 1
        glyphs[f"g{ord(c)}"], metrics[f"g{ord(c)}"] = pen.glyph(), ((w + 1) * PX, 0)

    fb = FontBuilder(1000, isTTF=True)
    fb.setupGlyphOrder(order)
    fb.setupCharacterMap(cmap)
    fb.setupGlyf(glyphs)
    fb.setupHorizontalMetrics(metrics)
    asc, desc = (CAP + 1) * PX, DESC * PX
    fb.setupHorizontalHeader(ascent=asc, descent=-desc)
    fb.setupNameTable({"familyName": FONT_NAME, "styleName": "Regular"})
    fb.setupOS2(sTypoAscender=asc, sTypoDescender=-desc, sTypoLineGap=0,
                usWinAscent=asc, usWinDescent=desc)
    fb.setupPost()
    fb.save(str(path))


def ensure_font(folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    f = folder / FONT_FILE
    if not f.exists():
        build_font(f)
    return f


def place_mojangles(folder, src):
    import shutil
    dst = Path(folder) / MOJ_FILE
    shutil.copyfile(src, dst)
    return dst


_model = None


def _load():
    global _model
    from faster_whisper import WhisperModel
    if _model is None:
        try:
            _model = WhisperModel(WHISPER_MODEL, device="cuda", compute_type="float16")
            list(_model.transcribe(np.zeros(16000, np.float32), language="en")[0])
        except Exception:
            _model = WhisperModel(WHISPER_MODEL, device="cpu", compute_type="int8")
    return _model


def _segs(audio, offset=0.0, prompt=PROMPT, hot=None, vad=True):
    kw = dict(word_timestamps=True, beam_size=5, initial_prompt=prompt,
              condition_on_previous_text=True, hotwords=hot or None)
    if vad:
        kw.update(vad_filter=True,
                  vad_parameters={"min_silence_duration_ms": 1000, "speech_pad_ms": 300})
    segs, _ = _load().transcribe(np.asarray(audio, dtype=np.float32), **kw)
    return [[(w.word.strip(), offset + float(w.start), offset + float(w.end), float(w.probability))
             for w in sg.words or []] for sg in segs]


MUMBLE_PROB = 0.55
MUMBLE_WORD = 0.25
MUMBLE_WIN = 0.05
VOCAB_MAX = 40
_COMMON = set("""the and that this with have just like what was for you are but not
they there their then them from your know yeah okay gonna want going about really
some here its it's i'm don't can't get got all can will would could should been
think because right well also only even much very more out one see look make""".split())


def _conf(ws):
    return float(np.mean([w[3] for w in ws])) if ws else 0.0


def _vocab(segs):
    cnt = {}
    for sg in segs:
        for w, a, b, pr in sg:
            k = re.sub(r"[^A-Za-z0-9'-]", "", w)
            if pr >= 0.8 and len(k) >= 4 and k.lower() not in _COMMON:
                cnt[k] = cnt.get(k, 0) + 1 + (1 if k[0].isupper() else 0)
    return [k for k, _ in sorted(cnt.items(), key=lambda kv: -kv[1])[:VOCAB_MAX]]


def _bw(w):
    return re.sub(r"[^a-z0-9'-]", "", w.lower())


def _from_vocab(old, new, vocab):
    import difflib
    a, b = [_bw(w[0]) for w in old], [_bw(w[0]) for w in new]
    known = {_bw(v) for v in vocab}
    changed = False
    for op, a0, a1, b0, b1 in difflib.SequenceMatcher(a=a, b=b, autojunk=False).get_opcodes():
        if op == "equal":
            continue
        if any(w not in known for w in b[b0:b1]):
            return False
        changed = changed or b0 < b1
    return changed


def unload():
    global _model
    _model = None
    import gc
    gc.collect()


def transcribe(wav16k, sr=16000, raw=False):
    x = np.asarray(wav16k, dtype=np.float32)
    segs = _segs(x)
    vocab = _vocab(segs)
    fixed = 0
    for i, sg in enumerate(segs):
        if not sg or (_conf(sg) >= MUMBLE_PROB and min(w[3] for w in sg) >= MUMBLE_WORD):
            continue
        a, b = max(0.0, sg[0][1] - 0.3), min(len(x) / sr, sg[-1][2] + 0.3)
        if b - a < 0.3:
            continue
        before = " ".join(w[0] for s2 in segs[max(0, i - 3):i] for w in s2)[-200:]
        redo = [w for s2 in _segs(x[int(a * sr):int(b * sr)], a, f"{PROMPT} {before}".strip(),
                                  " ".join(vocab), vad=False) for w in s2]
        redo = [w for w in redo if sg[0][1] - 0.15 <= (w[1] + w[2]) / 2 <= sg[-1][2] + 0.15]
        if redo and _conf(redo) >= _conf(sg) + MUMBLE_WIN and _from_vocab(sg, redo, vocab):
            segs[i] = redo
            fixed += 1
    transcribe.fixed = fixed
    words = [(w, a, b) for sg in segs for w, a, b, _ in sg]
    if not raw:
        return clean(words)
    return _add_fillers(words, x)


transcribe.fixed = 0


FILLER_PROMPT = "Umm, okay, so, uh, this is a video, and I'm, like, talking normally. Uhh, yeah."
_FILL = {"um", "uh", "uhh", "umm", "erm", "er", "uhm", "ah", "ahh"}
FILL_NEAR = 0.25
FILL_MIN_WORD = 0.06


def _is_fill(w):
    return _bw(w).strip("'-") in _FILL


def _add_fillers(words, x):
    extra = [w for sg in _segs(x, prompt=FILLER_PROMPT) for w in sg]
    out = list(words)
    transcribe.added = 0
    for f, a, b, _ in extra:
        if not _is_fill(f) or b - a <= 0:
            continue
        if any(_is_fill(w[0]) and w[1] - FILL_NEAR < b and w[2] + FILL_NEAR > a for w in out):
            continue
        hit = [k for k, w in enumerate(out) if min(w[2], b) - max(w[1], a) > 0]
        new = {}
        for k in hit:
            w, s, e = out[k]
            same = [z for z in extra if _bw(z[0]) == _bw(w) and z[2] > s - 0.3 and z[1] < e + 0.3]
            if min(e, b) - max(s, a) > 0.3 * (b - a) and not same:
                break
            after = same[0][1] >= b - 0.05 if same else s + e >= a + b
            s, e = (max(s, b), e) if after else (s, min(e, a))
            if e - s < FILL_MIN_WORD:
                break
            new[k] = (w, s, e)
        else:
            out = [new.get(k, w) for k, w in enumerate(out)] + [(f, a, b)]
            out.sort(key=lambda w: w[1])
            transcribe.added += 1
    return out


transcribe.added = 0


def listen(clip):
    return [w[:3] for sg in _segs(clip, prompt=FILLER_PROMPT, vad=False) for w in sg]


_ASCII = {"’": "'", "‘": "'", "“": '"', "”": '"', "—": "-",
          "–": "-", "…": "...", " ": " "}


def clean(words):
    out = []
    for w, a, b in words:
        for k, v in _ASCII.items():
            w = w.replace(k, v)
        w = "".join(c for c in w if c in GLYPHS)
        bare = re.sub(r"[^a-z']", "", w.lower())
        if not w or bare in FILLERS:
            tail = re.sub(r"[A-Za-z0-9']", "", w)
            if tail and out:
                out[-1] = (out[-1][0] + tail, out[-1][1], out[-1][2])
            continue
        if out and bare and bare == re.sub(r"[^a-z']", "", out[-1][0].lower()) \
                and not re.search(r"[.,!?]$", out[-1][0]):
            out[-1] = (w, out[-1][1], b)
            continue
        w = re.sub(r"^i('|$)", r"I\1", w)
        out.append((w, a, b))
    fixed = []
    for i, (w, a, b) in enumerate(out):
        if i == 0 or re.search(r"[.!?]$", out[i - 1][0]):
            w = w[:1].upper() + w[1:]
        fixed.append((w, a, b))
    return fixed


def _word_voice(seg, sr):
    lvl = 10 * np.log10(np.mean(seg ** 2) + 1e-12)
    sp = np.abs(np.fft.rfft(seg * np.hanning(len(seg)))) ** 2
    f = np.fft.rfftfreq(len(seg), 1 / sr)
    tilt = 10 * np.log10(sp[(f >= 1000) & (f < 4000)].sum()
                         / (sp[(f >= 100) & (f < 1000)].sum() + 1e-12) + 1e-12)
    n, hop = int(0.04 * sr), int(0.01 * sr)
    lo, hi = sr // 450, sr // 70
    f0s = []
    if len(seg) > n and hi < n:
        idx = np.arange(0, len(seg) - n, hop)[:, None] + np.arange(n)
        fr = seg[idx]
        fr = fr - fr.mean(1, keepdims=True)
        ac = np.fft.irfft(np.abs(np.fft.rfft(fr, 2 * n)) ** 2)[:, :n]
        k = lo + np.argmax(ac[:, lo:hi], 1)
        a0 = ac[:, 0]
        ok = (a0 > 0) & (ac[np.arange(len(k)), k] > 0.45 * a0)
        f0s = list(sr / k[ok])
    return lvl, tilt, (float(np.median(f0s)) if len(f0s) >= 2 else 0.0)


def _spread(v):
    v = v[~np.isnan(v)]
    if len(v) < 3:
        return 1.0
    return max(1e-3, 1.4826 * float(np.median(np.abs(v - np.median(v)))))


def loudness(words, wav16k, sr=16000):
    if not words:
        return words
    x = np.asarray(wav16k, dtype=np.float64)
    feats = []
    for w, a, b in words:
        seg = x[int(a * sr):int(b * sr)]
        feats.append(_word_voice(seg, sr) if len(seg) >= int(0.06 * sr) else (np.nan, np.nan, 0.0))
    lvl = np.array([v[0] for v in feats])
    tilt = np.array([v[1] for v in feats])
    f0 = np.array([v[2] for v in feats])
    if np.isnan(lvl).all():
        return [(w, a, b, 0.0, 0.0) for w, a, b in words]
    mids = np.array([(a + b) / 2 for _, a, b in words])
    l_base = float(np.nanmedian(lvl))
    t_base = float(np.nanmedian(tilt))
    voiced = f0 > 0
    f_base = float(np.median(f0[voiced])) if voiced.sum() >= 3 else 0.0

    dl = np.zeros(len(words))
    for i in range(len(words)):
        near = (np.abs(mids - mids[i]) <= HOT_WINDOW_S) & ~np.isnan(lvl)
        near[i] = False
        if near.sum() >= 2 and not np.isnan(lvl[i]):
            dl[i] = lvl[i] - float(np.median(lvl[near]))
    dt = np.where(np.isnan(tilt), 0.0, tilt - t_base)
    st = np.zeros(len(words))
    if f_base:
        st[voiced] = np.clip(12 * np.log2(f0[voiced] / f_base), -12, 12)
    quiet = np.isnan(lvl) | (lvl < l_base - HOT_QUIET_DB)

    over = np.zeros(len(words))
    for i in range(len(words)):
        near = (np.abs(mids - mids[i]) <= YELL_NORM_S) & ~np.isnan(lvl)
        if near.sum() >= 5 and not np.isnan(lvl[i]):
            over[i] = lvl[i] - float(np.median(lvl[near]))
    zs_raw = np.where(voiced, st / _spread(st[voiced]) if voiced.sum() >= 3 else 0.0, np.nan)
    zt_raw = np.where(np.isnan(tilt), np.nan, dt / _spread(dt))
    run_s = np.zeros(len(words))
    run_t = np.zeros(len(words))
    for i in range(len(words)):
        j = slice(max(0, i - YELL_RUN), i + YELL_RUN + 1)
        if np.sum(~np.isnan(zs_raw[j])) >= 3:
            run_s[i] = float(np.nanmedian(zs_raw[j]))
            run_t[i] = float(np.nanmedian(zt_raw[j]))

    yell = np.zeros(len(words))
    for i in range(len(words)):
        if quiet[i]:
            continue
        y_loud = (float(np.clip((over[i] - YELL_LOUD_DB) / (YELL_FULL_DB - YELL_LOUD_DB), 0, 1))
                  if run_s[i] >= 1.0 else 0.0)
        y_run = (float(np.clip((run_s[i] - YELL_RUN_Z) / 1.5, 0, 1))
                 if run_t[i] >= 1.1 and over[i] >= 0 else 0.0)
        y_mix = (0.5 * float(np.clip((over[i] - 6) / 6, 0, 1)) + 0.5 * float(np.clip(run_s[i] / 2.5, 0, 1))
                 if over[i] > 9 and run_s[i] > 2.0 else 0.0)
        yell[i] = min(1.0, max(y_loud, y_run, y_mix))

    zl = np.clip(dl / _spread(dl), 0, None)
    zt = np.clip(dt / _spread(dt), 0, None)
    zs = np.clip(st / _spread(st[voiced]) if voiced.any() else st, 0, None)
    comp = np.where(quiet, 0.0, zl + 0.7 * zt + 0.7 * zs)

    hot = np.zeros(len(words))
    for i in range(len(words)):
        nb = yell[max(0, i - 1):i + 2]
        h = 0.6 * yell[i] + 0.4 * float(nb.mean())
        if yell[i] == 0:
            h = 0.5 * float(nb.max()) if over[i] > 5 and nb.max() >= 0.6 else 0.0
        hot[i] = h if h >= HOT_MIN else 0.0
    pool = comp[(hot == 0) & ~quiet]
    cut = max(EMPH_FLOOR, float(np.quantile(pool, 1.0 - EMPH_RATE))) if len(pool) else 9e9

    out = []
    for i, (w, a, b) in enumerate(words):
        em = float(min(1.0, comp[i] / (2 * cut))) if comp[i] >= cut and hot[i] == 0 else 0.0
        out.append((w, a, b, float(hot[i]), em))
    return out


TIGHT_DROP_DB = 20.0
TIGHT_FLOOR_DB = 30.0
TIGHT_PAD_S = 0.06


def tighten(words, wav16k, sr=16000):
    if not words:
        return words
    x = np.asarray(wav16k, dtype=np.float64)
    hop, n = int(0.01 * sr), int(0.02 * sr)
    if len(x) < n:
        return words
    idx = np.arange(0, len(x) - n, hop)
    e = np.convolve(x ** 2, np.ones(n) / n, "valid")[idx]
    db = 10 * np.log10(e + 1e-12)
    peaks = []
    for w, a, b, *more in words:
        f = db[int(a * sr) // hop:max(int(a * sr) // hop + 1, int(b * sr) // hop)]
        peaks.append(float(f.max()) if len(f) else -120.0)
    ref = float(np.median(peaks))
    out = []
    for (w, a, b, *more), pk in zip(words, peaks):
        if pk < ref - TIGHT_FLOOR_DB:
            continue
        i0 = int(a * sr) // hop
        i1 = max(i0 + 1, int(b * sr) // hop)
        live = np.nonzero(db[i0:i1] >= pk - TIGHT_DROP_DB)[0]
        if len(live):
            a2 = max(a, (i0 + live[0]) * hop / sr - TIGHT_PAD_S)
            b = min(b, (i0 + live[-1]) * hop / sr + n / sr + TIGHT_PAD_S)
            a = min(a2, b - 0.05)
        out.append((w, a, max(b, a + 0.05), *more))
    return out


def to_cut(words, keep_segments):
    out, acc = [], 0.0
    for seg in keep_segments:
        s0, s1 = seg["start"], seg["end"]
        for w, a, b, *more in words:
            ov = min(b, s1) - max(a, s0)
            if ov > 0 and ov >= 0.5 * (b - a):
                out.append((w, acc + max(a, s0) - s0, acc + min(b, s1) - s0, *more))
        acc += s1 - s0
    return out


CENSOR = True
CURSE_ROOTS = ["fuck", "shit", "bitch", "cunt", "asshole", "bastard", "dick", "pussy",
               "motherfuck", "bullshit", "goddamn", "whore", "slut", "cock", "twat", "wank",
               "prick", "piss"]
CURSE_WORDS = {"ass", "asses", "dammit", "damnit"}
OBF_HZ = 12
_pools = {}


CURSE_SAFE = {"cocktail", "cocktails", "cockpit", "cockpits", "cockroach", "cockroaches",
              "cockatoo", "prickly", "dickens", "shiitake", "pussycat", "pussycats"}


def _is_curse(core):
    c = core.lower()
    if c in CURSE_SAFE:
        return False
    return c in CURSE_WORDS or any(c.startswith(r) or (len(r) > 4 and r in c)
                                   for r in CURSE_ROOTS)


def _pool(width):
    key = (_moj is not None, width)
    if key not in _pools:
        cands = "ABCDEFGHJKLMNOPQRSTUVWXYZabcdeghknopqrsuvwxyz0123456789"
        _pools[key] = [ch for ch in cands if abs(text_px(ch) - width) < 1e-6]
    return _pools[key]


def has_curse(text):
    return CENSOR and any(_is_curse(m) for m in re.findall(r"[A-Za-z']+", text))


def obfuscate(text, rng):
    if not CENSOR:
        return text

    def sub(m):
        core = m.group(0)
        if len(core) < 3 or not _is_curse(core.replace("'", "")):
            return core
        mid = []
        for ch in core[1:-1]:
            pool = [c for c in _pool(text_px(ch)) if c != ch] or [ch]
            mid.append(pool[int(rng.integers(len(pool)))])
        return core[0] + "".join(mid) + core[-1]

    return re.sub(r"[A-Za-z']+", sub, text)


INTERJECTIONS = {
    "oh", "ooh", "ohh", "oooh", "ah", "ahh", "aw", "aww", "wow", "whoa", "woah", "dang",
    "damn", "dude", "shit", "crap", "heck", "huh", "hm", "yo", "yay", "ugh", "oof", "ow",
    "ouch", "bruh", "nice", "sick", "yikes", "geez", "jeez", "gosh", "omg", "lol", "lmao",
    "god", "my", "no", "nope", "yes", "yeah", "yep", "ok", "okay", "what", "wait", "hey",
    "bro", "man", "holy", "oops", "whoops", "hmm", "uh-oh", "oh-no", "dang-it", "frick",
    "fuck", "fucking", "goodness",
}
INTERJ_MAX_WORDS = 3
INTERJ_GAP_S = 0.25
INTERJ_SCALE = 0.7


def _bare(w):
    return re.sub(r"[^a-z'-]", "", w.lower())


def is_interjection(cap):
    words = [_bare(w[0]) for w in cap]
    return (0 < len(cap) <= INTERJ_MAX_WORDS and all(w in INTERJECTIONS for w in words)
            and not (len(cap) == 1 and words[0] in {"yes", "no", "okay", "ok", "what", "my", "man"}))


def group(words, frame_w, scale):
    max_px = frame_w * LINE_MAX_W / scale
    caps, cur = [], []
    for w in words:
        if cur:
            line = " ".join(x[0] for x in cur + [w])
            gap = w[1] - cur[-1][2]
            long_ = w[2] - cur[0][1] > MAX_CAP_S
            stop = re.search(r"[.!?]$", cur[-1][0]) and len(cur) >= 2
            if text_px(line) > max_px or gap > GAP_SPLIT_S or long_ or stop:
                caps.append(cur)
                cur = []
        cur.append(w)
    if cur:
        caps.append(cur)
    out = []
    for cap in caps:
        i = 0
        while i < len(cap):
            run = 0
            while (i + run < len(cap) and run < INTERJ_MAX_WORDS
                   and _bare(cap[i + run][0]) in INTERJECTIONS):
                run += 1
            if run and run < len(cap):
                before = cap[i][1] - cap[i - 1][2] if i else 9.0
                after = cap[i + run][1] - cap[i + run - 1][2] if i + run < len(cap) else 9.0
                if before >= INTERJ_GAP_S and after >= INTERJ_GAP_S and is_interjection(cap[i:i + run]):
                    if i:
                        out.append(cap[:i])
                    out.append(cap[i:i + run])
                    cap = cap[i + run:]
                    i = 0
                    continue
            i += 1
        if cap:
            out.append(cap)
    return out


def bg_style(luma):
    if luma is None:
        return WHITE, None
    if luma < 0.18:
        return DIMWHITE, None
    if luma < 0.55:
        return WHITE, None
    a = int(np.clip(0x90 - (luma - 0.55) * 0x110, 0x48, 0x90))
    return WHITE, a


def mix(c1, c2, t):
    a = [int(c1[i:i + 2], 16) for i in (0, 2, 4)]
    b = [int(c2[i:i + 2], 16) for i in (0, 2, 4)]
    return "".join(f"{round(x + (y - x) * t):02X}" for x, y in zip(a, b))


def _ts(t):
    t = max(0.0, t)
    return f"{int(t // 3600)}:{int(t % 3600 // 60):02d}:{t % 60:05.2f}"


def write_ass(path, words, frame_w, frame_h, band_luma=None, band_hz=1):
    scale = max(2, round(frame_h * SCALE_PER_1080 / 1080))
    caps = group(words, frame_w, scale)
    size = (MOJ_ROWS if _moj is not None else CAP + 1 + DESC) * scale
    face = MOJ_NAME if _moj is not None else FONT_NAME
    base = int(frame_h * (1 - BOTTOM))
    small = max(2, round(scale * INTERJ_SCALE))
    lines = [
        "[Script Info]", "ScriptType: v4.00+", f"PlayResX: {frame_w}", f"PlayResY: {frame_h}",
        "ScaledBorderAndShadow: yes", "WrapStyle: 2", "",
        "[V4+ Styles]",
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, "
        "BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, "
        "BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding",
        f"Style: Cap,{face},{size},&H00{WHITE},&H00{WHITE},&H00000000,&H50{SHADOW},"
        f"0,0,0,0,100,100,0,0,1,0,{scale},1,0,0,0,1",
        f"Style: Box,{face},{size},&H00000000,&H00000000,&H00000000,&H00000000,"
        f"0,0,0,0,100,100,0,0,1,0,0,7,0,0,0,1",
        "", "[Events]",
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
    ]
    for ci, cap in enumerate(caps):
        sc = small if is_interjection(cap) else scale
        y = base + DESC * sc
        fsz = (MOJ_ROWS if _moj is not None else CAP + 1 + DESC) * sc
        sz = f"\\fs{fsz}\\shad{sc}"
        start = cap[0][1]
        nxt = caps[ci + 1][0][1] if ci + 1 < len(caps) else start + 99
        end = min(cap[-1][2] + LINGER_S, nxt - 0.02)
        text = " ".join(w[0] for w in cap)
        wpx = int(round(text_px(text) * sc))
        x = int((frame_w - wpx) // 2)
        luma = None
        if band_luma is not None and len(band_luma):
            a = int(start * band_hz)
            b = max(a + 1, int(end * band_hz) + 1)
            seg = band_luma[min(a, len(band_luma) - 1):min(b, len(band_luma))]
            luma = float(np.max(seg)) if len(seg) else None
        col, box = bg_style(luma)
        if box is not None:
            pad = 2 * sc
            bw, bh = wpx + 2 * pad, (CAP + DESC) * sc + 2 * pad
            by = base - CAP * sc - pad
            lines.append(f"Dialogue: 0,{_ts(start)},{_ts(end)},Box,,0,0,0,,"
                         f"{{\\pos({x - pad},{by})\\alpha&H{box:02X}&\\fad(80,80)\\p1}}"
                         f"m 0 0 l {bw} 0 {bw} {bh} 0 {bh}{{\\p0}}")
        marks = [start] + [w[1] for w in cap[1:]] + [end]
        scramble = has_curse(text)
        for k in range(len(cap)):
            t0, t1 = marks[k], marks[k + 1]
            if t1 <= t0:
                continue
            w = cap[k]
            hot = w[3] if len(w) > 3 else 0.0
            em = w[4] if len(w) > 4 else 0.0
            c = mix(GOLD, RED, hot) if hot > 0 else (AMBER if em > 0 else GOLD)
            amp = max(1, round(sc * (0.5 + 1.5 * hot))) if hot > 0 else 0
            hz = SHAKE_HZ if hot > 0 else (OBF_HZ if scramble else 0)
            steps = max(1, int((t1 - t0) * hz)) if hz else 1
            rng = np.random.default_rng(int(t0 * 1000) + k)
            for q in range(steps):
                a0 = t0 + (t1 - t0) * q / steps
                a1 = t0 + (t1 - t0) * (q + 1) / steps
                orng = np.random.default_rng(int(a0 * 1000) + 7)
                shown = [_markup(obfuscate(v[0], orng), sc) for v in cap]
                fa = (f"\\fad({80 if k == 0 and q == 0 else 0},"
                      f"{80 if k == len(cap) - 1 and q == steps - 1 else 0})")
                base_l = " ".join(f"{{\\c&H{col}&\\alpha{'&HFF&' if j == k else '&H00&'}}}{t}"
                                  for j, t in enumerate(shown))
                lines.append(f"Dialogue: 1,{_ts(a0)},{_ts(a1)},Cap,,0,0,0,,"
                             f"{{\\pos({x},{y}){fa}{sz}}}" + base_l)
                only = " ".join(
                    (f"{{\\alpha&H00&\\c&H{c}&}}" if j == k else "{\\alpha&HFF&}") + t
                    for j, t in enumerate(shown))
                dx, dy = ((int(v) for v in rng.integers(-amp, amp + 1, 2)) if amp else (0, 0))
                lines.append(f"Dialogue: 2,{_ts(a0)},{_ts(a1)},Cap,,0,0,0,,"
                             f"{{\\pos({x + dx},{y + dy}){fa}{sz}}}" + only)
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")
    return len(caps)


def shift_ass(src, dst, offset):
    def parse(ts):
        h, m, s = ts.split(":")
        return int(h) * 3600 + int(m) * 60 + float(s)

    out = []
    for line in Path(src).read_text(encoding="utf-8").splitlines():
        if line.startswith("Dialogue:"):
            head, rest = line.split(":", 1)
            f = rest.split(",", 9)
            a, b = parse(f[1]) - offset, parse(f[2]) - offset
            if b <= 0:
                continue
            f[1], f[2] = _ts(a), _ts(b)
            line = head + ":" + ",".join(f)
        out.append(line)
    Path(dst).write_text("\n".join(out) + "\n", encoding="utf-8")
