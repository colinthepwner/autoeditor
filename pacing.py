import re
import numpy as np

FILLERS = {"um", "uh", "uhh", "umm", "erm", "er", "uhm"}
AHS = {"ah", "ahh", "ahhh", "aah"}
AH_LONG_S = 0.35
SAID_TWICE = {"yeah", "yes", "no", "nope", "okay", "ok", "go", "wait", "come", "hey",
              "oh", "nice", "wow", "bye", "very", "really", "so", "please", "stop", "run"}
HID_MIN_S = 0.18
HID_MAX_S = 1.5
HID_PITCH_ST = 2.5
HID_VOICED = 0.6
HID_VOICED_SP = 0.2
HID_NEAR_ST = 7.0
HID_SPLIT_DB = 8.0
HID_HOST_LEN = 4
CAP_STOP = 0.70
CAP_COMMA = 0.45
CAP_NONE = 0.35
PAUSE_KEEP = 0.3
PAUSE_OVER = 0.5
MIN_CUT = 0.18
RETIME_MAX = 0.6
RETIME_NEAR = 0.15
RETIME_KEEP = 0.05
CHECK_PADS = (2.0, 3.0)
CHECK_EDGE = 0.5
CHECK_NEAR = 1.5
CHECK_SPILL = 0.08
CHECK_TRIES = 20
FLAT_MIN_S = 0.1
MIN_CUT_FILLER = 0.12
FILLER_CLEAR = 0.03
SNAP_MAX = 0.15
SNAP_DB = 12.0
SNAP_UNDER = 45.0
SNAP_SP = 0.15
FILLER_PAUSE_MIN = 0.12
EDGE_SEARCH = 0.08
QUIET_OVER_FLOOR_DB = 14.0
QUIET_UNDER_VOICE_DB = 30.0
SPEECH_UNDER_DB = 15.0
FILLER_SLACK = 0.2
SP_VOICE = 0.5
SP_NONE = 0.35
GLUE_FADE_S = 0.025
DIP_DB = 12.0


def _bare(w):
    return re.sub(r"[^a-z']", "", w.lower())


def _cap(word):
    if re.search(r"[.!?]$", word):
        return CAP_STOP
    if re.search(r"[,;:]$", word):
        return CAP_COMMA
    return CAP_NONE


def _natural(x, cap):
    if x <= cap:
        return x
    return min(cap + PAUSE_KEEP * (x - cap), cap + PAUSE_OVER)


def _drops(ws):
    bare = [_bare(w[0]) for w in ws]
    out = [b in FILLERS for b in bare]
    for i, b in enumerate(bare):
        if b in AHS:
            mid = i > 0 and not re.search(r"[.!?]$", ws[i - 1][0])
            out[i] = mid or (ws[i][2] - ws[i][1] >= AH_LONG_S)
    for i in range(len(ws) - 2):
        if out[i + 1] and not out[i] and bare[i] and bare[i] == bare[i + 2] and len(bare[i]) <= 4:
            out[i] = True
    for i in range(len(ws) - 1):
        for n in (2, 1):
            if (i + 2 * n <= len(ws) and bare[i:i + n] == bare[i + n:i + 2 * n]
                    and all(bare[i:i + 2 * n])
                    and (n == 2 or len(bare[i]) <= 4)
                    and not re.search(r"[.!?]$", ws[i + n - 1][0])
                    and not set(bare[i:i + n]) & SAID_TWICE
                    and ws[i + n][1] - ws[i + n - 1][2] < 0.6
                    and ws[i + n - 1][2] - ws[i][1] < 0.8 * n
                    and not any(out[i:i + 2 * n])):
                for k in range(i, i + n):
                    out[k] = True
                break
    return out


def _f0(x, sr, i0, i1):
    n, hop = int(0.04 * sr), sr // 100
    lo, hi = sr // 400, sr // 70
    st = np.arange(i0, i1) * hop
    st = st[st + n <= len(x)]
    if not len(st):
        return np.zeros(0)
    fr = x[st[:, None] + np.arange(n)]
    fr = fr - fr.mean(1, keepdims=True)
    ac = np.fft.irfft(np.abs(np.fft.rfft(fr, 2 * n)) ** 2)[:, :n]
    k = lo + np.argmax(ac[:, lo:hi], 1)
    ok = (ac[:, 0] > 0) & (ac[np.arange(len(k)), k] > 0.45 * ac[:, 0])
    ok &= (k > lo) & (k < hi - 1)
    return np.where(ok, sr / k, 0.0)


def _blobs(db, i0, i1, on, sp=None, thr=SP_VOICE):
    act = db[i0:i1] > on
    if sp is not None:
        act &= sp[i0:i1] > thr
    runs, a = [], None
    for k, v in enumerate(np.append(act, False)):
        if v and a is None:
            a = k
        elif not v and a is not None:
            runs.append((i0 + a, i0 + k))
            a = None
    out = []
    while runs:
        a, b = runs.pop()
        split = None
        if b - a >= 6:
            for m in a + 2 + np.argsort(db[a + 2:b - 2]):
                if db[m] <= min(db[a:m].max(), db[m + 1:b].max()) - HID_SPLIT_DB:
                    split = int(m)
                    break
        if split is not None:
            runs += [(a, split), (split + 1, b)]
        else:
            out.append((a, b))
    return sorted(out)


def _hidden(ws, qz, wav, sr):
    x = np.asarray(wav, dtype=np.float64)
    db = qz.db
    on = qz.voice - 25
    home = qz.home_pitch(x, sr)
    out = []
    for i, w in enumerate(ws):
        nxt = ws[i + 1][1] if i + 1 < len(ws) else w[2]
        regions = []
        if len(_bare(w[0])) <= HID_HOST_LEN and w[2] - w[1] > 0.4:
            regions.append((w[1], nxt, 1))
        elif nxt - w[2] > 0.25:
            r0 = int(w[2] * 100)
            bl = _blobs(db, r0, int(nxt * 100), on, qz.sp)
            regions.append((w[2], nxt, 1 if bl and bl[0][0] <= r0 + 1 else 0))
        found = []
        for r0, r1, skip in regions:
            for a, b in _blobs(db, int(r0 * 100), int(r1 * 100), on, qz.sp)[skip:]:
                if not (HID_MIN_S * 100 <= b - a <= HID_MAX_S * 100):
                    continue
                if b / 100 > nxt - 0.03:
                    continue
                if skip and a / 100 < w[1] + 0.10 + 0.06 * len(_bare(w[0])):
                    continue
                f = _f0(x, sr, a, b)
                if home:
                    f = np.where(np.abs(12 * np.log2(np.maximum(f, 1) / home)) <= HID_NEAR_ST, f, 0)
                v = f[f > 0]
                need = HID_VOICED_SP if qz.sp is not None else HID_VOICED
                if len(f) and len(v) >= max(4, need * len(f)):
                    spread = 12 * np.log2(np.percentile(v, 90) / np.percentile(v, 10))
                    if spread <= HID_PITCH_ST:
                        found.append((a / 100, b / 100))
        if found:
            out.append((w[0], w[1], min(w[2], found[0][0] - 0.01), *w[3:]))
            out += [("uhh", a, b) for a, b in found]
        else:
            out.append(w)
    return out


def _flat(x, sr, i0, i1, home):
    f = _f0(x, sr, i0, i1)
    if home:
        f = np.where(np.abs(12 * np.log2(np.maximum(f, 1) / home)) <= HID_NEAR_ST, f, 0)
    out, a, last = [], None, 0
    for k, v in enumerate(np.append(f, [0, 0])):
        if v > 0:
            a = k if a is None else a
            last = k
        elif a is not None and k - last > 1:
            v_ = f[a:last + 1]
            v_ = v_[v_ > 0]
            if last + 1 - a >= FLAT_MIN_S * 100 and \
                    12 * np.log2(np.percentile(v_, 90) / np.percentile(v_, 10)) <= HID_PITCH_ST:
                out.append((i0 + a, i0 + last + 1))
            a = None
    return out


def _retime(ws, qz, x, sr):
    on = qz.voice - 25
    home = qz.home_pitch(x, sr)
    ws = list(ws)
    for i, w in enumerate(ws):
        if _bare(w[0]) not in FILLERS | AHS:
            continue
        lo = max(ws[i - 1][2] if i else 0.0, w[1] - RETIME_MAX)
        nx = ws[i + 1] if i + 1 < len(ws) else None
        hi = min(nx[2] if nx else w[2] + RETIME_MAX, w[2] + RETIME_MAX)
        m = (w[1] + w[2]) / 2
        core, sc = None, -RETIME_NEAR
        for a, b in _flat(x, sr, int(lo * 100), int(np.ceil(hi * 100)), home):
            a, b = a / 100, b / 100
            ov = min(b, w[2]) - max(a, w[1])
            s = ov if ov > 0 else -min(abs(a - m), abs(b - m))
            inw = sum(max(0.0, min(b, z[2]) - max(a, z[1])) for z in (ws[i - 1] if i else None, nx) if z)
            if s > sc and inw <= 0.5 * (b - a):
                core, sc = (max(lo, a - 0.02), b + 0.02), s
        t0, t1 = core or (w[1], w[2])
        tm = (t0 + t1) / 2
        best, sc = None, -RETIME_NEAR
        for thr in (SP_VOICE, SP_NONE):
            bl = [(a / 100, b / 100) for a, b in
                  _blobs(qz.db, int(lo * 100), int(np.ceil((hi + 0.15) * 100)), on, qz.sp, thr)]
            bl = [(a, b) for a, b in bl if b - a >= 0.08]
            for k, (a, b) in enumerate(bl):
                ov = min(b, t1) - max(a, t0)
                s = ov if ov > 0 else -min(abs(a - tm), abs(b - tm))
                if s > sc:
                    best, sc = k, s
            if best is not None:
                break
        span = None
        if best is not None:
            k1 = best
            while k1 + 1 < len(bl) and bl[k1 + 1][0] - bl[k1][1] <= 0.03 and (
                    not nx or bl[k1 + 1][1] <= nx[1] + 0.02):
                k1 += 1
            span = (max(bl[best][0], lo), bl[k1][1])
            if core:
                span = (min(span[0], core[0]), max(span[1], core[1])) \
                    if not nx or span[1] <= nx[1] + 0.02 else core
        else:
            span = core
        if span is None:
            continue
        a, b = span
        if b - a > HID_MAX_S or b - a < 0.05:
            continue
        if nx and b > nx[2] - RETIME_KEEP:
            continue
        ws[i] = (w[0], a, b, *w[3:])
        if nx and b > nx[1]:
            ws[i + 1] = (nx[0], b, *nx[2:])
    return ws


def with_hidden(words, wav, sr, speech=None):
    qz = _Quiet(wav, sr, speech)
    return _hidden(_retime(words, qz, np.asarray(wav, dtype=np.float64), sr), qz, wav, sr)


class _Quiet:
    def __init__(self, wav, sr, speech=None):
        hop = sr // 100
        n = len(wav) // hop
        x = np.asarray(wav[:n * hop], dtype=np.float64).reshape(n, hop)
        self.db = 20 * np.log10(np.sqrt((x ** 2).mean(1)) + 1e-9)
        self.sp = None
        if speech is not None and len(speech):
            k = np.minimum((np.arange(n) * 0.01 / 0.032).astype(int), len(speech) - 1)
            self.sp = np.asarray(speech, dtype=np.float64)[k]
        live = self.db[self.db > -120]
        floor = float(np.percentile(live, 10)) if len(live) > 100 else -90.0
        vf = self.db[(self.sp > SP_VOICE) & (self.db > -120)] if self.sp is not None else live
        self.voice = float(np.percentile(vf, 90)) if len(vf) > 100 else -20.0
        self.q = self.db < max(floor + QUIET_OVER_FLOOR_DB, self.voice - QUIET_UNDER_VOICE_DB)
        if self.sp is not None:
            self.q |= self.sp < SP_NONE

    def home_pitch(self, x, sr):
        if getattr(self, "_home", None) is None:
            self._home = 0.0
            if self.sp is not None:
                idx = np.nonzero((self.sp > 0.8) & (self.db > self.voice - 12))[0]
                if len(idx) > 50:
                    idx = idx[np.linspace(0, len(idx) - 1, min(3000, len(idx))).astype(int)]
                    f = np.concatenate([_f0(x, sr, i, i + 1) for i in idx])
                    f = f[f > 0]
                    if len(f) > 50:
                        self._home = float(np.median(f))
        return self._home

    def all_quiet(self, a, b):
        i0, i1 = int(a * 100), max(int(a * 100) + 1, int(np.ceil(b * 100)))
        return bool(self.q[i0:i1].all())

    def no_speech(self, a, b, allowed):
        i0, i1 = int(a * 100), int(np.ceil(b * 100))
        t = np.arange(i0, i1) / 100
        ok = np.zeros(len(t), bool)
        for x, y in allowed:
            ok |= (t >= x) & (t <= y)
        calm = self.db[i0:i1] < self.voice - SPEECH_UNDER_DB
        if self.sp is not None:
            calm |= self.sp[i0:i1] < SP_NONE
        return bool(calm[~ok].all())

    def edge(self, t, lo, hi, soft=False):
        for d in range(int(EDGE_SEARCH * 100) + 1):
            for s in (d, -d):
                u = t + s / 100
                if lo <= u <= hi and self.q[min(len(self.q) - 1, max(0, int(u * 100)))]:
                    return u
        if soft:
            i0, i1 = max(0, int(lo * 100)), min(len(self.db), int(hi * 100) + 1)
            if i1 > i0:
                k = i0 + int(np.argmin(self.db[i0:i1]))
                near = self.db[max(0, k - 10):k + 11]
                if self.db[k] <= self.voice - DIP_DB or self.db[k] <= near.max() - DIP_DB:
                    return (k + 0.5) / 100
        return None


def _snap(qz, a, b, lo, hi, s0, s1, ua=True, ub=True):
    db, q, n = qz.db, qz.q, len(qz.db)
    k0, k1 = max(0, int((a - 0.5) * 100)), min(n, int((b + 0.5) * 100))
    live = db[k0:k1][db[k0:k1] > -120]
    thr = max((np.percentile(live, 5) if len(live) else -120.0) + SNAP_DB, qz.voice - SNAP_UNDER)
    sp = qz.sp if qz.sp is not None else np.ones(n)
    hush = lambda k: k < 0 or k >= n or db[k] <= thr or sp[k] < SNAP_SP
    m = int(SNAP_MAX * 100)
    fa = fb = None
    ka = int(round(a * 100)) - 1
    if ua and not hush(ka):
        j = next((j for j in range(ka - 1, max(ka - m, int(lo * 100)) - 1, -1) if hush(j)), None)
        if j is None:
            fa = None if q[ka] else GLUE_FADE_S
        else:
            a, ka = (j + 0.5) / 100, j
    kb = int(round(b * 100))
    if ub and not hush(kb):
        j = next((j for j in range(kb + 1, min(kb + m, int(np.ceil(hi * 100))) + 1) if hush(j)), None)
        if j is None:
            fb = None if q[min(kb, n - 1)] else GLUE_FADE_S
        else:
            b, kb = (j + 0.5) / 100, j
    c = int(round(FILLER_CLEAR * 100))
    if c:
        if ua and (fa or not all(k < s0 * 100 or q[k] for k in range(ka - c + 1, ka + 1))):
            return None
        if ub and (fb or not all(k >= s1 * 100 or k >= n or q[k] for k in range(kb, kb + c))):
            return None
    return a, b, fa, fb


def plan(segs, words, wav, sr, speech=None, listen=None):
    qz = _Quiet(wav, sr, speech)
    cuts, jobs = [], []
    for seg in segs:
        s0, s1 = seg["start"], seg["end"]
        ws = [w for w in words if s0 <= (w[1] + w[2]) / 2 < s1]
        if not ws:
            continue
        ws = _hidden(ws, qz, wav, sr)
        drop = _drops(ws)
        kept = [i for i in range(len(ws)) if not drop[i]]
        anchors = [None] + kept + [None]
        for left, right in zip(anchors, anchors[1:]):
            A = ws[left][2] if left is not None else s0
            B = ws[right][1] if right is not None else s1
            if B - A <= 0:
                continue
            lo_i = left + 1 if left is not None else 0
            hi_i = right if right is not None else len(ws)
            dropped = ws[lo_i:hi_i]
            if dropped:
                d0, d1 = dropped[0][1], dropped[-1][2]
                if left is None or right is None:
                    a = qz.edge(d0 - 0.02, A, d0 + 0.06, soft=True)
                    b = qz.edge(d1 + 0.02, d1 - 0.06, B + 0.06, soft=True)
                else:
                    silence = (B - A) - sum(w[2] - w[1] for w in dropped)
                    P = max(FILLER_PAUSE_MIN, _natural(max(0.0, silence), _cap(ws[left][0])))
                    l = min(P / 2, d0 - A)
                    r = min(P - l, B - d1)
                    l = min(P - r, d0 - A)
                    a = qz.edge(A + l, A - 0.04, d0 + 0.06, soft=True)
                    b = qz.edge(B - r, d1 - 0.06, B + 0.06, soft=True)
                fa = fb = None
                if a is None and b is not None and left is not None:
                    a, fa = max(A, d0 - 0.01), GLUE_FADE_S
                elif b is None and a is not None and right is not None:
                    b, fb = min(B, d1 + 0.01), GLUE_FADE_S
                ok = a is not None and b is not None
                if ok:
                    ua, ub = (_bare(dropped[k][0]) in FILLERS | AHS for k in (0, -1))
                    sn = _snap(qz, a, b, A, B, s0, s1, ua, ub)
                    ok = sn is not None
                    if ok:
                        a, b = sn[:2]
                        fa, fb = sn[2] if ua else fa, sn[3] if ub else fb
                ok = ok and b - a >= MIN_CUT_FILLER
                if ok and qz.no_speech(a, b, [(d0 - FILLER_SLACK, d1 + FILLER_SLACK)]):
                    cuts.append((a, b, fa, fb))
                    jobs.append((len(cuts) - 1, A, B, d0, d1, dropped))
                else:
                    jobs.append((None, A, B, d0, d1, dropped))
            elif left is not None and right is not None:
                L = B - A
                P = _natural(L, _cap(ws[left][0]))
                if L - P < MIN_CUT:
                    continue
                a, b = A + P / 2, B - P / 2
                if qz.all_quiet(a, b):
                    cuts.append((a, b, None, None))
                    continue
                i0, i1 = int(A * 100) + 3, int(B * 100) - 3
                run, best, bi = 0, 0, 0
                for i in range(i0, i1):
                    run = run + 1 if qz.q[i] else 0
                    if run > best:
                        best, bi = run, i
                take = best / 100 - 0.10
                if take >= MIN_CUT:
                    mid = (bi - best / 2 + 0.5) / 100
                    take = min(take, L - P)
                    cuts.append((mid - take / 2, mid + take / 2, None, None))
    plan.checked = (0, 0, 0)
    if listen:
        cuts = _check(cuts, jobs, qz, wav, sr, listen, segs)
    return cuts


plan.checked = (0, 0, 0)


def _splice(x, sr, w0, w1, cuts):
    keep, t = [], w0
    for a, b in sorted(cuts):
        a, b = max(a, w0), min(b, w1)
        if b <= a:
            continue
        if a > t:
            keep.append((t, a))
        t = max(t, b)
    if t < w1:
        keep.append((t, w1))
    n = 64
    f = np.linspace(0, 1, n, dtype=x.dtype)
    out = []
    for a, b in keep:
        y = x[int(a * sr):int(b * sr)].copy()
        if len(y) > 2 * n:
            if a > w0:
                y[:n] *= f
            if b < w1:
                y[-n:] *= f[::-1]
        out.append(y)
    return np.concatenate(out) if out else x[:0]


_SAME = {"gonna": "going to", "wanna": "want to", "gotta": "got to", "kinda": "kind of",
         "sorta": "sort of", "cause": "because", "'cause": "because", "ok": "okay"}


def _merge(iv):
    out = []
    for a, b in sorted(iv):
        if out and a <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], b))
        else:
            out.append((a, b))
    return out


def _ct(t, w0, cuts):
    return (t - w0) - sum(max(0.0, min(b, t) - max(a, w0)) for a, b in cuts if a < t)


def _junk(words):
    flat = sum(b - a < 0.02 for _, a, b in words)
    t = [_bare(w[0]) for w in words]
    grams = [tuple(t[i:i + 4]) for i in range(len(t) - 3)]
    return flat >= 4 or len(grams) != len(set(grams))


def _heard(words, lo, hi, L):
    out = []
    for w, a, b in words:
        m = (a + b) / 2
        if lo <= m <= hi and a >= CHECK_EDGE and b <= L - CHECK_EDGE:
            if re.search(r"\d", w):
                out += re.findall(r"\d", w)
            else:
                t = _bare(w)
                out += _SAME.get(t, t).split()
    return out


def _check(cuts, jobs, qz, wav, sr, listen, segs):
    import difflib
    from collections import Counter
    x = np.asarray(wav, dtype=np.float32)
    dur = len(x) / sr
    FA = FILLERS | AHS
    sg = sorted((s["start"], s["end"]) for s in segs)
    gaps = [(0.0, sg[0][0])] + [(p[1], q[0]) for p, q in zip(sg, sg[1:])] + [(sg[-1][1], dur)] if sg else []
    good = moved = gone = 0
    for ci, A, B, d0, d1, dropped in jobs:
        nf = sum(_bare(w[0]) in FA for w in dropped)
        if not nf:
            continue
        cur = cuts[ci][:2] if ci is not None else None
        tests = []
        others = gaps + [c[:2] for k, c in enumerate(cuts) if k != ci and c]
        om = _merge(others)
        for pad in CHECK_PADS:
            w0, w1 = max(0.0, A - pad), min(dur, B + pad)
            clip = _splice(x, sr, w0, w1, om)
            ws = listen(clip)
            if _junk(ws):
                continue
            base = _heard(ws, _ct(A, w0, om) - CHECK_NEAR, _ct(B, w0, om) + CHECK_NEAR, len(clip) / sr)
            want = [t for t in base if t and t not in FA]
            for w in dropped:
                if _bare(w[0]) in want and _bare(w[0]) not in FA:
                    want.remove(_bare(w[0]))
            tests.append((w0, w1, sum(t in FA for t in base), want))
        heard = any(t[2] for t in tests)
        if not tests or (not heard and not cur):
            continue

        def took(a, b):
            full = part = True
            lost = None
            cm = _merge(others + [(a, b)])
            for w0, w1, hf, want in tests:
                clip = _splice(x, sr, w0, w1, cm)
                L, ws = len(clip) / sr, listen(clip)
                ca, cb = _ct(A, w0, cm), _ct(B, w0, cm)
                h = _heard(ws, ca - CHECK_NEAR, cb + CHECK_NEAR, L)
                hn = [t for t in _heard(ws, ca - CHECK_NEAR - 0.4, cb + CHECK_NEAR + 0.4, L)
                      if t and t not in FA]
                n = sum(t in FA for t in h)
                full &= not hf or n <= max(0, hf - nf)
                part &= not hf or n < hf
                hc = Counter(hn)
                gone_ = {t for t in Counter(want) - hc if not hc[t] and (t.isdigit() or not any(
                    difflib.SequenceMatcher(a=t, b=u).ratio() >= 0.6 for u in hn))}
                lost = gone_ if lost is None else lost & gone_
            return full, part, not lost

        ok_w = True
        if cur:
            full, part, ok_w = took(*cur)
            if full and ok_w:
                good += 1
                continue
        hit = None
        if heard:
            st = {A, d0, A - CHECK_SPILL} | {w[1] for w in dropped} | ({cur[0]} if cur else set())
            en = {B, d1, B + CHECK_SPILL} | {w[2] for w in dropped} | ({cur[1]} if cur else set())
            s0, s1 = next(((p, q_) for p, q_ in sg if p <= (A + B) / 2 < q_), (0.0, dur))
            ua, ub = (_bare(dropped[k][0]) in FA for k in (0, -1))
            sn = [_snap(qz, a, b, min(a, A), max(b, B), s0, s1, ua, ub) for a in st for b in en if b > a]
            cands = sorted({c for c in sn if c and c[1] - c[0] >= MIN_CUT_FILLER and c[0] >= 0
                            and c[1] <= dur and c[:2] != cur}, key=lambda c: c[1] - c[0])
            some = None
            for c in cands[:CHECK_TRIES]:
                f_, p_, w_ = took(*c[:2])
                if w_ and f_:
                    hit = c
                    break
                if w_ and p_ and not some:
                    some = c
            if not hit and some and not (cur and ok_w):
                hit = some
        if hit:
            a, b, fa, fb = hit
            if ci is None:
                cuts.append((a, b, fa, fb))
            else:
                cuts[ci] = (a, b, fa, fb)
            moved += 1
            continue
        if cur and not ok_w:
            cuts[ci] = None
            gone += 1
    cuts = [c for c in cuts if c]
    plan.checked = (good, moved, gone)
    return cuts


def apply(segs, cuts):
    cuts = sorted(cuts)
    out = []
    for seg in segs:
        pieces = [(seg["start"], seg["end"], seg.get("fi"), seg.get("fo"))]
        for a, b, fa, fb in cuts:
            nxt = []
            for p0, p1, fi, fo in pieces:
                if b <= p0 or a >= p1:
                    nxt.append((p0, p1, fi, fo))
                    continue
                if a > p0:
                    nxt.append((p0, a, fi, fa))
                if b < p1:
                    nxt.append((b, p1, fb, fo))
            pieces = nxt
        for p0, p1, fi, fo in pieces:
            if p1 - p0 > 0.02:
                pc = {k: v for k, v in seg.items() if k not in ("fi", "fo")}
                pc.update(start=p0, end=p1)
                if fi:
                    pc["fi"] = fi
                if fo:
                    pc["fo"] = fo
                out.append(pc)
    return out


BREATH_DB = 12.0
BREATH_ROOM = 4.0
BREATH_MIN_S = 0.12
BREATH_MAX_S = 0.9
BREATH_PER_GAP = 2
BREATH_LOUD = 15.0
BREATH_SP = 0.5
BREATH_WORD = 0.08
BREATH_NEXT = 0.05
BREATH_FLAT = 0.08
BREATH_CEN = (900.0, 4500.0)
BREATH_LOW = 0.4


def _hiss(x, sr, a, b):
    y = x[int(a * sr):int(b * sr)]
    n = 512
    if len(y) < n:
        return 0.0, 0.0, 1.0
    fr = np.lib.stride_tricks.sliding_window_view(y, n)[::sr // 100] * np.hanning(n)
    P = np.abs(np.fft.rfft(fr, axis=1)) ** 2 + 1e-12
    f = np.fft.rfftfreq(n, 1 / sr)
    hi = P[:, f >= 250]
    flat = np.exp(np.log(hi).mean(1)) / hi.mean(1)
    return (float(np.median(flat)), float(np.median((P * f).sum(1) / P.sum(1))),
            float(np.median(P[:, f < 300].sum(1) / P.sum(1))))


def breaths(words, wav, sr, speech=None):
    qz = _Quiet(wav, sr, speech)
    x = np.asarray(wav, dtype=np.float64)
    db = qz.db
    ws = sorted(words, key=lambda w: w[1])
    out = []
    for p, nx in zip(ws, ws[1:]):
        g0, g1 = p[2], nx[1]
        if not 0.2 <= g1 - g0 <= 6.0:
            continue
        i0, i1 = int((g0 + BREATH_WORD) * 100), int((g1 - 0.01) * 100)
        if i1 - i0 < BREATH_MIN_S * 100:
            continue
        seg = db[i0:i1]
        live = seg[seg > -120]
        if len(live) < 4:
            continue
        fl = float(np.percentile(live, 10))
        act = np.append(seg > fl + 8, False)
        got = []
        k = 0
        while k < len(act) - 1:
            if not act[k]:
                k += 1
                continue
            j = k
            while act[j]:
                j += 1
            a, b, r0, k = (i0 + k) / 100, (i0 + j) / 100, k, j
            if not BREATH_MIN_S <= b - a <= BREATH_MAX_S:
                continue
            pk = float(seg[r0:j].max())
            if pk > qz.voice - BREATH_LOUD:
                continue
            if qz.sp is not None and qz.sp[i0 + r0:i0 + j].mean() >= BREATH_SP:
                continue
            f = _f0(x, sr, i0 + r0, i0 + j)
            if len(f) and np.mean(f > 0) >= 0.1:
                continue
            flat, cen, low = _hiss(x, sr, a, b)
            if flat < BREATH_FLAT or not BREATH_CEN[0] <= cen <= BREATH_CEN[1] or low >= BREATH_LOW:
                continue
            b = min(b, g1 - BREATH_NEXT - 0.03)
            dip = min(BREATH_DB, pk - fl - BREATH_ROOM)
            if b - a >= 0.06 and dip >= 3:
                got.append((a, b, dip))
        if len(got) <= BREATH_PER_GAP:
            out += got
    return out
