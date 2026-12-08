import json
import os
import sys
import time
from pathlib import Path

import numpy as np

SR = 16000


def data_dir():
    if sys.platform == "win32":
        base = Path(os.environ.get("APPDATA") or Path.home())
    elif sys.platform == "darwin":
        base = Path.home() / "Library" / "Application Support"
    else:
        base = Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config")
    d = base / "AutoEditor"
    d.mkdir(parents=True, exist_ok=True)
    return d


DATA = data_dir()
PROFILE = DATA / "calibration.json"
TAKES = DATA / "calibration"

STEPS = [
    dict(key="room", title="Room tone", secs=6, talk=False,
         do="Stay completely silent. Don't type, click or move - just let the mic hear your room.",
         say=None),
    dict(key="normal", title="Your normal voice", secs=10, talk=True,
         do="Sit how you usually sit when you record and talk like you normally do. Read this out:",
         say="Alright, so today we're heading down into the caves to find some iron. "
             "I've got a stack of torches, a stone pickaxe, and absolutely no plan."),
    dict(key="far", title="Leaning back", secs=9, talk=True,
         do="Lean back so you're about a foot further from the mic than usual. "
            "Keep talking at the same volume:",
         say="Okay, I'm leaning back now. This is what I sound like when I'm sitting "
             "back in my chair, just chilling, building a little dirt hut."),
    dict(key="soft", title="Quiet voice", secs=8, talk=True,
         do="Back to your normal spot. Now talk quietly, like you're thinking out loud "
            "or mumbling to yourself:",
         say="Hmm, where did I put the crafting table... I think it was over by the river. "
             "Or maybe the other way, I don't know."),
    dict(key="loud", title="Getting loud", secs=6, talk=True,
         do="Get loud, like a creeper just blew up your house. A real shout - "
            "but don't scream right into the mic.",
         say="NO NO NO! Are you serious?! My whole house is gone!"),
    dict(key="breath", title="Breathing", secs=9, talk=False,
         do="Don't talk. Take three or four normal breaths through your mouth, "
            "the way you do between sentences.",
         say=None),
    dict(key="keys", title="Keyboard and mouse", secs=7, talk=False,
         do="Don't talk. Play like normal: tap WASD, click the mouse, hit space a few times.",
         say=None),
]
STEP = {s["key"]: s for s in STEPS}

DEFAULTS = dict(RIDER_MAX_BOOST_DB=14.0, RIDER_MAX_CUT_DB=8.0, RIDER_SPEECH_FLOOR_DB=-48.0,
                GATE_THRESHOLD_DB=-50.0, BREATH_LOUD=15.0, BREATH_FLAT=0.08,
                BREATH_CEN=(900.0, 4500.0), BREATH_LOW=0.4, QUIET_UNDER_VOICE_DB=30.0,
                YELL_LOUD_DB=12.0, YELL_FULL_DB=17.0)
RIDER_TARGET = -20.0


def frames_db(x):
    hop = SR // 100
    n = len(x) // hop
    if n < 1:
        return np.zeros(0)
    f = np.asarray(x[:n * hop], dtype=np.float64).reshape(n, hop)
    return 20 * np.log10(np.sqrt((f ** 2).mean(1)) + 1e-9)


def rms400(x):
    hop, win = SR // 100, int(0.4 * SR)
    n = len(x) // hop
    if n < 1:
        return np.zeros(0)
    p = np.pad(np.asarray(x, dtype=np.float64), (win // 2, win // 2))
    c = np.concatenate(([0.0], np.cumsum(p ** 2)))
    i = np.minimum(np.arange(n) * hop, len(c) - win - 1)
    return 10 * np.log10(np.maximum((c[i + win] - c[i]) / win, 1e-20))


_vad = None


def speech_prob(x):
    global _vad
    try:
        import torch
        if _vad is None:
            from editor import load_vad
            _vad = load_vad()[0]
        n = len(x) // (SR // 100)
        with torch.no_grad():
            p = _vad.audio_forward(torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32)),
                                   SR).squeeze(0).float().numpy()
        getattr(_vad, "reset_states", lambda: None)()
        k = np.minimum((np.arange(n) * 0.01 / 0.032).astype(int), len(p) - 1)
        return p[k]
    except Exception:
        return None


def _live(db):
    v = db[db > -120]
    return v if len(v) else np.array([-120.0])


def _talky(x, db, sp, floor, thr=0.5):
    on = db > floor + 8
    if sp is not None and len(sp) == len(db):
        on &= sp > thr
    return on


def _blobs(on, lo=10, hi=150):
    out, k, a = [], 0, np.append(on, False)
    while k < len(on):
        if a[k]:
            j = k
            while a[j]:
                j += 1
            if lo <= j - k <= hi:
                out.append((k, j))
            k = j
        else:
            k += 1
    return out


def take_stats(key, x, floor=None):
    x = np.asarray(x, dtype=np.float64)
    db = frames_db(x)
    st = dict(key=key, secs=len(x) / SR, peak=float(20 * np.log10(np.abs(x).max() + 1e-9)),
              ok=True, why="")
    if len(db) < 50:
        return dict(st, ok=False, why="That was too short - try again.")
    lv = _live(db)
    if floor is None:
        floor = float(np.percentile(lv, 10))
    sp = speech_prob(x)
    st["sp"] = None if sp is None else float(np.mean(sp > 0.5))

    if key == "room":
        st["floor"] = float(np.median(lv)) if len(lv) > 20 else -100.0
        st["floor_rms"] = float(np.median(rms400(x)))
        if (db > -120).mean() < 0.2:
            st["floor"] = st["floor_rms"] = -100.0
        if sp is not None and np.mean(sp > 0.5) > 0.25:
            st.update(ok=False, why="Heard talking in there. The room take needs to be silent.")
        return st

    if key in ("normal", "far", "soft", "loud"):
        on = _talky(x, db, sp, floor, 0.3 if key in ("far", "soft") else 0.5)
        if on.sum() < (150 if key == "normal" else 60):
            on = db > floor + 8
            if on.sum() < (150 if key == "normal" else 60):
                return dict(st, ok=False, why="Didn't hear enough talking. Get a bit closer "
                                              "or speak up, and try again.")
        v = db[on]
        r = rms400(x)[on]
        st.update(p90=float(np.percentile(v, 90)), body=float(np.median(v)),
                  rms=float(np.percentile(r, 75)),
                  pow=float(10 * np.log10(np.mean(10 ** (v / 10)) + 1e-12)),
                  talk_s=float(on.sum() / 100))
        if st["peak"] > -0.3:
            st["clip"] = True
        return st

    if key == "breath":
        import pacing
        on = db > max(floor + 6, float(np.percentile(lv, 10)) + 6)
        got = []
        for i0, i1 in _blobs(on, 10, 150):
            f = pacing._f0(x, SR, i0, i1)
            if len(f) and np.mean(f > 0) >= 0.3:
                continue
            fl, cen, low = pacing._hiss(x, SR, i0 / 100, i1 / 100)
            got.append(dict(a=i0 / 100, b=i1 / 100, pk=float(db[i0:i1].max()),
                            flat=fl, cen=cen, low=low))
        st["breaths"] = got
        if sp is not None and np.mean(sp > 0.6) > 0.3:
            st.update(ok=False, why="Heard talking. Just breathe for this one.")
        return st

    if key == "keys":
        st["p95"] = float(np.percentile(lv, 95))
        st["hits"] = len(_blobs(db > floor + 10, 1, 40))
        return st
    return st


def build(stats, device=""):
    nm = stats["normal"]
    V = nm["p90"]
    room = stats.get("room", {})
    floor, floor_rms = room.get("floor", -90.0), room.get("floor_rms", -90.0)

    def rel(k, f):
        s = stats.get(k)
        return None if not s or not s.get("ok") or f not in s else s[f] - V

    r = dict(room=floor - V, room_rms=floor_rms - V, normal_rms=nm["rms"] - V,
             far=rel("far", "p90"), far_body=rel("far", "body"), far_rms=rel("far", "rms"),
             soft=rel("soft", "p90"), soft_body=rel("soft", "body"), soft_rms=rel("soft", "rms"),
             loud=rel("loud", "p90"), loud_rms=rel("loud", "rms"),
             loud_pow=(stats["loud"]["pow"] - nm["pow"]) if stats.get("loud", {}).get("ok") else None,
             keys=rel("keys", "p95"))
    br = [b for b in stats.get("breath", {}).get("breaths", []) if b["pk"] < V - 3]
    r["breath"] = float(np.percentile([b["pk"] for b in br], 90)) - V if br else None

    s = dict(DEFAULTS)
    why = {}
    nr = r["normal_rms"]
    quiet_rms = min(x for x in (r["far_rms"], r["soft_rms"], nr) if x is not None)

    if r["far_rms"] is not None:
        drop = nr - r["far_rms"]
        s["RIDER_MAX_BOOST_DB"] = round(float(np.clip(drop + 3, 8, 24)), 1)
        why["RIDER_MAX_BOOST_DB"] = f"leaning back drops you {drop:.0f} dB, this lifts it all back"
    if r["loud_rms"] is not None:
        up = r["loud_rms"] - nr
        s["RIDER_MAX_CUT_DB"] = round(float(np.clip(0.55 * up, 6, 12)), 1)
        why["RIDER_MAX_CUT_DB"] = f"your yell is {up:.0f} dB over normal, about half gets kept"
    gap = quiet_rms - r["room_rms"]
    s["SPEECH_FLOOR_REL"] = round(float(r["room_rms"] + gap / 2 if gap > 0 else quiet_rms - 6), 1)
    s["RIDER_SPEECH_FLOOR_DB"] = round(V + s["SPEECH_FLOOR_REL"], 1)
    why["RIDER_SPEECH_FLOOR_DB"] = "halfway between your room and your quietest talking"
    boost = s["RIDER_MAX_BOOST_DB"]
    soft_after = RIDER_TARGET + min(0.0, quiet_rms - nr + boost)
    room_after = RIDER_TARGET + (r["room_rms"] - nr)
    hi, lo = soft_after - 15, room_after + 6
    g = min(hi, max(lo, DEFAULTS["GATE_THRESHOLD_DB"]))
    s["GATE_THRESHOLD_DB"] = round(float(np.clip(g, -65, -42)), 1)
    why["GATE_THRESHOLD_DB"] = "over your room noise, well under your quiet voice"
    if r["breath"] is not None:
        s["BREATH_LOUD"] = round(float(np.clip(-r["breath"] - 5, 8, 22)), 1)
        why["BREATH_LOUD"] = f"your breaths peak {-r['breath']:.0f} dB under your voice"
        cen = [b["cen"] for b in br]
        s["BREATH_CEN"] = (round(min(900.0, float(np.percentile(cen, 10)) - 200), 0),
                           round(max(4500.0, float(np.percentile(cen, 90)) + 300), 0))
        s["BREATH_FLAT"] = round(float(np.clip(min(0.08, np.percentile([b["flat"] for b in br], 10) * 0.85),
                                               0.04, 0.08)), 3)
        s["BREATH_LOW"] = round(float(np.clip(max(0.4, np.percentile([b["low"] for b in br], 90) + 0.05),
                                              0.4, 0.55)), 2)
        why["BREATH_CEN"] = why["BREATH_FLAT"] = why["BREATH_LOW"] = "fit to how your breaths sound"
    bodies = [x for x in (r["far_body"], r["soft_body"]) if x is not None]
    if bodies:
        s["QUIET_UNDER_VOICE_DB"] = round(float(np.clip(-min(bodies) + 6, 30, 40)), 1)
        why["QUIET_UNDER_VOICE_DB"] = "so quiet talking never counts as a gap to cut in"
    if r["loud_pow"] is not None and r["loud_pow"] >= 4:
        d = r["loud_pow"]
        s["YELL_LOUD_DB"] = round(float(np.clip(d - 4, 8, 14)), 1)
        s["YELL_FULL_DB"] = round(float(np.clip(s["YELL_LOUD_DB"] + 5, 13, 22)), 1)
        why["YELL_LOUD_DB"] = why["YELL_FULL_DB"] = f"your yell is {d:.0f} dB over normal"

    return dict(version=1, made=time.strftime("%Y-%m-%d %H:%M"), device=device,
                voice=V, rel={k: (None if v is None else round(float(v), 1)) for k, v in r.items()},
                set=s, why=why, notes=notes(stats, r, V))


def notes(stats, r, V):
    out = []
    if any(s.get("clip") for s in stats.values()):
        out.append(("bad", "Your mic clipped (hit full scale). Turn the mic gain down a bit, "
                           "loud moments will sound crunchy otherwise."))
    elif V > -8:
        out.append(("warn", f"Your normal voice is very hot ({V:.0f} dBFS). A yell could clip, "
                            "turning the gain down a little would be safer."))
    if V < -38:
        out.append(("warn", f"Your mic is quiet ({V:.0f} dBFS). Turning the gain up would "
                            "lift you further off the room noise."))
    if r["room"] < -55:
        out.append(("good", f"Your room is nice and quiet ({-r['room']:.0f} dB under your voice)."))
    elif r["room"] > -35:
        out.append(("warn", f"Your room noise is only {-r['room']:.0f} dB under your voice. "
                            "OBS's Noise Suppression filter (RNNoise) would clean that up a lot."))
    if r["far_rms"] is not None and r["normal_rms"] - r["far_rms"] > 18:
        out.append(("warn", f"Leaning back drops you {r['normal_rms'] - r['far_rms']:.0f} dB. "
                            "The editor will lift it back, but room noise comes up with it."))
    if r["far_rms"] is not None and r["normal_rms"] - r["far_rms"] < 2:
        out.append(("info", "Leaning back barely changed your level - either your mic doesn't "
                            "mind distance, or you didn't lean back far."))
    if r["soft"] is not None and r["soft"] - r["room"] < 12:
        out.append(("warn", "Your quiet voice is barely over the room noise, so mumbles might "
                            "get treated as silence."))
    if r["keys"] is not None and r["soft"] is not None and r["keys"] > r["soft"] - 3:
        out.append(("info", "Your keyboard/mouse is about as loud as your quiet voice. Clicks "
                            "between words may get kept as if they were talking."))
    if r["breath"] is None:
        out.append(("info", "Couldn't hear your breaths at all, so they're already quiet. "
                            "The breath settings stay on their defaults."))
    if r["loud_pow"] is not None and r["loud_pow"] < 4:
        out.append(("info", "Your yell wasn't much louder than normal, so the yell captions "
                            "keep their defaults."))
    return out


def save(prof, path=None):
    Path(path or PROFILE).write_text(json.dumps(prof, indent=2), encoding="utf-8")


def load(path=None):
    try:
        p = json.loads(Path(path or PROFILE).read_text(encoding="utf-8"))
        return p if p.get("version") == 1 and "set" in p else None
    except Exception:
        return None


def rec_voice(wav, sp=None):
    db = frames_db(wav)
    live = db > -120
    if sp is not None and len(sp):
        k = np.minimum((np.arange(len(db)) * 0.01 / 0.032).astype(int), len(sp) - 1)
        v = db[(np.asarray(sp)[k] > 0.5) & live]
    else:
        v = db[live]
    return float(np.percentile(v, 90)) if len(v) > 100 else None


def apply(prof, g, wav, sp=None, keep_gate=False):
    import pacing
    import captions
    s = prof["set"]
    g["RIDER_MAX_BOOST_DB"] = float(s["RIDER_MAX_BOOST_DB"])
    g["RIDER_MAX_CUT_DB"] = float(s["RIDER_MAX_CUT_DB"])
    v = rec_voice(wav, sp)
    if v is not None and "SPEECH_FLOOR_REL" in s:
        g["RIDER_SPEECH_FLOOR_DB"] = float(np.clip(v + s["SPEECH_FLOOR_REL"], -75, -25))
    if not keep_gate and g.get("GATE_THRESHOLD_DB") is not None:
        g["GATE_THRESHOLD_DB"] = float(s["GATE_THRESHOLD_DB"])
    pacing.BREATH_LOUD = float(s["BREATH_LOUD"])
    pacing.BREATH_FLAT = float(s["BREATH_FLAT"])
    pacing.BREATH_CEN = tuple(float(c) for c in s["BREATH_CEN"])
    pacing.BREATH_LOW = float(s["BREATH_LOW"])
    pacing.QUIET_UNDER_VOICE_DB = float(s["QUIET_UNDER_VOICE_DB"])
    captions.YELL_LOUD_DB = float(s["YELL_LOUD_DB"])
    captions.YELL_FULL_DB = float(s["YELL_FULL_DB"])
    return (f"boost {g['RIDER_MAX_BOOST_DB']:.0f} dB, floor {g['RIDER_SPEECH_FLOOR_DB']:.0f} dB, "
            f"gate {g['GATE_THRESHOLD_DB'] if g['GATE_THRESHOLD_DB'] is not None else 'off'}")
