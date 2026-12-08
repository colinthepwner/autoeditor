
import hashlib
import math
import wave

import numpy as np

SR = 48000

BPM_RANGE = (98.0, 156.0)

LVL_UNDER_SPEECH = -10.5
LVL_IN_GAPS = -8.5
DUCK_ATTACK_S = 0.25
DUCK_RELEASE_S = 0.70
DUCK_WINDOW_S = 3.0
DUCK_CTRL_HZ = 100


def _db(x):
    return 10.0 ** (x / 20.0)


def seed_for(path, duration):
    h = hashlib.sha1(f"{str(path).lower()}|{duration:.2f}".encode()).digest()
    return int.from_bytes(h[:8], "little")


OUTRO_GAP = 1.5
OUTRO_MIN = 4.0
OUTRO_MAX = 25.0
OUTRO_CLAMP = 2.5
INTRO_FADE = 16.0

ENERGY_HZ = 10
FOLLOW_ODDS = 0.8


class Timeline:

    def __init__(self, keep_segments, voice_segments, total_out, voice_db=None, db_hz=10,
                 mood=None, mood_hz=1):
        self.total = total_out
        self.cuts = []
        self.spans = []
        acc = 0.0
        for seg in keep_segments:
            dur = seg["end"] - seg["start"]
            mid = (seg["start"] + seg["end"]) / 2.0
            speech = any(v["start"] <= mid < v["end"] for v in voice_segments)
            self.spans.append((acc, acc + dur, speech))
            if acc > 0:
                self.cuts.append(acc)
            acc += dur
        self._read_voice(voice_db, db_hz)
        self._mood = mood
        self._mood_hz = mood_hz

    def mood(self, t0, t1):
        if self._mood is None or len(self._mood) == 0:
            return 0.0
        a = max(0, int(t0 * self._mood_hz))
        b = max(a + 1, min(len(self._mood), int(t1 * self._mood_hz)))
        m = self._mood[a:b] if a < len(self._mood) else self._mood[-1:]
        dark = np.clip((0.30 - m[:, 0]) / 0.15, 0.0, 1.0)
        warm = np.clip((m[:, 1] - 0.02) / 0.10, 0.0, 1.0)
        return float(np.mean(dark * warm))

    def _read_voice(self, voice_db, db_hz):
        hz = ENERGY_HZ
        m = int(self.total * hz) + 2
        sp = np.zeros(m, dtype=bool)
        for a, b, speech in self.spans:
            if speech:
                sp[int(a * hz):int(b * hz)] = True
        run = np.zeros(m)
        cur = gap = 0
        for i in range(m):
            if sp[i]:
                cur, gap = cur + 1, 0
            else:
                gap += 1
                if gap > hz:
                    cur = 0
            run[i] = cur / hz
        settle = np.clip((run - 8.0) / 30.0, 0.0, 1.0)

        loud = np.full(m, 0.5)
        if voice_db is not None and len(voice_db) > 1 and sp.any():
            v = np.interp(np.arange(m) / hz, np.arange(len(voice_db)) / db_hz, voice_db)
            z = np.clip((v - np.median(v[sp])) / 8.0, -1.0, 1.0)
            loud = 0.5 + 0.5 * z
        e = np.clip(0.55 * loud + 0.45 * (1.0 - settle), 0.0, 1.0)
        k = int(4 * hz)
        e = np.convolve(np.pad(e, (k, k), mode="edge"), np.ones(k) / k, mode="same")[k:k + m]
        self.energy_arr = e

    def energy(self, t):
        i = int(t * ENERGY_HZ)
        return float(self.energy_arr[max(0, min(len(self.energy_arr) - 1, i))])

    def outro(self):
        end = max(0.0, self.total - OUTRO_GAP)
        sp = [a for a, b, speech in self.spans if speech]
        cue = sp[-1] if sp else None
        if cue is None or end - cue > OUTRO_MAX or end - cue < OUTRO_MIN:
            cue = end - OUTRO_MIN if (cue is None or end - cue > OUTRO_MAX) else cue
        start = min(cue, end - OUTRO_MIN)
        return max(0.0, start), end

    def cut_density(self, t, window=4.0):
        lo, hi = t - window / 2, t + window / 2
        k = sum(1 for c in self.cuts if lo <= c < hi)
        return k / window

    def intensity(self, t, follow=True):
        in_speech = any(a <= t < b and sp for a, b, sp in self.spans)
        e = self.energy(t) if follow else 0.5
        base = (0.12 + 0.30 * e) if in_speech else (0.44 + 0.16 * e)
        dens = min(self.cut_density(t) / 1.0, 1.0) * 0.22
        prog = (t / max(self.total, 1.0)) * 0.18
        return float(min(base + dens + prog, 0.95))


CHORDS = {
    "m9": (3, 10, [3, 7, 10, 14]),
    "m7": (3, 10, [3, 7, 10, 12]),
    "m11": (3, 10, [3, 10, 14, 17]),
    "maj7": (4, 11, [4, 7, 11, 14]),
    "9": (4, 10, [4, 7, 10, 14]),
    "69": (4, 9, [4, 7, 9, 14]),
    "sus": (5, 10, [5, 7, 10, 14]),
    "13": (4, 10, [4, 10, 14, 21]),
    "maj9": (4, 11, [4, 11, 14, 19]),
}

THEMES = [
    {"name": "dorian vamp",
     "chords": [(0, "m9"), (5, "9"), (0, "m9"), (5, "9")],
     "leads": [
         [(2, 0.5, 7, 0.5), (2, 1.0, 9, 0.5), (2, 1.5, 12, 1.5),
          (3, 0.0, 14, 0.5), (3, 0.5, 12, 0.5), (3, 1.5, 9, 2.0),
          (6, 0.5, 7, 0.5), (6, 1.0, 9, 0.5), (6, 1.5, 12, 1.0), (6, 3.0, 15, 1.0),
          (7, 0.0, 14, 1.0), (7, 1.5, 12, 2.5)],
         [(2, 0.0, 15, 1.0), (2, 1.5, 14, 0.5), (2, 2.0, 12, 1.5),
          (3, 1.0, 9, 0.5), (3, 1.5, 7, 2.0),
          (6, 0.0, 15, 1.0), (6, 1.5, 14, 0.5), (6, 2.0, 12, 1.0), (6, 3.5, 9, 0.5),
          (7, 0.0, 7, 1.5), (7, 2.0, 12, 2.0)],
     ]},
    {"name": "night shift",
     "chords": [(0, "m9"), (0, "m9"), (8, "maj7"), (10, "69")],
     "leads": [
         [(2, 0.0, 7, 1.0), (2, 1.5, 10, 0.5), (2, 2.0, 14, 2.0),
          (3, 1.0, 12, 0.5), (3, 1.5, 10, 0.5), (3, 2.0, 7, 2.0),
          (6, 0.0, 5, 1.0), (6, 1.5, 7, 0.5), (6, 2.0, 14, 1.5), (6, 3.5, 12, 0.5),
          (7, 0.0, 10, 1.0), (7, 1.5, 7, 2.5)],
         [(2, 0.5, 3, 0.5), (2, 1.0, 7, 0.5), (2, 2.0, 10, 1.0), (2, 3.0, 7, 1.0),
          (3, 0.5, 3, 0.5), (3, 1.0, 2, 2.5),
          (6, 0.5, 2, 0.5), (6, 1.0, 5, 0.5), (6, 2.0, 10, 1.0), (6, 3.0, 7, 1.0),
          (7, 0.5, 5, 0.5), (7, 1.0, 7, 3.0)],
     ]},
    {"name": "factory floor",
     "chords": [(0, "m7"), (1, "maj7"), (0, "m7"), (10, "sus")],
     "leads": [
         [(2, 0.0, 12, 1.5), (2, 1.5, 8, 0.5), (2, 2.0, 5, 2.0),
          (3, 1.0, 8, 0.5), (3, 1.5, 12, 0.5), (3, 2.0, 13, 2.0),
          (6, 0.0, 12, 1.5), (6, 1.5, 10, 0.5), (6, 2.0, 5, 1.5), (6, 3.5, 3, 0.5),
          (7, 0.0, 5, 1.0), (7, 1.5, 7, 2.5)],
         [(2, 0.5, 5, 0.5), (2, 1.0, 8, 0.5), (2, 1.5, 12, 0.5), (2, 2.5, 13, 1.5),
          (3, 0.5, 12, 0.5), (3, 1.0, 8, 3.0),
          (6, 0.5, 5, 0.5), (6, 1.0, 10, 0.5), (6, 1.5, 12, 0.5), (6, 2.5, 15, 1.5),
          (7, 0.5, 12, 0.5), (7, 1.0, 7, 3.0)],
     ]},
    {"name": "slow turn",
     "chords": [(0, "m11"), (7, "m7"), (8, "maj7"), (5, "m7")],
     "leads": [
         [(2, 0.0, 14, 1.0), (2, 1.0, 10, 0.5), (2, 1.5, 7, 1.5), (2, 3.0, 5, 1.0),
          (3, 0.0, 7, 0.5), (3, 0.5, 10, 0.5), (3, 1.5, 14, 2.5),
          (6, 0.0, 15, 1.0), (6, 1.0, 12, 0.5), (6, 1.5, 8, 1.5), (6, 3.0, 5, 1.0),
          (7, 0.0, 8, 0.5), (7, 0.5, 7, 0.5), (7, 1.5, 12, 2.5)],
         [(2, 1.0, 7, 0.5), (2, 1.5, 10, 0.5), (2, 2.0, 14, 2.0),
          (3, 2.0, 10, 0.5), (3, 2.5, 7, 1.5),
          (6, 1.0, 8, 0.5), (6, 1.5, 12, 0.5), (6, 2.0, 15, 2.0),
          (7, 2.0, 12, 0.5), (7, 2.5, 8, 0.5), (7, 3.0, 7, 1.0)],
     ]},
    {"name": "low tide",
     "chords": [(0, "m7"), (3, "maj7"), (8, "maj7"), (7, "sus")],
     "leads": [
         [(2, 0.0, 10, 1.0), (2, 1.0, 14, 0.5), (2, 1.5, 15, 1.5), (2, 3.0, 14, 1.0),
          (3, 0.0, 10, 0.5), (3, 0.5, 7, 3.0),
          (6, 0.0, 12, 1.0), (6, 1.0, 14, 0.5), (6, 1.5, 17, 1.5), (6, 3.0, 14, 1.0),
          (7, 0.0, 12, 0.5), (7, 0.5, 7, 3.0)],
         [(2, 0.5, 7, 0.5), (2, 1.0, 10, 0.5), (2, 1.5, 14, 0.5), (2, 2.0, 15, 2.0),
          (3, 1.0, 14, 0.5), (3, 1.5, 10, 2.5),
          (6, 0.5, 7, 0.5), (6, 1.0, 12, 0.5), (6, 1.5, 14, 0.5), (6, 2.0, 17, 2.0),
          (7, 1.0, 14, 0.5), (7, 1.5, 12, 2.5)],
     ]},
    {"name": "open air",
     "chords": [(0, "maj7"), (5, "maj7"), (0, "maj7"), (7, "sus")],
     "leads": [
         [(2, 0.0, 9, 1.0), (2, 1.5, 12, 0.5), (2, 2.0, 16, 2.0),
          (3, 1.0, 14, 0.5), (3, 1.5, 12, 0.5), (3, 2.0, 9, 2.0),
          (6, 0.0, 7, 1.0), (6, 1.5, 12, 0.5), (6, 2.0, 14, 1.5), (6, 3.5, 12, 0.5),
          (7, 0.0, 9, 1.0), (7, 1.5, 7, 2.5)],
         [(2, 0.5, 4, 0.5), (2, 1.0, 7, 0.5), (2, 2.0, 9, 1.0), (2, 3.0, 12, 1.0),
          (3, 0.5, 9, 0.5), (3, 1.0, 7, 3.0),
          (6, 0.5, 2, 0.5), (6, 1.0, 7, 0.5), (6, 2.0, 12, 1.0), (6, 3.0, 14, 1.0),
          (7, 0.5, 12, 0.5), (7, 1.0, 7, 3.0)],
     ]},
    {"name": "side street",
     "chords": [(0, "m7"), (0, "m7"), (5, "9"), (0, "m7")],
     "leads": [
         [(2, 0.0, 12, 0.5), (2, 0.5, 10, 0.5), (2, 1.0, 7, 0.5), (2, 2.0, 3, 0.5),
          (2, 2.5, 5, 0.5), (2, 3.0, 7, 1.0), (3, 1.5, 10, 0.5), (3, 2.0, 12, 2.0),
          (6, 0.0, 12, 0.5), (6, 0.5, 10, 0.5), (6, 1.0, 7, 0.5), (6, 2.0, 3, 0.5),
          (6, 2.5, 5, 0.5), (6, 3.0, 7, 1.0), (7, 1.5, 3, 0.5), (7, 2.0, 0, 2.0)],
         [(2, 0.0, 15, 1.0), (2, 1.0, 14, 0.5), (2, 1.5, 12, 0.5), (2, 2.5, 10, 1.5),
          (3, 0.5, 7, 0.5), (3, 1.0, 10, 0.5), (3, 1.5, 12, 2.5),
          (6, 0.0, 15, 1.0), (6, 1.0, 17, 0.5), (6, 1.5, 15, 0.5), (6, 2.5, 12, 1.5),
          (7, 0.5, 10, 0.5), (7, 1.0, 7, 0.5), (7, 1.5, 12, 2.5)],
     ]},
    {"name": "conveyor",
     "chords": [(0, "m9"), (10, "69"), (8, "maj7"), (10, "69")],
     "leads": [
         [(2, 0.0, 14, 0.5), (2, 0.5, 12, 0.5), (2, 1.0, 10, 1.0), (2, 2.5, 7, 1.5),
          (3, 0.5, 5, 0.5), (3, 1.0, 7, 0.5), (3, 1.5, 10, 2.5),
          (6, 0.0, 14, 0.5), (6, 0.5, 12, 0.5), (6, 1.0, 10, 1.0), (6, 2.5, 14, 1.5),
          (7, 0.5, 12, 0.5), (7, 1.0, 10, 0.5), (7, 1.5, 7, 2.5)],
         [(2, 1.5, 17, 0.5), (2, 2.0, 14, 1.0), (2, 3.0, 12, 1.0),
          (3, 0.0, 10, 1.5), (3, 2.0, 7, 2.0),
          (6, 1.5, 17, 0.5), (6, 2.0, 19, 1.0), (6, 3.0, 17, 1.0),
          (7, 0.0, 14, 1.5), (7, 2.0, 12, 2.0)],
     ]},
]

ARPS = [
    [(0.0, 0), (0.5, 1), (1.0, 2), (1.5, 3), (2.5, 2), (3.0, 1)],
    [(0.0, 3), (0.75, 2), (1.5, 1), (2.25, 0), (3.0, 1), (3.5, 2)],
    [(0.0, 0), (0.5, 2), (1.5, 1), (2.0, 3), (3.0, 2)],
]

STYLES = [
    {"name": "rhodes", "keys": "ep", "lead": "ep", "bass": "saw", "mel": "line"},
    {"name": "nylon", "keys": "ks", "lead": "ks", "bass": "round", "mel": "both"},
    {"name": "glass", "keys": "pad", "lead": "bell", "bass": "round", "mel": "line"},
    {"name": "kalimba", "keys": "ep", "lead": "kalimba", "bass": "pluck", "mel": "line"},
    {"name": "vibes", "keys": "bell", "lead": "ks", "bass": "saw", "mel": "arp"},
    {"name": "drift", "keys": "pad", "lead": "ep", "bass": "pluck", "mel": "both"},
    {"name": "felt", "keys": "felt", "lead": "felt", "bass": "upright", "mel": "line", "jazz": True},
    {"name": "bossa", "keys": "ep", "lead": "ks", "bass": "upright", "mel": "both", "jazz": True},
    {"name": "smoky", "keys": "felt", "lead": "ep", "bass": "upright", "mel": "line", "jazz": True},
    {"name": "velvet", "keys": "pad", "lead": "felt", "bass": "upright", "mel": "line", "jazz": True},
]
DINGY = {"bell", "ks", "kalimba"}
JAZZ_MOOD = 0.45
JAZZ_BPM = (78.0, 104.0)

KEY_MOVES = [5, 7, 5, 7, -5, -7]
SONG_PHRASES = (4, 6)

FORMS = {
    4: ["A", "B", "A", "OUT"],
    5: ["A", "A", "B", "A", "OUT"],
    6: ["A", "A", "B", "A", "C", "OUT"],
}
KITS = ["factory", "shaker", "ride", "wood"]
JAZZ_KITS = ["brushes", "ride"]
COMPS = [
    [(0.0, 1.4, 0.65), (2.5, 1.3, 0.5)],
    [(0.0, 1.9, 0.62), (1.5, 1.0, 0.5)],
    [(0.5, 0.5, 0.5), (1.5, 0.5, 0.56), (2.5, 0.5, 0.5), (3.5, 0.5, 0.56)],
    [(0.0, 3.6, 0.6)],
]
CANDY = [
    [(2.0, 3), (2.5, 2), (3.5, 0)],
    [(1.5, 1), (3.0, 3)],
    [(2.5, 0), (3.0, 2), (3.5, 3)],
    [(0.5, 3), (2.0, 3), (3.5, 1)],
]
CANDY_ODDS = 0.3
CANDY_G = 0.085
HANG_ODDS = 0.4

HARD_BASS = [(0.0, "R", 1.0), (0.5, "R", 0.7), (1.0, "o", 0.9), (1.5, "R", 0.7),
             (2.0, "R", 1.0), (2.5, "R", 0.7), (3.0, "7", 0.85), (3.5, "o", 0.9)]

JAZZ_THEMES = [
    {"name": "blue hour",
     "chords": [(0, "maj9"), (9, "m9"), (2, "m9"), (7, "13")],
     "leads": [
         [(2, 0.0, 12, 1.0), (2, 1.0, 16, 0.5), (2, 1.5, 19, 1.5), (2, 3.0, 16, 1.0),
          (3, 0.0, 14, 0.5), (3, 0.5, 12, 0.5), (3, 1.0, 9, 3.0),
          (6, 0.0, 11, 1.0), (6, 1.0, 14, 0.5), (6, 1.5, 17, 1.5), (6, 3.0, 16, 1.0),
          (7, 0.0, 14, 0.5), (7, 0.5, 11, 0.5), (7, 1.0, 7, 3.0)],
         [(2, 0.5, 19, 0.5), (2, 1.0, 21, 0.5), (2, 1.5, 16, 2.5),
          (3, 1.0, 12, 0.5), (3, 1.5, 14, 0.5), (3, 2.0, 16, 2.0),
          (6, 0.5, 17, 0.5), (6, 1.0, 16, 0.5), (6, 1.5, 14, 0.5), (6, 2.0, 11, 2.0),
          (7, 0.5, 9, 0.5), (7, 1.0, 14, 3.0)],
     ]},
    {"name": "smoke rings",
     "chords": [(0, "m9"), (5, "m9"), (10, "13"), (3, "maj7")],
     "leads": [
         [(2, 0.0, 8, 1.0), (2, 1.0, 12, 0.5), (2, 1.5, 15, 1.5), (2, 3.0, 12, 1.0),
          (3, 0.5, 10, 0.5), (3, 1.0, 8, 3.0),
          (6, 0.0, 7, 1.0), (6, 1.0, 10, 0.5), (6, 1.5, 14, 1.5), (6, 3.0, 15, 1.0),
          (7, 0.0, 14, 0.5), (7, 0.5, 10, 0.5), (7, 1.0, 7, 3.0)],
         [(2, 0.5, 15, 0.5), (2, 1.0, 17, 0.5), (2, 1.5, 12, 2.5),
          (3, 1.5, 8, 0.5), (3, 2.0, 10, 2.0),
          (6, 0.5, 14, 0.5), (6, 1.0, 15, 0.5), (6, 1.5, 17, 0.5), (6, 2.0, 19, 2.0),
          (7, 1.0, 15, 0.5), (7, 1.5, 14, 2.5)],
     ]},
    {"name": "lamplight",
     "chords": [(2, "m9"), (7, "13"), (0, "maj9"), (9, "m7")],
     "leads": [
         [(2, 0.0, 16, 1.5), (2, 1.5, 14, 0.5), (2, 2.0, 11, 2.0),
          (3, 1.0, 12, 0.5), (3, 1.5, 14, 0.5), (3, 2.0, 16, 2.0),
          (6, 0.0, 16, 1.0), (6, 1.0, 19, 0.5), (6, 1.5, 21, 1.5), (6, 3.0, 19, 1.0),
          (7, 0.0, 16, 0.5), (7, 0.5, 12, 3.5)],
         [(2, 1.0, 11, 0.5), (2, 1.5, 14, 0.5), (2, 2.0, 17, 2.0),
          (3, 0.5, 16, 0.5), (3, 1.0, 14, 3.0),
          (6, 1.0, 12, 0.5), (6, 1.5, 16, 0.5), (6, 2.0, 21, 2.0),
          (7, 1.0, 19, 0.5), (7, 1.5, 16, 2.5)],
     ]},
]
JAZZY = {"dorian vamp", "night shift", "slow turn"}

BASS_PATS = [
    [(0, "R", 2.0), (2, "5", 1.0), (3, "o", 1.0), (4, "o", 2.0), (6, "3", 1.0), (7, "R", 1.0)],
    [(0, "R", 1.5), (1.5, "R", 0.5), (2.5, "R", 1.0), (3.5, "7", 0.5),
     (4, "R", 1.5), (5.5, "R", 0.5), (6.5, "5", 1.0), (7.5, "7", 0.5)],
    [(0, "R", 3.0), (3, "5", 1.0), (4, "R", 2.5), (6.5, "7", 0.75), (7.25, "o", 0.75)],
    [(0, "R", 1.0), (1, "3", 1.0), (2, "5", 1.0), (3, "7", 1.0),
     (4, "o", 1.0), (5, "7", 1.0), (6, "5", 1.0), (7, "3", 1.0)],
]

JAZZ_BASS = [
    [(0, "R", 2.0), (2, "5", 2.0), (4, "R", 2.0), (6, "5", 1.0), (7, "7", 1.0)],
    [(0, "R", 1.0), (1, "3", 1.0), (2, "5", 1.0), (3, "7", 1.0),
     (4, "o", 1.0), (5, "7", 1.0), (6, "5", 1.0), (7, "3", 1.0)],
    [(0, "R", 2.0), (2, "3", 1.0), (3, "5", 1.0), (4, "o", 2.0), (6, "7", 2.0)],
]

FACTORY_HITS = [0.0, 1.5, 1.625, 1.75, 1.875, 2.0, 2.5, 3.0, 5.0, 5.5, 6.5, 7.5]
FACTORY_BURST = [1.5, 1.625, 1.75, 1.875, 2.0]

BASS_G = 0.60
KEYS_G = 0.085
LEAD_G = 0.16
REVERB_G = 0.30
HAT_SEND = 0.14
GLUE_TAPS = 63
GLUE_THRESH = 10 ** (-25 / 20)
GLUE_MAKEUP = 1.3
MASTER = 0.8


def midi_hz(m):
    return 440.0 * (2.0 ** ((m - 69) / 12.0))


def bass_midi(root, tok, third, sev):
    r = root
    while r > 51:
        r -= 12
    while r < 40:
        r += 12
    if tok == "o":
        return r + 12 if r <= 47 else r - 12
    if tok == "5":
        return r + 7 if r + 7 <= 55 else r - 5
    if tok == "3":
        return r + third
    if tok == "7":
        return r + sev - 12
    return r


def _env(n, attack, decay, sustain_level=0.0, release=None):
    e = np.zeros(n, dtype=np.float32)
    a = max(1, int(attack * SR))
    d = max(1, int(decay * SR))
    if a < n:
        e[:a] = np.linspace(0, 1, a, dtype=np.float32)
    end_d = min(n, a + d)
    if end_d > a:
        e[a:end_d] = np.linspace(1, sustain_level, end_d - a, dtype=np.float32)
    if end_d < n:
        e[end_d:] = sustain_level
    if release:
        r = min(n, max(1, int(release * SR)))
        e[-r:] *= np.linspace(1, 0, r, dtype=np.float32)
    return e


def _lp_fast(x, cutoff):
    if cutoff >= SR / 2 or len(x) < 16:
        return x
    n = 1 << (len(x) - 1).bit_length()
    X = np.fft.rfft(x, n)
    f = np.fft.rfftfreq(n, 1.0 / SR)
    H = 1.0 / (1.0 + (f / cutoff) ** 2)
    return np.fft.irfft(X * H, n)[:len(x)].astype(np.float32)


def synth_bass(midi, dur, vel=1.0):
    f0 = midi_hz(midi)
    n = int((dur + 0.07) * SR)
    t = np.arange(n, dtype=np.float32) / SR
    nh = int(max(4, min(40, 6000 // f0)))
    k = np.arange(1, nh + 1, dtype=np.float32)[:, None]
    fc = f0 * 2.2 + (500.0 + 1300.0 * vel) * np.exp(-t / 0.11)
    r = (k * f0) / fc[None, :]
    H = 1.0 / np.sqrt((1.0 - r * r) ** 2 + (r / 1.9) ** 2)
    amp = H / k
    ph = (2 * np.pi * f0) * t
    saw = (amp * np.sin(k * ph[None, :])).sum(axis=0)
    saw += (amp * np.sin(k * (ph * 1.0035)[None, :] + 1.3)).sum(axis=0) * 0.7
    sig = np.tanh(saw * 0.55) + np.sin(ph) * 0.45
    e = _env(n, 0.005, 0.22, 0.72, release=0.07)
    return (sig * e * 0.5).astype(np.float32)


def synth_ep(midi, dur, vel=0.7):
    f = midi_hz(midi)
    n = int((dur + 0.5) * SR)
    t = np.arange(n, dtype=np.float32) / SR
    tau = 1.5 * (261.6 / f) ** 0.3
    amp = np.exp(-t / tau)
    hold = int(dur * SR)
    if hold < n:
        amp[hold:] *= np.exp(-(t[hold:] - dur) / 0.10)
    amp *= np.minimum(t / 0.003, 1.0)
    idx = (0.35 + 2.3 * vel) * np.exp(-t / 0.32) + 0.3 * vel
    tine = 1.6 * vel * np.exp(-t / 0.06) * min(1.0, 20000.0 / (15.0 * f))
    out = np.empty((n, 2), dtype=np.float32)
    for ch, cents in ((0, -3.0), (1, 3.0)):
        w = 2 * np.pi * f * (2.0 ** (cents / 1200.0)) * t
        body = np.sin(w + idx * np.sin(w))
        ting = np.sin(w + tine * np.sin(14.0 * w))
        out[:, ch] = (body * 0.8 + ting * 0.3) * amp
    return out * (0.35 + 0.65 * vel)


def synth_hat(level, rng, closed=True):
    n = int((0.045 if closed else 0.11) * SR)
    t = np.arange(n, dtype=np.float32) / SR
    noise = rng.standard_normal(n).astype(np.float32)
    metal = np.zeros(n, dtype=np.float32)
    for f in (6240.0, 8150.0, 9430.0, 11700.0):
        metal += np.sin(2 * np.pi * f * t).astype(np.float32)
    metal /= 4.0
    if closed:
        sig = noise * 0.8 + metal * 0.2
    else:
        sig = noise * 0.3 + np.sign(metal) * np.abs(metal) ** 0.5 * 0.55
    sig = sig - _lp_fast(sig, 6000.0)
    sig = _lp_fast(sig, 12000.0)
    decay = np.exp(-t * (150.0 if closed else 48.0)).astype(np.float32)
    sig = sig * decay * _env(n, 0.0004, 0.002, 1.0)
    return (sig * level).astype(np.float32)


def synth_shaker(level, rng):
    n = int(0.05 * SR)
    t = np.arange(n, dtype=np.float32) / SR
    x = rng.standard_normal(n).astype(np.float32)
    x = _lp_fast(x, 9000.0) - _lp_fast(x, 3800.0)
    e = np.minimum(t / 0.003, 1.0) * np.exp(-np.maximum(t - 0.003, 0.0) * 95.0)
    return (x * e * level * 0.7).astype(np.float32)


def synth_rim(level, rng):
    n = int(0.05 * SR)
    t = np.arange(n, dtype=np.float32) / SR
    x = np.sin(2 * np.pi * 820.0 * t) + 0.7 * np.sin(2 * np.pi * 1730.0 * t)
    x = x * np.exp(-t * 170.0)
    x[:96] += rng.standard_normal(96).astype(np.float32) * np.linspace(0.6, 0.0, 96)
    return (x * level * 0.33).astype(np.float32)


def synth_wood(level, rng):
    n = int(0.09 * SR)
    t = np.arange(n, dtype=np.float32) / SR
    f = 1040.0 * float(rng.uniform(0.97, 1.03))
    x = np.sin(2 * np.pi * f * t) + 0.35 * np.sin(2 * np.pi * f * 2.7 * t)
    return (x * np.exp(-t * 75.0) * np.minimum(t / 0.0006, 1.0) * level * 0.38).astype(np.float32)


def synth_ride(level, rng):
    n = int(0.42 * SR)
    t = np.arange(n, dtype=np.float32) / SR
    x = np.zeros(n, dtype=np.float32)
    for f, a in ((3170.0, 1.0), (4290.0, 0.8), (5630.0, 0.7), (7110.0, 0.5), (9370.0, 0.4)):
        x += a * np.sin(2 * np.pi * f * float(rng.uniform(0.995, 1.005)) * t).astype(np.float32)
    x = x * np.exp(-t * 9.0) * 0.14
    k = int(0.004 * SR)
    x[:k] += rng.standard_normal(k).astype(np.float32) * np.linspace(0.5, 0.0, k)
    return (x * level).astype(np.float32)


def synth_swish(level, rng):
    n = int(0.17 * SR)
    t = np.arange(n, dtype=np.float32) / SR
    x = rng.standard_normal(n).astype(np.float32)
    x = _lp_fast(x, 5000.0) - _lp_fast(x, 900.0)
    e = np.minimum(t / 0.025, 1.0) * np.exp(-np.maximum(t - 0.025, 0.0) * 22.0)
    return (x * e * level * 0.6).astype(np.float32)


def synth_tap(level, rng):
    n = int(0.03 * SR)
    t = np.arange(n, dtype=np.float32) / SR
    x = rng.standard_normal(n).astype(np.float32)
    x = _lp_fast(x, 7000.0) - _lp_fast(x, 1800.0)
    return (x * np.exp(-t * 140.0) * level * 0.8).astype(np.float32)


def _hat_closed(level, rng):
    return synth_hat(level, rng, closed=True)


def _hat_open(level, rng):
    return synth_hat(level, rng, closed=False)


DRUMS = {"swish": synth_swish, "tap": synth_tap,
         "hc": _hat_closed, "ho": _hat_open, "shk": synth_shaker, "rim": synth_rim,
         "wood": synth_wood, "ride": synth_ride}


def synth_felt(midi, dur, vel=0.6):
    f = midi_hz(midi)
    n = int((dur + 0.6) * SR)
    t = np.arange(n, dtype=np.float32) / SR
    k = np.arange(1, 11, dtype=np.float32)[:, None]
    fk = f * k * np.sqrt(1.0 + 0.0004 * k * k)
    keep = (fk[:, 0] < 9000.0).astype(np.float32)[:, None]
    tau = 1.9 * (261.6 / f) ** 0.45
    amp = keep * (1.0 / k ** (2.3 - 0.5 * vel)) * np.exp(-t[None, :] * (1.0 / tau) * (0.6 + 0.4 * k))
    out = np.empty((n, 2), dtype=np.float32)
    for ch, cents in ((0, -2.0), (1, 2.0)):
        c = 2.0 ** (cents / 1200.0)
        out[:, ch] = (amp * np.sin(2 * np.pi * fk * c * t[None, :])).sum(axis=0)
    e = np.minimum(t / 0.006, 1.0) * np.where(t > dur, np.exp(-(t - dur) / 0.25), 1.0)
    return out * (e * (0.4 + 0.6 * vel) * 0.9)[:, None]


def synth_upright(midi, dur, vel=1.0):
    f0 = midi_hz(midi)
    n = int((dur + 0.12) * SR)
    t = np.arange(n, dtype=np.float32) / SR
    w = 2 * np.pi * f0 * t
    x = (np.sin(w) + 0.33 * np.sin(2 * w) * np.exp(-t / 0.6)
         + 0.12 * np.sin(3 * w) * np.exp(-t / 0.08))
    e = np.minimum(t / 0.012, 1.0) * np.exp(-t / 1.4) * np.where(t > dur, np.exp(-(t - dur) / 0.06), 1.0)
    return (x * e * (0.6 + 0.4 * vel) * 0.55).astype(np.float32)


def synth_round(midi, dur, vel=1.0):
    f0 = midi_hz(midi)
    n = int((dur + 0.08) * SR)
    ph = (2 * np.pi * f0) * (np.arange(n, dtype=np.float32) / SR)
    sig = np.tanh((np.sin(ph) + 0.28 * np.sin(2 * ph) + 0.1 * np.sin(3 * ph)) * 1.3)
    return (sig * _env(n, 0.008, 0.3, 0.75, release=0.08) * 0.5).astype(np.float32)


def _ks(f, n, vel, seed, tau):
    N = max(2, int(round(SR / f)))
    rng = np.random.default_rng(seed)
    buf = rng.uniform(-1.0, 1.0, N).astype(np.float32)
    buf = _lp_fast(buf, 1400.0 + 5000.0 * vel)
    buf -= buf.mean()
    rho = math.exp(-N / (SR * tau))
    reps = n // N + 3
    out = np.empty(reps * N, dtype=np.float32)
    for i in range(reps):
        out[i * N:(i + 1) * N] = buf
        buf = (0.5 * rho) * (buf + np.roll(buf, 1))
    r = f * (N + 0.5) / SR
    x = np.interp(np.arange(n) * r, np.arange(len(out)), out)
    return (x / (np.abs(x).max() or 1.0)).astype(np.float32)


def synth_ks(midi, dur, vel=0.7):
    f = midi_hz(midi)
    n = int((dur + 0.35) * SR)
    t = np.arange(n, dtype=np.float32) / SR
    a = _ks(f, n, vel, midi * 7 + 1, 1.1)
    b = _ks(f * 1.002, n, vel, midi * 7 + 2, 1.1)
    e = np.where(t > dur, np.exp(-(t - dur) / 0.1), 1.0).astype(np.float32)
    out = np.stack([0.75 * a + 0.25 * b, 0.25 * a + 0.75 * b], axis=1)
    return out * (e * (0.35 + 0.65 * vel))[:, None]


def synth_pluckbass(midi, dur, vel=1.0):
    f0 = midi_hz(midi)
    n = int((dur + 0.1) * SR)
    t = np.arange(n, dtype=np.float32) / SR
    k = np.arange(1, 7, dtype=np.float32)[:, None]
    amp = (1.0 / k ** 1.6) * np.exp(-t[None, :] * (1.2 + 3.5 * (k - 1)))
    x = (amp * np.sin(k * (2 * np.pi * f0) * t[None, :])).sum(axis=0)
    e = np.minimum(t / 0.004, 1.0) * np.where(t > dur, np.exp(-(t - dur) / 0.05), 1.0)
    return (x * e * (0.6 + 0.4 * vel) * 0.55).astype(np.float32)


def synth_bell(midi, dur, vel=0.7):
    f = midi_hz(midi)
    n = int((dur + 0.8) * SR)
    t = np.arange(n, dtype=np.float32) / SR
    amp = np.exp(-t / (1.1 * (523.0 / f) ** 0.25)) * np.minimum(t / 0.002, 1.0)
    amp = np.where(t > dur, amp * np.exp(-(t - dur) / 0.3), amp)
    idx = 1.1 * vel * np.exp(-t / 0.22) + 0.12
    out = np.empty((n, 2), dtype=np.float32)
    for ch, cents in ((0, -2.5), (1, 2.5)):
        w = 2 * np.pi * f * (2.0 ** (cents / 1200.0)) * t
        trem = 1.0 + 0.13 * np.sin(2 * np.pi * 5.3 * t + ch * 1.5)
        out[:, ch] = np.sin(w + idx * np.sin(4.0 * w)) * amp * trem
    return out * (0.35 + 0.65 * vel)


def synth_pad(midi, dur, vel=0.5):
    f = midi_hz(midi)
    n = int((dur + 0.9) * SR)
    t = np.arange(n, dtype=np.float32) / SR
    k = np.arange(1, 6, dtype=np.float32)[:, None]
    a = 1.0 / k ** 2.5
    e = np.minimum(t / min(0.35, dur * 0.4), 1.0)
    e = np.where(t > dur, e * np.exp(-(t - dur) / 0.35), e)
    out = np.empty((n, 2), dtype=np.float32)
    for ch, cents in ((0, (-4.0, 2.5)), (1, (-2.5, 4.0))):
        acc = 0.0
        for c in cents:
            w = (2 * np.pi * f * (2.0 ** (c / 1200.0))) * t
            acc = acc + (a * np.sin(k * w[None, :] + c)).sum(axis=0)
        out[:, ch] = acc * e
    return out * (0.25 * (0.4 + 0.6 * vel))


def synth_chime(midi, dur, vel=0.5):
    f = midi_hz(midi)
    n = int((dur + 1.2) * SR)
    t = np.arange(n, dtype=np.float32) / SR
    amp = np.exp(-t / 0.5) * np.minimum(t / 0.001, 1.0)
    idx = 0.9 * np.exp(-t / 0.1) + 0.05
    out = np.empty((n, 2), dtype=np.float32)
    for ch, cents in ((0, -4.0), (1, 4.0)):
        w = 2 * np.pi * f * (2.0 ** (cents / 1200.0)) * t
        out[:, ch] = np.sin(w + idx * np.sin(3.53 * w)) * amp
    return out * (0.4 + 0.6 * vel)


def synth_kalimba(midi, dur, vel=0.7):
    f = midi_hz(midi)
    n = int((dur + 0.7) * SR)
    t = np.arange(n, dtype=np.float32) / SR
    amp = np.exp(-t / (0.5 * (523.0 / f) ** 0.3)) * np.minimum(t / 0.001, 1.0)
    out = np.empty((n, 2), dtype=np.float32)
    for ch, cents in ((0, -2.0), (1, 2.0)):
        w = 2 * np.pi * f * (2.0 ** (cents / 1200.0)) * t
        x = np.sin(w) + 0.22 * np.sin(2 * w) * np.exp(-t / 0.2)
        x += 0.3 * vel * np.sin(5.4 * w) * np.exp(-t / 0.03) * min(1.0, 3000.0 / f)
        out[:, ch] = x * amp
    return out * (0.4 + 0.6 * vel)


INST = {
    "saw": (synth_bass, 1.0), "round": (synth_round, 1.1), "pluck": (synth_pluckbass, 0.9),
    "ep": (synth_ep, 1.0), "ks": (synth_ks, 2.6), "bell": (synth_bell, 0.88),
    "pad": (synth_pad, 1.25), "kalimba": (synth_kalimba, 1.0), "chime": (synth_chime, 0.8),
    "felt": (synth_felt, 0.89), "upright": (synth_upright, 0.8),
}


class Glue:

    def __init__(self):
        n = np.arange(GLUE_TAPS) - GLUE_TAPS // 2
        lp = np.sinc(2 * 6500.0 / SR * n) * (2 * 6500.0 / SR) * np.hanning(GLUE_TAPS)
        lp /= lp.sum()
        self.h = (0.3 * lp).astype(np.float32)
        self.h[GLUE_TAPS // 2] += 0.7
        self.hist = np.zeros((GLUE_TAPS - 1, 2), dtype=np.float32)
        self.w = int(0.12 * SR)
        self.pw = np.zeros(self.w, dtype=np.float64)

    def __call__(self, x):
        y = np.empty_like(x)
        full = np.concatenate([self.hist, x])
        for ch in range(2):
            y[:, ch] = np.convolve(full[:, ch], self.h, mode="valid")
        self.hist = full[-(GLUE_TAPS - 1):].copy()
        y = np.tanh(y * 0.55) / 0.55
        p = np.concatenate([self.pw, (y.astype(np.float64) ** 2).mean(axis=1)])
        c = np.cumsum(p)
        rms = np.sqrt(np.maximum((c[self.w:] - c[:-self.w]) / self.w, 1e-12))
        self.pw = p[-self.w:].copy()
        over = np.maximum(rms / GLUE_THRESH, 1.0)
        return y * (GLUE_MAKEUP / np.sqrt(over)).astype(np.float32)[:, None]


def _conv(x, ir):
    B = 1 << 16
    L = len(ir)
    N = 1 << (B + L - 1).bit_length()
    IR = np.fft.rfft(ir, N)
    out = np.zeros(len(x) + L, dtype=np.float32)
    for i in range(0, len(x), B):
        seg = x[i:i + B]
        y = np.fft.irfft(np.fft.rfft(seg, N) * IR, N)[:len(seg) + L - 1]
        out[i:i + len(y)] += y
    return out


def _reverb_ir(seed):
    rng = np.random.default_rng(seed ^ 0x5EED)
    n = int(1.5 * SR)
    t = np.arange(n, dtype=np.float32) / SR
    ir = rng.standard_normal((n, 2)).astype(np.float32) * np.exp(-t / 0.24)[:, None]
    pre = int(0.018 * SR)
    ir = np.concatenate([np.zeros((pre, 2), dtype=np.float32), ir])
    for ch in range(2):
        x = _lp_fast(ir[:, ch], 5200.0)
        ir[:, ch] = x - _lp_fast(x, 350.0)
    return ir / float(np.sqrt((ir ** 2).sum(axis=0)).max())


def plan_songs(total, seed, tl=None):
    rng = np.random.default_rng(seed)
    songs, t = [], 0.0
    key = int(rng.integers(43, 51))
    bpm = 0.0

    def bag(n):
        last = -1
        while True:
            order = [int(i) for i in rng.permutation(n)]
            if order[0] == last and n > 1:
                order.append(order.pop(0))
            for i in order:
                last = i
                yield i

    themes, basses, arps = bag(len(THEMES)), bag(len(BASS_PATS)), bag(len(ARPS))
    jthemes = bag(len(JAZZ_THEMES) + len(JAZZY))
    jbasses, jkits = bag(len(JAZZ_BASS)), bag(len(JAZZ_KITS))
    jazzy_list = [x for x in THEMES if x["name"] in JAZZY]
    candies = bag(len(CANDY))
    kits, comps = bag(len(KITS)), bag(len(COMPS))
    used = {}

    def next_style(prev, jazz):
        def parts(i):
            return {STYLES[i]["keys"], STYLES[i]["lead"]}
        pool = [i for i in range(len(STYLES)) if STYLES[i].get("jazz")] if jazz \
            else range(len(STYLES))
        if prev is None:
            ok = list(pool)
        elif jazz:
            ok = [i for i in pool if i != prev and STYLES[i]["lead"] != STYLES[prev]["lead"]]
        else:
            ok = [i for i in pool if i != prev and not parts(i) & parts(prev)]
        ok = ok or [i for i in pool if i != prev] or list(pool)
        if prev is not None:
            ok = [i for i in ok if STYLES[i]["bass"] != STYLES[prev]["bass"]] or ok
        w = np.array([(1 + len(songs) - used.get(i, -3)) * (0.5 if parts(i) & DINGY else 1.0)
                      for i in ok], dtype=np.float64)
        return int(ok[int(rng.choice(len(ok), p=w / w.sum()))])

    st = None
    if tl is not None:
        o_start, o_end = tl.outro()
    else:
        o_end = max(0.0, total - OUTRO_GAP)
        o_start = o_end - OUTRO_MIN
    limit = o_end
    while t < limit:
        jazz = tl is not None and tl.mood(t, t + 75.0) > JAZZ_MOOD
        st = next_style(st, jazz)
        if jazz:
            j = next(jthemes)
            theme = JAZZ_THEMES[j] if j < len(JAZZ_THEMES) else jazzy_list[j - len(JAZZ_THEMES)]
        else:
            theme = THEMES[next(themes)]
        used[st] = len(songs)
        lo, hi = JAZZ_BPM if jazz else BPM_RANGE
        e = 0.5 if tl is None else float(np.mean([tl.energy(t + x) for x in range(0, 60, 3)]))
        mid = lo + (hi - lo) * (0.15 + 0.7 * e)
        spread = (hi - lo) / 3
        if not songs:
            mid, spread = lo + (hi - lo) * 0.15, (hi - lo) / 10
        for _ in range(40):
            nb = float(np.clip(mid + rng.uniform(-spread, spread), lo, hi))
            if abs(nb - bpm) >= 10.0:
                break
        bpm = nb
        spb = 60.0 / bpm
        bar = spb * 4
        if songs:
            key += int(rng.choice(KEY_MOVES))
            while key > 52:
                key -= 12
            while key < 41:
                key += 12
        start = t + (bar if songs else 0.0)
        nph = int(rng.integers(SONG_PHRASES[0], SONG_PHRASES[1] + 1))
        length = nph * 8 * bar
        b_sec = str(rng.choice(["B", "B", "FEAT", "DRIVE"]))
        c_sec = "FEAT" if b_sec == "DRIVE" else str(rng.choice(["DRIVE", "DRIVE", "FEAT"]))
        if b_sec == "FEAT":
            c_sec = "DRIVE"
        if jazz:
            b_sec, c_sec = "B", "FEAT"
        form = [{"B": b_sec, "C": c_sec}.get(x, x) for x in FORMS[nph]]
        last = limit - (start + length) < 45.0 or start + length > o_start
        end = limit if last else start + length
        kit = JAZZ_KITS[next(jkits)] if jazz else KITS[next(kits)]
        if songs and kit == songs[-1]["kit"]:
            kit = (JAZZ_KITS if jazz else KITS)[(
                (JAZZ_KITS if jazz else KITS).index(kit) + 1) % len(JAZZ_KITS if jazz else KITS)]
        songs.append({
            "start": start, "end": end, "spb": spb, "bpm": bpm, "key": key,
            "style": STYLES[st], "theme": theme, "jazz": jazz,
            "bass": JAZZ_BASS[next(jbasses)] if jazz else BASS_PATS[next(basses)],
            "arp": ARPS[next(arps)],
            "bass2": JAZZ_BASS[next(jbasses)] if jazz else BASS_PATS[next(basses)],
            "arp2": ARPS[next(arps)],
            "form": form, "last": last, "solo_out": bool(rng.random() < 0.6),
            "candy": CANDY[next(candies)], "hang": bool(rng.random() < HANG_ODDS),
            "kit": kit, "comp": COMPS[next(comps)],
            "pivot": t if songs else None,
            "fade": (max(start, o_start) if last else end - 8 * bar),
        })
        t = end
    return songs


def compose(tl, total, seed):
    rng = np.random.default_rng(seed + 1)
    songs = plan_songs(total, seed, tl)
    ev = []

    for si, sg in enumerate(songs):
        spb, key, sty, th = sg["spb"], sg["key"], sg["style"], sg["theme"]
        bar = spb * 4
        held = sty["keys"] == "pad"

        def fg(t, sg=sg):
            if t <= sg["fade"]:
                return 1.0
            x = min(1.0, (t - sg["fade"]) / max(0.01, sg["end"] - sg["fade"]))
            return 0.5 * (1.0 + math.cos(math.pi * x))

        def hit(at, name, lvl, r):
            ev.append((at, "drum", name, 0, int(r.integers(1 << 30)), 0,
                       lvl * float(r.uniform(0.9, 1.0)), 0.0))

        def drums(t0, half, pos, hi, inten, f, r, sg=sg, spb=spb):
            kit = sg["kit"]
            if hi <= 0.26:
                return
            if kit == "factory":
                phase = half * 4.0
                for h in FACTORY_HITS:
                    if not (phase <= h < phase + 4.0):
                        continue
                    local = h - phase
                    burst = h in FACTORY_BURST
                    if burst and hi < 0.62:
                        continue
                    down = local == 0.0
                    closed = burst or not (down or local % 1.0 == 0.5)
                    lvl = (0.25 + 0.12 * inten) if down else (0.2 + 0.12 * inten)
                    hit(t0 + local * spb, "hc" if closed else "ho", lvl * f, r)
                if hi > 0.42:
                    k = 0.5
                    while k < 4.0:
                        hit(t0 + k * spb, "hc", (0.14 + 0.09 * inten) * f, r)
                        k += 0.5 if hi > 0.7 else 1.0
            elif kit == "shaker":
                for k in range(16):
                    hit(t0 + k * 0.25 * spb, "shk",
                        (0.13 + 0.09 * inten) * (1.0, 0.42, 0.68, 0.42)[k % 4] * f, r)
                if hi > 0.42:
                    hit(t0 + 1.0 * spb, "rim", (0.2 + 0.1 * inten) * f, r)
                    hit(t0 + 3.0 * spb, "rim", (0.22 + 0.1 * inten) * f, r)
            elif kit == "brushes":
                for k in range(8):
                    hit(t0 + k * 0.5 * spb, "tap", (0.05 + 0.04 * inten) * (1.0 if k % 2 else 0.7) * f, r)
                for b_ in (1.0, 3.0):
                    hit(t0 + b_ * spb - 0.015, "swish", (0.16 + 0.08 * inten) * f, r)
                if hi > 0.55:
                    for k in range(4):
                        hit(t0 + k * spb, "ride", (0.06 + 0.05 * inten) * f, r)
            elif kit == "ride":
                for k in range(4):
                    hit(t0 + k * spb, "ride", (0.13 + 0.08 * inten) * (1.0 if k % 2 else 1.2) * f, r)
                if hi > 0.42:
                    hit(t0 + 1.5 * spb, "ride", (0.09 + 0.06 * inten) * f, r)
                    hit(t0 + 3.5 * spb, "ride", (0.09 + 0.06 * inten) * f, r)
                if hi > 0.5:
                    hit(t0 + 1.0 * spb, "hc", (0.16 + 0.08 * inten) * f, r)
                    hit(t0 + 3.0 * spb, "hc", (0.16 + 0.08 * inten) * f, r)
            else:
                for b_ in ((0.0, 1.5, 3.0) if half == 0 else (1.0, 2.0)):
                    hit(t0 + b_ * spb, "wood", (0.2 + 0.1 * inten) * f, r)
                if hi > 0.42:
                    for k in (0.5, 1.5, 2.5, 3.5):
                        hit(t0 + k * spb, "hc", (0.12 + 0.08 * inten) * f, r)
            if not sg["jazz"] and kit not in ("factory", "brushes") and hi > 0.62 and pos == 7:
                for k in range(5):
                    hit(t0 + (3.0 + k * 0.25) * spb, "shk" if kit == "shaker" else "hc",
                        (0.14 + 0.03 * k) * f, r)

        def chord_notes(root, voic):
            base = key + 12 + (root if root <= 6 else root - 12)
            return sorted(base + v if base + v <= 79 else base + v - 12 for v in voic)

        def strum(at, notes, ln, vel, g):
            for i, m in enumerate(notes):
                ev.append((at + (0.0 if held else i * 0.009), "keys", sty["keys"], m,
                           round(ln * spb, 3), vel, KEYS_G * g,
                           -0.5 + i / max(1, len(notes) - 1)))

        if sg["pivot"] is not None:
            pt = sg["pivot"]
            inten = tl.intensity(pt)
            strum(pt, chord_notes(7, CHORDS["sus"][2]), 3.7, 0.5, 0.9)
            ev.append((pt, "bass", sty["bass"], bass_midi(key + 7, "R", 5, 10),
                       round(3.5 * spb, 3), 0.8, 0.8, 0.0))
            if inten > 0.26:
                if sg["jazz"]:
                    for beat, lvl in ((1.0, 0.12), (3.0, 0.15)):
                        hit(pt + beat * spb, "ride", lvl, rng)
                else:
                    for beat, lvl in ((3.0, 0.16), (3.5, 0.2), (3.75, 0.26)):
                        hit(pt + beat * spb, "shk" if sg["kit"] == "shaker" else "hc", lvl, rng)

        form = sg["form"][:-1] if sg["last"] else sg["form"]
        half_fade = (sg["fade"] + sg["end"]) / 2

        n_bars = int(math.ceil((sg["end"] - sg["start"]) / bar))
        for b in range(n_bars):
            t0 = sg["start"] + b * bar
            if t0 >= sg["end"]:
                break
            pos, phr, half = b % 8, b // 8, b % 2
            sec = form[phr % len(form)] if sg["last"] else form[min(phr, len(form) - 1)]
            crng = np.random.default_rng(seed + (si * 4096 + b) * 104729)
            follow = np.random.default_rng(seed + (si * 512 + phr) * 7919).random() < FOLLOW_ODDS
            inten = float(np.clip(tl.intensity(t0 + bar / 2, follow)
                                  + crng.uniform(-0.05, 0.05), 0, 1))
            hang = sec == "OUT" and sg["hang"] and pos >= 4
            croot, cname = th["chords"][2 if hang else pos // 2]
            third, sev, voic = CHORDS[cname]
            drive = sec == "DRIVE" and inten >= 0.3
            feat = sec == "FEAT" or (sec == "DRIVE" and not drive)
            solo = sec == "OUT" and sg["solo_out"]
            f = ft = fg(t0)
            if solo:
                f = max(0.0, 1.0 - (t0 - sg["fade"]) / max(0.01, half_fade - sg["fade"])) ** 2
                ft = 1.0 if t0 <= half_fade else 0.5 * (1.0 + math.cos(
                    math.pi * min(1.0, (t0 - half_fade) / max(0.01, sg["end"] - half_fade))))

            def jit():
                return float(crng.uniform(-0.005, 0.005))

            if hang:
                if pos == 4:
                    ev.append((t0 + jit(), "bass", sty["bass"],
                               bass_midi(key + croot, "R", third, sev),
                               round(7.5 * spb, 3), 1.0, f, 0.0))
            elif drive:
                for beat, tok, vel in HARD_BASS:
                    ev.append((t0 + beat * spb + jit(), "bass", sty["bass"],
                               bass_midi(key + croot, tok, third, sev),
                               round(0.45 * spb, 3), vel, f, 0.0))
            else:
                for beat, tok, ln in (sg["bass2"] if sec == "B" else sg["bass"]):
                    if not (half * 4 <= beat < half * 4 + 4):
                        continue
                    lb = beat - half * 4
                    if inten < 0.3 or feat or solo:
                        if lb != 0:
                            continue
                        ln = 3.5
                    if pos == 7 and lb >= 3:
                        continue
                    ev.append((t0 + lb * spb + jit(), "bass", sty["bass"],
                               bass_midi(key + croot, tok, third, sev),
                               round(ln * spb * 0.92, 3), 1.0 if lb == 0 else 0.8, f, 0.0))

            notes = chord_notes(croot, voic)
            if hang:
                comp = [(0.0, 7.7, 0.6)] if pos == 4 else []
            elif held:
                comp = [(0.0, 7.7, 0.4 if inten < 0.3 else 0.55)] if half == 0 else []
            elif inten < 0.3 or feat or solo:
                comp = [(0.0, 3.6, 0.45)] if half == 0 else []
            else:
                comp = list(sg["comp"])
                if inten >= 0.75 or drive:
                    comp += [(b_, 0.4, 0.45) for b_ in (1.5, 3.5)
                             if all(abs(b_ - c[0]) > 0.4 for c in comp)]
            for beat, ln, vel in comp:
                strum(t0 + beat * spb + jit(), notes, ln, vel, f)

            tg = (0.6 + 0.5 * float(np.clip((inten - 0.2) / 0.5, 0, 1))) * ft
            qa = pos in (2, 3, 6, 7)

            def lead(which):
                for lbar, beat, sem, ln in th["leads"][which]:
                    if lbar != pos:
                        continue
                    m = key + 24 + sem
                    if m > 86:
                        m -= 12
                    ev.append((t0 + beat * spb + jit(), "lead", sty["lead"], m,
                               round(ln * spb, 3), 0.8 if beat == 0 else 0.68,
                               LEAD_G * tg, spb))

            def figure(fig, g, front=False, double=False):
                for rpt in ((0, 1) if double else (0,)):
                    for k, (beat, ni) in enumerate(fig):
                        m = notes[ni % len(notes)] + 12
                        if rpt and m + 12 <= 91:
                            m += 12
                        at = t0 + ((beat / 2 + rpt * 2) if double else beat) * spb + jit()
                        if front:
                            ev.append((at, "lead", sty["lead"], m, round(0.7 * spb, 3), 0.62,
                                       LEAD_G * g * tg, spb))
                        else:
                            ev.append((at, "arp", sty["lead"], m,
                                       round((0.35 if double else 0.6) * spb, 3), 0.6,
                                       LEAD_G * g * tg, 0.45 if k % 2 else -0.45))

            if hang and not solo:
                pass
            elif solo:
                figure(sg["arp"], 1.1, front=True)
            elif drive:
                figure(sg["arp"], 0.95, double=True)
            elif feat:
                figure(sg["arp2"], 1.15, front=True)
            elif sec == "B":
                if qa:
                    lead(1)
                else:
                    figure(sg["arp2"], 0.7)
            else:
                if sty["mel"] != "arp" and qa:
                    lead(0)
                if (sty["mel"] == "arp" and qa) or (sty["mel"] == "both" and not qa):
                    figure(sg["arp"], 0.7)

            if not sg["jazz"] and sec != "OUT" and not feat and pos in (1, 5) and np.random.default_rng(
                    seed + (si * 512 + phr) * 31 + pos).random() < CANDY_ODDS:
                for beat, ni in sg["candy"]:
                    m = notes[ni % len(notes)] + 24
                    while m < 84:
                        m += 12
                    while m > 98:
                        m -= 12
                    ev.append((t0 + beat * spb + jit(), "lead", "chime", m, round(spb, 3), 0.5,
                               CANDY_G * (0.75 + 0.25 * tg) * f, spb))

            hi = min(inten, 0.4) if (feat or solo) else inten + (0.15 if drive else 0.0)
            if hang:
                hi = 0.0
            drums(t0, half, pos, hi, inten, f, crng)

        for c in tl.cuts:
            if not (sg["start"] <= c < sg["end"]):
                continue
            if sg["jazz"] or tl.cut_density(c) < 0.4 or rng.random() >= 0.45:
                continue
            for k in range(len(FACTORY_BURST)):
                hit(c - (len(FACTORY_BURST) - k) * spb * 0.125,
                    "shk" if sg["kit"] == "shaker" else "hc", (0.22 + 0.04 * k) * fg(c), rng)

    ev.sort(key=lambda e: e[0])
    return songs, ev


def render_blocks(keep_segments, voice_segments, total_out, seed, verbose=False, blk_s=45.0,
                  voice_db=None, mood=None):
    tl = Timeline(keep_segments, voice_segments, total_out, voice_db, mood=mood)
    songs, ev = compose(tl, total_out, seed)
    glue = Glue()
    if verbose:
        for sg in songs:
            print(f"   score {sg['start']:6.1f}s: {sg['style']['name']:8s} '{sg['theme']['name']}' "
                  f"{sg['bpm']:.0f} BPM, {sg['kit']} kit, {'JAZZ ' if sg['jazz'] else ''}"
                  f"{' '.join(sg['form'][:-1] if sg['last'] else sg['form'])}")
    duck = duck_ctrl(tl, total_out)
    o_end = tl.outro()[1]
    ir = _reverb_ir(seed)
    n_total = int(total_out * SR)
    BLK, TAIL = int(blk_s * SR), 8 * SR
    carry = np.zeros((TAIL, 2), dtype=np.float32)
    cache = {}
    ei = 0

    def note(inst, m, dur, vel):
        k = (inst, m, dur, vel)
        if k not in cache:
            fn, g = INST[inst]
            cache[k] = fn(m, dur, vel) * g
        return cache[k]

    for s0 in range(0, n_total, BLK):
        n = min(BLK, n_total - s0)
        dry = np.zeros(n + TAIL, dtype=np.float32)
        keys = np.zeros((n + TAIL, 2), dtype=np.float32)
        send = np.zeros(n + TAIL, dtype=np.float32)

        def put(buf, sig, at):
            i = max(0, int(at * SR) - s0)
            j = min(len(buf), i + len(sig))
            if j > i:
                buf[i:j] += sig[:j - i]

        while ei < len(ev) and ev[ei][0] * SR < s0 + n:
            t, kind, inst, a, b, c, g, x = ev[ei]
            ei += 1
            if kind == "drum":
                h = DRUMS[inst](g, np.random.default_rng(b))
                put(dry, h, t)
                put(send, h * HAT_SEND, t)
            elif kind == "bass":
                put(dry, note(inst, a, b, c) * (BASS_G * g), t)
            elif kind == "lead":
                sig = note(inst, a, b, c)
                put(keys, sig * g, t)
                put(keys, sig * (g * np.float32([0.1, 0.42])), t + 0.75 * x)
                put(keys, sig * (g * np.float32([0.2, 0.05])), t + 1.5 * x)
            else:
                th_ = (x + 1.0) * math.pi / 4
                put(keys, note(inst, a, b, c)
                    * (g * 1.414 * np.float32([math.cos(th_), math.sin(th_)])), t)

        tt = (s0 + np.arange(n + TAIL, dtype=np.float32)) / SR
        trem = 0.09 * np.sin(2 * np.pi * 4.1 * tt)
        keys[:, 0] *= 1.0 + trem
        keys[:, 1] *= 1.0 - trem
        mix = keys.copy()
        for ch in range(2):
            mix[:, ch] += REVERB_G * _conv(keys[:, ch] + send, ir[:, ch])[:n + TAIL]
        mix += dry[:, None]
        mix[:TAIL] += carry
        carry = mix[n:n + TAIL].copy()

        g = np.interp((s0 + np.arange(n)) / (SR / DUCK_CTRL_HZ),
                      np.arange(len(duck)), duck).astype(np.float32)
        ts = (s0 + np.arange(n)) / SR
        x = np.clip((o_end - ts) / OUTRO_CLAMP, 0.0, 1.0)
        g = g * (0.5 - 0.5 * np.cos(np.pi * x)).astype(np.float32)
        x = np.clip(ts / INTRO_FADE, 0.0, 1.0)
        g = g * (0.5 - 0.5 * np.cos(np.pi * x)).astype(np.float32)
        yield np.clip(glue(mix[:n]) * (MASTER * g)[:, None], -1.0, 1.0)


def render(keep_segments, voice_segments, total_out, seed, verbose=False, voice_db=None,
           mood=None):
    blocks = list(render_blocks(keep_segments, voice_segments, total_out, seed, verbose,
                                voice_db=voice_db, mood=mood))
    return np.concatenate(blocks) if blocks else np.zeros((0, 2), dtype=np.float32)


def write_score(path, keep_segments, voice_segments, total_out, seed, verbose=False,
                voice_db=None, mood=None):
    with wave.open(str(path), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(SR)
        for blk in render_blocks(keep_segments, voice_segments, total_out, seed, verbose,
                                 voice_db=voice_db, mood=mood):
            w.writeframes((blk * 32767.0).astype("<i2").tobytes())


def duck_ctrl(tl, total):
    m = int(total * DUCK_CTRL_HZ) + 2
    quiet = np.ones(m, dtype=np.float64)
    for a, b, speech in tl.spans:
        if speech:
            quiet[int(a * DUCK_CTRL_HZ):int(b * DUCK_CTRL_HZ)] = 0.0

    w = max(1, int(DUCK_WINDOW_S * DUCK_CTRL_HZ))
    pad = w // 2
    q = np.pad(quiet, (pad, pad), mode="edge")
    c = np.concatenate(([0.0], np.cumsum(q, dtype=np.float64)))
    frac = ((c[w:] - c[:-w]) / w)[:len(quiet)]

    f = np.clip(frac, 0.0, 1.0)
    f = f * f * (3.0 - 2.0 * f)
    ctrl_db = LVL_UNDER_SPEECH + (LVL_IN_GAPS - LVL_UNDER_SPEECH) * f

    a_dn = math.exp(-1.0 / (DUCK_ATTACK_S * DUCK_CTRL_HZ))
    a_up = math.exp(-1.0 / (DUCK_RELEASE_S * DUCK_CTRL_HZ))
    cur = float(ctrl_db[0])
    for i, tgt in enumerate(ctrl_db):
        a = a_dn if tgt < cur else a_up
        cur = tgt + (cur - tgt) * a
        ctrl_db[i] = cur
    return _db(ctrl_db).astype(np.float32)


def write_wav(path, sig, rate=SR):
    pcm = (np.clip(sig, -1.0, 1.0) * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1 if pcm.ndim == 1 else pcm.shape[1])
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(pcm.tobytes())
