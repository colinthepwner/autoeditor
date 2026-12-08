
import argparse
import json
import os
import re
import subprocess
import sys
import threading
from bisect import bisect_left
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from colorama import Fore, Style, init
from tqdm import tqdm

init(autoreset=True)

for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

if getattr(sys, "frozen", False):
    _ff = Path(sys.executable).resolve().parent / "ffmpeg"
    if _ff.is_dir():
        os.environ["PATH"] = str(_ff) + os.pathsep + os.environ.get("PATH", "")

SAMPLE_RATE = 16000
PAD_SECONDS = 0.8
VAD_MIN_SPEECH_MS = 120
CUT_QUIET_S = 0.12
CUT_MAX_LATE_S = 1.5
CUT_MAX_EARLY_S = 1.0
CUT_QUIET_OVER_FLOOR_DB = 12.0
MERGE_GAP_SECONDS = 1.0

GAP_MIN_SECONDS = 6.0
HIGHLIGHT_CLIP_SECONDS = 1.4
MAX_HIGHLIGHTS_PER_GAP = 3
GAP_SECONDS_PER_HIGHLIGHT = 8.0
HIGHLIGHT_MIN_SPACING = 2.0
GAP_EDGE_MARGIN = 0.4

MOTION_SCAN_WIDTH = 160
MOTION_SCAN_FPS = 4
MOTION_SCAN_WORKERS = 4

AUDIO_FX = True
TARGET_LUFS = -16.0
TARGET_PEAK_DB = -1.5
HP_FREQ = 45

RIDER = True
RIDER_TARGET_DBFS = -20.0
RIDER_MAX_BOOST_DB = 14.0
RIDER_MAX_CUT_DB = 8.0
RIDER_SMOOTH_S = 1.2
RIDER_SPEECH_FLOOR_DB = -48.0
RIDER_RATE = 1000
RIDER_JOIN_SMOOTH_S = 0.05
BREATHS = True
BREATH_RAMP_S = 0.04

GATE_THRESHOLD_DB = -50
COMPRESSOR = "acompressor=threshold=-18dB:ratio=2.5:attack=8:release=150:knee=6"
LIMITER_ATTACK_MS = 5
LIMITER_OVERSAMPLE = 4
AUDIO_RATE = 48000
AUDIO_BITRATE = "192k"
AUDIO_CHANNELS = None

MUSIC = False
CAPTIONS = False
CAPTION_FONT = "blocky"
CENSOR = True
MOJANGLES_PATH = Path(__file__).resolve().parent / "fonts" / "mojangles.otf"


VIDEO_FADE = True
FADE_IN_S = 0.75
FADE_OUT_S = 1.0
GPU_PRESET = "p1"
CQ = "15"
ENCODE_WORKERS = int(os.environ.get("AUTOEDITOR_WORKERS", "3"))
SEEK_MAX_INPUTS = 8
FPS = 0.0
JOIN_FADE_S = 0.004
TIGHTEN = True
PROFILE = True
CANCELLED = False


def _stage(name):
    if os.environ.get("AUTOEDITOR_GUI"):
        print(f"@@stage {name}", flush=True)


def _watch_cancel(path: Path):
    import _thread
    import time
    import psutil
    global CANCELLED
    while not path.exists():
        time.sleep(0.25)
    CANCELLED = True
    _thread.interrupt_main()
    me = psutil.Process()
    while True:
        for c in me.children(recursive=True):
            try:
                c.kill()
            except psutil.Error:
                pass
        time.sleep(0.2)


def _nudge():
    return 0.25 / FPS if FPS else 0.0


def snap_to_frames(segs, duration):
    if not FPS:
        return segs
    out = []
    for sg in segs:
        a = round(sg["start"] * FPS) / FPS
        b = min(round(sg["end"] * FPS), int(duration * FPS)) / FPS
        if b - a >= 1 / FPS:
            out.append({**sg, "start": a, "end": b})
    return out
HWACCEL = ["-hwaccel", "cuda"]
HWACCEL_GPU_FRAMES = ["-hwaccel", "cuda", "-hwaccel_output_format", "cuda"]


_caps = {}


def check_ffmpeg():
    try:
        filters = subprocess.run(["ffmpeg", "-hide_banner", "-filters"], check=True,
                                 capture_output=True, text=True, encoding="utf-8").stdout
        subprocess.run(["ffprobe", "-version"], check=True, capture_output=True)
    except Exception:
        print(f"{Fore.RED}🚨 ffmpeg / ffprobe not found. Please ensure they are in your system's PATH.")
        sys.exit(1)
    _caps["scale_cuda"] = " scale_cuda " in filters
    if _caps["scale_cuda"]:
        h = subprocess.run(["ffmpeg", "-hide_banner", "-h", "filter=scale_cuda"],
                           capture_output=True, text=True, encoding="utf-8").stdout
        _caps["scale_cuda_crop"] = "crop_w" in h
    else:
        _caps["scale_cuda_crop"] = False
    want = os.environ.get("AUTOEDITOR_ENCODER", "").lower()
    enc = "x264"
    if want in ("", "nvenc"):
        try:
            subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i",
                            "color=s=256x256:d=0.1", "-c:v", "h264_nvenc", "-f", "null", "-"],
                           check=True, capture_output=True, timeout=30)
            enc = "nvenc"
        except Exception:
            pass
    if enc != "nvenc":
        encs = subprocess.run(["ffmpeg", "-hide_banner", "-encoders"], capture_output=True,
                              text=True, encoding="utf-8").stdout
        if " libx264 " not in encs and " h264_videotoolbox " in encs:
            enc = "videotoolbox"
        HWACCEL.clear()
        HWACCEL_GPU_FRAMES.clear()
        _caps["scale_cuda"] = _caps["scale_cuda_crop"] = False
        tqdm.write(f"{Fore.YELLOW}⚠️ No NVENC here, encoding on the CPU ({enc}). Slower, same result.")
    _caps["enc"] = enc


def venc():
    e = _caps.get("enc", "nvenc")
    if e == "nvenc":
        return ["-c:v", "h264_nvenc", "-preset", GPU_PRESET, "-cq", CQ]
    if e == "videotoolbox":
        return ["-c:v", "h264_videotoolbox", "-b:v", "16M"]
    return ["-c:v", "libx264", "-preset", "veryfast", "-crf", "16"]


def ffprobe_info(path: Path) -> tuple[int, int, float, float]:
    cmd = [
        "ffprobe", "-v", "error", "-select_streams", "v:0",
        "-show_entries", "stream=width,height,r_frame_rate:format=duration",
        "-of", "json", str(path)
    ]
    try:
        data = json.loads(subprocess.check_output(cmd).decode())
        stream = data["streams"][0]
        W, H = int(stream["width"]), int(stream["height"])
        num, den = map(int, stream["r_frame_rate"].split("/"))
        fr = num / den
        duration = float(data["format"]["duration"])
    except Exception as e:
        print(f"{Fore.RED}❌ Could not read video properties for {path}. Error: {e}")
        sys.exit(1)
    if not W or not H or fr <= 0 or duration <= 0:
        print(f"{Fore.RED}❌ Invalid video properties for {path}. Aborting.")
        sys.exit(1)
    return W, H, fr, duration


def _run_ffmpeg(cmd: list, on_time=None, cwd=None) -> str:
    cmd = [cmd[0], "-progress", "pipe:1", "-nostats", *cmd[1:]]
    time_us_re = re.compile(r"out_time_us=(\d+)")
    time_ms_re = re.compile(r"out_time_ms=(\d+)")

    err = []
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            universal_newlines=True, encoding="utf-8",
                            cwd=str(cwd) if cwd else None)

    def _drain():
        for line in proc.stderr:
            err.append(line)

    t = threading.Thread(target=_drain, daemon=True)
    t.start()

    for line in proc.stdout:
        if on_time is None:
            continue
        m = time_us_re.search(line)
        cur = None
        if m:
            cur = int(m.group(1)) / 1_000_000.0
        else:
            m = time_ms_re.search(line)
            if m:
                cur = int(m.group(1)) / 1_000_000.0
        if cur is not None:
            on_time(cur)

    proc.wait()
    t.join()
    stderr_output = "".join(err)
    if proc.returncode != 0:
        raise subprocess.CalledProcessError(proc.returncode, cmd, output=None, stderr=stderr_output)
    return stderr_output


class SharedProgress:

    def __init__(self, desc: str, total_seconds: float):
        self.lock = threading.Lock()
        self.seen = {}
        self.total = max(total_seconds, 0.001)
        self.done_seconds = 0.0
        self.bar = tqdm(total=100, desc=desc, ncols=90, colour="cyan",
                        bar_format="{l_bar}" + Fore.CYAN + "{bar}" + Style.RESET_ALL + "{r_bar}")

    def reporter(self, key):
        def on_time(cur):
            with self.lock:
                prev = self.seen.get(key, 0.0)
                if cur <= prev:
                    return
                self.seen[key] = cur
                self.done_seconds += cur - prev
                pct = min(self.done_seconds / self.total * 100, 100)
                self.bar.n = int(pct)
                self.bar.refresh()
        return on_time

    def finish(self):
        self.bar.n = 100
        self.bar.refresh()
        self.bar.close()


MIN_CROP_RATIO = 0.5
MIN_BORDER_PIXELS = 4


def detect_crop_dimensions(video_path: Path, W: int, H: int, duration: float,
                           position: int = 0) -> str | None:
    crop_re = re.compile(r"crop=(\d+):(\d+):(\d+):(\d+)")
    offsets = [duration * f for f in (0.10, 0.35, 0.60, 0.85)]

    def probe(off):
        cmd = [
            "ffmpeg", "-hide_banner", *HWACCEL, "-ss", f"{off:.2f}", "-i", str(video_path),
            "-t", "2",
            "-vf", "cropdetect=round=2:reset=0",
            "-f", "null", "-"
        ]
        try:
            result = subprocess.run(cmd, capture_output=True, text=True,
                                    encoding="utf-8", timeout=60)
            matches = crop_re.findall(result.stderr)
            if matches:
                return tuple(int(v) for v in matches[-1])
        except Exception as e:
            tqdm.write(f"{Fore.YELLOW}⚠️ Crop probe at {off:.0f}s failed: {e}")
        return None

    x0, y0, x1, y1 = W, H, 0, 0
    found_any = False

    with tqdm(total=len(offsets), desc="🔎 Border Detect", ncols=90, colour="blue",
              position=position, leave=True, bar_format="{l_bar}{bar}{r_bar}") as pbar:
        with ThreadPoolExecutor(max_workers=len(offsets)) as pool:
            for res in pool.map(probe, offsets):
                if res:
                    cw, ch, cx, cy = res
                    x0, y0 = min(x0, cx), min(y0, cy)
                    x1, y1 = max(x1, cx + cw), max(y1, cy + ch)
                    found_any = True
                pbar.update(1)

    if not found_any:
        tqdm.write(f"{Fore.GREEN}✅ No black borders detected.")
        return None

    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(W, x1), min(H, y1)
    cw, ch = (x1 - x0) & ~1, (y1 - y0) & ~1

    if cw <= 0 or ch <= 0 or cw < W * MIN_CROP_RATIO or ch < H * MIN_CROP_RATIO:
        tqdm.write(f"{Fore.YELLOW}⚠️ Ignoring implausible crop {cw}x{ch} from {W}x{H} "
                   f"(likely a dark scene, not a border). Using the full frame.")
        return None

    if (W - cw) < MIN_BORDER_PIXELS and (H - ch) < MIN_BORDER_PIXELS:
        tqdm.write(f"{Fore.GREEN}✅ Video is full frame (no borders).")
        return None

    final_crop = f"{cw}:{ch}:{x0}:{y0}"
    tqdm.write(f"{Fore.GREEN}✅ Detected crop: {final_crop} (from {W}x{H})")
    return final_crop


def extract_audio_pcm(video_path: Path, duration: float, position: int = 0) -> np.ndarray:
    cmd = [
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-i", str(video_path),
        "-vn", "-ar", str(SAMPLE_RATE), "-ac", "1", "-f", "s16le", "pipe:1"
    ]
    expected = max(int(duration * SAMPLE_RATE * 2), 1)
    err = []
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)

    def _drain():
        for line in proc.stderr:
            err.append(line.decode("utf-8", "replace"))

    t = threading.Thread(target=_drain, daemon=True)
    t.start()

    buf = bytearray()
    with tqdm(total=100, desc="🎧 Audio Extract", ncols=90, colour="cyan", position=position,
              leave=True,
              bar_format="{l_bar}" + Fore.CYAN + "{bar}" + Style.RESET_ALL + "{r_bar}") as pbar:
        while True:
            chunk = proc.stdout.read(1 << 20)
            if not chunk:
                break
            buf.extend(chunk)
            pbar.n = min(int(len(buf) / expected * 100), 100)
            pbar.refresh()
        proc.wait()
        t.join()
        pbar.n = 100
        pbar.refresh()

    if proc.returncode != 0:
        raise subprocess.CalledProcessError(proc.returncode, cmd, stderr="".join(err))
    pcm = np.frombuffer(bytes(buf), dtype="<i2")
    return pcm.astype(np.float32) / 32768.0


def scan_visual_motion(video_path: Path, W: int, H: int, gaps: list[tuple[float, float]],
                       meta_prefix: Path, tmp_files: list) -> list[tuple[float, float]]:
    if not gaps:
        return []

    sh = max(2, int(round(H * MOTION_SCAN_WIDTH / W)) & ~1)

    def scan_one(idx_gap):
        i, (gs, ge) = idx_gap
        meta = meta_prefix.with_name(f"_ae_motion_{i}.txt")
        tmp_files.append(meta)
        if _caps.get("scale_cuda"):
            accel = HWACCEL_GPU_FRAMES
            chain = f"scale_cuda={MOTION_SCAN_WIDTH}:{sh},hwdownload,format=nv12,"
        else:
            accel = HWACCEL
            chain = f"scale={MOTION_SCAN_WIDTH}:-2,"
        fg = (f"{chain}fps={MOTION_SCAN_FPS},select='gte(scene,0)',"
              f"metadata=print:file={meta.name}")
        cmd = [
            "ffmpeg", "-hide_banner", "-loglevel", "error", *accel,
            "-ss", f"{gs:.3f}", "-t", f"{ge - gs:.3f}", "-i", str(video_path.resolve()),
            "-vf", fg, "-an", "-f", "null", "-"
        ]
        try:
            _run_ffmpeg(cmd, cwd=meta.parent)
        except Exception as e:
            tqdm.write(f"{Fore.YELLOW}⚠️ Motion scan of gap at {gs:.0f}s failed: {_short_err(e)}")
            return []
        try:
            text = meta.read_text(encoding="utf-8", errors="replace")
        except Exception:
            return []
        return parse_motion_meta(text, offset=gs)

    out = []
    with tqdm(total=len(gaps), desc="🎥 Motion Scan", ncols=90, colour="magenta",
              bar_format="{l_bar}{bar}{r_bar}") as pbar:
        with ThreadPoolExecutor(max_workers=min(MOTION_SCAN_WORKERS, len(gaps))) as pool:
            for res in pool.map(scan_one, list(enumerate(gaps))):
                out.extend(res)
                pbar.update(1)

    out.sort()
    if not out:
        tqdm.write(f"{Fore.YELLOW}⚠️ No motion data captured; silent gaps will be cut as usual.")
    else:
        tqdm.write(f"{Fore.GREEN}✅ Motion scan: {len(out)} samples across {len(gaps)} gaps.")
    return out


def parse_motion_meta(text: str, offset: float = 0.0) -> list[tuple[float, float]]:
    time_re = re.compile(r"pts_time:\s*(-?[\d.]+)")
    score_re = re.compile(r"lavfi\.scene_score=\s*([\d.]+)")
    samples, pending_t = [], None
    for line in text.splitlines():
        m = time_re.search(line)
        if m:
            try:
                pending_t = float(m.group(1))
            except ValueError:
                pending_t = None
            continue
        m = score_re.search(line)
        if m and pending_t is not None:
            try:
                samples.append((offset + pending_t, float(m.group(1))))
            except ValueError:
                pass
            pending_t = None
    return samples


def _window_scorer(samples):
    times = [t for t, _ in samples]
    pre = [0.0]
    for _, sc in samples:
        pre.append(pre[-1] + sc)

    def score(start, end):
        lo = bisect_left(times, start)
        hi = bisect_left(times, end)
        return pre[hi] - pre[lo]

    return score


def pick_gap_highlights(keep_segments, motion_samples, total_duration: float):
    if not keep_segments:
        return []

    clip = HIGHLIGHT_CLIP_SECONDS
    highlights = []
    score_window = _window_scorer(motion_samples) if motion_samples else None

    for gap_start, gap_end in silence_gaps(keep_segments, total_duration):
        if gap_end >= total_duration - 1e-6:
            continue
        start = gap_start + GAP_EDGE_MARGIN
        end = gap_end - GAP_EDGE_MARGIN
        if (gap_end - gap_start) < GAP_MIN_SECONDS or (end - start) < clip:
            continue

        n_wanted = min(
            MAX_HIGHLIGHTS_PER_GAP,
            max(1, int((gap_end - gap_start) // GAP_SECONDS_PER_HIGHLIGHT)),
        )

        step = max(clip / 2.0, 0.25)
        candidates = []
        t = start
        while t + clip <= end + 1e-6:
            candidates.append(t)
            t += step
        if not candidates:
            continue

        if score_window:
            scored = sorted(
                ((score_window(c, c + clip), c) for c in candidates),
                key=lambda x: (-x[0], x[1]),
            )
            chosen = []
            for score, c in scored:
                if len(chosen) >= n_wanted:
                    break
                if score <= 0 and chosen:
                    break
                if all(abs(c - other) >= HIGHLIGHT_MIN_SPACING for other in chosen):
                    chosen.append(c)
        else:
            span = max(end - clip - start, 0.0)
            chosen = [start + span * (i + 1) / (n_wanted + 1) for i in range(n_wanted)]

        for c in sorted(chosen):
            highlights.append({"start": c, "end": min(c + clip, gap_end)})

    if highlights:
        kept = sum(h["end"] - h["start"] for h in highlights)
        tqdm.write(f"{Fore.GREEN}✅ Keeping {len(highlights)} eventful clips from silent gaps "
                   f"({kept:.1f}s total).")
    return highlights


def silence_gaps(keep_segments, total_duration: float) -> list[tuple[float, float]]:
    if not keep_segments:
        return []
    bounds = [(0.0, keep_segments[0]["start"])]
    for a, b in zip(keep_segments, keep_segments[1:]):
        bounds.append((a["end"], b["start"]))
    bounds.append((keep_segments[-1]["end"], total_duration))
    return [(s, e) for s, e in bounds if e > s]


def settle_cuts(segments, wav, sr: int, total: float):
    hop = sr // 100
    n = len(wav) // hop
    if n < 10 or not segments:
        return segments
    db = 20 * np.log10(np.sqrt((wav[:n * hop].reshape(n, hop).astype(np.float64) ** 2)
                               .mean(axis=1)) + 1e-9)
    floor = float(np.percentile(db, 10))
    loud = db > floor + CUT_QUIET_OVER_FLOOR_DB
    need = max(1, int(CUT_QUIET_S * 100))
    fwd = np.zeros(n + 1, dtype=np.int32)
    for i in range(n - 1, -1, -1):
        fwd[i] = 0 if loud[i] else fwd[i + 1] + 1
    back = np.zeros(n + 1, dtype=np.int32)
    for i in range(n):
        back[i + 1] = 0 if loud[i] else back[i] + 1

    def settle_end(t):
        i = int(t * 100)
        for j in range(i, min(n, i + int(CUT_MAX_LATE_S * 100))):
            if fwd[j] >= need:
                return j / 100 + 0.03
        return t

    def settle_start(t):
        i = int(t * 100)
        for j in range(i, max(0, i - int(CUT_MAX_EARLY_S * 100)), -1):
            if back[j] >= need:
                return max(0.0, j / 100 - 0.03)
        return t

    out = [{"start": settle_start(s["start"]), "end": min(total, settle_end(s["end"]))}
           for s in segments]
    return merge_segments(out)


def merge_segments(segments):
    ordered = sorted(segments, key=lambda s: s["start"])
    out = []
    for s in ordered:
        if out and s["start"] <= out[-1]["end"]:
            out[-1]["end"] = max(out[-1]["end"], s["end"])
        else:
            out.append({"start": s["start"], "end": s["end"]})
    return out


def load_vad():
    try:
        from silero_vad import load_silero_vad, get_speech_timestamps as gst
        return load_silero_vad(), gst
    except Exception:
        pass

    cached = Path(torch.hub.get_dir()) / "snakers4_silero-vad_master"
    if cached.exists():
        model, utils = torch.hub.load(repo_or_dir=str(cached), model="silero_vad",
                                      source="local", trust_repo=True)
        return model, utils[0]

    model, utils = torch.hub.load(repo_or_dir="snakers4/silero-vad", model="silero_vad",
                                  trust_repo=True, force_reload=False)
    return model, utils[0]


def get_speech_timestamps(wav_np: np.ndarray, model, get_ts_func):
    wav = torch.from_numpy(np.ascontiguousarray(wav_np))
    if torch.cuda.is_available():
        wav = wav.to("cuda")

    with tqdm(total=1, desc="🗣️  Voice Detect", ncols=90, colour="yellow") as pbar:
        speech_timestamps = get_ts_func(wav, model, sampling_rate=SAMPLE_RATE,
                                        min_speech_duration_ms=VAD_MIN_SPEECH_MS)
        pbar.update(1)

    return [{"start": t["start"] / SAMPLE_RATE, "end": t["end"] / SAMPLE_RATE}
            for t in speech_timestamps]


def process_timestamps(ts, pad: float, merge_gap: float):
    if not ts:
        return []
    padded = [{"start": max(0, t["start"] - pad), "end": t["end"] + pad} for t in ts]
    out, s, e = [], padded[0]["start"], padded[0]["end"]
    for nxt in padded[1:]:
        if nxt["start"] <= e + merge_gap:
            e = max(e, nxt["end"])
        else:
            out.append({"start": s, "end": e})
            s, e = nxt["start"], nxt["end"]
    out.append({"start": s, "end": e})
    return out


def split_into_chunks(segments, n_chunks: int):
    n_chunks = max(1, min(n_chunks, len(segments)))
    if n_chunks == 1:
        return [segments]
    total = sum(s["end"] - s["start"] for s in segments)
    target = total / n_chunks
    chunks, cur, cur_len, placed = [], [], 0.0, 0
    for seg in segments:
        cur.append(seg)
        cur_len += seg["end"] - seg["start"]
        remaining = len(segments) - placed - len(cur)
        if (cur_len >= target and len(chunks) < n_chunks - 1
                and remaining >= (n_chunks - len(chunks) - 1)):
            chunks.append(cur)
            placed += len(cur)
            cur, cur_len = [], 0.0
    if cur:
        chunks.append(cur)
    return chunks


def probe_keyframe_interval(path: Path, duration: float) -> float:
    span = min(60.0, max(duration, 1.0))
    cmd = [
        "ffprobe", "-v", "error", "-select_streams", "v:0",
        "-show_entries", "packet=pts_time,flags",
        "-read_intervals", f"%+{span:.0f}", "-of", "csv=p=0", str(path)
    ]
    try:
        out = subprocess.check_output(cmd, timeout=60).decode()
    except Exception:
        return 2.0
    ks = []
    for line in out.splitlines():
        bits = line.split(",")
        if len(bits) >= 2 and "K" in bits[-1]:
            try:
                ks.append(float(bits[0]))
            except ValueError:
                pass
    if len(ks) < 2:
        return span
    gaps = [b - a for a, b in zip(ks, ks[1:]) if b > a]
    return (sum(gaps) / len(gaps)) if gaps else span


def build_segment_inputs(inp: Path, segs, gpu_frames: bool) -> list:
    accel = HWACCEL_GPU_FRAMES if gpu_frames else HWACCEL
    args = []
    for seg in segs:
        args += [*accel, "-ss", f"{seg['start'] - _nudge():.6f}",
                 "-t", f"{seg['end'] - seg['start']:.6f}", "-i", str(inp)]
    return args


def build_segment_video_graph(segs, crop_params: str | None, gpu_frames: bool) -> tuple[str, str]:
    parts, labels = [], []
    for i, _ in enumerate(segs):
        chain = []
        if crop_params:
            cw, ch, cx, cy = crop_params.split(":")
            if gpu_frames and _caps.get("scale_cuda_crop"):
                chain.append(f"scale_cuda=w={cw}:h={ch}:crop_x={cx}:crop_y={cy}"
                             f":crop_w={cw}:crop_h={ch}")
            else:
                chain.append(f"crop={crop_params}")
        chain.append("setpts=PTS-STARTPTS")
        parts.append(f"[{i}:v]" + ",".join(chain) + f"[v{i}]")
        labels.append(f"[v{i}]")
    parts.append(f"{''.join(labels)}concat=n={len(segs)}:v=1:a=0[vout]")
    return ";".join(parts), "[vout]"


def build_range_video_graph(segs, t0: float, crop_params: str | None,
                            gpu_frames: bool) -> tuple[str, str]:
    n = len(segs)
    parts = []
    src = "[0:v]"
    if crop_params:
        if gpu_frames and _caps.get("scale_cuda_crop"):
            cw, ch, cx, cy = crop_params.split(":")
            parts.append(f"[0:v]scale_cuda=w={cw}:h={ch}:crop_x={cx}:crop_y={cy}"
                         f":crop_w={cw}:crop_h={ch}[vc]")
        else:
            parts.append(f"[0:v]crop={crop_params}[vc]")
        src = "[vc]"
    parts.append(f"{src}split={n}" + "".join(f"[s{i}]" for i in range(n)))
    for i, seg in enumerate(segs):
        parts.append(f"[s{i}]trim=start={seg['start'] - t0:.6f}:end={seg['end'] - t0:.6f},"
                     f"setpts=PTS-STARTPTS[v{i}]")
    parts.append("".join(f"[v{i}]" for i in range(n)) + f"concat=n={n}:v=1:a=0[vout]")
    return ";".join(parts), "[vout]"


def build_voice_chain_pre() -> str:
    return f"highpass=f={HP_FREQ}:poles=2"


def build_voice_chain_post() -> str:
    parts = []
    if GATE_THRESHOLD_DB is not None:
        parts.append(f"agate=threshold={GATE_THRESHOLD_DB}dB:ratio=4"
                     f":attack=10:release=250:knee=6")
    parts.append(COMPRESSOR)
    return ",".join(parts)


def build_voice_chain() -> str:
    return f"{build_voice_chain_pre()},{build_voice_chain_post()}"


def build_limiter() -> str:
    hi = AUDIO_RATE * LIMITER_OVERSAMPLE
    skew = round(LIMITER_ATTACK_MS * AUDIO_RATE / 1000)
    return (f"aresample={hi}"
            f",alimiter=limit={TARGET_PEAK_DB}dB:attack={LIMITER_ATTACK_MS}"
            f":release=50:level=disabled"
            f",aresample={AUDIO_RATE}"
            f",atrim=start_sample={skew},asetpts=PTS-STARTPTS")


def gain_curve(wav, sr: int) -> np.ndarray:
    step = max(1, sr // RIDER_RATE)
    win = max(1, int(0.4 * sr))
    n = max(1, len(wav) // step)
    pad = np.pad(wav.astype(np.float64), (win // 2, win // 2))
    c = np.concatenate(([0.0], np.cumsum(pad ** 2)))
    idx = np.minimum(np.arange(n) * step, len(c) - win - 1)
    rms = np.sqrt(np.maximum((c[idx + win] - c[idx]) / win, 1e-20))
    lvl = 20 * np.log10(np.maximum(rms, 1e-12))

    want = np.clip(RIDER_TARGET_DBFS - lvl, -RIDER_MAX_CUT_DB, RIDER_MAX_BOOST_DB)
    speech = lvl > RIDER_SPEECH_FLOOR_DB
    if not speech.any():
        return np.zeros(n, dtype=np.float32)
    g = want.copy()
    last = float(want[speech][0])
    for i in range(n):
        if speech[i]:
            last = float(want[i])
        else:
            g[i] = last
    return _smooth(g, RIDER_SMOOTH_S, RIDER_RATE).astype(np.float32)


def _smooth(x, seconds: float, rate: int):
    k = max(1, int(seconds * rate))
    if k < 2:
        return x
    kern = np.hanning(k)
    kern /= kern.sum()
    return np.convolve(np.pad(x, (k, k), mode="edge"), kern, mode="same")[k:k + len(x)]


def breath_dips(n: int, dips) -> np.ndarray:
    d = np.zeros(n, dtype=np.float64)
    for a, b, db in dips:
        d[max(0, int(a * RIDER_RATE)):min(n, int(b * RIDER_RATE))] = db
    return _smooth(d, BREATH_RAMP_S, RIDER_RATE) if len(dips) else d


def rider_envelope(wav, sr: int, keep_segments, dips=()) -> np.ndarray:
    src = gain_curve(wav, sr) if RIDER else np.zeros(max(1, len(wav) // max(1, sr // RIDER_RATE)), np.float32)
    if len(dips):
        src = (src - breath_dips(len(src), dips)).astype(np.float32)
    out = []
    for seg in keep_segments:
        a = int(seg["start"] * RIDER_RATE)
        b = int(seg["end"] * RIDER_RATE)
        a, b = max(0, min(a, len(src))), max(0, min(b, len(src)))
        piece = src[a:b] if b > a else np.zeros(0, dtype=np.float32)
        want = int(round((seg["end"] - seg["start"]) * RIDER_RATE))
        if len(piece) < want:
            padv = piece[-1] if len(piece) else 0.0
            piece = np.concatenate([piece, np.full(want - len(piece), padv, np.float32)])
        out.append(piece[:want])
    env_db = np.concatenate(out) if out else np.zeros(0, dtype=np.float32)
    env_db = _smooth(env_db, RIDER_JOIN_SMOOTH_S, RIDER_RATE)
    return (10.0 ** (env_db / 20.0)).astype(np.float32)


def build_cut_audio_graph(keep_segments, tail: str = "", out_label: str = "[aout]") -> str:
    n = len(keep_segments)
    parts = [f"[0:a]asplit={n}" + "".join(f"[a{i}]" for i in range(n))]
    for i, seg in enumerate(keep_segments):
        d = seg["end"] - seg["start"]
        fi = min(seg.get("fi") or JOIN_FADE_S, d / 4)
        fo = min(seg.get("fo") or JOIN_FADE_S, d / 4)
        parts.append(f"[a{i}]atrim=start={seg['start']:.6f}:end={seg['end']:.6f},"
                     f"asetpts=PTS-STARTPTS,afade=t=in:d={fi:.4f},"
                     f"afade=t=out:st={d - fo:.6f}:d={fo:.4f}[t{i}]")
    cat = "".join(f"[t{i}]" for i in range(n)) + f"concat=n={n}:v=0:a=1"
    parts.append(cat + ("[acut]" if tail else out_label))
    if tail:
        parts.append(f"[acut]{tail}{out_label}")
    return ";".join(parts)


def build_audio_job(inp: Path, keep_segments, rider_path: Path | None,
                    music_path: Path | None, measuring: bool,
                    measured: dict | None = None) -> tuple[list, str]:
    inputs = ["-i", str(inp)]
    idx = 1
    rider_idx = music_idx = None
    if rider_path:
        inputs += ["-f", "f32le", "-ar", str(RIDER_RATE), "-ac", "1", "-i", str(rider_path)]
        rider_idx = idx
        idx += 1
    if music_path and not measuring:
        inputs += ["-i", str(music_path)]
        music_idx = idx
        idx += 1

    parts = [build_cut_audio_graph(keep_segments, out_label="[acut]")]
    node = "[acut]"

    if AUDIO_FX:
        parts.append(f"{node}{build_voice_chain_pre()}[vpre]")
        node = "[vpre]"
        if rider_idx is not None:
            parts.append(f"[{rider_idx}:a]aresample={AUDIO_RATE}[renv]")
            parts.append(f"{node}[renv]amultiply[vrid]")
            node = "[vrid]"
        parts.append(f"{node}{build_voice_chain_post()}[vpost]")
        node = "[vpost]"

    if measuring:
        parts.append(f"{node}loudnorm=I={TARGET_LUFS}:TP={TARGET_PEAK_DB}"
                     f":LRA=11:print_format=json[aout]")
        return inputs, ";".join(parts)

    if AUDIO_FX:
        norm = f"loudnorm=I={TARGET_LUFS}:TP={TARGET_PEAK_DB}:LRA=11"
        if measured:
            norm += (f":linear=true:measured_I={measured['input_i']}"
                     f":measured_TP={measured['input_tp']}"
                     f":measured_LRA={measured['input_lra']}"
                     f":measured_thresh={measured['input_thresh']}"
                     f":offset={measured['target_offset']}")
        parts.append(f"{node}{norm}[vnorm]")
        node = "[vnorm]"

    if music_idx is not None:
        parts.append(f"{node}aformat=channel_layouts=stereo[vst]")
        node = "[vst]"
        parts.append(f"[{music_idx}:a]aresample={AUDIO_RATE},"
                     f"aformat=channel_layouts=stereo[mus]")
        parts.append(f"{node}[mus]amix=inputs=2:normalize=0:duration=longest[mixed]")
        node = "[mixed]"

    if AUDIO_FX or music_idx is not None:
        parts.append(f"{node}{build_limiter()}[aout]")
    else:
        parts.append(f"{node}anull[aout]")
    return inputs, ";".join(parts)


def measure_loudness(inp: Path, keep_segments, rider_path: Path | None,
                     script: Path) -> dict | None:
    inputs, graph = build_audio_job(inp, keep_segments, rider_path, None, measuring=True)
    script.write_text(graph, encoding="utf-8")
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "info", *inputs,
           "-filter_complex_script", str(script), "-map", "[aout]", "-f", "null", "-"]
    try:
        err = _run_ffmpeg(cmd)
    except Exception as e:
        tqdm.write(f"{Fore.YELLOW}⚠️ Loudness measure failed ({_short_err(e)}); "
                   f"falling back to single-pass normalization.")
        return None
    finally:
        script.unlink(missing_ok=True)
    brace = err.rfind("{")
    if brace < 0:
        return None
    try:
        return json.loads(err[brace:])
    except Exception:
        return None


def render_audio(inp: Path, keep_segments, out_path: Path, script_dir: Path, stem: str,
                 music_path: Path | None = None, rider_path: Path | None = None):
    script = script_dir / f"{stem}_afilter.txt"
    measured = measure_loudness(inp, keep_segments, rider_path, script) if AUDIO_FX else None
    inputs, graph = build_audio_job(inp, keep_segments, rider_path, music_path,
                                    measuring=False, measured=measured)
    script.write_text(graph, encoding="utf-8")
    ch = ["-ac", str(AUDIO_CHANNELS)] if AUDIO_CHANNELS else []
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", *inputs,
           "-filter_complex_script", str(script), "-map", "[aout]",
           "-ar", str(AUDIO_RATE), *ch, "-c:a", "aac", "-b:a", AUDIO_BITRATE,
           str(out_path), "-y"]
    try:
        _run_ffmpeg(cmd)
    finally:
        script.unlink(missing_ok=True)


def encode_video_chunks(inp: Path, chunks, crop_params: str | None, work_dir: Path,
                        stem: str, gpu_frames_all: bool, strategy: str,
                        progress: SharedProgress, tmp_files: list,
                        caps_path: Path | None = None, workers: int = 0) -> list[Path]:
    jobs, outs = [], []
    for i, segs in enumerate(chunks):
        chunk_out = work_dir / f"{stem}_chunk{i}.mkv"
        script = work_dir / f"{stem}_chunk{i}.filter.txt"
        tmp_files += [chunk_out, script]
        outs.append(chunk_out)
        jobs.append((i, segs, chunk_out, script))

    def run_chunk(job):
        i, segs, chunk_out, script = job
        fade_in = VIDEO_FADE and i == 0
        fade_out = VIDEO_FADE and i == len(jobs) - 1
        gpu_frames = gpu_frames_all and not (fade_in or fade_out or caps_path)
        if strategy == "range":
            t0, t1 = segs[0]["start"], segs[-1]["end"]
            graph, label = build_range_video_graph(segs, t0, crop_params, gpu_frames)
            accel = HWACCEL_GPU_FRAMES if gpu_frames else HWACCEL
            inputs = [*accel, "-ss", f"{t0 - _nudge():.6f}", "-t", f"{t1 - t0:.6f}", "-i", str(inp)]
        else:
            graph, label = build_segment_video_graph(segs, crop_params, gpu_frames)
            inputs = build_segment_inputs(inp, segs, gpu_frames)
        dur = sum(s["end"] - s["start"] for s in segs)
        fades = []
        if fade_in and dur > FADE_IN_S * 2:
            fades.append(f"fade=t=in:st=0:d={FADE_IN_S}")
        if fade_out and dur > FADE_OUT_S * 2:
            fades.append(f"fade=t=out:st={dur - FADE_OUT_S:.3f}:d={FADE_OUT_S}")
        if caps_path:
            import captions
            local = caps_path.parent / f"chunk{i}.ass"
            tmp_files.append(local)
            captions.shift_ass(caps_path, local, offsets[i])
            fades.insert(0, f"ass=filename={local.name}:fontsdir=.")
        if fades:
            graph += f";{label}{','.join(fades)}[vfade]"
            label = "[vfade]"
        script.write_text(graph, encoding="utf-8")
        cmd = [
            "ffmpeg", "-hide_banner", "-loglevel", "error", *inputs,
            "-filter_complex_script", str(script),
            "-map", label,
            *venc(), "-pix_fmt", "yuv420p",
            "-an", str(chunk_out), "-y"
        ]
        _run_ffmpeg(cmd, progress.reporter(i), cwd=caps_path.parent if caps_path else None)

    offsets, acc = [], 0.0
    for segs in chunks:
        offsets.append(acc)
        acc += sum(x["end"] - x["start"] for x in segs)

    with ThreadPoolExecutor(max_workers=workers or len(jobs)) as pool:
        list(pool.map(run_chunk, jobs))
    return outs


def pick_strategy(keep_segments, kept_total: float, duration: float, gop: float) -> str:
    n = len(keep_segments)
    seek_cost = kept_total + n * gop / 2.0
    return "seek" if seek_cost < duration * 0.9 else "range"


def stitch(chunk_paths: list[Path], audio_path: Path, out_path: Path, work_dir: Path,
           stem: str, tmp_files: list):
    listing = work_dir / f"{stem}_concat.txt"
    tmp_files.append(listing)
    listing.write_text("".join(f"file '{p.as_posix()}'\n" for p in chunk_paths),
                       encoding="utf-8")
    cmd = [
        "ffmpeg", "-hide_banner", "-loglevel", "error",
        "-f", "concat", "-safe", "0", "-i", str(listing),
        "-i", str(audio_path),
        "-map", "0:v:0", "-map", "1:a:0",
        "-c", "copy", "-movflags", "+faststart",
        str(out_path), "-y"
    ]
    _run_ffmpeg(cmd)


def video_mood(inp: Path, keep_segments, hz: int = 1) -> np.ndarray | None:
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-skip_frame", "nokey",
           "-i", str(inp), "-vf", f"fps={hz},scale=32:18:flags=area", "-an",
           "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"]
    try:
        raw = subprocess.run(cmd, capture_output=True, timeout=900).stdout
    except Exception:
        return None
    px = 32 * 18
    nf = len(raw) // (px * 3)
    if nf == 0:
        return None
    fr = np.frombuffer(raw[:nf * px * 3], np.uint8).reshape(nf, px, 3).astype(np.float32) / 255.0
    lum = fr @ np.float32([0.2126, 0.7152, 0.0722])
    bright = lum.mean(axis=1)
    cut = np.percentile(lum, 80, axis=1)[:, None]
    lit = lum >= cut
    rsum = (fr[:, :, 0] * lit).sum(axis=1)
    bsum = (fr[:, :, 2] * lit).sum(axis=1)
    tot = (fr.sum(axis=2) * lit).sum(axis=1) + 1e-3
    warm = (rsum - bsum) / tot
    band = np.percentile(lum.reshape(nf, 18, 32)[:, 14:, 5:27].reshape(nf, -1), 90, axis=1)
    src = np.stack([bright, warm, band], axis=1)
    out = []
    for seg in keep_segments:
        a = int(seg["start"] * hz)
        b = max(a + 1, int(seg["end"] * hz))
        out.append(src[min(a, nf - 1):min(b, nf)] if a < nf else src[-1:])
    return np.concatenate(out) if out else None


def voice_level(wav, sr: int, keep_segments, hz: int = 10) -> np.ndarray:
    step = sr // hz
    n = len(wav) // step
    db = 20 * np.log10(np.sqrt((wav[:n * step].reshape(n, step).astype(np.float64) ** 2)
                               .mean(axis=1)) + 1e-9)
    out = [db[int(s["start"] * hz):int(s["end"] * hz)] for s in keep_segments]
    return np.concatenate(out) if out else np.zeros(0)


def make_score(inp: Path, keep_segments, voice_segments, kept_total: float,
               work_dir: Path, stem: str, tmp_files: list, wav=None,
               mood=None) -> Path | None:
    if not MUSIC:
        return None
    try:
        import music
        path = work_dir / f"{stem}_score.wav"
        tmp_files.append(path)
        seed = music.seed_for(inp.name, kept_total)
        lvl = voice_level(wav, SAMPLE_RATE, keep_segments) if wav is not None else None
        music.write_score(path, keep_segments, voice_segments, kept_total, seed, verbose=True,
                          voice_db=lvl, mood=mood)
        tqdm.write(f"{Fore.GREEN}✅ Scored {kept_total:.1f}s (seed {seed % 100000}).")
        return path
    except Exception as e:
        tqdm.write(f"{Fore.YELLOW}⚠️ Score failed ({e}); carrying on without music.")
        return None


def make_rider(wav, sr: int, keep_segments, work_dir: Path, stem: str,
               tmp_files: list, dips=()) -> Path | None:
    if not (AUDIO_FX and (RIDER or len(dips))):
        return None
    try:
        env = rider_envelope(wav, sr, keep_segments, dips)
        if len(env) == 0:
            return None
        path = work_dir / f"{stem}_rider.f32"
        tmp_files.append(path)
        env.astype("<f4").tofile(path)
        gdb = 20 * np.log10(np.maximum(env, 1e-6))
        if RIDER:
            tqdm.write(f"{Fore.GREEN}✅ Level rider: {gdb.min():+.1f} to {gdb.max():+.1f} dB.")
        return path
    except Exception as e:
        tqdm.write(f"{Fore.YELLOW}⚠️ Rider failed ({e}); levelling with the "
                   f"compressor alone.")
        return None


def speech_probs(wav, model) -> np.ndarray | None:
    try:
        x = torch.from_numpy(np.ascontiguousarray(wav, dtype=np.float32))
        dev = next(model.parameters()).device if hasattr(model, "parameters") else None
        if dev is not None:
            x = x.to(dev)
        with torch.no_grad():
            return model.audio_forward(x, SAMPLE_RATE).squeeze(0).float().cpu().numpy()
    except Exception as e:
        tqdm.write(f"{Fore.YELLOW}⚠️ No speech track for tightening ({e}); going on level alone.")
        return None


def hear(wav, speech=None):
    import captions
    try:
        from faster_whisper.utils import download_model
        download_model(captions.WHISPER_MODEL, local_files_only=True)
    except Exception:
        _stage("model")
        print("⬇️  Downloading the speech model (first run only, about 1.6 GB)...", flush=True)
        try:
            download_model(captions.WHISPER_MODEL)
        except Exception as e:
            tqdm.write(f"{Fore.YELLOW}⚠️ Model download failed ({e}), trying anyway.")
        _stage("words")
    print("💬 Transcribing...")
    words = captions.transcribe(wav, SAMPLE_RATE, raw=True)
    if captions.transcribe.fixed:
        tqdm.write(f"{Fore.CYAN}🔁 Re-heard {captions.transcribe.fixed} mumbled bits.")
    if captions.transcribe.added:
        tqdm.write(f"{Fore.CYAN}👂 Caught {captions.transcribe.added} more uh's.")
    import pacing
    return pacing.with_hidden(captions.tighten(words, wav, SAMPLE_RATE), wav, SAMPLE_RATE, speech)


def tighten_pacing(keep_segments, words, wav, speech=None):
    import pacing, captions
    cuts = pacing.plan(keep_segments, words, wav, SAMPLE_RATE, speech, listen=captions.listen)
    ok, fixed, dropped = pacing.plan.checked
    if ok or fixed or dropped:
        tqdm.write(f"{Fore.CYAN}🎧 Checked the uh cuts by ear: {ok} good, {fixed} moved, "
                   f"{dropped} dropped (would've taken a word).")
    if not cuts:
        return keep_segments
    out = pacing.apply(keep_segments, cuts)
    tqdm.write(f"{Fore.CYAN}🪡 Tightened: {len(cuts)} trims, "
               f"{sum(c[1] - c[0] for c in cuts):.1f}s of ums and dead air.")
    return out


def make_captions(words, keep_segments, frame_w: int, frame_h: int, mood, work_dir: Path,
                  stem: str, tmp_files: list, wav=None) -> Path | None:
    if not CAPTIONS:
        return None
    try:
        import captions
        if not words:
            return None
        words = captions.clean([w[:3] for w in words])
        words = captions.loudness(words, wav, SAMPLE_RATE)
        words = captions.to_cut(words, keep_segments)
        folder = work_dir / f"{stem}_captions"
        folder.mkdir(exist_ok=True)
        tmp_files.append(captions.ensure_font(folder))
        captions.use_blocky()
        captions.CENSOR = CENSOR
        if CAPTION_FONT == "mojangles":
            if MOJANGLES_PATH.exists() and captions.use_mojangles(MOJANGLES_PATH):
                tmp_files.append(captions.place_mojangles(folder, MOJANGLES_PATH))
            else:
                tqdm.write(f"{Fore.YELLOW}⚠️ Couldn't load {MOJANGLES_PATH.name}; "
                           f"captions use AE Blocky.")
        path = folder / "all.ass"
        tmp_files.append(path)
        band = mood[:, 2] if mood is not None and mood.shape[1] > 2 else None
        n = captions.write_ass(path, words, frame_w, frame_h, band)
        tqdm.write(f"{Fore.GREEN}✅ {n} captions from {len(words)} words.")
        return path
    except Exception as e:
        tqdm.write(f"{Fore.YELLOW}⚠️ Captions failed ({e}); carrying on without them.")
        return None


def render(inp: Path, outp: Path, keep_segments, crop_params: str | None, kept_total: float,
           duration: float, gop: float, work_dir: Path, stem: str, tmp_files: list,
           music_path: Path | None = None, rider_path: Path | None = None,
           caps_path: Path | None = None):
    audio_path = work_dir / f"{stem}_audio.m4a"
    tmp_files.append(audio_path)
    strategy = pick_strategy(keep_segments, kept_total, duration, gop)
    tqdm.write(f"{Fore.CYAN}⚙️  {strategy} strategy "
               f"({len(keep_segments)} segments, {gop:.1f}s GOP).")

    gpu_ok = _caps.get("scale_cuda", False) and (not crop_params or _caps.get("scale_cuda_crop"))
    attempts = []
    for workers in (ENCODE_WORKERS, 1):
        if gpu_ok:
            attempts.append((workers, True))
        attempts.append((workers, False))
        if workers == 1:
            break

    last_err = None
    for workers, gpu_frames in attempts:
        chunks = split_into_chunks(keep_segments, workers)
        if strategy == "seek":
            chunks = [c[k:k + SEEK_MAX_INPUTS] for c in chunks
                      for k in range(0, len(c), SEEK_MAX_INPUTS)]
        how = "GPU frames" if gpu_frames else "CPU frames"
        progress = SharedProgress(f"🎬 Editing ({workers}x, {how})", kept_total)
        if strategy == "range":
            progress.total = max(sum(c[-1]["end"] - c[0]["start"] for c in chunks), 0.001)
        audio_pool = ThreadPoolExecutor(max_workers=1)
        fut_audio = audio_pool.submit(render_audio, inp, keep_segments, audio_path,
                                      work_dir, stem, music_path, rider_path)
        try:
            chunk_paths = encode_video_chunks(inp, chunks, crop_params, work_dir, stem,
                                              gpu_frames, strategy, progress, tmp_files,
                                              caps_path, workers)
            fut_audio.result()
        except Exception as e:
            last_err = e
            tqdm.write(f"{Fore.YELLOW}⚠️ Render attempt failed ({workers} workers, {how}): "
                       f"{_short_err(e)}")
            continue
        finally:
            progress.finish()
            try:
                fut_audio.result()
            except Exception:
                pass
            audio_pool.shutdown(wait=True)

        stitch(chunk_paths, audio_path, outp, work_dir, stem, tmp_files)
        return

    raise last_err if last_err else RuntimeError("render failed with no error")


def _short_err(e) -> str:
    txt = getattr(e, "stderr", None) or str(e)
    lines = [l for l in str(txt).strip().splitlines() if l.strip()]
    return lines[-1][:200] if lines else str(e)[:200]


def ask(question: str, yes_flag: bool, no_flag: bool) -> bool:
    if yes_flag or no_flag:
        return yes_flag and not no_flag
    if not sys.stdin.isatty():
        return False
    while True:
        try:
            a = input(f"{Fore.CYAN}{question} [y/n] {Style.RESET_ALL}").strip().lower()
        except EOFError:
            return False
        if a in ("y", "yes"):
            return True
        if a in ("n", "no", ""):
            return False


def pick(question: str, options) -> str:
    if not sys.stdin.isatty():
        return options[0][0]
    print(f"{Fore.CYAN}{question}{Style.RESET_ALL}")
    for i, (_, label) in enumerate(options, 1):
        print(f"   {i}) {label}")
    while True:
        try:
            a = input(f"{Fore.CYAN}   choose [1-{len(options)}] {Style.RESET_ALL}").strip()
        except EOFError:
            return options[0][0]
        if a == "":
            return options[0][0]
        if a.isdigit() and 1 <= int(a) <= len(options):
            return options[int(a) - 1][0]


def main():
    global FPS, TIGHTEN, ENCODE_WORKERS, AUDIO_FX, TARGET_LUFS, TARGET_PEAK_DB, GATE_THRESHOLD_DB
    global AUDIO_CHANNELS, MUSIC, RIDER, VIDEO_FADE, CAPTIONS, CAPTION_FONT, CENSOR, BREATHS
    global PROFILE
    parser = argparse.ArgumentParser(
        description="A smart video editor: cuts silence, but keeps its most eventful moments.")
    parser.add_argument("input_file", type=str, help="Path to the input video file.")
    parser.add_argument("--workers", type=int, default=ENCODE_WORKERS,
                        help="Parallel encode processes (NVENC session limits apply).")
    parser.add_argument("--no-audio-fx", action="store_true",
                        help="Skip the voice chain; cut the audio and leave it alone.")
    parser.add_argument("--lufs", type=float, default=TARGET_LUFS,
                        help=f"Loudness target (default {TARGET_LUFS} LUFS).")
    parser.add_argument("--peak", type=float, default=TARGET_PEAK_DB,
                        help=f"True peak ceiling in dB (default {TARGET_PEAK_DB}).")
    parser.add_argument("--gate", default=str(GATE_THRESHOLD_DB),
                        help=f"Noise gate threshold in dB, or 'off' "
                             f"(default {GATE_THRESHOLD_DB}).")
    parser.add_argument("--no-tighten", action="store_true",
                        help="Leave ums, stutters and long pauses inside the speech alone.")
    parser.add_argument("--no-fade", action="store_true",
                        help="Don't fade the picture in from black and out to black.")
    parser.add_argument("--no-rider", action="store_true",
                        help="Don't level mic distance with the gain rider.")
    parser.add_argument("--no-breaths", action="store_true",
                        help="Leave breaths between words at full volume.")
    parser.add_argument("--mono", action="store_true",
                        help="Downmix to mono (a voice recording rarely needs two).")
    parser.add_argument("--music", action="store_true",
                        help="Add the backing score without asking.")
    parser.add_argument("--no-music", action="store_true",
                        help="No backing score, without asking.")
    parser.add_argument("--captions", action="store_true",
                        help="Burn in captions without asking.")
    parser.add_argument("--no-captions", action="store_true",
                        help="No captions, without asking.")
    parser.add_argument("--no-censor", action="store_true",
                        help="Leave swearing readable in the captions.")
    parser.add_argument("--font", choices=["blocky", "mojangles"],
                        help="Caption font, without asking. Mojangles is for "
                             "non-commercial videos only (its licence).")
    parser.add_argument("--profile", type=str, default=None,
                        help="Mic calibration to use (default: the one the app saved, if "
                             "you've calibrated).")
    parser.add_argument("--no-profile", action="store_true",
                        help="Ignore the mic calibration, run on the built in defaults.")
    parser.add_argument("--cancel-file", type=str, default=None, help=argparse.SUPPRESS)
    args = parser.parse_args()
    inp = Path(args.input_file)

    ENCODE_WORKERS = max(1, args.workers)
    AUDIO_FX = not args.no_audio_fx
    TARGET_LUFS, TARGET_PEAK_DB = args.lufs, args.peak
    GATE_THRESHOLD_DB = None if str(args.gate).lower() in ("off", "none") else float(args.gate)
    AUDIO_CHANNELS = 1 if args.mono else None
    RIDER = not args.no_rider
    BREATHS = not args.no_breaths
    CENSOR = not args.no_censor
    VIDEO_FADE = not args.no_fade
    TIGHTEN = not args.no_tighten
    PROFILE = not args.no_profile
    prof = None
    if PROFILE:
        import calibrate
        prof = calibrate.load(args.profile or calibrate.PROFILE)
        if args.profile and prof is None:
            print(f"{Fore.YELLOW}⚠️ Couldn't read the calibration {args.profile}; using defaults.")
    if args.cancel_file:
        threading.Thread(target=_watch_cancel, args=(Path(args.cancel_file),), daemon=True).start()
    if not inp.exists():
        print(f"{Fore.RED}❌ File not found: {inp}")
        sys.exit(1)

    MUSIC = ask("🎵 Add background music?", args.music, args.no_music)
    CAPTIONS = ask("💬 Add captions?", args.captions, args.no_captions)
    if CAPTIONS:
        CAPTION_FONT = args.font or pick(
            "🔤 Caption font?",
            [("blocky", "AE Blocky (ours, fine for any video)"),
             ("mojangles", "Mojangles (non-commercial videos only)")])

    outp = inp.with_name(f"{inp.stem}_edited.mp4")
    work_dir = inp.parent
    stem = inp.stem
    motionp = inp.with_name(f"{inp.stem}_motion.txt")
    tmp_files = []
    t_start = __import__("time").time()
    ok = False

    check_ffmpeg()

    try:
        W, H, fr, original_duration = ffprobe_info(inp)
        FPS = fr if 1 <= fr <= 240 else 0.0

        pool = ThreadPoolExecutor(max_workers=2)
        fut_audio = pool.submit(extract_audio_pcm, inp, original_duration, 0)
        fut_crop = pool.submit(detect_crop_dimensions, inp, W, H, original_duration, 1)

        _stage("prep")
        print("🎙️  Loading Silero VAD model...")
        try:
            model, get_ts_func = load_vad()
            if torch.cuda.is_available():
                model.to("cuda")
                tqdm.write(Fore.CYAN + "✅ VAD model moved to GPU.")
            tqdm.write(Fore.GREEN + "✅ Model loaded.")
        except Exception as e:
            print(f"{Fore.RED}❌ Failed to load Silero VAD model. Error: {e}")
            sys.exit(1)

        _stage("audio")
        wav = fut_audio.result()

        _stage("voice")
        speech_ts = get_speech_timestamps(wav, model, get_ts_func)
        voice_segments = process_timestamps(speech_ts, PAD_SECONDS, MERGE_GAP_SECONDS)
        tqdm.write(f"{Fore.GREEN}✅ Found {len(voice_segments)} voice segments.")
        if not voice_segments:
            print(f"{Fore.RED}❌ No voice activity detected. Aborting.")
            sys.exit(1)

        long_gaps = [(s, e) for s, e in silence_gaps(voice_segments, original_duration)
                     if e < original_duration - 1e-6]
        long_gaps = [(s, e) for s, e in long_gaps
                     if (e - s) >= GAP_MIN_SECONDS]
        if long_gaps:
            _stage("motion")
            motion_samples = scan_visual_motion(inp, W, H, long_gaps, motionp, tmp_files)
            highlights = pick_gap_highlights(voice_segments, motion_samples, original_duration)
        else:
            tqdm.write(f"{Fore.GREEN}✅ No long silences; skipping motion scan.")
            highlights = []

        keep_segments = merge_segments(voice_segments + highlights)
        keep_segments = settle_cuts(keep_segments, wav, SAMPLE_RATE, original_duration)
        for s in keep_segments:
            s["start"] = max(0.0, s["start"])
            s["end"] = min(original_duration, s["end"])
        keep_segments = [s for s in keep_segments if s["end"] - s["start"] > 1e-3]
        words = None
        speech = speech_probs(wav, model) if (TIGHTEN or prof) else None
        if prof:
            import calibrate
            got = calibrate.apply(prof, globals(), wav, speech,
                                  keep_gate=args.gate != str(parser.get_default("gate")))
            tqdm.write(f"{Fore.CYAN}🎚️  Using your mic calibration from {prof['made']} ({got}).")
        if CAPTIONS or TIGHTEN:
            _stage("words")
            try:
                words = hear(wav, speech)
            except Exception as e:
                tqdm.write(f"{Fore.YELLOW}⚠️ Transcription failed ({e}); no captions or tightening.")
        dips = []
        if BREATHS and AUDIO_FX and words:
            import pacing
            dips = pacing.breaths(words, wav, SAMPLE_RATE, speech)
            if dips:
                tqdm.write(f"{Fore.CYAN}🌬️  Turning down {len(dips)} breaths.")
        if TIGHTEN and words:
            _stage("tighten")
            keep_segments = tighten_pacing(keep_segments, words, wav, speech)
        if CAPTIONS or TIGHTEN:
            import captions
            captions.unload()
        keep_segments = snap_to_frames(keep_segments, original_duration)
        kept_total = sum(s["end"] - s["start"] for s in keep_segments)
        tqdm.write(f"{Fore.CYAN}✂️  {len(keep_segments)} segments kept, "
                   f"{kept_total:.1f}s of {original_duration:.1f}s.")

        _stage("extras")
        crop_params = fut_crop.result()
        pool.shutdown(wait=True)

        gop = probe_keyframe_interval(inp, original_duration)
        mood = video_mood(inp, keep_segments) if (MUSIC or CAPTIONS) else None
        if crop_params:
            fw, fh = (int(v) for v in crop_params.split(":")[:2])
        else:
            fw, fh = W, H
        caps = make_captions(words, keep_segments, fw, fh, mood, work_dir, stem, tmp_files, wav)
        score = make_score(inp, keep_segments, voice_segments, kept_total,
                           work_dir, stem, tmp_files, wav, mood)
        rider = make_rider(wav, SAMPLE_RATE, keep_segments, work_dir, stem, tmp_files, dips)
        _stage("render")
        render(inp, outp, keep_segments, crop_params, kept_total, original_duration, gop,
               work_dir, stem, tmp_files, score, rider, caps)

        ok = not CANCELLED
        if ok:
            print(f"\n{Fore.GREEN}🎉 Done! Saved final video → {outp}\n")
            if os.environ.get("AUTOEDITOR_GUI"):
                print(f"@@done {original_duration:.2f} {kept_total:.2f} {outp}", flush=True)

    except KeyboardInterrupt:
        if not CANCELLED:
            print(f"{Fore.YELLOW}🛑 Stopped.")
    except subprocess.CalledProcessError as e:
        if not CANCELLED:
            print(f"{Fore.RED}❌ An FFMPEG error occurred: {_short_err(e)}")
    except Exception as e:
        if not CANCELLED:
            print(f"{Fore.RED}❌ An unexpected error occurred: {e}")
    finally:
        print("🧹 Cleaning up temporary files...")
        for tmp in tmp_files:
            try:
                tmp.unlink(missing_ok=True)
            except Exception as e:
                print(f"{Fore.YELLOW}⚠️ Could not delete temp file: {tmp}. Error: {e}")
        try:
            (work_dir / f"{stem}_captions").rmdir()
        except OSError:
            pass
        if CANCELLED and outp.exists() and outp.stat().st_mtime >= t_start:
            try:
                outp.unlink()
            except OSError:
                pass
    if CANCELLED:
        print(f"{Fore.YELLOW}🛑 Cancelled.", flush=True)
        sys.stderr.flush()
        os._exit(2)
    if not ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
