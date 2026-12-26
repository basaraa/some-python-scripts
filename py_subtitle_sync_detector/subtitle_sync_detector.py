"""Subtitle Shift Detector & Sync Tool - Procedural Tkinter GUI utility.

Language-independent detection of global and mid-video subtitle desynchronization
using either embedded video text subtitles (Gate 1, default) or video audio speech
activity via Silero VAD (Gate 2, automatic fallback or manual selection).
"""

import copy
from datetime import datetime
import gc
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk


# --- AUTO-INSTALL DEPENDENCIES ---
def ensure_package(import_name, pip_name):
    """Import a package or install it into the active Python environment."""
    try:
        __import__(import_name)
    except ImportError:
        print(f"Installing missing dependency: {pip_name}")
        subprocess.check_call(
            [sys.executable, "-m", "pip", "install", pip_name],
            shell=False,
        )


for _imp_name, _pip_name in (
    ("numpy", "numpy"),
    ("scipy", "scipy"),
    ("pysubs2", "pysubs2"),
    ("faster_whisper", "faster-whisper"),
):
    ensure_package(_imp_name, _pip_name)

import numpy as np  # noqa: E402
from scipy.signal import correlate  # noqa: E402
import pysubs2  # noqa: E402

try:
    from faster_whisper.vad import VadOptions, get_speech_timestamps  # noqa: E402

    HAS_SILERO_VAD = True
except Exception:
    VadOptions = None
    get_speech_timestamps = None
    HAS_SILERO_VAD = False


# --- CONSTANTS & GLOBAL STATE ---
SCRIPT_DIR = Path(__file__).resolve().parent

VIDEO_EXTENSIONS = (
    ".mkv",
    ".mp4",
    ".avi",
    ".mov",
    ".webm",
    ".m4v",
    ".ts",
    ".flv",
    ".wmv",
)
SUBTITLE_EXTENSIONS = (".srt", ".ass", ".ssa", ".vtt", ".sub")

TEXT_SUB_CODECS = {
    "subrip",
    "srt",
    "ass",
    "ssa",
    "webvtt",
    "mov_text",
    "text",
    "sami",
    "microdvd",
    "jacosub",
    "mpl2",
    "pjs",
    "realtext",
    "stl",
    "subviewer",
    "subviewer1",
    "vplayer",
    "ttml",
}

SIGN_STYLE_KEYWORDS = (
    "sign",
    "title",
    "op",
    "ed",
    "karaoke",
    "lyric",
    "note",
    "credit",
    "logo",
    "caption",
    "typeset",
)

FPS = 50  # 20 ms frame resolution
AUDIO_SR = 16000
AUDIO_CHUNK_SECONDS = 300
AUDIO_OVERLAP_SECONDS = 2

ASS_TAG_RE = re.compile(r"\{[^}]*\}")
ASS_DRAWING_RE = re.compile(r"\\p[1-9]")
ASS_POS_RE = re.compile(r"\\(?:pos|move)\(|\\an[789]\b")
ENCODINGS_TO_TRY = ("utf-8-sig", "utf-8", "cp1250", "cp1252", "latin-1")

DETECTION_MODES = {
    "Balanced": 0.85,
    "Global Only (Single Shift)": None,
    "Sensitive (Frequent Jumps)": 0.45,
}

APP_STATE = {
    "root": None,
    "active_dir": SCRIPT_DIR,
    "scanned_videos": [],
    "scanned_subs": [],
    "video_path": None,
    "sub_path": None,
    "sub_encoding": "utf-8",
    "video_duration_s": 0.0,
    "text_sub_streams": [],
    "bitmap_sub_count": 0,
    "audio_streams": [],
    "loaded_subs": None,
    "rows": [],
    "segments": [],
    "visible_row_indices": [],
    "selection_anchor": None,
    "session_output_path": None,
    "worker_running": False,
    "stop_event": threading.Event(),
    "ui": {},
}


# --- PATH SAFETY, FORMATTING & SUBTITLE I/O ---
def is_path_within_dir(target_path, allowed_dir):
    """Return True when target_path resolves inside allowed_dir."""
    try:
        resolved_target = Path(target_path).resolve()
        resolved_allowed = Path(allowed_dir).resolve()
        return resolved_target.is_relative_to(resolved_allowed)
    except (OSError, ValueError):
        return False


def format_ms(ms):
    """Format milliseconds into HH:MM:SS,mmm."""
    clamped = max(0, int(round(ms)))
    hrs, rem = divmod(clamped, 3600000)
    mins, rem = divmod(rem, 60000)
    secs, millis = divmod(rem, 1000)
    return f"{hrs:02d}:{mins:02d}:{secs:02d},{millis:03d}"


def format_shift_ms(ms):
    """Format a shift delta in milliseconds as signed seconds."""
    if ms == 0:
        return "0.00s"
    return f"{ms / 1000.0:+.2f}s"


def format_duration_s(seconds):
    """Format duration in seconds into MM:SS or H:MM:SS."""
    total = max(0, int(round(seconds)))
    hrs, rem = divmod(total, 3600)
    mins, secs = divmod(rem, 60)
    if hrs > 0:
        return f"{hrs}:{mins:02d}:{secs:02d}"
    return f"{mins:02d}:{secs:02d}"


def clean_event_text(event):
    """Strip ASS override tags and collapse newlines for table display."""
    raw = str(getattr(event, "text", "") or "")
    no_tags = ASS_TAG_RE.sub("", raw)
    collapsed = no_tags.replace("\\N", " | ").replace("\\n", " | ").replace("\\h", " ")
    collapsed = collapsed.replace("\r\n", " | ").replace("\n", " | ").replace("\r", " ")
    return " ".join(collapsed.split())


def load_subtitle_file(sub_path):
    """Load a subtitle file trying common encodings; return (SSAFile, encoding)."""
    path_obj = Path(sub_path).resolve()
    last_error = None
    for enc in ENCODINGS_TO_TRY:
        try:
            subs = pysubs2.load(str(path_obj), encoding=enc)
            return subs, enc
        except Exception as exc:
            last_error = exc
    raise RuntimeError(f"Could not load subtitle file '{path_obj.name}': {last_error}")


def decode_subtitle_bytes(raw_bytes):
    """Decode raw subtitle bytes using common encodings."""
    for enc in ENCODINGS_TO_TRY:
        try:
            return raw_bytes.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw_bytes.decode("utf-8", errors="replace")


def build_output_path(source_sub_path, overwrite_in_place=False):
    """Build and validate the destination path for zero-click saving."""
    src_path = Path(source_sub_path).resolve()
    if overwrite_in_place:
        return src_path

    safe_name = Path(src_path.name).name
    stem = Path(safe_name).stem
    ext = Path(safe_name).suffix or ".srt"
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = (SCRIPT_DIR / f"{stem}_{timestamp}{ext}").resolve()
    if not is_path_within_dir(out_path, SCRIPT_DIR):
        raise ValueError("Computed output path escaped the script directory.")
    return out_path


def scan_media_files(folder_path, recursive=False):
    """Scan folder for video and subtitle files."""
    base = Path(folder_path).resolve()
    if not base.exists() or not base.is_dir():
        return [], []

    iterator = base.rglob("*") if recursive else base.iterdir()
    videos = []
    subs = []
    for entry in iterator:
        try:
            if not entry.is_file():
                continue
        except OSError:
            continue
        if not is_path_within_dir(entry, base):
            continue
        ext = entry.suffix.lower()
        if ext in VIDEO_EXTENSIONS:
            videos.append(entry)
        elif ext in SUBTITLE_EXTENSIONS:
            subs.append(entry)

    videos.sort(key=lambda p: str(p).lower())
    subs.sort(key=lambda p: str(p).lower())
    return videos, subs


def check_ffmpeg_tools():
    """Return (ffmpeg_path, ffprobe_path) or raise a clear RuntimeError."""
    ffmpeg_bin = shutil.which("ffmpeg")
    ffprobe_bin = shutil.which("ffprobe")
    if not ffmpeg_bin or not ffprobe_bin:
        missing = []
        if not ffmpeg_bin:
            missing.append("ffmpeg")
        if not ffprobe_bin:
            missing.append("ffprobe")
        raise RuntimeError(
            f"Missing required system tools on PATH: {', '.join(missing)}. "
            "Please install FFmpeg and ensure it is available in PATH."
        )
    return ffmpeg_bin, ffprobe_bin


# --- FFMPEG / FFPROBE EXTRACTION (GATE 1 & GATE 2) ---
def probe_video_streams(video_path):
    """Inspect a video file with ffprobe and classify text subtitle and audio tracks."""
    _, ffprobe_bin = check_ffmpeg_tools()
    cmd = [
        ffprobe_bin,
        "-v",
        "quiet",
        "-print_format",
        "json",
        "-show_streams",
        "-show_format",
        str(Path(video_path).resolve()),
    ]
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        shell=False,
        timeout=60,
    )
    if proc.returncode != 0 or not proc.stdout.strip():
        err_msg = (proc.stderr or "").strip() or "ffprobe returned no stream metadata."
        raise RuntimeError(f"Failed to probe video: {err_msg}")

    data = json.loads(proc.stdout)
    fmt = data.get("format", {})
    duration_s = 0.0
    try:
        duration_s = float(fmt.get("duration") or 0.0)
    except (TypeError, ValueError):
        duration_s = 0.0

    text_sub_streams = []
    bitmap_sub_count = 0
    audio_streams = []

    for stream in data.get("streams", []):
        codec_type = str(stream.get("codec_type", "")).lower()
        codec_name = str(stream.get("codec_name", "")).lower()
        idx = stream.get("index")
        tags = stream.get("tags") or {}
        lang = str(tags.get("language") or "und")
        title = str(tags.get("title") or "").strip()

        if duration_s <= 0.0:
            try:
                stream_dur = float(stream.get("duration") or 0.0)
                if stream_dur > duration_s:
                    duration_s = stream_dur
            except (TypeError, ValueError):
                pass

        if codec_type == "subtitle":
            if codec_name in TEXT_SUB_CODECS:
                title_part = f" - {title}" if title else ""
                label = f"[#{idx}] {lang}{title_part} ({codec_name})"
                text_sub_streams.append(
                    {
                        "index": idx,
                        "codec": codec_name,
                        "language": lang,
                        "title": title,
                        "label": label,
                    }
                )
            else:
                bitmap_sub_count += 1
        elif codec_type == "audio":
            channels = stream.get("channels") or ""
            ch_part = f" {channels}ch" if channels else ""
            title_part = f" - {title}" if title else ""
            label = f"[#{idx}] {lang}{title_part}{ch_part} ({codec_name})"
            audio_streams.append(
                {
                    "index": idx,
                    "codec": codec_name,
                    "language": lang,
                    "title": title,
                    "channels": channels,
                    "label": label,
                }
            )

    return {
        "duration_s": duration_s,
        "text_sub_streams": text_sub_streams,
        "bitmap_sub_count": bitmap_sub_count,
        "audio_streams": audio_streams,
    }


def merge_intervals(intervals, max_gap_s=0.05):
    """Merge overlapping or closely adjacent (start_s, end_s) intervals."""
    if not intervals:
        return []
    cleaned = sorted(
        (float(s), float(e)) for s, e in intervals if float(e) > float(s)
    )
    if not cleaned:
        return []
    merged = [cleaned[0]]
    for start_s, end_s in cleaned[1:]:
        prev_s, prev_e = merged[-1]
        if start_s <= prev_e + max_gap_s:
            merged[-1] = (prev_s, max(prev_e, end_s))
        else:
            merged.append((start_s, end_s))
    return merged


def classify_subtitle_events(subs):
    """Classify each SSAEvent as comment, sign/non-dialogue, or dialogue."""
    events_info = []
    non_comment_count = 0

    for idx, ev in enumerate(subs):
        start_ms = int(ev.start)
        end_ms = int(ev.end)
        dur_ms = end_ms - start_ms
        is_comment = bool(getattr(ev, "is_comment", False))
        text = str(getattr(ev, "text", "") or "")
        style = str(getattr(ev, "style", "") or "").lower()

        is_sign = False
        if not is_comment:
            non_comment_count += 1
            if ASS_DRAWING_RE.search(text):
                is_sign = True
            elif any(kw in style for kw in SIGN_STYLE_KEYWORDS):
                is_sign = True
            elif dur_ms < 100 or dur_ms > 25000:
                is_sign = True
            elif ASS_POS_RE.search(text):
                is_sign = True

        events_info.append(
            {
                "index": idx,
                "start_ms": start_ms,
                "end_ms": end_ms,
                "dur_ms": dur_ms,
                "is_comment": is_comment,
                "is_sign": is_sign,
            }
        )

    dialogue_indices = [
        info["index"]
        for info in events_info
        if not info["is_comment"] and not info["is_sign"]
    ]

    # Safety fallback when a stylized file tags most lines as positioned/signs.
    min_required = max(5, int(0.20 * non_comment_count))
    if len(dialogue_indices) < min_required and non_comment_count > 0:
        fallback_indices = [
            info["index"]
            for info in events_info
            if not info["is_comment"] and 80 <= info["dur_ms"] <= 30000
        ]
        if fallback_indices:
            fallback_set = set(fallback_indices)
            for info in events_info:
                if info["index"] in fallback_set:
                    info["is_sign"] = False
            dialogue_indices = fallback_indices

    return events_info, dialogue_indices


def extract_dialogue_intervals_from_subs(ref_subs):
    """Extract sorted dialogue speech intervals in seconds from an SSAFile."""
    events_info, dialogue_indices = classify_subtitle_events(ref_subs)
    raw = []
    for idx in dialogue_indices:
        info = events_info[idx]
        s_sec = max(0.0, info["start_ms"] / 1000.0)
        e_sec = max(s_sec, info["end_ms"] / 1000.0)
        if e_sec - s_sec >= 0.05:
            raw.append((s_sec, e_sec))
    return merge_intervals(raw, max_gap_s=0.05)


def extract_embedded_subtitles(video_path, stream_info):
    """Extract a text subtitle stream via FFmpeg pipe and return dialogue intervals."""
    ffmpeg_bin, _ = check_ffmpeg_tools()
    codec = str(stream_info.get("codec", "")).lower()
    out_fmt = "ass" if codec in ("ass", "ssa") else "srt"
    cmd = [
        ffmpeg_bin,
        "-nostdin",
        "-v",
        "error",
        "-i",
        str(Path(video_path).resolve()),
        "-map",
        f"0:{stream_info['index']}",
        "-f",
        out_fmt,
        "pipe:1",
    ]
    proc = subprocess.run(
        cmd,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        shell=False,
        timeout=180,
    )
    if proc.returncode != 0 or not proc.stdout:
        err_text = (proc.stderr or b"").decode("utf-8", errors="replace").strip()
        raise RuntimeError(
            f"FFmpeg failed to extract embedded subtitle stream #{stream_info['index']}: "
            f"{err_text or 'empty output'}"
        )

    sub_text = decode_subtitle_bytes(proc.stdout)
    ref_subs = pysubs2.SSAFile.from_string(sub_text, format_=out_fmt)
    intervals = extract_dialogue_intervals_from_subs(ref_subs)
    if not intervals:
        raise RuntimeError(
            f"Embedded subtitle stream #{stream_info['index']} contains no usable dialogue."
        )
    return intervals, len(ref_subs)


def fallback_energy_vad(audio, sr=AUDIO_SR):
    """Lightweight offline NumPy energy-based VAD fallback if Silero VAD fails."""
    frame_len = int(sr * 0.02)  # 20 ms
    if len(audio) < frame_len:
        return []
    n_frames = len(audio) // frame_len
    trimmed = audio[: n_frames * frame_len].reshape(n_frames, frame_len)
    rms = np.sqrt(np.mean(trimmed * trimmed, axis=1) + 1e-12)
    noise_floor = float(np.percentile(rms, 25))
    peak_level = float(np.percentile(rms, 95))
    if peak_level <= 1e-6:
        return []
    threshold = max(noise_floor * 3.0, peak_level * 0.14, 0.004)
    active = rms >= threshold

    segments = []
    in_seg = False
    seg_start = 0
    for i, flag in enumerate(active):
        if flag and not in_seg:
            in_seg = True
            seg_start = i
        elif not flag and in_seg:
            in_seg = False
            if (i - seg_start) * 0.02 >= 0.15:
                segments.append(
                    {"start": seg_start * frame_len, "end": i * frame_len}
                )
    if in_seg and (n_frames - seg_start) * 0.02 >= 0.15:
        segments.append({"start": seg_start * frame_len, "end": n_frames * frame_len})
    return segments


def extract_audio_vad_intervals(
    video_path,
    audio_stream_idx,
    duration_s=0.0,
    stop_event=None,
    progress_cb=None,
):
    """Stream mono 16 kHz audio via FFmpeg in chunks and detect speech intervals."""
    ffmpeg_bin, _ = check_ffmpeg_tools()
    cmd = [
        ffmpeg_bin,
        "-nostdin",
        "-v",
        "error",
        "-i",
        str(Path(video_path).resolve()),
        "-map",
        f"0:{audio_stream_idx}",
        "-vn",
        "-sn",
        "-dn",
        "-ac",
        "1",
        "-ar",
        str(AUDIO_SR),
        "-f",
        "f32le",
        "pipe:1",
    ]

    chunk_samples = AUDIO_CHUNK_SECONDS * AUDIO_SR
    overlap_samples = AUDIO_OVERLAP_SECONDS * AUDIO_SR
    chunk_bytes = chunk_samples * 4

    vad_opts = None
    use_silero = HAS_SILERO_VAD
    if use_silero:
        vad_opts = VadOptions(
            threshold=0.45,
            min_speech_duration_ms=150,
            min_silence_duration_ms=250,
            speech_pad_ms=80,
            max_speech_duration_s=float("inf"),
        )

    all_intervals = []
    carry = np.empty(0, dtype=np.float32)
    processed_samples = 0

    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        shell=False,
    )
    try:
        while True:
            if stop_event is not None and stop_event.is_set():
                raise InterruptedError("Detection cancelled by user.")

            raw = proc.stdout.read(chunk_bytes)
            if not raw:
                break

            usable_len = (len(raw) // 4) * 4
            if usable_len == 0:
                break

            new_audio = np.frombuffer(raw[:usable_len], dtype=np.float32)
            chunk_start_sample = processed_samples - len(carry)
            if len(carry) > 0:
                chunk_audio = np.concatenate((carry, new_audio))
            else:
                chunk_audio = new_audio

            if use_silero:
                try:
                    segments = get_speech_timestamps(
                        chunk_audio,
                        vad_opts,
                        sampling_rate=AUDIO_SR,
                    )
                except Exception:
                    use_silero = False
                    segments = fallback_energy_vad(chunk_audio, AUDIO_SR)
            else:
                segments = fallback_energy_vad(chunk_audio, AUDIO_SR)

            for seg in segments:
                s_abs = (chunk_start_sample + int(seg["start"])) / float(AUDIO_SR)
                e_abs = (chunk_start_sample + int(seg["end"])) / float(AUDIO_SR)
                if e_abs > s_abs:
                    all_intervals.append((max(0.0, s_abs), e_abs))

            processed_samples += len(new_audio)
            if len(chunk_audio) > overlap_samples:
                carry = chunk_audio[-overlap_samples:].copy()
            else:
                carry = chunk_audio.copy()

            if progress_cb is not None:
                done_s = processed_samples / float(AUDIO_SR)
                if duration_s > 0.0:
                    frac = min(0.99, done_s / duration_s)
                    progress_cb(
                        frac * 65.0,
                        f"Gate 2 (Audio VAD): {format_duration_s(done_s)} / "
                        f"{format_duration_s(duration_s)}",
                    )
                else:
                    progress_cb(
                        min(60.0, 5.0 + done_s / 30.0),
                        f"Gate 2 (Audio VAD): {format_duration_s(done_s)}",
                    )

        proc.stdout.close()
        rc = proc.wait(timeout=30)
        if rc != 0 and not all_intervals:
            raise RuntimeError(f"FFmpeg audio decode failed (exit {rc}).")
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
        carry = None
        gc.collect()

    merged = merge_intervals(all_intervals, max_gap_s=0.05)
    engine_label = "Silero VAD" if use_silero else "Energy VAD fallback"
    return merged, engine_label


# --- LANGUAGE-INDEPENDENT SHIFT DETECTION ENGINE ---
def build_gaussian_kernel(sigma=2.0, radius=6):
    """Build a normalized 1D Gaussian kernel."""
    x = np.arange(-radius, radius + 1, dtype=np.float32)
    kernel = np.exp(-0.5 * (x / sigma) ** 2)
    kernel /= float(np.sum(kernel))
    return kernel


def build_signal_arrays(intervals, total_frames, fps=FPS):
    """Rasterize (start_s, end_s) intervals into binary and onset float32 signals."""
    bin_sig = np.zeros(total_frames, dtype=np.float32)
    onset_sig = np.zeros(total_frames, dtype=np.float32)
    if not intervals or total_frames <= 0:
        return bin_sig, onset_sig

    merged = merge_intervals(intervals, max_gap_s=0.08)
    for start_s, end_s in merged:
        s_f = max(0, min(total_frames - 1, int(round(start_s * fps))))
        e_f = max(s_f + 1, min(total_frames, int(round(end_s * fps))))
        bin_sig[s_f:e_f] = 1.0
        onset_sig[s_f] += 1.0
        if e_f - 1 >= 0:
            onset_sig[min(total_frames - 1, e_f - 1)] += 0.6

    kernel = build_gaussian_kernel(sigma=2.0, radius=6)
    onset_smooth = np.convolve(onset_sig, kernel, mode="same").astype(np.float32)
    return bin_sig, onset_smooth


def _sliding_pearson_fft(ref_slice, sub_slice):
    """Compute exact sliding Pearson correlation using FFT and O(N) prefix sums."""
    win_len = len(sub_slice)
    out_len = len(ref_slice) - win_len + 1
    if win_len <= 1 or out_len <= 0:
        return np.zeros(max(0, out_len), dtype=np.float32)

    sub_centered = sub_slice - float(np.mean(sub_slice))
    sub_norm = float(np.linalg.norm(sub_centered))
    if sub_norm < 1e-6:
        return np.zeros(out_len, dtype=np.float32)

    ref64 = ref_slice.astype(np.float64, copy=False)
    sub64 = sub_centered.astype(np.float64, copy=False)

    raw_corr = correlate(ref64, sub64, mode="valid", method="fft")

    csum = np.empty(len(ref64) + 1, dtype=np.float64)
    csum[0] = 0.0
    np.cumsum(ref64, out=csum[1:])

    csum2 = np.empty(len(ref64) + 1, dtype=np.float64)
    csum2[0] = 0.0
    np.cumsum(ref64 * ref64, out=csum2[1:])

    win_sum = csum[win_len:] - csum[:-win_len]
    win_sum2 = csum2[win_len:] - csum2[:-win_len]
    ref_var = win_sum2 - (win_sum * win_sum) / float(win_len)
    ref_var = np.maximum(ref_var, 0.0)
    denom = np.sqrt(ref_var) * sub_norm

    scores = np.zeros(out_len, dtype=np.float32)
    valid = denom > 1e-6
    scores[valid] = np.clip(raw_corr[valid] / denom[valid], -1.0, 1.0).astype(
        np.float32
    )
    return scores


def _extract_padded_slice(arr, start_idx, end_idx):
    """Extract arr[start_idx:end_idx] zero-padded outside valid bounds."""
    length = end_idx - start_idx
    out = np.zeros(length, dtype=np.float32)
    src_s = max(0, start_idx)
    src_e = min(len(arr), end_idx)
    if src_e > src_s:
        dst_s = src_s - start_idx
        dst_e = dst_s + (src_e - src_s)
        out[dst_s:dst_e] = arr[src_s:src_e]
    return out


def correlate_window_fft(
    ref_bin,
    ref_onset,
    sub_bin,
    sub_onset,
    w_start,
    w_end,
    lag_min,
    lag_max,
):
    """Correlate sub[w_start:w_end] against ref shifted by lags in [lag_min, lag_max].

    Sign convention: peak at lag L means ref aligns with sub moved by +L frames,
    so new_time = orig_time + L / FPS.
    """
    sub_b = _extract_padded_slice(sub_bin, w_start, w_end)
    sub_o = _extract_padded_slice(sub_onset, w_start, w_end)
    ref_b = _extract_padded_slice(ref_bin, w_start + lag_min, w_end + lag_max)
    ref_o = _extract_padded_slice(ref_onset, w_start + lag_min, w_end + lag_max)

    pearson_b = _sliding_pearson_fft(ref_b, sub_b)
    pearson_o = _sliding_pearson_fft(ref_o, sub_o)
    return np.clip(0.75 * pearson_b + 0.25 * pearson_o, -1.0, 1.0).astype(np.float32)


def find_top_peaks(curve, lag_min, num_peaks=5, min_sep_frames=20):
    """Greedily find top local peaks separated by at least min_sep_frames."""
    n = len(curve)
    if n == 0:
        return []
    work = curve.copy()
    peaks = []
    for _ in range(num_peaks):
        idx = int(np.argmax(work))
        score = float(work[idx])
        if score <= -0.99:
            break
        peaks.append((lag_min + idx, score))
        lo = max(0, idx - min_sep_frames)
        hi = min(n, idx + min_sep_frames + 1)
        work[lo:hi] = -2.0
    return peaks


def parabolic_peak_lag(curve, lag_min):
    """Find best lag with 3-point parabolic sub-frame interpolation."""
    n = len(curve)
    if n == 0:
        return 0.0, 0.0
    idx = int(np.argmax(curve))
    score = float(curve[idx])
    offset = 0.0
    if 0 < idx < n - 1:
        y0 = float(curve[idx - 1])
        y1 = float(curve[idx])
        y2 = float(curve[idx + 1])
        denom = y0 - 2.0 * y1 + y2
        if abs(denom) > 1e-6:
            delta = 0.5 * (y0 - y2) / denom
            offset = max(-0.5, min(0.5, delta))
    return float(lag_min + idx) + offset, score


def build_dialogue_windows(dialogue_events, fps=FPS):
    """Build sliding windows over dialogue events, respecting giant silence gaps."""
    n = len(dialogue_events)
    if n == 0:
        return []

    if n < 40:
        win_lines = max(6, n // 4)
        step_lines = max(2, win_lines // 3)
    else:
        win_lines = 14
        step_lines = 5

    if n <= win_lines:
        s_f = max(0, int(round(dialogue_events[0]["start_ms"] * fps / 1000.0)) - 25)
        e_f = int(round(dialogue_events[-1]["end_ms"] * fps / 1000.0)) + 25
        return [{"i_start": 0, "i_end": n, "f_start": s_f, "f_end": e_f}]

    # Split into continuous chunks at large gaps (>= 20s) to avoid straddling OPs/breaks.
    chunks = []
    c_start = 0
    for i in range(1, n):
        gap_ms = dialogue_events[i]["start_ms"] - dialogue_events[i - 1]["end_ms"]
        if gap_ms >= 20000 and (i - c_start) >= 4:
            chunks.append((c_start, i))
            c_start = i
    if n - c_start >= 4:
        chunks.append((c_start, n))
    elif chunks:
        prev_s, _ = chunks[-1]
        chunks[-1] = (prev_s, n)
    else:
        chunks.append((0, n))

    windows = []
    for cs, ce in chunks:
        c_len = ce - cs
        if c_len <= win_lines:
            s_f = max(0, int(round(dialogue_events[cs]["start_ms"] * fps / 1000.0)) - 25)
            e_f = int(round(dialogue_events[ce - 1]["end_ms"] * fps / 1000.0)) + 25
            windows.append({"i_start": cs, "i_end": ce, "f_start": s_f, "f_end": e_f})
            continue

        pos = cs
        while pos + win_lines <= ce:
            w_end = pos + win_lines
            s_f = max(
                0, int(round(dialogue_events[pos]["start_ms"] * fps / 1000.0)) - 25
            )
            e_f = int(round(dialogue_events[w_end - 1]["end_ms"] * fps / 1000.0)) + 25
            windows.append({"i_start": pos, "i_end": w_end, "f_start": s_f, "f_end": e_f})
            pos += step_lines

        if windows[-1]["i_end"] < ce:
            pos = max(cs, ce - win_lines)
            s_f = max(
                0, int(round(dialogue_events[pos]["start_ms"] * fps / 1000.0)) - 25
            )
            e_f = int(round(dialogue_events[ce - 1]["end_ms"] * fps / 1000.0)) + 25
            windows.append({"i_start": pos, "i_end": ce, "f_start": s_f, "f_end": e_f})

    return windows


def _cluster_candidate_lags(weighted_lags, cluster_radius=6, max_candidates=60):
    """Cluster candidate lags within ±cluster_radius frames, keeping best score."""
    if not weighted_lags:
        return [0]
    sorted_items = sorted(weighted_lags, key=lambda x: x[1], reverse=True)
    kept = []
    for lag, score in sorted_items:
        if all(abs(lag - prev_lag) > cluster_radius for prev_lag, _ in kept):
            kept.append((lag, score))
            if len(kept) >= max_candidates:
                break
    lags = sorted(lag for lag, _ in kept)
    return lags if lags else [0]


def segment_shifts_viterbi(
    windows,
    curves,
    lag_min,
    global_lag,
    global_peaks,
    deadzone_frames,
    switch_penalty,
):
    """Run Viterbi DP across dialogue windows to find piecewise constant shifts."""
    n_win = len(windows)
    if n_win == 0:
        return [{"w_start": 0, "w_end": 0, "lag": global_lag}]

    if switch_penalty is None or n_win == 1:
        return [{"w_start": 0, "w_end": n_win, "lag": global_lag}]

    # Pool candidate lags from global and strong local window peaks.
    pool = [(0, 1.0), (global_lag, 0.99)]
    for lag, sc in global_peaks:
        pool.append((lag, sc))
    for curve in curves:
        for lag, sc in find_top_peaks(curve, lag_min, num_peaks=3, min_sep_frames=20):
            if sc >= 0.16:
                pool.append((lag, sc))

    candidates = _cluster_candidate_lags(pool, cluster_radius=6, max_candidates=60)
    n_cand = len(candidates)
    lag_tol = 2  # ±40 ms local max tolerance
    jump_tol = max(deadzone_frames, 12)  # >= 0.24s difference counts as a jump

    emissions = np.zeros((n_win, n_cand), dtype=np.float64)
    for k, curve in enumerate(curves):
        c_len = len(curve)
        for c_idx, lag in enumerate(candidates):
            center = lag - lag_min
            lo = max(0, center - lag_tol)
            hi = min(c_len, center + lag_tol + 1)
            val = float(np.max(curve[lo:hi])) if hi > lo else -1.0
            if abs(lag) <= deadzone_frames:
                val += 0.015
            if abs(lag - global_lag) <= 2:
                val += 0.008
            emissions[k, c_idx] = val

    # Viterbi forward pass.
    dp = np.full((n_win, n_cand), -1e18, dtype=np.float64)
    back = np.zeros((n_win, n_cand), dtype=np.int32)
    dp[0] = emissions[0]

    cand_arr = np.array(candidates, dtype=np.int32)
    for k in range(1, n_win):
        prev_best_idx = int(np.argmax(dp[k - 1]))
        prev_best_val = float(dp[k - 1, prev_best_idx])
        for c_idx in range(n_cand):
            lag_c = cand_arr[c_idx]
            stay_mask = np.abs(cand_arr - lag_c) <= jump_tol
            stay_scores = np.where(stay_mask, dp[k - 1], -1e18)
            stay_best_idx = int(np.argmax(stay_scores))
            stay_best_val = float(stay_scores[stay_best_idx])

            switch_val = prev_best_val - switch_penalty
            if switch_val > stay_best_val:
                dp[k, c_idx] = switch_val + emissions[k, c_idx]
                back[k, c_idx] = prev_best_idx
            else:
                dp[k, c_idx] = stay_best_val + emissions[k, c_idx]
                back[k, c_idx] = stay_best_idx

    # Backtrack optimal state sequence.
    path = [0] * n_win
    path[-1] = int(np.argmax(dp[-1]))
    for k in range(n_win - 2, -1, -1):
        path[k] = int(back[k + 1, path[k + 1]])

    # Merge adjacent windows sharing the same shift within jump_tol.
    coarse = []
    for k, state_idx in enumerate(path):
        lag = int(candidates[state_idx])
        if not coarse or abs(lag - coarse[-1]["lag"]) > jump_tol:
            coarse.append({"w_start": k, "w_end": k + 1, "lag": lag})
        else:
            coarse[-1]["w_end"] = k + 1
    return coarse


def _event_alignment_score(ev, lag_frames, ref_bin, ref_onset):
    """Score how well a single dialogue event aligns with reference at lag_frames."""
    s_f = int(round(ev["start_ms"] * FPS / 1000.0)) + lag_frames
    e_f = int(round(ev["end_ms"] * FPS / 1000.0)) + lag_frames
    if e_f <= s_f:
        e_f = s_f + 1
    ref_len = len(ref_bin)
    cs = max(0, s_f)
    ce = min(ref_len, e_f)
    if ce > cs:
        overlap = float(np.mean(ref_bin[cs:ce]))
    else:
        overlap = 0.0
    onset_val = float(ref_onset[s_f]) if 0 <= s_f < ref_len else 0.0
    return (overlap - 0.35) + 0.35 * onset_val


def refine_breakpoints_and_segments(
    coarse_segs,
    windows,
    dialogue_events,
    ref_bin,
    ref_onset,
    sub_bin,
    sub_onset,
    min_shift_s,
    max_lag_frames,
):
    """Refine segment boundaries per dialogue event and polish lag to 10 ms."""
    n_ev = len(dialogue_events)
    if n_ev == 0 or not coarse_segs:
        return []

    # Map coarse window segments to initial dialogue event boundaries.
    bounds = [0]
    for m in range(len(coarse_segs) - 1):
        left_seg = coarse_segs[m]
        right_seg = coarse_segs[m + 1]
        lag1 = int(left_seg["lag"])
        lag2 = int(right_seg["lag"])

        # Search transition zone covering the last window of left and first of right.
        w_left = windows[left_seg["w_end"] - 1]
        w_right = windows[right_seg["w_start"]]
        zone_s = max(bounds[-1] + 1, min(w_left["i_start"], w_right["i_start"]))
        zone_e = min(n_ev - 1, max(w_left["i_end"], w_right["i_end"]))

        if zone_e <= zone_s:
            bounds.append(max(bounds[-1] + 1, min(n_ev - 1, w_right["i_start"])))
            continue

        scores1 = np.array(
            [
                _event_alignment_score(dialogue_events[i], lag1, ref_bin, ref_onset)
                for i in range(zone_s, zone_e + 1)
            ],
            dtype=np.float64,
        )
        scores2 = np.array(
            [
                _event_alignment_score(dialogue_events[i], lag2, ref_bin, ref_onset)
                for i in range(zone_s, zone_e + 1)
            ],
            dtype=np.float64,
        )
        prefix1 = np.zeros(len(scores1) + 1, dtype=np.float64)
        np.cumsum(scores1, out=prefix1[1:])
        suffix2 = np.zeros(len(scores2) + 1, dtype=np.float64)
        suffix2[:-1] = np.cumsum(scores2[::-1])[::-1]

        best_offset = int(np.argmax(prefix1 + suffix2))
        split_idx = zone_s + best_offset
        split_idx = max(bounds[-1] + 1, min(n_ev - 1, split_idx))
        bounds.append(split_idx)
    bounds.append(n_ev)

    # Fine-tune shift for each segment using local ±1.5s correlation and parabola.
    refined = []
    fine_radius = int(round(1.5 * FPS))  # ±75 frames
    for m, seg in enumerate(coarse_segs):
        d_start = bounds[m]
        d_end = bounds[m + 1]
        if d_end <= d_start:
            continue

        ev_start = dialogue_events[d_start]
        ev_end = dialogue_events[d_end - 1]
        f_start = max(0, int(round(ev_start["start_ms"] * FPS / 1000.0)) - 25)
        f_end = int(round(ev_end["end_ms"] * FPS / 1000.0)) + 25
        seg_lag = int(seg["lag"])

        l_min = max(-max_lag_frames, seg_lag - fine_radius)
        l_max = min(max_lag_frames, seg_lag + fine_radius)
        fine_curve = correlate_window_fft(
            ref_bin, ref_onset, sub_bin, sub_onset, f_start, f_end, l_min, l_max
        )
        best_lag_f, peak_score = parabolic_peak_lag(fine_curve, l_min)
        zero_idx = -l_min
        score_zero = float(fine_curve[zero_idx]) if 0 <= zero_idx < len(fine_curve) else 0.0

        # Round to nearest 10 ms (0.01s).
        shift_ms = int(round((best_lag_f / float(FPS)) * 100.0)) * 10
        shift_s = abs(shift_ms) / 1000.0

        if peak_score >= 0.35:
            confidence = "High"
        elif peak_score >= 0.18:
            confidence = "Medium"
        else:
            confidence = "Low"

        # Deadzone: ignore shifts <= min_shift_s (default 0.20s).
        if shift_s <= min_shift_s:
            shift_ms = 0
        # Low-confidence guard: avoid hallucinating shifts on noisy/unmatched sections.
        elif peak_score < 0.12 and (peak_score - score_zero) < 0.05:
            confidence = "Low"
            shift_ms = 0

        refined.append(
            {
                "seg_num": len(refined) + 1,
                "d_start": d_start,
                "d_end": d_end,
                "orig_ev_start": ev_start["index"],
                "orig_ev_end": ev_end["index"],
                "shift_ms": shift_ms,
                "score": peak_score,
                "confidence": confidence,
            }
        )

    # Re-merge adjacent segments whose refined shifts are within min_shift_s.
    if not refined:
        return []
    merged = [refined[0]]
    min_shift_ms = int(round(min_shift_s * 1000.0))
    for seg in refined[1:]:
        prev = merged[-1]
        if abs(seg["shift_ms"] - prev["shift_ms"]) <= min_shift_ms:
            len_prev = prev["d_end"] - prev["d_start"]
            len_curr = seg["d_end"] - seg["d_start"]
            total_len = max(1, len_prev + len_curr)
            prev["d_end"] = seg["d_end"]
            prev["orig_ev_end"] = seg["orig_ev_end"]
            prev["score"] = (prev["score"] * len_prev + seg["score"] * len_curr) / total_len
            if prev["score"] >= 0.35:
                prev["confidence"] = "High"
            elif prev["score"] >= 0.18:
                prev["confidence"] = "Medium"
            else:
                prev["confidence"] = "Low"
        else:
            merged.append(seg)

    for idx, seg in enumerate(merged):
        seg["seg_num"] = idx + 1
    return merged


def detect_subtitle_shifts(
    ref_intervals,
    target_subs,
    min_shift_s=0.20,
    max_shift_s=60.0,
    sensitivity="Balanced",
    progress_cb=None,
    stop_event=None,
):
    """Detect global and mid-video shifts for target_subs against ref_intervals."""
    if not ref_intervals:
        raise RuntimeError("Reference track has no detected speech/dialogue intervals.")
    if len(target_subs) == 0:
        raise RuntimeError("Target subtitle file has no events.")

    events_info, dialogue_indices = classify_subtitle_events(target_subs)
    if not dialogue_indices:
        raise RuntimeError("Target subtitle file has no usable dialogue events.")

    dialogue_events = [events_info[i] for i in dialogue_indices]
    max_lag_frames = max(10, int(round(max_shift_s * FPS)))
    deadzone_frames = int(round(min_shift_s * FPS))

    max_ref_s = max(e for _, e in ref_intervals)
    max_sub_s = max(info["end_ms"] / 1000.0 for info in events_info)
    total_frames = int(round((max(max_ref_s, max_sub_s) + 5.0) * FPS)) + 1

    if progress_cb is not None:
        progress_cb(70.0, "Building language-independent speech envelopes...")

    ref_bin, ref_onset = build_signal_arrays(ref_intervals, total_frames, fps=FPS)
    sub_intervals = [
        (max(0.0, info["start_ms"] / 1000.0), max(0.0, info["end_ms"] / 1000.0))
        for info in dialogue_events
    ]
    sub_bin, sub_onset = build_signal_arrays(sub_intervals, total_frames, fps=FPS)

    # Global coarse correlation across the entire subtitle span.
    g_start = max(0, int(round(dialogue_events[0]["start_ms"] * FPS / 1000.0)) - 25)
    g_end = min(
        total_frames,
        int(round(dialogue_events[-1]["end_ms"] * FPS / 1000.0)) + 25,
    )
    if progress_cb is not None:
        progress_cb(76.0, "Running global FFT cross-correlation...")
    global_curve = correlate_window_fft(
        ref_bin,
        ref_onset,
        sub_bin,
        sub_onset,
        g_start,
        g_end,
        -max_lag_frames,
        max_lag_frames,
    )
    global_peaks = find_top_peaks(
        global_curve, -max_lag_frames, num_peaks=6, min_sep_frames=20
    )
    global_lag = global_peaks[0][0] if global_peaks else 0

    # Local sliding windows for mid-video drift / jump detection.
    windows = build_dialogue_windows(dialogue_events, fps=FPS)
    switch_penalty = DETECTION_MODES.get(sensitivity, 0.85)
    curves = []
    if switch_penalty is not None and len(windows) > 1:
        for idx, win in enumerate(windows):
            if stop_event is not None and stop_event.is_set():
                raise InterruptedError("Detection cancelled by user.")
            curve = correlate_window_fft(
                ref_bin,
                ref_onset,
                sub_bin,
                sub_onset,
                win["f_start"],
                win["f_end"],
                -max_lag_frames,
                max_lag_frames,
            )
            curves.append(curve)
            if progress_cb is not None:
                frac = (idx + 1) / float(len(windows))
                progress_cb(
                    78.0 + frac * 15.0,
                    f"Analyzing local windows ({idx + 1}/{len(windows)})...",
                )
    else:
        curves = [global_curve]

    if progress_cb is not None:
        progress_cb(95.0, "Segmenting shifts and refining exact boundaries...")

    coarse_segs = segment_shifts_viterbi(
        windows,
        curves,
        -max_lag_frames,
        global_lag,
        global_peaks,
        deadzone_frames,
        switch_penalty,
    )

    segments = refine_breakpoints_and_segments(
        coarse_segs,
        windows,
        dialogue_events,
        ref_bin,
        ref_onset,
        sub_bin,
        sub_onset,
        min_shift_s,
        max_lag_frames,
    )

    # Map every dialogue index to its segment.
    seg_by_orig_idx = {}
    for seg in segments:
        for d_pos in range(seg["d_start"], seg["d_end"]):
            orig_i = dialogue_events[d_pos]["index"]
            seg_by_orig_idx[orig_i] = seg

    def _nearest_segment_for_time(mid_ms):
        best_seg = segments[0]
        best_dist = float("inf")
        for seg in segments:
            s_ms = dialogue_events[seg["d_start"]]["start_ms"]
            e_ms = dialogue_events[seg["d_end"] - 1]["end_ms"]
            if s_ms <= mid_ms <= e_ms:
                return seg
            dist = min(abs(mid_ms - s_ms), abs(mid_ms - e_ms))
            if dist < best_dist:
                best_dist = dist
                best_seg = seg
        return best_seg

    rows = []
    shifted_count = 0
    for idx, ev in enumerate(target_subs):
        info = events_info[idx]
        mid_ms = (info["start_ms"] + info["end_ms"]) * 0.5
        if info["is_comment"]:
            seg = None
            proposed_ms = 0
            seg_label = "-"
            conf = "-"
            status = "Comment"
        else:
            seg = seg_by_orig_idx.get(idx) or _nearest_segment_for_time(mid_ms)
            proposed_ms = seg["shift_ms"]
            seg_label = f"S{seg['seg_num']}"
            conf = seg["confidence"]
            if proposed_ms != 0:
                status = "Proposed"
                shifted_count += 1
            else:
                status = "In Sync"

        rows.append(
            {
                "row_idx": idx,
                "line_num": idx + 1,
                "seg_num": seg["seg_num"] if seg else 0,
                "seg_label": seg_label,
                "orig_start_ms": info["start_ms"],
                "orig_end_ms": info["end_ms"],
                "proposed_shift_ms": proposed_ms,
                "applied_shift_ms": 0,
                "confidence": conf,
                "status": status,
                "is_comment": info["is_comment"],
                "is_sign": info["is_sign"],
                "display_text": clean_event_text(ev),
            }
        )

    summary = {
        "total_lines": len(rows),
        "dialogue_lines": len(dialogue_events),
        "sign_lines": sum(1 for i in events_info if i["is_sign"]),
        "comment_lines": sum(1 for i in events_info if i["is_comment"]),
        "shifted_lines": shifted_count,
        "segment_count": len(segments),
        "ref_interval_count": len(ref_intervals),
    }

    del ref_bin, ref_onset, sub_bin, sub_onset, curves, global_curve
    gc.collect()
    return rows, segments, summary


# --- SAVE & ROW MUTATION ---
def save_working_subtitles(create_new=False):
    """Save current rows to a timestamped copy (or in-place if enabled)."""
    loaded_subs = APP_STATE.get("loaded_subs")
    sub_path = APP_STATE.get("sub_path")
    rows = APP_STATE.get("rows")
    if loaded_subs is None or not sub_path or not rows:
        return None

    overwrite = bool(APP_STATE["ui"]["overwrite_var"].get())
    if overwrite:
        out_path = build_output_path(sub_path, overwrite_in_place=True)
    elif create_new or APP_STATE.get("session_output_path") is None:
        out_path = build_output_path(sub_path, overwrite_in_place=False)
        APP_STATE["session_output_path"] = out_path
    else:
        out_path = Path(APP_STATE["session_output_path"]).resolve()
        if not is_path_within_dir(out_path, SCRIPT_DIR):
            out_path = build_output_path(sub_path, overwrite_in_place=False)
            APP_STATE["session_output_path"] = out_path

    out_subs = copy.deepcopy(loaded_subs)
    for row in rows:
        ev = out_subs[row["row_idx"]]
        shift_ms = int(row["applied_shift_ms"])
        new_start = row["orig_start_ms"] + shift_ms
        new_end = row["orig_end_ms"] + shift_ms
        if new_start < 0:
            dur = max(100, row["orig_end_ms"] - row["orig_start_ms"])
            new_start = 0
            new_end = max(dur, new_end)
        if new_end <= new_start:
            new_end = new_start + 100
        ev.start = int(new_start)
        ev.end = int(new_end)

    out_subs.save(str(out_path), encoding="utf-8")
    APP_STATE["ui"]["saved_path_var"].set(f"Saved: {out_path}")
    log_message(f"Saved output to: {out_path}")
    return out_path


# --- UI HELPERS ---
def log_message(text):
    """Append a timestamped message to the GUI log box (thread-safe via root.after)."""
    root = APP_STATE.get("root")
    if root is None:
        return

    def _append():
        log_widget = APP_STATE["ui"].get("log_text")
        if log_widget is None:
            return
        stamp = datetime.now().strftime("%H:%M:%S")
        log_widget.configure(state="normal")
        log_widget.insert(tk.END, f"[{stamp}] {text}\n")
        log_widget.see(tk.END)
        log_widget.configure(state="disabled")

    root.after(0, _append)


def set_status(text, progress=None):
    """Update status label and optional progress bar value."""
    status_var = APP_STATE["ui"].get("status_var")
    if status_var is not None:
        status_var.set(text)
    if progress is not None:
        prog_var = APP_STATE["ui"].get("progress_var")
        if prog_var is not None:
            prog_var.set(max(0.0, min(100.0, float(progress))))


def set_controls_busy(is_busy):
    """Toggle buttons when background analysis is running."""
    APP_STATE["worker_running"] = is_busy
    ui = APP_STATE["ui"]
    ui["detect_btn"].configure(state="disabled" if is_busy else "normal")
    ui["stop_btn"].configure(state="normal" if is_busy else "disabled")
    for key in (
        "apply_all_btn",
        "apply_sel_btn",
        "revert_sel_btn",
        "revert_all_btn",
        "apply_custom_btn",
        "save_new_btn",
    ):
        btn = ui.get(key)
        if btn is not None:
            has_rows = bool(APP_STATE["rows"])
            btn.configure(state=("disabled" if (is_busy or not has_rows) else "normal"))


def format_row_values(row):
    """Return tuple of Treeview cell values for a single row dict."""
    orig_str = f"{format_ms(row['orig_start_ms'])} -> {format_ms(row['orig_end_ms'])}"
    det_str = "-" if row["is_comment"] else format_shift_ms(row["proposed_shift_ms"])
    app_str = "-" if row["is_comment"] else format_shift_ms(row["applied_shift_ms"])
    prev_start = max(0, row["orig_start_ms"] + row["applied_shift_ms"])
    prev_end = max(prev_start + 100, row["orig_end_ms"] + row["applied_shift_ms"])
    prev_str = f"{format_ms(prev_start)} -> {format_ms(prev_end)}"
    status_str = row["status"]
    if row["confidence"] == "Low" and row["status"] == "Proposed":
        status_str = "Proposed (Low)"
    return (
        row["line_num"],
        row["seg_label"],
        orig_str,
        det_str,
        app_str,
        prev_str,
        status_str,
        row["display_text"],
    )


def get_row_tag(row):
    """Choose visual row tag name based on current row status."""
    if row["is_comment"]:
        return "comment"
    if row["status"] == "Applied":
        return "applied"
    if row["status"] == "Reverted":
        return "reverted"
    if row["status"] == "Proposed":
        return "low_conf" if row["confidence"] == "Low" else "proposed"
    return "in_sync"


def update_selection_label():
    """Update the live selected-rows counter label."""
    tree = APP_STATE["ui"].get("tree")
    sel_var = APP_STATE["ui"].get("selection_var")
    if tree is None or sel_var is None:
        return
    sel_var.set(f"Selected: {len(tree.selection())}")


def populate_segment_dropdown():
    """Populate the segment filter combobox from detected segments."""
    segments = APP_STATE["segments"]
    cb = APP_STATE["ui"]["segment_cb"]
    values = ["All Segments"]
    for seg in segments:
        start_line = seg["orig_ev_start"] + 1
        end_line = seg["orig_ev_end"] + 1
        values.append(
            f"S{seg['seg_num']}: Lines {start_line}-{end_line} "
            f"({format_shift_ms(seg['shift_ms'])}, {seg['confidence']})"
        )
    cb.configure(values=values)
    APP_STATE["ui"]["segment_filter_var"].set("All Segments")


def get_selected_segment_num():
    """Return integer segment number from the segment combobox, or 0 for all."""
    val = APP_STATE["ui"]["segment_filter_var"].get()
    if not val or val == "All Segments":
        return 0
    m = re.match(r"S(\d+):", val)
    return int(m.group(1)) if m else 0


def refresh_table():
    """Rebuild the Treeview rows according to active filters."""
    tree = APP_STATE["ui"]["tree"]
    prev_selection = set(tree.selection())
    tree.delete(*tree.get_children())

    shifted_only = bool(APP_STATE["ui"]["shifted_only_var"].get())
    seg_num = get_selected_segment_num()

    visible = []
    for row in APP_STATE["rows"]:
        if seg_num and row["seg_num"] != seg_num:
            continue
        if shifted_only and row["proposed_shift_ms"] == 0 and row["applied_shift_ms"] == 0:
            continue
        iid = str(row["row_idx"])
        tree.insert(
            "",
            tk.END,
            iid=iid,
            values=format_row_values(row),
            tags=(get_row_tag(row),),
        )
        visible.append(row["row_idx"])

    APP_STATE["visible_row_indices"] = visible
    restored = [iid for iid in prev_selection if tree.exists(iid)]
    if restored:
        tree.selection_set(restored)
    update_selection_label()


def refresh_single_rows(row_indices):
    """Update only specified rows in-place inside the Treeview."""
    tree = APP_STATE["ui"]["tree"]
    for idx in row_indices:
        iid = str(idx)
        if tree.exists(iid):
            row = APP_STATE["rows"][idx]
            tree.item(iid, values=format_row_values(row), tags=(get_row_tag(row),))
    update_selection_label()


# --- MULTI-SELECTION HANDLERS (Click / Shift / Ctrl / Ctrl+Shift) ---
def on_tree_button_click(event):
    """Handle row selection with full Click, Shift+Click, Ctrl+Click, Ctrl+Shift+Click."""
    tree = APP_STATE["ui"]["tree"]
    region = tree.identify_region(event.x, event.y)
    if region not in ("cell", "tree"):
        return  # Allow header sorting / column resize normally.

    clicked_iid = tree.identify_row(event.y)
    if not clicked_iid:
        return

    children = tree.get_children("")
    if not children:
        return

    try:
        clicked_pos = children.index(clicked_iid)
    except ValueError:
        return

    shift_down = bool(event.state & 0x0001)
    ctrl_down = bool(event.state & 0x0004)
    anchor_pos = APP_STATE.get("selection_anchor")

    if ctrl_down and shift_down and anchor_pos is not None:
        # Add contiguous range [anchor..clicked] to existing selection.
        lo = min(anchor_pos, clicked_pos)
        hi = max(anchor_pos, clicked_pos)
        current = list(tree.selection())
        existing = set(current)
        for iid in children[lo : hi + 1]:
            if iid not in existing:
                current.append(iid)
                existing.add(iid)
        tree.selection_set(current)
    elif shift_down and anchor_pos is not None:
        # Replace selection with contiguous range [anchor..clicked].
        lo = min(anchor_pos, clicked_pos)
        hi = max(anchor_pos, clicked_pos)
        tree.selection_set(children[lo : hi + 1])
    elif ctrl_down:
        # Toggle clicked item independently and update anchor.
        if clicked_iid in tree.selection():
            tree.selection_remove(clicked_iid)
        else:
            tree.selection_add(clicked_iid)
        APP_STATE["selection_anchor"] = clicked_pos
    else:
        # Plain click selects only the clicked row and sets anchor.
        tree.selection_set(clicked_iid)
        APP_STATE["selection_anchor"] = clicked_pos

    tree.focus(clicked_iid)
    tree.focus_set()
    update_selection_label()
    return "break"


def on_tree_select_all(_event=None):
    """Select all currently visible rows in the Treeview."""
    tree = APP_STATE["ui"]["tree"]
    children = tree.get_children("")
    if children:
        tree.selection_set(children)
        APP_STATE["selection_anchor"] = 0
        update_selection_label()
    return "break"


def on_tree_clear_selection(_event=None):
    """Clear all selected rows in the Treeview."""
    tree = APP_STATE["ui"]["tree"]
    tree.selection_remove(tree.selection())
    APP_STATE["selection_anchor"] = None
    update_selection_label()
    return "break"


# --- ACTION HANDLERS ---
def apply_shift_to_rows(row_indices, custom_shift_ms=None):
    """Apply proposed (or custom) shift to given row indices and auto-save."""
    if not row_indices or not APP_STATE["rows"]:
        return

    updated = []
    for idx in row_indices:
        row = APP_STATE["rows"][idx]
        if row["is_comment"] and custom_shift_ms is None:
            continue
        target_ms = (
            int(custom_shift_ms)
            if custom_shift_ms is not None
            else int(row["proposed_shift_ms"])
        )
        row["applied_shift_ms"] = target_ms
        if target_ms != 0:
            row["status"] = "Applied"
        else:
            row["status"] = "Comment" if row["is_comment"] else "In Sync"
        updated.append(idx)

    if not updated:
        return

    refresh_single_rows(updated)
    if APP_STATE["ui"]["shifted_only_var"].get():
        refresh_table()
    try:
        save_working_subtitles(create_new=False)
    except Exception as exc:
        messagebox.showerror("Save Error", str(exc))
    update_summary_banner()


def revert_rows(row_indices):
    """Revert given row indices back to original timestamps and auto-save."""
    if not row_indices or not APP_STATE["rows"]:
        return

    updated = []
    for idx in row_indices:
        row = APP_STATE["rows"][idx]
        row["applied_shift_ms"] = 0
        if row["is_comment"]:
            row["status"] = "Comment"
        elif row["proposed_shift_ms"] != 0:
            row["status"] = "Reverted"
        else:
            row["status"] = "In Sync"
        updated.append(idx)

    refresh_single_rows(updated)
    if APP_STATE["ui"]["shifted_only_var"].get():
        refresh_table()
    try:
        save_working_subtitles(create_new=False)
    except Exception as exc:
        messagebox.showerror("Save Error", str(exc))
    update_summary_banner()


def get_selected_row_indices():
    """Return sorted list of row_idx values currently selected in the Treeview."""
    tree = APP_STATE["ui"]["tree"]
    indices = []
    for iid in tree.selection():
        try:
            indices.append(int(iid))
        except ValueError:
            continue
    return sorted(indices)


def on_apply_all_proposed():
    indices = [
        r["row_idx"]
        for r in APP_STATE["rows"]
        if not r["is_comment"] and r["proposed_shift_ms"] != 0
    ]
    if not indices:
        messagebox.showinfo("Nothing to Apply", "No rows have a proposed shift.")
        return
    apply_shift_to_rows(indices)


def on_apply_selected():
    indices = get_selected_row_indices()
    if not indices:
        messagebox.showinfo("No Selection", "Select one or more rows first.")
        return
    apply_shift_to_rows(indices)


def on_revert_selected():
    indices = get_selected_row_indices()
    if not indices:
        messagebox.showinfo("No Selection", "Select one or more rows first.")
        return
    revert_rows(indices)


def on_revert_all():
    indices = [r["row_idx"] for r in APP_STATE["rows"]]
    if not indices:
        return
    revert_rows(indices)


def on_apply_custom():
    indices = get_selected_row_indices()
    if not indices:
        messagebox.showinfo("No Selection", "Select one or more rows first.")
        return
    raw = APP_STATE["ui"]["custom_shift_var"].get().strip().replace(",", ".")
    try:
        custom_s = float(raw)
    except ValueError:
        messagebox.showerror("Invalid Shift", "Enter a valid number of seconds (e.g. -1.5 or 2.25).")
        return
    custom_ms = int(round(custom_s * 1000.0))
    apply_shift_to_rows(indices, custom_shift_ms=custom_ms)


def on_select_shifted():
    tree = APP_STATE["ui"]["tree"]
    to_select = []
    for row in APP_STATE["rows"]:
        iid = str(row["row_idx"])
        if tree.exists(iid) and (
            row["proposed_shift_ms"] != 0 or row["applied_shift_ms"] != 0
        ):
            to_select.append(iid)
    tree.selection_set(to_select)
    update_selection_label()


def on_select_segment_rows():
    seg_num = get_selected_segment_num()
    if seg_num == 0:
        on_tree_select_all()
        return
    tree = APP_STATE["ui"]["tree"]
    to_select = []
    for row in APP_STATE["rows"]:
        iid = str(row["row_idx"])
        if row["seg_num"] == seg_num and tree.exists(iid):
            to_select.append(iid)
    tree.selection_set(to_select)
    update_selection_label()


def on_save_new_copy():
    if not APP_STATE["rows"]:
        return
    try:
        save_working_subtitles(create_new=True)
    except Exception as exc:
        messagebox.showerror("Save Error", str(exc))


def update_summary_banner():
    """Update the summary label showing shifted/applied/reverted counts."""
    rows = APP_STATE["rows"]
    if not rows:
        APP_STATE["ui"]["summary_var"].set("No analysis results yet.")
        return
    seg_count = len(APP_STATE["segments"])
    proposed = sum(1 for r in rows if r["proposed_shift_ms"] != 0)
    applied = sum(1 for r in rows if r["applied_shift_ms"] != 0)
    reverted = sum(1 for r in rows if r["status"] == "Reverted")
    APP_STATE["ui"]["summary_var"].set(
        f"Segments: {seg_count} | Total lines: {len(rows)} | "
        f"Detected shifts: {proposed} | Applied: {applied} | Reverted: {reverted}"
    )


# --- FILE SCANNING & STREAM PROBING ---
def perform_folder_scan(folder_path=None):
    """Scan active directory for videos and subtitles and populate comboboxes."""
    if folder_path is not None:
        APP_STATE["active_dir"] = Path(folder_path).resolve()
        APP_STATE["ui"]["folder_var"].set(str(APP_STATE["active_dir"]))

    recursive = bool(APP_STATE["ui"]["recursive_var"].get())
    videos, subs = scan_media_files(APP_STATE["active_dir"], recursive=recursive)
    APP_STATE["scanned_videos"] = videos
    APP_STATE["scanned_subs"] = subs

    base = APP_STATE["active_dir"]
    video_labels = [str(p.relative_to(base)) for p in videos]
    sub_labels = [str(p.relative_to(base)) for p in subs]

    APP_STATE["ui"]["video_cb"].configure(values=video_labels)
    APP_STATE["ui"]["sub_cb"].configure(values=sub_labels)

    log_message(
        f"Scanned '{base}' (recursive={recursive}): "
        f"{len(videos)} video(s), {len(subs)} subtitle(s)."
    )

    if videos:
        APP_STATE["ui"]["video_var"].set(video_labels[0])
        select_video_path(videos[0])
    else:
        APP_STATE["ui"]["video_var"].set("")
        if subs:
            APP_STATE["ui"]["sub_var"].set(sub_labels[0])
            APP_STATE["sub_path"] = subs[0]


def select_video_path(video_path):
    """Set active video, auto-match subtitle by stem if present, and probe streams."""
    APP_STATE["video_path"] = Path(video_path).resolve()
    APP_STATE["session_output_path"] = None

    # Auto-match subtitle with matching stem in scanned list.
    vid_stem = APP_STATE["video_path"].stem.lower()
    matched_sub = None
    for sub in APP_STATE["scanned_subs"]:
        if sub.stem.lower() == vid_stem or sub.stem.lower().startswith(vid_stem + "."):
            matched_sub = sub
            break
    if matched_sub is not None:
        APP_STATE["sub_path"] = matched_sub
        try:
            rel = str(matched_sub.relative_to(APP_STATE["active_dir"]))
        except ValueError:
            rel = str(matched_sub)
        APP_STATE["ui"]["sub_var"].set(rel)

    set_status(f"Probing streams for '{APP_STATE['video_path'].name}'...")
    worker = threading.Thread(
        target=_probe_worker,
        args=(APP_STATE["video_path"],),
        daemon=True,
    )
    worker.start()


def _probe_worker(video_path):
    """Background worker to inspect streams via ffprobe."""
    try:
        info = probe_video_streams(video_path)
    except Exception as exc:
        def _err():
            set_status("Stream probe failed.")
            log_message(f"Probe error: {exc}")
        APP_STATE["root"].after(0, _err)
        return

    def _apply_probe():
        if APP_STATE.get("video_path") != video_path:
            return
        APP_STATE["video_duration_s"] = info["duration_s"]
        APP_STATE["text_sub_streams"] = info["text_sub_streams"]
        APP_STATE["bitmap_sub_count"] = info["bitmap_sub_count"]
        APP_STATE["audio_streams"] = info["audio_streams"]

        sub_cb = APP_STATE["ui"]["sub_track_cb"]
        aud_cb = APP_STATE["ui"]["audio_track_cb"]

        sub_labels = [s["label"] for s in info["text_sub_streams"]]
        if sub_labels:
            sub_cb.configure(values=sub_labels, state="readonly")
            APP_STATE["ui"]["sub_track_var"].set(sub_labels[0])
        else:
            empty_msg = (
                f"No text subtitles ({info['bitmap_sub_count']} bitmap ignored)"
                if info["bitmap_sub_count"] > 0
                else "No embedded text subtitles"
            )
            sub_cb.configure(values=[empty_msg], state="disabled")
            APP_STATE["ui"]["sub_track_var"].set(empty_msg)

        aud_labels = [a["label"] for a in info["audio_streams"]]
        if aud_labels:
            aud_cb.configure(values=aud_labels, state="readonly")
            APP_STATE["ui"]["audio_track_var"].set(aud_labels[0])
        else:
            aud_cb.configure(values=["No audio tracks"], state="disabled")
            APP_STATE["ui"]["audio_track_var"].set("No audio tracks")

        dur_str = format_duration_s(info["duration_s"])
        set_status(
            f"Ready ({dur_str}) | Text subs: {len(sub_labels)} | "
            f"Audio tracks: {len(aud_labels)}"
        )
        log_message(
            f"Probed '{video_path.name}' ({dur_str}): "
            f"{len(sub_labels)} text sub(s), {info['bitmap_sub_count']} bitmap sub(s), "
            f"{len(aud_labels)} audio track(s)."
        )

    APP_STATE["root"].after(0, _apply_probe)


def on_browse_folder():
    chosen = filedialog.askdirectory(initialdir=str(APP_STATE["active_dir"]))
    if chosen:
        perform_folder_scan(chosen)


def on_browse_video():
    chosen = filedialog.askopenfilename(
        initialdir=str(APP_STATE["active_dir"]),
        filetypes=[
            ("Video files", "*.mkv *.mp4 *.avi *.mov *.webm *.m4v *.ts *.flv *.wmv"),
            ("All files", "*.*"),
        ],
    )
    if chosen:
        path = Path(chosen).resolve()
        APP_STATE["ui"]["video_var"].set(str(path))
        select_video_path(path)


def on_browse_sub():
    chosen = filedialog.askopenfilename(
        initialdir=str(APP_STATE["active_dir"]),
        filetypes=[
            ("Subtitle files", "*.srt *.ass *.ssa *.vtt *.sub"),
            ("All files", "*.*"),
        ],
    )
    if chosen:
        path = Path(chosen).resolve()
        APP_STATE["sub_path"] = path
        APP_STATE["session_output_path"] = None
        APP_STATE["ui"]["sub_var"].set(str(path))


def on_video_combo_selected(_event=None):
    sel = APP_STATE["ui"]["video_var"].get().strip()
    if not sel:
        return
    base = APP_STATE["active_dir"]
    candidate = (base / sel).resolve()
    if candidate.exists() and is_path_within_dir(candidate, base):
        select_video_path(candidate)


def on_sub_combo_selected(_event=None):
    sel = APP_STATE["ui"]["sub_var"].get().strip()
    if not sel:
        return
    base = APP_STATE["active_dir"]
    candidate = (base / sel).resolve()
    if candidate.exists() and is_path_within_dir(candidate, base):
        APP_STATE["sub_path"] = candidate
        APP_STATE["session_output_path"] = None


# --- DETECTION WORKFLOW ---
def on_detect_clicks():
    """Validate inputs and start background shift detection worker."""
    if APP_STATE["worker_running"]:
        return

    video_path = APP_STATE.get("video_path")
    sub_path = APP_STATE.get("sub_path")
    if not video_path or not Path(video_path).exists():
        messagebox.showerror("Missing Video", "Please select a valid video file.")
        return
    if not sub_path or not Path(sub_path).exists():
        messagebox.showerror("Missing Subtitle", "Please select a valid subtitle file.")
        return

    try:
        min_shift_s = float(
            APP_STATE["ui"]["deadzone_var"].get().strip().replace(",", ".")
        )
        max_shift_s = float(
            APP_STATE["ui"]["max_shift_var"].get().strip().replace(",", ".")
        )
        if min_shift_s < 0 or max_shift_s <= 0:
            raise ValueError("Values must be positive.")
    except ValueError:
        messagebox.showerror(
            "Invalid Settings",
            "Please enter valid numeric values for 'Ignore shifts <=' and 'Max shift'.",
        )
        return

    mode = APP_STATE["ui"]["mode_var"].get()
    sensitivity = APP_STATE["ui"]["sensitivity_var"].get()

    sub_track_idx = APP_STATE["ui"]["sub_track_cb"].current()
    aud_track_idx = APP_STATE["ui"]["audio_track_cb"].current()

    selected_sub_stream = (
        APP_STATE["text_sub_streams"][sub_track_idx]
        if 0 <= sub_track_idx < len(APP_STATE["text_sub_streams"])
        else None
    )
    selected_audio_stream = (
        APP_STATE["audio_streams"][aud_track_idx]
        if 0 <= aud_track_idx < len(APP_STATE["audio_streams"])
        else None
    )

    APP_STATE["stop_event"].clear()
    APP_STATE["session_output_path"] = None
    set_controls_busy(True)
    set_status("Loading target subtitles...", 2.0)

    worker = threading.Thread(
        target=_detect_worker,
        args=(
            Path(video_path).resolve(),
            Path(sub_path).resolve(),
            mode,
            selected_sub_stream,
            selected_audio_stream,
            APP_STATE["video_duration_s"],
            min_shift_s,
            max_shift_s,
            sensitivity,
        ),
        daemon=True,
    )
    worker.start()


def on_stop_clicked():
    APP_STATE["stop_event"].set()
    set_status("Stopping analysis...")


def _detect_worker(
    video_path,
    sub_path,
    mode,
    selected_sub_stream,
    selected_audio_stream,
    duration_s,
    min_shift_s,
    max_shift_s,
    sensitivity,
):
    """Background worker implementing Gate 1 -> Gate 2 fallback and alignment."""
    stop_event = APP_STATE["stop_event"]

    def _progress(pct, msg):
        APP_STATE["root"].after(0, lambda: set_status(msg, pct))

    try:
        target_subs, enc = load_subtitle_file(sub_path)
        log_message(
            f"Loaded target subtitle '{sub_path.name}' "
            f"({len(target_subs)} events, encoding={enc})."
        )

        gate_used = None
        ref_intervals = None

        # Gate 1: Try embedded text subtitles if mode is "embedded".
        if mode == "embedded":
            if selected_sub_stream is not None:
                _progress(
                    15.0,
                    f"Gate 1: Extracting embedded track {selected_sub_stream['label']}...",
                )
                try:
                    ref_intervals, total_ref_events = extract_embedded_subtitles(
                        video_path, selected_sub_stream
                    )
                    gate_used = f"Gate 1: Embedded Subtitles ({selected_sub_stream['language']})"
                    log_message(
                        f"Gate 1 extracted {len(ref_intervals)} dialogue intervals "
                        f"from {total_ref_events} embedded subtitle events."
                    )
                except Exception as exc:
                    log_message(
                        f"Gate 1 failed ({exc}). Falling back to Gate 2 (Audio VAD)..."
                    )
            else:
                log_message(
                    "Gate 1 found no embedded text subtitle tracks. "
                    "Falling back to Gate 2 (Audio VAD)..."
                )

        # Gate 2: Audio Speech Activity (Silero VAD).
        if ref_intervals is None:
            if selected_audio_stream is None:
                raise RuntimeError(
                    "No usable embedded text subtitles and no audio track found in the video."
                )
            _progress(10.0, "Gate 2: Analyzing audio speech activity (Silero VAD)...")
            ref_intervals, vad_engine = extract_audio_vad_intervals(
                video_path,
                selected_audio_stream["index"],
                duration_s=duration_s,
                stop_event=stop_event,
                progress_cb=_progress,
            )
            gate_used = f"Gate 2: Audio ({vad_engine}, {selected_audio_stream['language']})"
            log_message(
                f"Gate 2 ({vad_engine}) detected {len(ref_intervals)} speech intervals."
            )

        rows, segments, summary = detect_subtitle_shifts(
            ref_intervals,
            target_subs,
            min_shift_s=min_shift_s,
            max_shift_s=max_shift_s,
            sensitivity=sensitivity,
            progress_cb=_progress,
            stop_event=stop_event,
        )

        def _finish_ok():
            APP_STATE["loaded_subs"] = target_subs
            APP_STATE["sub_encoding"] = enc
            APP_STATE["rows"] = rows
            APP_STATE["segments"] = segments
            APP_STATE["selection_anchor"] = None
            populate_segment_dropdown()
            refresh_table()
            update_summary_banner()
            APP_STATE["ui"]["saved_path_var"].set(
                "Not saved yet (click Apply/Revert or Save New Copy)."
            )
            set_status(
                f"Done via {gate_used} | {summary['segment_count']} segment(s) | "
                f"{summary['shifted_lines']}/{summary['total_lines']} shifted",
                100.0,
            )
            log_message(
                f"Analysis complete via {gate_used}: "
                f"{summary['segment_count']} segment(s), "
                f"{summary['dialogue_lines']} dialogue, "
                f"{summary['sign_lines']} sign/non-dialogue, "
                f"{summary['comment_lines']} comment, "
                f"{summary['shifted_lines']} shifted (> {min_shift_s:.2f}s)."
            )
            for seg in segments:
                log_message(
                    f"  S{seg['seg_num']}: lines {seg['orig_ev_start'] + 1}-"
                    f"{seg['orig_ev_end'] + 1} | shift={format_shift_ms(seg['shift_ms'])} "
                    f"| conf={seg['confidence']} (score={seg['score']:.2f})"
                )
            set_controls_busy(False)

        APP_STATE["root"].after(0, _finish_ok)

    except InterruptedError:
        def _finish_cancel():
            set_status("Detection cancelled.", 0.0)
            log_message("Detection cancelled by user.")
            set_controls_busy(False)
        APP_STATE["root"].after(0, _finish_cancel)
    except Exception as exc:
        def _finish_err():
            set_status("Detection failed.", 0.0)
            log_message(f"Error: {exc}")
            messagebox.showerror("Detection Error", str(exc))
            set_controls_busy(False)
        APP_STATE["root"].after(0, _finish_err)


# --- GUI CONSTRUCTION ---
def build_ui(root):
    """Build the complete Tkinter/ttk GUI layout."""
    style = ttk.Style()
    style.theme_use("clam")

    ui = APP_STATE["ui"]

    # Tk Variables
    ui["folder_var"] = tk.StringVar(value=str(APP_STATE["active_dir"]))
    ui["recursive_var"] = tk.BooleanVar(value=False)
    ui["video_var"] = tk.StringVar(value="")
    ui["sub_var"] = tk.StringVar(value="")
    ui["mode_var"] = tk.StringVar(value="embedded")
    ui["sub_track_var"] = tk.StringVar(value="")
    ui["audio_track_var"] = tk.StringVar(value="")
    ui["deadzone_var"] = tk.StringVar(value="0.20")
    ui["max_shift_var"] = tk.StringVar(value="60.0")
    ui["sensitivity_var"] = tk.StringVar(value="Balanced")
    ui["progress_var"] = tk.DoubleVar(value=0.0)
    ui["status_var"] = tk.StringVar(value="Ready.")
    ui["summary_var"] = tk.StringVar(value="No analysis results yet.")
    ui["segment_filter_var"] = tk.StringVar(value="All Segments")
    ui["shifted_only_var"] = tk.BooleanVar(value=False)
    ui["selection_var"] = tk.StringVar(value="Selected: 0")
    ui["custom_shift_var"] = tk.StringVar(value="0.00")
    ui["overwrite_var"] = tk.BooleanVar(value=False)
    ui["saved_path_var"] = tk.StringVar(value="Output auto-saves in script folder.")

    main = ttk.Frame(root, padding=10)
    main.pack(fill=tk.BOTH, expand=True)

    # Section A: Workspace & File Selection
    files_frame = ttk.LabelFrame(main, text="1. Workspace & Files", padding=8)
    files_frame.pack(fill=tk.X, pady=(0, 6))

    row0 = ttk.Frame(files_frame)
    row0.pack(fill=tk.X, pady=(0, 4))
    ttk.Label(row0, text="Folder:").pack(side=tk.LEFT, padx=(0, 6))
    ttk.Entry(row0, textvariable=ui["folder_var"]).pack(
        side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 6)
    )
    ttk.Button(row0, text="Browse Folder...", command=on_browse_folder).pack(
        side=tk.LEFT, padx=(0, 6)
    )
    ttk.Checkbutton(
        row0,
        text="Recursive Scan",
        variable=ui["recursive_var"],
        command=lambda: perform_folder_scan(ui["folder_var"].get()),
    ).pack(side=tk.LEFT, padx=(0, 6))
    ttk.Button(
        row0,
        text="Rescan",
        command=lambda: perform_folder_scan(ui["folder_var"].get()),
    ).pack(side=tk.LEFT)

    row1 = ttk.Frame(files_frame)
    row1.pack(fill=tk.X)
    row1.columnconfigure(1, weight=1)
    row1.columnconfigure(4, weight=1)

    ttk.Label(row1, text="Video:").grid(row=0, column=0, sticky=tk.W, padx=(0, 6))
    ui["video_cb"] = ttk.Combobox(row1, textvariable=ui["video_var"], state="readonly")
    ui["video_cb"].grid(row=0, column=1, sticky=tk.EW, padx=(0, 4))
    ui["video_cb"].bind("<<ComboboxSelected>>", on_video_combo_selected)
    ttk.Button(row1, text="Browse...", command=on_browse_video, width=9).grid(
        row=0, column=2, padx=(0, 14)
    )

    ttk.Label(row1, text="Subtitle:").grid(row=0, column=3, sticky=tk.W, padx=(0, 6))
    ui["sub_cb"] = ttk.Combobox(row1, textvariable=ui["sub_var"], state="readonly")
    ui["sub_cb"].grid(row=0, column=4, sticky=tk.EW, padx=(0, 4))
    ui["sub_cb"].bind("<<ComboboxSelected>>", on_sub_combo_selected)
    ttk.Button(row1, text="Browse...", command=on_browse_sub, width=9).grid(
        row=0, column=5
    )

    # Section B: Comparison Mode & Detection Settings
    mode_frame = ttk.LabelFrame(
        main, text="2. Comparison Mode & Detection Settings", padding=8
    )
    mode_frame.pack(fill=tk.X, pady=(0, 6))

    mrow0 = ttk.Frame(mode_frame)
    mrow0.pack(fill=tk.X, pady=(0, 4))
    ttk.Radiobutton(
        mrow0,
        text="Embedded Video Subtitles (Auto-fallback to Audio VAD if missing)",
        variable=ui["mode_var"],
        value="embedded",
    ).pack(side=tk.LEFT, padx=(0, 18))
    ttk.Radiobutton(
        mrow0,
        text="Video Audio (Speech Activity / Silero VAD)",
        variable=ui["mode_var"],
        value="audio",
    ).pack(side=tk.LEFT)

    mrow1 = ttk.Frame(mode_frame)
    mrow1.pack(fill=tk.X, pady=(0, 6))
    mrow1.columnconfigure(1, weight=1)
    mrow1.columnconfigure(3, weight=1)
    ttk.Label(mrow1, text="Subtitle Track:").grid(row=0, column=0, sticky=tk.W, padx=(0, 6))
    ui["sub_track_cb"] = ttk.Combobox(
        mrow1, textvariable=ui["sub_track_var"], state="disabled"
    )
    ui["sub_track_cb"].grid(row=0, column=1, sticky=tk.EW, padx=(0, 14))
    ttk.Label(mrow1, text="Audio Track:").grid(row=0, column=2, sticky=tk.W, padx=(0, 6))
    ui["audio_track_cb"] = ttk.Combobox(
        mrow1, textvariable=ui["audio_track_var"], state="disabled"
    )
    ui["audio_track_cb"].grid(row=0, column=3, sticky=tk.EW)

    mrow2 = ttk.Frame(mode_frame)
    mrow2.pack(fill=tk.X)
    ttk.Label(mrow2, text="Ignore shifts <= (s):").pack(side=tk.LEFT, padx=(0, 4))
    ttk.Entry(mrow2, textvariable=ui["deadzone_var"], width=6).pack(
        side=tk.LEFT, padx=(0, 12)
    )
    ttk.Label(mrow2, text="Max shift (s):").pack(side=tk.LEFT, padx=(0, 4))
    ttk.Entry(mrow2, textvariable=ui["max_shift_var"], width=6).pack(
        side=tk.LEFT, padx=(0, 12)
    )
    ttk.Label(mrow2, text="Detection Mode:").pack(side=tk.LEFT, padx=(0, 4))
    ttk.Combobox(
        mrow2,
        textvariable=ui["sensitivity_var"],
        values=list(DETECTION_MODES.keys()),
        state="readonly",
        width=26,
    ).pack(side=tk.LEFT, padx=(0, 14))

    ui["stop_btn"] = ttk.Button(
        mrow2, text="Stop", command=on_stop_clicked, state="disabled", width=8
    )
    ui["stop_btn"].pack(side=tk.RIGHT, padx=(6, 0))
    ui["detect_btn"] = ttk.Button(
        mrow2, text="Detect Shifts", command=on_detect_clicks, width=15
    )
    ui["detect_btn"].pack(side=tk.RIGHT)

    prog_row = ttk.Frame(mode_frame)
    prog_row.pack(fill=tk.X, pady=(6, 0))
    ttk.Progressbar(
        prog_row, variable=ui["progress_var"], maximum=100.0
    ).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 10))
    ttk.Label(prog_row, textvariable=ui["status_var"], width=48, anchor=tk.E).pack(
        side=tk.RIGHT
    )

    # Section C: Segments & Filter Bar
    filter_frame = ttk.Frame(main, padding=(2, 2))
    filter_frame.pack(fill=tk.X, pady=(0, 4))
    ttk.Label(
        filter_frame, textvariable=ui["summary_var"], font=("TkDefaultFont", 9, "bold")
    ).pack(side=tk.LEFT, padx=(0, 14))

    ttk.Label(filter_frame, textvariable=ui["selection_var"]).pack(side=tk.RIGHT)
    ttk.Checkbutton(
        filter_frame,
        text="Show Shifted Only",
        variable=ui["shifted_only_var"],
        command=refresh_table,
    ).pack(side=tk.RIGHT, padx=(0, 12))
    ttk.Button(
        filter_frame,
        text="Select Segment Rows",
        command=on_select_segment_rows,
    ).pack(side=tk.RIGHT, padx=(0, 8))
    ui["segment_cb"] = ttk.Combobox(
        filter_frame,
        textvariable=ui["segment_filter_var"],
        values=["All Segments"],
        state="readonly",
        width=32,
    )
    ui["segment_cb"].pack(side=tk.RIGHT, padx=(0, 6))
    ui["segment_cb"].bind("<<ComboboxSelected>>", lambda _e: refresh_table())

    # Section D: Interactive Preview Table
    table_frame = ttk.Frame(main)
    table_frame.pack(fill=tk.BOTH, expand=True, pady=(0, 6))

    columns = (
        "line",
        "seg",
        "orig",
        "detected",
        "applied",
        "preview",
        "status",
        "text",
    )
    tree = ttk.Treeview(
        table_frame,
        columns=columns,
        show="headings",
        selectmode="extended",
    )
    ui["tree"] = tree

    headings = {
        "line": ("#", 46, tk.CENTER),
        "seg": ("Seg", 46, tk.CENTER),
        "orig": ("Original Time", 185, tk.CENTER),
        "detected": ("Detected Shift", 92, tk.CENTER),
        "applied": ("Applied Shift", 88, tk.CENTER),
        "preview": ("Preview Time", 185, tk.CENTER),
        "status": ("Status", 104, tk.CENTER),
        "text": ("Subtitle Text", 390, tk.W),
    }
    for col_id, (label, width, anchor) in headings.items():
        tree.heading(col_id, text=label)
        tree.column(col_id, width=width, anchor=anchor, stretch=(col_id == "text"))

    tree.tag_configure("in_sync", foreground="#555555")
    tree.tag_configure("proposed", background="#fff6d6", foreground="#111111")
    tree.tag_configure("applied", background="#dff5e1", foreground="#111111")
    tree.tag_configure("reverted", background="#e8eef7", foreground="#111111")
    tree.tag_configure("low_conf", background="#ffe6de", foreground="#111111")
    tree.tag_configure("comment", foreground="#888888")

    # Explicit multi-selection bindings supporting Click, Shift, Ctrl, Ctrl+Shift.
    tree.bind("<Button-1>", on_tree_button_click)
    tree.bind("<Control-a>", on_tree_select_all)
    tree.bind("<Control-A>", on_tree_select_all)
    tree.bind("<Escape>", on_tree_clear_selection)

    vsb = ttk.Scrollbar(table_frame, orient=tk.VERTICAL, command=tree.yview)
    hsb = ttk.Scrollbar(table_frame, orient=tk.HORIZONTAL, command=tree.xview)
    tree.configure(yscrollcommand=vsb.set, xscrollcommand=hsb.set)
    tree.grid(row=0, column=0, sticky="nsew")
    vsb.grid(row=0, column=1, sticky="ns")
    hsb.grid(row=1, column=0, sticky="ew")
    table_frame.rowconfigure(0, weight=1)
    table_frame.columnconfigure(0, weight=1)

    # Section E: Apply / Revert / Save Bar
    actions_frame = ttk.LabelFrame(main, text="3. Apply / Revert & Save", padding=6)
    actions_frame.pack(fill=tk.X, pady=(0, 6))

    arow0 = ttk.Frame(actions_frame)
    arow0.pack(fill=tk.X, pady=(0, 4))
    ui["apply_all_btn"] = ttk.Button(
        arow0, text="Apply All Proposed", command=on_apply_all_proposed, state="disabled"
    )
    ui["apply_all_btn"].pack(side=tk.LEFT, padx=(0, 5))
    ui["apply_sel_btn"] = ttk.Button(
        arow0, text="Apply Selected", command=on_apply_selected, state="disabled"
    )
    ui["apply_sel_btn"].pack(side=tk.LEFT, padx=(0, 5))
    ui["revert_sel_btn"] = ttk.Button(
        arow0, text="Revert Selected", command=on_revert_selected, state="disabled"
    )
    ui["revert_sel_btn"].pack(side=tk.LEFT, padx=(0, 5))
    ui["revert_all_btn"] = ttk.Button(
        arow0, text="Revert All", command=on_revert_all, state="disabled"
    )
    ui["revert_all_btn"].pack(side=tk.LEFT, padx=(0, 12))
    ttk.Button(arow0, text="Select Shifted", command=on_select_shifted).pack(
        side=tk.LEFT, padx=(0, 16)
    )

    ttk.Label(arow0, text="Custom (s):").pack(side=tk.LEFT, padx=(0, 4))
    ttk.Entry(arow0, textvariable=ui["custom_shift_var"], width=7).pack(
        side=tk.LEFT, padx=(0, 4)
    )
    ui["apply_custom_btn"] = ttk.Button(
        arow0,
        text="Apply Custom to Selected",
        command=on_apply_custom,
        state="disabled",
    )
    ui["apply_custom_btn"].pack(side=tk.LEFT)

    ui["save_new_btn"] = ttk.Button(
        arow0, text="Save New Copy", command=on_save_new_copy, state="disabled"
    )
    ui["save_new_btn"].pack(side=tk.RIGHT)

    arow1 = ttk.Frame(actions_frame)
    arow1.pack(fill=tk.X)
    ttk.Checkbutton(
        arow1,
        text="Overwrite original in-place",
        variable=ui["overwrite_var"],
    ).pack(side=tk.LEFT, padx=(0, 14))
    ttk.Label(arow1, textvariable=ui["saved_path_var"], foreground="#333333").pack(
        side=tk.LEFT, fill=tk.X, expand=True
    )

    # Section F: Compact Console Log
    log_frame = ttk.LabelFrame(main, text="Log", padding=4)
    log_frame.pack(fill=tk.X)
    log_text = tk.Text(
        log_frame,
        height=5,
        wrap=tk.WORD,
        state="disabled",
        bg="#1e1e1e",
        fg="#e8e8e8",
        font=("Consolas", 9),
    )
    ui["log_text"] = log_text
    log_scroll = ttk.Scrollbar(log_frame, orient=tk.VERTICAL, command=log_text.yview)
    log_text.configure(yscrollcommand=log_scroll.set)
    log_text.pack(side=tk.LEFT, fill=tk.X, expand=True)
    log_scroll.pack(side=tk.RIGHT, fill=tk.Y)


def main():
    root = tk.Tk()
    root.title("Subtitle Shift Detector & Sync Tool")
    root.geometry("1220x780")
    root.minsize(980, 620)
    APP_STATE["root"] = root

    build_ui(root)
    log_message(
        f"Started. Silero VAD available: {HAS_SILERO_VAD}. "
        "Click / Shift+Click / Ctrl+Click / Ctrl+Shift+Click supported in table."
    )
    perform_folder_scan(SCRIPT_DIR)
    root.mainloop()


if __name__ == "__main__":
    main()
