# Subtitle Shift Detector & Sync Tool

A 100% offline, standalone Python GUI utility built with **Tkinter**, **FFmpeg**, **Silero VAD**, **NumPy**, **SciPy**, and **pysubs2** for **language-independent detection and correction of subtitle timing shifts**.

It compares your external subtitle file (`.srt`, `.ass`, `.ssa`, `.vtt`, `.sub`) against the video using **two detection gates** — regardless of whether the spoken audio and subtitle text are in different languages, and even when line counts differ or extra signs/captions are present.

---

## Key Features

- **Two-Gate Language-Independent Detection**
  - **Gate 1 (Embedded Video Subtitles):** Probes the video with `ffprobe` for embedded text subtitle tracks (skipping bitmap tracks such as PGS/VobSub) and aligns speech/dialogue timing envelopes via FFT cross-correlation.
  - **Gate 2 (Audio Speech Activity / Silero VAD):** Automatically used as a fallback if no usable embedded text subtitles exist, or selectable directly via radio button. Streams mono 16 kHz audio in 300-second chunks via `ffmpeg` to keep memory usage low.
- **Global & Mid-Video Shift Segmentation**
  - Detects both uniform offsets and piecewise mid-video jumps (e.g., commercial cuts, OP/ED differences, alternate releases) using sliding-window FFT Pearson correlation, onset matching, Viterbi dynamic programming, and per-line boundary refinement.
  - Automatically filters out ASS drawings, positioned signs, credits, and comments during alignment so they do not skew shift detection.
- **Configurable Deadzone (Default: `0.20s`)**
  - Tiny timing differences at or below the threshold (default `0.20` seconds) are ignored and reported as `In Sync`.
- **Interactive Multi-Select Preview Table**
  - Displays every line's original timestamps, detected shift, applied shift, preview timestamps, segment ID, confidence status, and stripped preview text (preserving original ASS tags when saving).
  - Full multi-selection support: `Click`, `Shift+Click`, `Ctrl+Click`, `Ctrl+Shift+Click` (add range to existing selection), `Ctrl+A`, and `Esc`.
  - Apply or revert shifts for all proposed lines, selected rows, or a custom shift value in seconds.
- **Zero-Click Safe Saving**
  - Automatically saves timestamped copies (`<filename>_YYYYMMDD_HHMMSS.<ext>`) inside the script's folder upon Apply/Revert without "Save As" prompts.
  - Optional **Overwrite original in-place** checkbox (unchecked by default).

---

## Disclaimer

> [!IMPORTANT]
> - This program was created strictly for **personal use, educational, and research purposes**.
> - The author **accepts no responsibility or liability** for any misuse of the program for illicit, unauthorized, harmful, or unethical purposes, or for any data loss arising from its use.
> - **You, the user, are solely responsible** for ensuring that your use complies with all applicable local, national, and international laws and regulations.

---

## Requirements & Libraries

- **Python**: `3.8+`
- **Python Libraries** (auto-installed at startup if missing):
  - `numpy`
  - `scipy`
  - `pysubs2`
  - `faster-whisper` (provides local offline Silero VAD)
- **GUI**: `tkinter` (Python standard library)
- **External System Dependencies**:
  - **FFmpeg** and **FFprobe** installed and available on your system `PATH`

---

## How It Works

1. **Launch the application**:
   ```bash
   python subtitle_sync_detector.py
   ```
2. **Select files**:
   - On startup, the script scans its own directory for video and subtitle files (toggle **Recursive Scan** if needed, or click **Browse Folder...** / **Browse...**).
   - Selecting a video automatically matches a subtitle with the same stem (if present) and probes embedded text subtitle and audio tracks.
3. **Choose comparison mode & run detection**:
   - Select **Embedded Video Subtitles (Auto-fallback to Audio VAD if missing)** or **Video Audio (Speech Activity / Silero VAD)**.
   - Adjust **Ignore shifts <= (s)** (default `0.20`), **Max shift (s)** (default `60.0`), and **Detection Mode** (`Balanced`, `Global Only (Single Shift)`, or `Sensitive (Frequent Jumps)`).
   - Click **Detect Shifts**.
4. **Review & apply/revert shifts**:
   - Filter by segment or enable **Show Shifted Only**.
   - Select rows using:
     - **Click**: select a single row
     - **Shift+Click**: select a contiguous range
     - **Ctrl+Click**: toggle individual rows
     - **Ctrl+Shift+Click**: add a contiguous range to the current selection
     - **Ctrl+A** / **Esc**: select all visible / clear selection
   - Click **Apply All Proposed**, **Apply Selected**, **Revert Selected**, **Revert All**, or **Apply Custom to Selected**.
5. **Output**:
   - Changes are saved automatically in the script directory as `<filename>_YYYYMMDD_HHMMSS.<ext>` (UTF-8), preserving original subtitle styles and override tags. Click **Save New Copy** at any time to write a fresh timestamped snapshot.

### Project Structure

```text
py_subtitle_sync_detector/
├── subtitle_sync_detector.py
├── requirements.txt
└── README.md
```
