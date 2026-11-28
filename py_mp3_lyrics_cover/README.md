# 🎵 MP3 Lyrics, Cover & Metadata Embedder

A lightweight, 100% offline desktop GUI utility built with **Python**, **Tkinter**, **Mutagen**, and **Pillow** for losslessly embedding unsynchronized lyrics (`.txt` → ID3v2.3 `USLT`), front cover artwork (`APIC`), **Artist** (`TPE1`), and **Song Styles** (`TCON`) into `.mp3` audio files.

All changes modify **ID3v2.3 metadata only** (UTF-16 encoded for mobile and desktop player compatibility) without re-encoding or altering audio frames.

---

## ✨ Features

- **Lossless Metadata-Only Editing**:
  - Uses `mutagen.id3` (`v2_version=3`) to update tags without touching the audio stream.
- **Manual Mode (Interactive Editor & Preview)**:
  - Select an `.mp3` from the scanned table or browse manually.
  - Edit **Artist (`TPE1`)**, **Song Styles (`TCON`)** (auto-loaded from `<song>_styles.txt` if present), and **Lyrics (`USLT`)** (auto-loaded from `<song>.txt` if present).
  - Preview current embedded cover art alongside the new cover image before saving.
- **Batch Mode (Folder Automation)**:
  - Matches `<song>.mp3` with `<song>.txt`, `<song>_styles.txt`, and `<song>.<img_ext>` by exact filename stem.
  - Sets **Global Artist (`TPE1`)** from the top toolbar (trimmed) for all tracks or only those missing an artist.
  - Independent **"Only if MP3 has NO ... yet"** filters for lyrics, cover, styles, and artist.
  - Live progress bar, stop button, and per-file log.
- **Missing Audit Tab**:
  - Check which `.mp3` files in the active folder are missing **Cover**, **Lyrics**, **Song Styles**, or have an **Artist** different from the **Global Artist** (NULL-safe, trimmed comparison).
  - Groups results by exact missing combination (e.g., `Cover + Lyrics`, `Cover`, `Lyrics`) in a scrollable, copyable report.
- **Safe Non-Destructive Default**:
  - By default, saves timestamped copies (`<filename>_YYYYMMDD_HHMMSS.mp3`) in the script directory without overwriting originals.
  - Optional **"Modify original MP3 in-place"** checkbox for direct updates.

---

## ⚠️ Disclaimer

> [!IMPORTANT]
> - This program was created strictly for **personal use, educational, and research purposes** (such as organizing personal or AI-generated music collections).
> - The author **accepts no responsibility or liability** for any misuse of the program for illicit, unauthorized, harmful, or unethical purposes, or for any data loss arising from its use.
> - **You, the user, are solely responsible** for ensuring that your use complies with all applicable local, national, and international laws and copyright regulations.

---

## 📋 Requirements & Libraries

- **Python**: `3.8+`
- **Python Libraries** (auto-installed at startup if missing):
  - `mutagen`
  - `Pillow`
- **GUI**: `tkinter` (standard library)
- **External System Dependencies**: None required.

---

## 🚀 How It Works

1. **Launch the application**:
   ```bash
   python mp3_lyrics_cover.py
   ```
2. **Scan a folder & optionally set Global Artist**:
   - On startup, the script scans its own directory for `.mp3` files.
   - Use **Browse Folder...** to choose another directory and toggle **Recursive Scan** if needed.
   - Optionally enter a **Global Artist (TPE1)** in the second toolbar row.
3. **Manual Mode**:
   - Click any row in the top table (or click **Browse MP3...**), adjust Artist, Song Styles, Lyrics, or Cover, and click **Embed into MP3**.
4. **Batch Mode**:
   - Switch to **Batch Mode**, choose which tags to embed and which **"Only if MP3 has NO ... yet"** filters to keep enabled, then click **Run Batch Embed**.
5. **Missing Audit**:
   - Switch to **Missing Audit**, check the criteria you want to inspect (Cover, Lyrics, Song Styles, Artist != Global Artist), and review or copy the grouped report.

### Project Structure

```text
py_mp3_lyrics_cover/
├── mp3_lyrics_cover.py
├── requirements.txt
└── README.md
```
