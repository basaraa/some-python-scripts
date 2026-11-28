# 🎵 MP3 Lyrics & Cover Embedder

A lightweight, 100% offline desktop GUI utility built with **Python**, **Tkinter**, **Mutagen**, and **Pillow** for embedding unsynchronized lyrics (`.txt` → ID3v2.3 `USLT`) and front cover artwork (ID3v2.3 `APIC`) into `.mp3` audio files.

Designed for maximum compatibility across mobile and desktop music players using **ID3v2.3** with **UTF-16** encoding.

---

## ✨ Features

- **Manual Mode (Interactive Editor & Preview)**:
  - Select an `.mp3` file from the scanned list or browse manually.
  - Automatically loads a matching `<song_name>.txt` file into an editable text view if found (or lets you load/edit existing embedded lyrics).
  - Automatically detects and previews a matching cover image (`.jpg`, `.jpeg`, `.png`, `.webp`, `.bmp`) alongside the current embedded cover art.
- **Batch Mode (Folder Automation)**:
  - Matches `<song_name>.mp3` with `<song_name>.txt` and `<song_name>.<img_ext>` by filename stem.
  - Automatically skips files without matching pairs.
  - Optional **"Only if MP3 has NO lyrics yet"** and **"Only if MP3 has NO cover yet"** filters so existing tags are preserved.
  - Live progress bar, stop button, and per-file status log.
- **Automatic Tag Detection**:
  - Scans `.mp3` files on launch and displays whether `USLT` lyrics and `APIC` cover art are already embedded.
- **Safe Non-Destructive Default**:
  - By default, saves timestamped copies (`<filename>_YYYYMMDD_HHMMSS.mp3`) in the script directory without overwriting originals.
  - Optional **"Modify original MP3 in-place"** checkbox when you want direct updates.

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
2. **Scan a folder**:
   - On startup, the script scans its own directory for `.mp3` files.
   - Use **Browse Folder...** to choose another directory, and toggle **Recursive Scan** if you want to include subdirectories.
3. **Manual Mode**:
   - Click any row in the top file table (or click **Browse MP3...**).
   - Review or edit the lyrics text in the editor, and check the current vs. new cover previews.
   - Click **Embed into MP3**.
4. **Batch Mode**:
   - Switch to the **Batch Mode** tab.
   - Choose whether to embed lyrics, covers, or both, and keep the **"Only if MP3 has NO ... yet"** checkboxes enabled to avoid overwriting existing tags.
   - Click **Run Batch Embed**.

### Project Structure

```text
py_mp3_lyrics_cover/
├── mp3_lyrics_cover.py
├── requirements.txt
└── README.md
```
