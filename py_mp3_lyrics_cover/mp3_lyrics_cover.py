"""MP3 Lyrics & Cover Embedder - Procedural Tkinter GUI utility."""

from datetime import datetime
from io import BytesIO
from pathlib import Path
import shutil
import subprocess
import sys
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk


def ensure_package(import_name, pip_name):
    """Import a package or install it into the active Python environment."""
    try:
        __import__(import_name)
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", pip_name], shell=False)


ensure_package("mutagen", "mutagen")
ensure_package("PIL", "Pillow")

from mutagen.id3 import APIC, Encoding, ID3, ID3NoHeaderError, USLT  # noqa: E402
from PIL import Image, ImageTk  # noqa: E402


SCRIPT_DIR = Path(__file__).resolve().parent
COVER_EXTENSIONS = (".jpg", ".jpeg", ".png", ".webp", ".bmp")
PREVIEW_SIZE = (150, 150)

APP_STATE = {
    "root": None,
    "active_dir": SCRIPT_DIR,
    "scanned_items": [],
    "item_by_iid": {},
    "manual_mp3_path": None,
    "manual_txt_path": None,
    "manual_cover_path": None,
    "current_cover_photo": None,
    "new_cover_photo": None,
    "worker_running": False,
    "batch_stop_event": threading.Event(),
    "ui": {},
}


def is_path_within_dir(target_path, allowed_dir):
    """Return True when target_path resolves inside allowed_dir."""
    try:
        resolved_target = Path(target_path).resolve()
        resolved_allowed = Path(allowed_dir).resolve()
        return resolved_target.is_relative_to(resolved_allowed)
    except (OSError, ValueError):
        return False


def load_id3_tags(mp3_path):
    """Load ID3 tags from an MP3 file, or return None if no ID3 header exists."""
    try:
        return ID3(str(mp3_path))
    except ID3NoHeaderError:
        return None


def detect_mp3_status(mp3_path):
    """Return a dict indicating whether the MP3 already contains USLT lyrics and APIC cover."""
    tags = load_id3_tags(mp3_path)
    if tags is None:
        return {"has_lyrics": False, "has_cover": False}

    has_lyrics = any(bool(getattr(frame, "text", "").strip()) for frame in tags.getall("USLT"))
    has_cover = any(bool(getattr(frame, "data", b"")) for frame in tags.getall("APIC"))
    return {"has_lyrics": has_lyrics, "has_cover": has_cover}


def read_embedded_lyrics(mp3_path):
    """Return the first non-empty embedded USLT lyrics string, or empty string."""
    tags = load_id3_tags(mp3_path)
    if tags is None:
        return ""
    for frame in tags.getall("USLT"):
        text = getattr(frame, "text", "")
        if text and text.strip():
            return text.replace("\r\n", "\n").replace("\r", "\n")
    return ""


def read_embedded_cover_bytes(mp3_path):
    """Return raw image bytes from the front cover APIC frame (or first APIC), or None."""
    tags = load_id3_tags(mp3_path)
    if tags is None:
        return None
    apics = tags.getall("APIC")
    if not apics:
        return None
    for frame in apics:
        if getattr(frame, "type", None) == 3 and getattr(frame, "data", b""):
            return frame.data
    for frame in apics:
        if getattr(frame, "data", b""):
            return frame.data
    return None


def read_text_file(txt_path):
    """Read a .txt file with UTF-8/CP1250/Latin-1 fallback and normalize line endings."""
    raw = Path(txt_path).read_bytes()
    for encoding in ("utf-8-sig", "cp1250", "latin-1"):
        try:
            text = raw.decode(encoding)
            return text.replace("\r\n", "\n").replace("\r", "\n")
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace").replace("\r\n", "\n").replace("\r", "\n")


def prepare_cover_image(img_path):
    """Load cover image and return (bytes, mime_type) compatible with mobile/PC players."""
    path = Path(img_path)
    with Image.open(path) as img:
        fmt = (img.format or "").upper()
        if fmt == "JPEG":
            return path.read_bytes(), "image/jpeg"
        if fmt == "PNG":
            return path.read_bytes(), "image/png"

        rgb_img = img.convert("RGB")
        buffer = BytesIO()
        rgb_img.save(buffer, format="JPEG", quality=92)
        return buffer.getvalue(), "image/jpeg"


def find_matching_txt(mp3_path):
    """Return matching <stem>.txt Path in the same directory if it exists, else None."""
    candidate = Path(mp3_path).with_suffix(".txt")
    if candidate.is_file():
        return candidate
    return None


def find_matching_cover(mp3_path):
    """Return matching <stem>.<img_ext> Path in the same directory if it exists, else None."""
    base = Path(mp3_path)
    for ext in COVER_EXTENSIONS:
        candidate = base.with_suffix(ext)
        if candidate.is_file():
            return candidate
    return None


def build_output_mp3_path(mp3_path, output_dir, timestamp_str):
    """Build a non-colliding timestamped output MP3 path inside output_dir."""
    stem = Path(mp3_path).stem
    candidate = Path(output_dir) / f"{stem}_{timestamp_str}.mp3"
    counter = 1
    while candidate.exists():
        candidate = Path(output_dir) / f"{stem}_{timestamp_str}_{counter}.mp3"
        counter += 1
    if not is_path_within_dir(candidate, output_dir):
        raise ValueError(f"Output path escapes allowed directory: {candidate}")
    return candidate


def embed_into_mp3(
    mp3_path,
    lyrics_text,
    cover_path,
    embed_lyrics,
    embed_cover,
    in_place,
    output_dir,
    timestamp_str,
):
    """Embed lyrics (USLT) and/or cover (APIC) as ID3v2.3 UTF-16 into target MP3."""
    source_path = Path(mp3_path).resolve()
    if not source_path.is_file():
        raise FileNotFoundError(f"MP3 file not found: {source_path}")

    if in_place:
        target_path = source_path
    else:
        target_path = build_output_mp3_path(source_path, output_dir, timestamp_str)
        shutil.copy2(source_path, target_path)

    try:
        tags = ID3(str(target_path))
    except ID3NoHeaderError:
        tags = ID3()

    if embed_lyrics and lyrics_text is not None:
        normalized_lyrics = lyrics_text.replace("\r\n", "\n").replace("\r", "\n")
        tags.delall("USLT")
        tags.add(
            USLT(
                encoding=Encoding.UTF16,
                lang="eng",
                desc="",
                text=normalized_lyrics,
            )
        )

    if embed_cover and cover_path is not None:
        img_bytes, mime_type = prepare_cover_image(cover_path)
        tags.delall("APIC")
        tags.add(
            APIC(
                encoding=Encoding.UTF16,
                mime=mime_type,
                type=3,
                desc="Cover",
                data=img_bytes,
            )
        )

    tags.save(str(target_path), v2_version=3)
    return target_path


def scan_mp3_directory(folder_path, recursive):
    """Scan folder_path for .mp3 files and collect tag/match metadata."""
    root_dir = Path(folder_path).resolve()
    if not root_dir.is_dir():
        return []

    iterator = root_dir.rglob("*") if recursive else root_dir.iterdir()
    mp3_files = sorted(
        (p for p in iterator if p.is_file() and p.suffix.lower() == ".mp3"),
        key=lambda p: str(p).lower(),
    )

    items = []
    for mp3_path in mp3_files:
        if not is_path_within_dir(mp3_path, root_dir):
            continue
        try:
            status = detect_mp3_status(mp3_path)
        except Exception:
            status = {"has_lyrics": False, "has_cover": False}
        matched_txt = find_matching_txt(mp3_path)
        matched_cover = find_matching_cover(mp3_path)
        items.append(
            {
                "mp3_path": mp3_path,
                "rel_name": str(mp3_path.relative_to(root_dir)),
                "has_lyrics": status["has_lyrics"],
                "has_cover": status["has_cover"],
                "matched_txt": matched_txt,
                "matched_cover": matched_cover,
            }
        )
    return items


def make_preview_photo(image_source):
    """Create a 150x150 ImageTk.PhotoImage from bytes or file path, or return None."""
    if not image_source:
        return None
    try:
        if isinstance(image_source, (bytes, bytearray)):
            stream = BytesIO(image_source)
            with Image.open(stream) as img:
                thumb = img.copy()
        else:
            with Image.open(Path(image_source)) as img:
                thumb = img.copy()
        thumb.thumbnail(PREVIEW_SIZE, Image.Resampling.LANCZOS)
        return ImageTk.PhotoImage(thumb)
    except Exception:
        return None


def set_status_text(message):
    """Update the bottom status bar text."""
    APP_STATE["ui"]["status_var"].set(message)


def refresh_batch_summary():
    """Update the Batch Mode summary label based on scanned items."""
    items = APP_STATE["scanned_items"]
    total = len(items)
    txt_matches = sum(1 for item in items if item["matched_txt"] is not None)
    cover_matches = sum(1 for item in items if item["matched_cover"] is not None)
    missing_lyrics = sum(1 for item in items if not item["has_lyrics"])
    missing_cover = sum(1 for item in items if not item["has_cover"])
    summary = (
        f"Folder MP3s: {total} | Matching .txt: {txt_matches} | "
        f"Matching covers: {cover_matches} | Missing lyrics: {missing_lyrics} | "
        f"Missing covers: {missing_cover}"
    )
    APP_STATE["ui"]["batch_summary_var"].set(summary)


def populate_file_tree(items):
    """Populate the Treeview with scanned MP3 items."""
    tree = APP_STATE["ui"]["tree"]
    for iid in tree.get_children():
        tree.delete(iid)
    APP_STATE["item_by_iid"].clear()

    for idx, item in enumerate(items):
        iid = f"mp3_{idx}"
        APP_STATE["item_by_iid"][iid] = item
        lyrics_flag = "Yes" if item["has_lyrics"] else "No"
        cover_flag = "Yes" if item["has_cover"] else "No"
        txt_name = item["matched_txt"].name if item["matched_txt"] else "-"
        cov_name = item["matched_cover"].name if item["matched_cover"] else "-"
        tree.insert("", tk.END, iid=iid, values=(item["rel_name"], lyrics_flag, cover_flag, txt_name, cov_name))

    refresh_batch_summary()
    set_status_text(f"Scanned {len(items)} MP3 file(s) in {APP_STATE['active_dir']}")


def rescan_active_folder():
    """Rescan the active directory and refresh the file table."""
    recursive = APP_STATE["ui"]["recursive_var"].get()
    APP_STATE["ui"]["folder_var"].set(str(APP_STATE["active_dir"]))
    items = scan_mp3_directory(APP_STATE["active_dir"], recursive)
    APP_STATE["scanned_items"] = items
    populate_file_tree(items)


def on_browse_folder():
    """Let the user choose a folder to scan for MP3 files."""
    chosen = filedialog.askdirectory(initialdir=str(APP_STATE["active_dir"]), title="Select MP3 Folder")
    if not chosen:
        return
    APP_STATE["active_dir"] = Path(chosen).resolve()
    rescan_active_folder()


def update_cover_preview(label_widget, state_key, image_source, empty_text):
    """Render a cover image preview on a Label and retain PhotoImage reference."""
    photo = make_preview_photo(image_source)
    APP_STATE[state_key] = photo
    if photo is not None:
        label_widget.configure(image=photo, text="")
    else:
        label_widget.configure(image="", text=empty_text)


def set_lyrics_editor_text(text_content):
    """Replace contents of the manual lyrics editor."""
    editor = APP_STATE["ui"]["lyrics_text"]
    editor.delete("1.0", tk.END)
    if text_content:
        editor.insert("1.0", text_content)


def load_manual_mp3(mp3_path):
    """Load an MP3 into Manual Mode, auto-loading matching .txt and cover if present."""
    path = Path(mp3_path).resolve()
    if not path.is_file():
        return

    APP_STATE["manual_mp3_path"] = path
    APP_STATE["ui"]["manual_mp3_var"].set(str(path))

    try:
        status = detect_mp3_status(path)
    except Exception:
        status = {"has_lyrics": False, "has_cover": False}

    lyrics_badge = "Embedded Lyrics: Yes" if status["has_lyrics"] else "Embedded Lyrics: No"
    cover_badge = "Embedded Cover: Yes" if status["has_cover"] else "Embedded Cover: No"
    APP_STATE["ui"]["manual_badges_var"].set(f"{lyrics_badge}   |   {cover_badge}")

    # Load current embedded cover preview
    embedded_cover = read_embedded_cover_bytes(path)
    update_cover_preview(
        APP_STATE["ui"]["current_cover_label"],
        "current_cover_photo",
        embedded_cover,
        "No embedded\ncover",
    )

    # Auto-load matching .txt, or fall back to existing embedded lyrics
    matched_txt = find_matching_txt(path)
    if matched_txt is not None:
        APP_STATE["manual_txt_path"] = matched_txt
        APP_STATE["ui"]["manual_txt_var"].set(str(matched_txt))
        try:
            set_lyrics_editor_text(read_text_file(matched_txt))
            APP_STATE["ui"]["lyrics_source_var"].set(f"Auto-loaded from {matched_txt.name}")
        except Exception as exc:
            set_lyrics_editor_text("")
            APP_STATE["ui"]["lyrics_source_var"].set(f"Failed to read {matched_txt.name}: {exc}")
    else:
        APP_STATE["manual_txt_path"] = None
        APP_STATE["ui"]["manual_txt_var"].set("(No matching .txt found)")
        embedded_lyrics = read_embedded_lyrics(path)
        set_lyrics_editor_text(embedded_lyrics)
        if embedded_lyrics:
            APP_STATE["ui"]["lyrics_source_var"].set("Loaded existing embedded lyrics (editable)")
        else:
            APP_STATE["ui"]["lyrics_source_var"].set("Manual input (no matching .txt)")

    # Auto-load matching cover image
    matched_cover = find_matching_cover(path)
    if matched_cover is not None:
        APP_STATE["manual_cover_path"] = matched_cover
        APP_STATE["ui"]["manual_cover_var"].set(str(matched_cover))
        update_cover_preview(
            APP_STATE["ui"]["new_cover_label"],
            "new_cover_photo",
            matched_cover,
            "Invalid image",
        )
    else:
        APP_STATE["manual_cover_path"] = None
        APP_STATE["ui"]["manual_cover_var"].set("(No matching cover found)")
        update_cover_preview(
            APP_STATE["ui"]["new_cover_label"],
            "new_cover_photo",
            None,
            "No new cover\nselected",
        )


def on_tree_select(_event):
    """Handle row selection in the MP3 table."""
    tree = APP_STATE["ui"]["tree"]
    selection = tree.selection()
    if not selection:
        return
    item = APP_STATE["item_by_iid"].get(selection[0])
    if item:
        load_manual_mp3(item["mp3_path"])


def on_browse_manual_mp3():
    """Browse for a single MP3 file in Manual Mode."""
    chosen = filedialog.askopenfilename(
        initialdir=str(APP_STATE["active_dir"]),
        title="Select MP3 File",
        filetypes=[("MP3 Audio", "*.mp3"), ("All Files", "*.*")],
    )
    if chosen:
        load_manual_mp3(chosen)


def on_browse_manual_txt():
    """Browse for a .txt lyrics file and load it into the editable text area."""
    chosen = filedialog.askopenfilename(
        initialdir=str(APP_STATE["active_dir"]),
        title="Select Lyrics .txt File",
        filetypes=[("Text Files", "*.txt"), ("All Files", "*.*")],
    )
    if not chosen:
        return
    txt_path = Path(chosen).resolve()
    APP_STATE["manual_txt_path"] = txt_path
    APP_STATE["ui"]["manual_txt_var"].set(str(txt_path))
    try:
        set_lyrics_editor_text(read_text_file(txt_path))
        APP_STATE["ui"]["lyrics_source_var"].set(f"Loaded from {txt_path.name}")
    except Exception as exc:
        messagebox.showerror("Read Error", f"Could not read lyrics file:\n{exc}")


def on_load_embedded_lyrics():
    """Load existing embedded lyrics from the selected MP3 into the editor."""
    mp3_path = APP_STATE["manual_mp3_path"]
    if not mp3_path:
        messagebox.showinfo("No MP3 Selected", "Select an MP3 file first.")
        return
    embedded = read_embedded_lyrics(mp3_path)
    set_lyrics_editor_text(embedded)
    if embedded:
        APP_STATE["ui"]["lyrics_source_var"].set("Loaded existing embedded lyrics (editable)")
    else:
        APP_STATE["ui"]["lyrics_source_var"].set("MP3 has no embedded lyrics")


def on_clear_lyrics():
    """Clear the lyrics editor."""
    APP_STATE["manual_txt_path"] = None
    APP_STATE["ui"]["manual_txt_var"].set("(Cleared)")
    set_lyrics_editor_text("")
    APP_STATE["ui"]["lyrics_source_var"].set("Manual input")


def on_browse_manual_cover():
    """Browse for a cover image file and preview it."""
    chosen = filedialog.askopenfilename(
        initialdir=str(APP_STATE["active_dir"]),
        title="Select Cover Image",
        filetypes=[
            ("Image Files", "*.jpg *.jpeg *.png *.webp *.bmp"),
            ("All Files", "*.*"),
        ],
    )
    if not chosen:
        return
    cover_path = Path(chosen).resolve()
    APP_STATE["manual_cover_path"] = cover_path
    APP_STATE["ui"]["manual_cover_var"].set(str(cover_path))
    update_cover_preview(
        APP_STATE["ui"]["new_cover_label"],
        "new_cover_photo",
        cover_path,
        "Invalid image",
    )


def on_clear_cover():
    """Clear the selected new cover image."""
    APP_STATE["manual_cover_path"] = None
    APP_STATE["ui"]["manual_cover_var"].set("(None)")
    update_cover_preview(
        APP_STATE["ui"]["new_cover_label"],
        "new_cover_photo",
        None,
        "No new cover\nselected",
    )


def set_controls_busy(is_busy):
    """Toggle action buttons while background work is running."""
    APP_STATE["worker_running"] = is_busy
    state = tk.DISABLED if is_busy else tk.NORMAL
    APP_STATE["ui"]["manual_embed_btn"].configure(state=state)
    APP_STATE["ui"]["batch_run_btn"].configure(state=state)
    APP_STATE["ui"]["batch_stop_btn"].configure(state=tk.NORMAL if is_busy else tk.DISABLED)


def on_manual_embed():
    """Validate Manual Mode inputs and embed lyrics/cover in a background thread."""
    if APP_STATE["worker_running"]:
        return

    mp3_path = APP_STATE["manual_mp3_path"]
    if not mp3_path or not Path(mp3_path).is_file():
        messagebox.showwarning("No MP3 Selected", "Please select a valid MP3 file first.")
        return

    embed_lyrics = APP_STATE["ui"]["manual_embed_lyrics_var"].get()
    embed_cover = APP_STATE["ui"]["manual_embed_cover_var"].get()
    if not embed_lyrics and not embed_cover:
        messagebox.showwarning("Nothing Selected", "Enable Embed Lyrics and/or Embed Cover.")
        return

    lyrics_content = APP_STATE["ui"]["lyrics_text"].get("1.0", "end-1c")
    if embed_lyrics and not lyrics_content.strip():
        messagebox.showwarning("Empty Lyrics", "Lyrics text is empty. Enter lyrics or uncheck Embed Lyrics.")
        return

    cover_path = APP_STATE["manual_cover_path"]
    if embed_cover and (not cover_path or not Path(cover_path).is_file()):
        messagebox.showwarning("No Cover Selected", "Select a cover image or uncheck Embed Cover.")
        return

    in_place = APP_STATE["ui"]["in_place_var"].get()
    timestamp_str = datetime.now().strftime("%Y%m%d_%H%M%S")
    set_controls_busy(True)
    set_status_text(f"Embedding into {Path(mp3_path).name}...")

    def worker():
        try:
            saved_path = embed_into_mp3(
                mp3_path=mp3_path,
                lyrics_text=lyrics_content,
                cover_path=cover_path,
                embed_lyrics=embed_lyrics,
                embed_cover=embed_cover,
                in_place=in_place,
                output_dir=SCRIPT_DIR,
                timestamp_str=timestamp_str,
            )

            def on_done():
                set_controls_busy(False)
                rescan_active_folder()
                load_manual_mp3(saved_path if in_place else mp3_path)
                set_status_text(f"Saved: {saved_path.name}")
                messagebox.showinfo("Success", f"Embedded tags saved to:\n{saved_path}")

            APP_STATE["root"].after(0, on_done)
        except Exception as exc:
            def on_err():
                set_controls_busy(False)
                set_status_text(f"Error: {exc}")
                messagebox.showerror("Embed Error", str(exc))

            APP_STATE["root"].after(0, on_err)

    threading.Thread(target=worker, daemon=True).start()


def append_batch_log(line):
    """Append a line to the Batch Mode log widget and scroll to bottom."""
    log_widget = APP_STATE["ui"]["batch_log"]
    log_widget.configure(state=tk.NORMAL)
    log_widget.insert(tk.END, line + "\n")
    log_widget.see(tk.END)
    log_widget.configure(state=tk.DISABLED)


def clear_batch_log():
    """Clear the Batch Mode log widget."""
    log_widget = APP_STATE["ui"]["batch_log"]
    log_widget.configure(state=tk.NORMAL)
    log_widget.delete("1.0", tk.END)
    log_widget.configure(state=tk.DISABLED)


def on_stop_batch():
    """Signal the running batch worker to stop after the current file."""
    APP_STATE["batch_stop_event"].set()
    set_status_text("Stopping batch after current file...")


def on_run_batch():
    """Run batch embedding across all scanned MP3 files in a background thread."""
    if APP_STATE["worker_running"]:
        return

    items = list(APP_STATE["scanned_items"])
    if not items:
        messagebox.showinfo("No MP3 Files", "No MP3 files found in the active folder.")
        return

    want_lyrics = APP_STATE["ui"]["batch_lyrics_var"].get()
    only_missing_lyrics = APP_STATE["ui"]["batch_only_missing_lyrics_var"].get()
    want_cover = APP_STATE["ui"]["batch_cover_var"].get()
    only_missing_cover = APP_STATE["ui"]["batch_only_missing_cover_var"].get()
    in_place = APP_STATE["ui"]["in_place_var"].get()

    if not want_lyrics and not want_cover:
        messagebox.showwarning("Nothing Selected", "Enable at least one batch option (Lyrics or Cover).")
        return

    APP_STATE["batch_stop_event"].clear()
    clear_batch_log()
    progress_bar = APP_STATE["ui"]["batch_progress"]
    progress_bar.configure(maximum=len(items), value=0)
    set_controls_busy(True)
    set_status_text("Running batch embed...")
    timestamp_str = datetime.now().strftime("%Y%m%d_%H%M%S")

    def worker():
        updated_count = 0
        skipped_count = 0
        error_count = 0
        root = APP_STATE["root"]

        for idx, item in enumerate(items, start=1):
            if APP_STATE["batch_stop_event"].is_set():
                root.after(0, lambda: append_batch_log("Batch stopped by user."))
                break

            mp3_path = item["mp3_path"]
            rel_name = item["rel_name"]
            matched_txt = item["matched_txt"]
            matched_cover = item["matched_cover"]

            do_lyrics = False
            do_cover = False
            skip_reasons = []

            if want_lyrics:
                if matched_txt is None:
                    skip_reasons.append("no matching .txt")
                elif only_missing_lyrics and item["has_lyrics"]:
                    skip_reasons.append("lyrics already exist")
                else:
                    do_lyrics = True

            if want_cover:
                if matched_cover is None:
                    skip_reasons.append("no matching cover")
                elif only_missing_cover and item["has_cover"]:
                    skip_reasons.append("cover already exists")
                else:
                    do_cover = True

            if not do_lyrics and not do_cover:
                skipped_count += 1
                reason_text = ", ".join(skip_reasons) if skip_reasons else "nothing to do"
                msg = f"[SKIP] {rel_name} ({reason_text})"
                root.after(0, lambda m=msg, v=idx: (append_batch_log(m), progress_bar.configure(value=v)))
                continue

            try:
                lyrics_text = read_text_file(matched_txt) if do_lyrics else None
                if do_lyrics and not lyrics_text.strip():
                    do_lyrics = False
                    skip_reasons.append("empty .txt")

                if not do_lyrics and not do_cover:
                    skipped_count += 1
                    msg = f"[SKIP] {rel_name} ({', '.join(skip_reasons)})"
                    root.after(0, lambda m=msg, v=idx: (append_batch_log(m), progress_bar.configure(value=v)))
                    continue

                out_path = embed_into_mp3(
                    mp3_path=mp3_path,
                    lyrics_text=lyrics_text,
                    cover_path=matched_cover if do_cover else None,
                    embed_lyrics=do_lyrics,
                    embed_cover=do_cover,
                    in_place=in_place,
                    output_dir=SCRIPT_DIR,
                    timestamp_str=timestamp_str,
                )
                updated_count += 1
                actions = []
                if do_lyrics:
                    actions.append("lyrics")
                if do_cover:
                    actions.append("cover")
                msg = f"[OK]   {rel_name} -> {out_path.name} ({' + '.join(actions)})"
                root.after(0, lambda m=msg, v=idx: (append_batch_log(m), progress_bar.configure(value=v)))
            except Exception as exc:
                error_count += 1
                msg = f"[ERR]  {rel_name}: {exc}"
                root.after(0, lambda m=msg, v=idx: (append_batch_log(m), progress_bar.configure(value=v)))

        def on_finish():
            set_controls_busy(False)
            rescan_active_folder()
            summary = f"Batch finished — Updated: {updated_count}, Skipped: {skipped_count}, Errors: {error_count}"
            append_batch_log("-" * 60)
            append_batch_log(summary)
            set_status_text(summary)

        root.after(0, on_finish)

    threading.Thread(target=worker, daemon=True).start()


def build_gui():
    """Construct the Tkinter + ttk application window and bind callbacks."""
    root = tk.Tk()
    root.title("MP3 Lyrics & Cover Embedder (ID3v2.3)")
    root.geometry("1040x780")
    root.minsize(900, 660)
    APP_STATE["root"] = root

    ui = APP_STATE["ui"]

    # Top Toolbar
    toolbar = ttk.Frame(root, padding=(10, 8))
    toolbar.pack(fill=tk.X)

    ui["folder_var"] = tk.StringVar(value=str(APP_STATE["active_dir"]))
    ttk.Label(toolbar, text="Folder:").pack(side=tk.LEFT)
    ttk.Entry(toolbar, textvariable=ui["folder_var"], state="readonly", width=48).pack(
        side=tk.LEFT, padx=(4, 6), fill=tk.X, expand=True
    )
    ttk.Button(toolbar, text="Browse Folder...", command=on_browse_folder).pack(side=tk.LEFT, padx=(0, 8))

    ui["recursive_var"] = tk.BooleanVar(value=False)
    ttk.Checkbutton(
        toolbar,
        text="Recursive Scan",
        variable=ui["recursive_var"],
        command=rescan_active_folder,
    ).pack(side=tk.LEFT, padx=(0, 8))

    ttk.Button(toolbar, text="Rescan", command=rescan_active_folder).pack(side=tk.LEFT, padx=(0, 10))

    ui["in_place_var"] = tk.BooleanVar(value=False)
    ttk.Checkbutton(
        toolbar,
        text="Modify original MP3 in-place",
        variable=ui["in_place_var"],
    ).pack(side=tk.LEFT)

    # Upper Panel: MP3 File Table
    table_frame = ttk.LabelFrame(root, text="Scanned MP3 Files", padding=6)
    table_frame.pack(fill=tk.BOTH, expand=False, padx=10, pady=(0, 8))

    columns = ("file", "lyrics", "cover", "matched_txt", "matched_cover")
    tree = ttk.Treeview(table_frame, columns=columns, show="headings", height=8, selectmode="browse")
    tree.heading("file", text="MP3 File")
    tree.heading("lyrics", text="Lyrics")
    tree.heading("cover", text="Cover")
    tree.heading("matched_txt", text="Matched .txt")
    tree.heading("matched_cover", text="Matched Cover")

    tree.column("file", width=360, anchor=tk.W)
    tree.column("lyrics", width=70, anchor=tk.CENTER)
    tree.column("cover", width=70, anchor=tk.CENTER)
    tree.column("matched_txt", width=210, anchor=tk.W)
    tree.column("matched_cover", width=210, anchor=tk.W)

    tree_scroll = ttk.Scrollbar(table_frame, orient=tk.VERTICAL, command=tree.yview)
    tree.configure(yscrollcommand=tree_scroll.set)
    tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
    tree_scroll.pack(side=tk.RIGHT, fill=tk.Y)
    tree.bind("<<TreeviewSelect>>", on_tree_select)
    ui["tree"] = tree

    # Lower Panel: Notebook (Manual Mode & Batch Mode)
    notebook = ttk.Notebook(root)
    notebook.pack(fill=tk.BOTH, expand=True, padx=10, pady=(0, 6))

    # --- Tab 1: Manual Mode ---
    manual_tab = ttk.Frame(notebook, padding=10)
    notebook.add(manual_tab, text="Manual Mode")

    mp3_row = ttk.Frame(manual_tab)
    mp3_row.pack(fill=tk.X, pady=(0, 8))
    ui["manual_mp3_var"] = tk.StringVar(value="(Select an MP3 from the list or browse)")
    ui["manual_badges_var"] = tk.StringVar(value="Embedded Lyrics: -   |   Embedded Cover: -")
    ttk.Label(mp3_row, text="MP3:").pack(side=tk.LEFT)
    ttk.Entry(mp3_row, textvariable=ui["manual_mp3_var"], state="readonly").pack(
        side=tk.LEFT, fill=tk.X, expand=True, padx=6
    )
    ttk.Button(mp3_row, text="Browse MP3...", command=on_browse_manual_mp3).pack(side=tk.LEFT, padx=(0, 10))
    ttk.Label(mp3_row, textvariable=ui["manual_badges_var"], font=("TkDefaultFont", 9, "bold")).pack(
        side=tk.LEFT
    )

    manual_split = ttk.Frame(manual_tab)
    manual_split.pack(fill=tk.BOTH, expand=True)

    # Left: Lyrics Editor
    lyrics_frame = ttk.LabelFrame(manual_split, text="Lyrics (USLT - Editable before embedding)", padding=8)
    lyrics_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 8))

    txt_bar = ttk.Frame(lyrics_frame)
    txt_bar.pack(fill=tk.X, pady=(0, 4))
    ui["manual_txt_var"] = tk.StringVar(value="(None)")
    ttk.Entry(txt_bar, textvariable=ui["manual_txt_var"], state="readonly").pack(
        side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 6)
    )
    ttk.Button(txt_bar, text="Browse .txt...", command=on_browse_manual_txt).pack(side=tk.LEFT, padx=(0, 4))
    ttk.Button(txt_bar, text="Load Embedded", command=on_load_embedded_lyrics).pack(side=tk.LEFT, padx=(0, 4))
    ttk.Button(txt_bar, text="Clear", command=on_clear_lyrics).pack(side=tk.LEFT)

    txt_opts = ttk.Frame(lyrics_frame)
    txt_opts.pack(fill=tk.X, pady=(0, 4))
    ui["manual_embed_lyrics_var"] = tk.BooleanVar(value=True)
    ttk.Checkbutton(txt_opts, text="Embed Lyrics", variable=ui["manual_embed_lyrics_var"]).pack(side=tk.LEFT)
    ui["lyrics_source_var"] = tk.StringVar(value="")
    ttk.Label(txt_opts, textvariable=ui["lyrics_source_var"]).pack(side=tk.RIGHT)

    editor_wrap = ttk.Frame(lyrics_frame)
    editor_wrap.pack(fill=tk.BOTH, expand=True)
    lyrics_text = tk.Text(editor_wrap, wrap=tk.WORD, height=12, undo=True)
    lyrics_scroll = ttk.Scrollbar(editor_wrap, orient=tk.VERTICAL, command=lyrics_text.yview)
    lyrics_text.configure(yscrollcommand=lyrics_scroll.set)
    lyrics_text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
    lyrics_scroll.pack(side=tk.RIGHT, fill=tk.Y)
    ui["lyrics_text"] = lyrics_text

    # Right: Cover Art
    cover_frame = ttk.LabelFrame(manual_split, text="Cover Art (APIC - Front Cover)", padding=8)
    cover_frame.pack(side=tk.RIGHT, fill=tk.Y)

    cov_bar = ttk.Frame(cover_frame)
    cov_bar.pack(fill=tk.X, pady=(0, 4))
    ui["manual_cover_var"] = tk.StringVar(value="(None)")
    ttk.Entry(cov_bar, textvariable=ui["manual_cover_var"], state="readonly", width=24).pack(
        side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 4)
    )
    ttk.Button(cov_bar, text="Browse Cover...", command=on_browse_manual_cover).pack(side=tk.LEFT, padx=(0, 4))
    ttk.Button(cov_bar, text="Clear", command=on_clear_cover).pack(side=tk.LEFT)

    ui["manual_embed_cover_var"] = tk.BooleanVar(value=True)
    ttk.Checkbutton(cover_frame, text="Embed Cover", variable=ui["manual_embed_cover_var"]).pack(
        anchor=tk.W, pady=(0, 6)
    )

    previews_row = ttk.Frame(cover_frame)
    previews_row.pack(fill=tk.BOTH, expand=True)

    cur_box = ttk.LabelFrame(previews_row, text="Current Embedded", padding=4)
    cur_box.pack(side=tk.LEFT, padx=(0, 6))
    cur_label = ttk.Label(cur_box, text="No embedded\ncover", anchor=tk.CENTER, width=20)
    cur_label.pack(ipadx=8, ipady=8)
    ui["current_cover_label"] = cur_label

    new_box = ttk.LabelFrame(previews_row, text="New Cover", padding=4)
    new_box.pack(side=tk.LEFT)
    new_label = ttk.Label(new_box, text="No new cover\nselected", anchor=tk.CENTER, width=20)
    new_label.pack(ipadx=8, ipady=8)
    ui["new_cover_label"] = new_label

    manual_actions = ttk.Frame(manual_tab)
    manual_actions.pack(fill=tk.X, pady=(8, 0))
    manual_embed_btn = ttk.Button(manual_actions, text="Embed into MP3", command=on_manual_embed)
    manual_embed_btn.pack(side=tk.RIGHT)
    ui["manual_embed_btn"] = manual_embed_btn

    # --- Tab 2: Batch Mode ---
    batch_tab = ttk.Frame(notebook, padding=10)
    notebook.add(batch_tab, text="Batch Mode")

    ui["batch_summary_var"] = tk.StringVar(value="")
    ttk.Label(batch_tab, textvariable=ui["batch_summary_var"], font=("TkDefaultFont", 9, "bold")).pack(
        anchor=tk.W, pady=(0, 8)
    )

    opts_frame = ttk.LabelFrame(batch_tab, text="Batch Matching Rules (exact filename stem match)", padding=8)
    opts_frame.pack(fill=tk.X, pady=(0, 8))

    ui["batch_lyrics_var"] = tk.BooleanVar(value=True)
    ui["batch_only_missing_lyrics_var"] = tk.BooleanVar(value=True)
    ui["batch_cover_var"] = tk.BooleanVar(value=True)
    ui["batch_only_missing_cover_var"] = tk.BooleanVar(value=True)

    ttk.Checkbutton(
        opts_frame,
        text="Embed Lyrics (matching <song>.txt)",
        variable=ui["batch_lyrics_var"],
    ).grid(row=0, column=0, sticky=tk.W, padx=(0, 20), pady=2)
    ttk.Checkbutton(
        opts_frame,
        text="Only if MP3 has NO lyrics yet",
        variable=ui["batch_only_missing_lyrics_var"],
    ).grid(row=0, column=1, sticky=tk.W, pady=2)

    ttk.Checkbutton(
        opts_frame,
        text="Embed Cover Image (matching <song>.jpg/.png/.webp/.bmp)",
        variable=ui["batch_cover_var"],
    ).grid(row=1, column=0, sticky=tk.W, padx=(0, 20), pady=2)
    ttk.Checkbutton(
        opts_frame,
        text="Only if MP3 has NO cover yet",
        variable=ui["batch_only_missing_cover_var"],
    ).grid(row=1, column=1, sticky=tk.W, pady=2)

    ctrl_row = ttk.Frame(batch_tab)
    ctrl_row.pack(fill=tk.X, pady=(0, 6))
    batch_run_btn = ttk.Button(ctrl_row, text="Run Batch Embed", command=on_run_batch)
    batch_run_btn.pack(side=tk.LEFT, padx=(0, 6))
    batch_stop_btn = ttk.Button(ctrl_row, text="Stop", command=on_stop_batch, state=tk.DISABLED)
    batch_stop_btn.pack(side=tk.LEFT, padx=(0, 12))
    batch_progress = ttk.Progressbar(ctrl_row, orient=tk.HORIZONTAL, mode="determinate")
    batch_progress.pack(side=tk.LEFT, fill=tk.X, expand=True)
    ui["batch_run_btn"] = batch_run_btn
    ui["batch_stop_btn"] = batch_stop_btn
    ui["batch_progress"] = batch_progress

    log_wrap = ttk.Frame(batch_tab)
    log_wrap.pack(fill=tk.BOTH, expand=True)
    batch_log = tk.Text(log_wrap, wrap=tk.WORD, height=10, state=tk.DISABLED)
    log_scroll = ttk.Scrollbar(log_wrap, orient=tk.VERTICAL, command=batch_log.yview)
    batch_log.configure(yscrollcommand=log_scroll.set)
    batch_log.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
    log_scroll.pack(side=tk.RIGHT, fill=tk.Y)
    ui["batch_log"] = batch_log

    # Status Bar
    ui["status_var"] = tk.StringVar(value="Ready")
    ttk.Label(root, textvariable=ui["status_var"], relief=tk.SUNKEN, anchor=tk.W, padding=(8, 3)).pack(
        fill=tk.X, side=tk.BOTTOM
    )

    rescan_active_folder()
    root.mainloop()


if __name__ == "__main__":
    build_gui()
