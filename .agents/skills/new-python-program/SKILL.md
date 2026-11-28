---
name: new-python-program
description: >-
  Use this skill automatically whenever the user asks to create a new Python
  program, script, or GUI utility that does not yet exist in the repository.
  Handles project folder scaffolding, single-file procedural Tkinter code,
  requirements.txt, project README.md with legal disclaimer, and updating the
  root README.md overview table.
---

# New Python Program Workflow

Follow these steps whenever creating a **new** Python program/script that does not already exist in this repository.

## 1. Create Project Folder
- Create a new directory in the repository root named after the program (e.g., `py_<tool_name>/` or `<kebab-case-name>/`).
- Keep everything for the new program self-contained inside this folder.

## 2. Create the Standalone Python Script
Write the entire program in **one standalone `.py` file** inside the new folder (e.g., `app.py` or `<program_name>.py`), following all core rules in `AGENTS.md` plus these initial-scaffolding requirements:

- **Architecture & Environment**:
  - Single `.py` file, strictly procedural (`def` functions only; no OOP/classes).
  - Target the global Python environment directly (do not suggest or require virtual environments).
  - Auto-check and install missing third-party packages at startup via `sys.executable` (e.g., `subprocess.check_call([sys.executable, "-m", "pip", "install", pkg])`).
- **UI/UX (Tkinter)**:
  - Use `tkinter` + `ttk` with an intuitive, minimal-click layout.
  - **Startup Auto-Scan**: If the program works with files, immediately scan and list target-specific files from the script's root directory on launch (filtered by relevant extensions only).
  - **Recursive Checkbox**: Always include a `"Recursive Scan"` checkbox, **unchecked by default**.
- **Outputs & Saving**:
  - **Zero-Click Save**: Auto-save immediately upon completion; never open "Save As" prompts.
  - **Location**: Save outputs in the script's root folder (only create a subfolder for massive file splits, e.g., audio chunks).
  - **Naming**: Append timestamps to original filenames: `<filename>_%Y%m%d_%H%M%S.<ext>`.
- **Offline, Performance & Security**:
  - 100% offline (local libraries or locally cached Hugging Face models only; no external/paid APIs, zero telemetry).
  - Prevent 100% CPU/RAM/VRAM spikes (lazy loading, batching, memory cleanup); use CUDA by default for heavy/AI tasks; keep UI responsive via `threading` or `update_idletasks()`.
  - Safe subprocess calls (argument lists with `shell=False`), path traversal validation, no `eval()`/`exec()`/untrusted `pickle`, and `trust_remote_code=False` for local AI models.

## 3. Create `requirements.txt` (If Applicable)
- If the program uses any third-party Python libraries (beyond the Python standard library), create `requirements.txt` inside the new program's folder listing those packages.
- If the program uses only standard library modules (e.g., `tkinter`, `os`, `pathlib`), skip creating `requirements.txt`.

## 4. Create Project `README.md`
Create a `README.md` (in English) inside the new program's folder with the following sections:

1. **Title & Overview**: Clear explanation of what the program is for, its purpose, and key features.
2. **Disclaimer**: Include a clear disclaimer block stating that:
   - The program was created strictly for **personal use, educational, and research purposes**.
   - The author **accepts no responsibility or liability** for any misuse of the program for illicit, unauthorized, harmful, or unethical purposes.
   - The user is solely responsible for complying with applicable laws.
3. **Requirements & Libraries**: Python version (`3.8+`), required Python libraries (matching `requirements.txt` if present), and any external system dependencies (e.g., FFmpeg) if needed.
4. **How It Works**: Step-by-step usage instructions and a brief project structure tree.

## 5. Update Root `README.md`
Read the root `README.md` (`## 📂 Repository Structure & Project Overview`) and add an entry for the new program to the most appropriate domain table (or create a new domain section matching the existing format if none fits):

```markdown
| [**`<folder_name>/`**](./<folder_name>) | **<Short Title>:** <Concise description of what it does.> | <Primary Technologies> |
```

## 6. Verification
- Verify the Python script has valid syntax (`python -m py_compile <script>.py`).
- Confirm the new folder contains the `.py` script, `README.md` (with disclaimer), and `requirements.txt` (if third-party libraries are used).
- Confirm the root `README.md` table includes the new project link and description.
