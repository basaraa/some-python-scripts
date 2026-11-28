# System Directives: Python

## 0. New Programs
- New script/program not yet in repo: auto-read and follow `.agents/skills/new-python-program/SKILL.md`.

## 1. Architecture & Environment
- Language: All code, comments, UI, and docs must be in English.
- Single File: One standalone `.py` file (unless over 2000 lines).
- Procedural: `def` functions only; no OOP/classes.
- No Venv: Target global Python directly.
- Auto-Install: Bootstrap missing packages at startup via `subprocess.check_call([sys.executable, "-m", "pip", "install", pkg])`.

## 2. Offline & Resources
- 100% Offline: Local libs or cached Hugging Face models only; no external/paid APIs.
- Hardware Longevity: Lazy load, batch, and clean up memory to avoid 100% CPU/RAM/VRAM spikes.
- CUDA: Use CUDA by default for heavy/AI tasks.
- Non-Blocking UI: Use `threading` or `update_idletasks()`.

## 3. Security & Safety
- Safe Subprocess: Arg lists with `shell=False`.
- Path Guard: Resolve and validate input/output paths within working directories.
- Safe Execution: No `eval()`, `exec()`, or untrusted `pickle`.
- Safe AI Loading: Enforce `trust_remote_code=False` unless strictly vetted.
- Zero Telemetry: No tracking or hidden outbound network pings.