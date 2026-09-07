"""Shared interaction, filesystem, and logging helpers."""
from __future__ import annotations
import logging
import sys
from pathlib import Path
import tkinter as tk
from tkinter import filedialog

class AppError(RuntimeError): pass
def configure_logging() -> None:
    Path("logs").mkdir(exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", handlers=[logging.FileHandler("logs/latest.log", encoding="utf-8"), logging.StreamHandler()])
def choose_video() -> Path | None:
    root = tk.Tk(); root.withdraw(); root.attributes("-topmost", True)
    name = filedialog.askopenfilename(title="Select input video", filetypes=[("Video", "*.mp4 *.mov *.mkv *.avi")]); root.destroy()
    return Path(name) if name else None
def confirm(prompt: str, default: bool = True) -> bool:
    try: answer = input(prompt).strip().lower()
    except EOFError: return default
    return default if not answer else answer in {"y", "yes"}
def application_root() -> Path:
    """Return the writable application directory in source and frozen builds."""
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parents[1]
