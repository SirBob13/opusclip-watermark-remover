"""A polished, dependency-free Tkinter launcher for local processing."""
from __future__ import annotations

from pathlib import Path
import subprocess
import sys
import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk


BACKGROUND = "#0B1020"
CARD = "#151C31"
CARD_BORDER = "#293351"
TEXT = "#F5F7FF"
MUTED = "#9CA9C9"
ACCENT = "#7C5CFC"
ACCENT_HOVER = "#9278FF"
SECONDARY = "#252E49"
SECONDARY_HOVER = "#303C5E"


def _rounded(canvas: tk.Canvas, x1: int, y1: int, x2: int, y2: int, radius: int, **kwargs: object) -> int:
    """Draw a rounded rectangle without requiring a third-party widget toolkit."""
    points = [x1 + radius, y1, x2 - radius, y1, x2, y1, x2, y1 + radius,
              x2, y2 - radius, x2, y2, x2 - radius, y2, x1 + radius, y2,
              x1, y2, x1, y2 - radius, x1, y1 + radius, x1, y1]
    return canvas.create_polygon(points, smooth=True, **kwargs)


def _make_button(parent: tk.Widget, text: str, command: object, primary: bool = False) -> tk.Label:
    """Create a responsive flat button with hover styling."""
    base, hover = (ACCENT, ACCENT_HOVER) if primary else (SECONDARY, SECONDARY_HOVER)
    label = tk.Label(parent, text=text, bg=base, fg=TEXT, font=("Segoe UI Semibold", 11),
                     cursor="hand2", padx=18, pady=11, anchor="center")
    label.bind("<Button-1>", lambda _: command())
    label.bind("<Enter>", lambda _: label.configure(bg=hover))
    label.bind("<Leave>", lambda _: label.configure(bg=base))
    return label


def _draw_logo(parent: tk.Widget) -> tk.Label:
    """Load the supplied BobErase logo at a crisp, compact size."""
    source = Path(__file__).resolve().parents[1] / "assets" / "boberase_logo.png"
    image = Image.open(source).convert("RGBA")
    image.thumbnail((58, 58), Image.Resampling.LANCZOS)
    photo = ImageTk.PhotoImage(image)
    label = tk.Label(parent, image=photo, bg=CARD)
    label.image = photo  # Keep Tk's backing image alive for the life of the UI.
    return label


def _draw_wordmark(parent: tk.Widget) -> tk.Label:
    """Render the supplied BobErase wordmark with its white backdrop removed."""
    source = Path(__file__).resolve().parents[1] / "assets" / "boberase_wordmark.png"
    image = Image.open(source).convert("RGBA")
    pixels = image.load()
    for y in range(image.height):
        for x in range(image.width):
            red, green, blue, alpha = pixels[x, y]
            if red > 242 and green > 242 and blue > 242:
                pixels[x, y] = (red, green, blue, 0)
    image.thumbnail((410, 120), Image.Resampling.LANCZOS)
    photo = ImageTk.PhotoImage(image)
    label = tk.Label(parent, image=photo, bg=CARD)
    label.image = photo
    return label


def launch_gui() -> None:
    """Open the visual desktop launcher and dispatch selected local jobs."""
    root = tk.Tk()
    root.title("BobErase")
    root.geometry("760x530")
    root.minsize(680, 480)
    root.configure(bg=BACKGROUND)

    path = tk.StringVar(value="No video selected")
    path_detail = tk.StringVar(value="Choose an MP4, MOV, MKV, or AVI video to begin.")

    card = tk.Frame(root, bg=CARD, highlightbackground=CARD_BORDER, highlightthickness=1)
    card.place(relx=.5, rely=.47, anchor="center", width=620, height=370)

    header = tk.Frame(card, bg=CARD)
    header.pack(fill="x", padx=42, pady=(32, 20))
    logo = _draw_logo(header)
    logo.pack(side="left", padx=(0, 16))
    _draw_wordmark(header).pack(side="left", fill="x", expand=True, anchor="w")

    selection = tk.Frame(card, bg="#10172A", highlightbackground="#283657", highlightthickness=1)
    selection.pack(fill="x", padx=42, pady=(0, 20))
    tk.Label(selection, text="SELECTED VIDEO", bg="#10172A", fg=MUTED,
             font=("Segoe UI Semibold", 8)).pack(anchor="w", padx=16, pady=(12, 1))
    tk.Label(selection, textvariable=path, bg="#10172A", fg=TEXT, font=("Segoe UI Semibold", 11),
             anchor="w", wraplength=500).pack(fill="x", padx=16)
    tk.Label(selection, textvariable=path_detail, bg="#10172A", fg=MUTED, font=("Segoe UI", 9),
             anchor="w", wraplength=500).pack(fill="x", padx=16, pady=(3, 12))

    def choose() -> None:
        value = filedialog.askopenfilename(title="Select a video", filetypes=[("Video files", "*.mp4 *.mov *.mkv *.avi"), ("All files", "*.*")])
        if value:
            video = Path(value)
            path.set(video.name)
            path_detail.set(str(video.parent))

    def run(manual: bool = False) -> None:
        if path.get() == "No video selected":
            messagebox.showwarning("Select a Video", "Choose a video before starting watermark removal.")
            return
        video_path = Path(path_detail.get()) / path.get()
        args = [sys.executable, "main.py", "--input", str(video_path)]
        if manual:
            args.append("--manual")
        subprocess.Popen(args, cwd=Path(__file__).resolve().parents[1])
        messagebox.showinfo("Processing Started", "The local processing job has started in a terminal window.")

    actions = tk.Frame(card, bg=CARD)
    actions.pack(fill="x", padx=42)
    _make_button(actions, "Select Video", choose).pack(side="left", fill="x", expand=True, padx=(0, 6))
    _make_button(actions, "Remove Watermark", lambda: run(False), primary=True).pack(side="left", fill="x", expand=True, padx=6)
    _make_button(actions, "Manual Dynamic Selection", lambda: run(True)).pack(side="left", fill="x", expand=True, padx=(6, 0))

    footer = tk.Frame(root, bg=BACKGROUND)
    footer.place(relx=.5, rely=.91, anchor="center", width=620)
    tk.Label(footer, text="Automatic detection  •  Dynamic tracking  •  Local-only processing", bg=BACKGROUND,
             fg=MUTED, font=("Segoe UI", 9)).pack(side="left")
    tk.Label(footer, text="Abdelrahman Mostafa", bg=BACKGROUND, fg="#A78BFA",
             font=("Segoe Script", 10, "italic")).pack(side="right")
    root.mainloop()
