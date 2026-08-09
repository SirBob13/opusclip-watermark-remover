"""Small local Tkinter launcher."""
from __future__ import annotations
import tkinter as tk
from tkinter import filedialog, messagebox
from pathlib import Path
def launch_gui() -> None:
    root=tk.Tk(); root.title("OpusClip Watermark Remover"); root.geometry("520x300")
    path=tk.StringVar(value="No video selected")
    tk.Label(root,text="OpusClip Watermark Remover",font=("Segoe UI",18,"bold")).pack(pady=20)
    tk.Label(root,textvariable=path,wraplength=460).pack(pady=8)
    def choose():
        value=filedialog.askopenfilename(filetypes=[("Video","*.mp4 *.mov *.mkv")])
        if value: path.set(value)
    def run(manual:bool=False):
        if path.get()=="No video selected": return messagebox.showwarning("Select Video","Choose a video first.")
        import subprocess,sys
        args=[sys.executable,"main.py","--input",path.get()]+(["--manual"] if manual else [])
        subprocess.Popen(args); messagebox.showinfo("Started","Processing started in a terminal window.")
    tk.Button(root,text="Select Video",command=choose,width=25).pack(pady=8)
    tk.Button(root,text="Remove Watermark",command=run,width=25).pack(pady=8)
    tk.Button(root,text="Manual Dynamic Selection",command=lambda:run(True),width=25).pack(pady=4)
    tk.Label(root,text="Automatic detection • Best available local backend • output/<video>_cleaned.mp4").pack(pady=15)
    root.mainloop()
