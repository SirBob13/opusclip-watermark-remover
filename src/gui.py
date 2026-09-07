"""Modern responsive BobErase desktop launcher."""
from __future__ import annotations
from pathlib import Path
import json, subprocess, sys, tkinter as tk
from tkinter import filedialog, messagebox, ttk
from PIL import Image, ImageTk
from .utils import application_root

BG="#080D1C"; SURFACE="#111A2E"; CARD="#151F36"; CARD_2="#0E172A"; BORDER="#263653"
TEXT="#F4F7FF"; MUTED="#91A0BE"; ACCENT="#8068FF"; ACCENT_HOVER="#9885FF"; SUCCESS="#37D39A"
VIDEO_EXT=("*.mp4 *.mov *.mkv *.avi",)

def _button(parent, text, command, primary=False):
    base=ACCENT if primary else CARD_2; hover=ACCENT_HOVER if primary else "#1A2945"
    b=tk.Button(parent,text=text,command=command,bg=base,activebackground=hover,fg=TEXT,activeforeground=TEXT,
                relief="flat",bd=0,cursor="hand2",font=("Segoe UI Semibold",10),padx=14,pady=10)
    b.bind("<Enter>",lambda _ : b.configure(bg=hover)); b.bind("<Leave>",lambda _ : b.configure(bg=base))
    return b

def _logo(parent):
    source=application_root()/"assets"/"boberase_logo.png"
    image=Image.open(source).convert("RGBA"); image.thumbnail((42,42),Image.Resampling.LANCZOS)
    photo=ImageTk.PhotoImage(image); label=tk.Label(parent,image=photo,bg=BG); label.image=photo; return label

def launch_gui(config_path: Path | None = None, model_path: Path | None = None, device: str | None = None, backend: str | None = None, lossless: bool = False) -> None:
    root=tk.Tk(); root.title("BobErase · Local AI Watermark Remover"); root.geometry("980x720"); root.minsize(820,620); root.configure(bg=BG)
    root.columnconfigure(0,weight=1); root.rowconfigure(1,weight=1)
    selected: list[Path]=[]; path=tk.StringVar(value="No videos selected"); detail=tk.StringVar(value="Choose one or more local video files to begin."); status=tk.StringVar(value="Ready for local processing")
    process: subprocess.Popen | None = None
    backend_choice = tk.StringVar(value=backend if backend in {"opencv", "lama"} else "opencv")
    lossless_choice = tk.BooleanVar(value=lossless)
    progress_path = application_root() / "temp" / "gui_progress.json"
    header=tk.Frame(root,bg=BG); header.grid(row=0,column=0,sticky="ew",padx=34,pady=(26,18)); header.columnconfigure(1,weight=1)
    _logo(header).grid(row=0,column=0,rowspan=2,padx=(0,14))
    tk.Label(header,text="BobErase",bg=BG,fg=TEXT,font=("Segoe UI Semibold",22)).grid(row=0,column=1,sticky="w")
    tk.Label(header,text="Local AI Watermark Remover  ·  Your files stay on your device",bg=BG,fg=MUTED,font=("Segoe UI",10)).grid(row=1,column=1,sticky="w")
    pill=tk.Label(header,text="●  LOCAL PROCESSING",bg="#102E2B",fg=SUCCESS,font=("Segoe UI Semibold",9),padx=12,pady=6); pill.grid(row=0,column=2,rowspan=2,sticky="e")

    body=tk.Frame(root,bg=BG); body.grid(row=1,column=0,sticky="nsew",padx=34); body.columnconfigure(0,weight=3); body.columnconfigure(1,weight=2); body.rowconfigure(0,weight=1)
    workspace=tk.Frame(body,bg=SURFACE,highlightbackground=BORDER,highlightthickness=1); workspace.grid(row=0,column=0,sticky="nsew",padx=(0,12)); workspace.columnconfigure(0,weight=1); workspace.rowconfigure(2,weight=1)
    tk.Label(workspace,text="VIDEO INPUT",bg=SURFACE,fg=MUTED,font=("Segoe UI Semibold",9)).grid(row=0,column=0,sticky="w",padx=24,pady=(22,8))
    drop=tk.Frame(workspace,bg=CARD_2,highlightbackground="#33486F",highlightthickness=1,height=105); drop.grid(row=1,column=0,sticky="ew",padx=24); drop.columnconfigure(0,weight=1)
    tk.Label(drop,text="＋  Drop videos here",bg=CARD_2,fg=TEXT,font=("Segoe UI Semibold",14)).grid(row=0,column=0,pady=(18,2))
    tk.Label(drop,text="or browse MP4, MOV, MKV, AVI files",bg=CARD_2,fg=MUTED,font=("Segoe UI",9)).grid(row=1,column=0,pady=(0,16))
    list_wrap=tk.Frame(workspace,bg=SURFACE); list_wrap.grid(row=2,column=0,sticky="nsew",padx=24,pady=14); list_wrap.columnconfigure(0,weight=1); list_wrap.rowconfigure(0,weight=1)
    listing=tk.Listbox(list_wrap,bg=CARD_2,fg=TEXT,selectbackground=ACCENT,relief="flat",bd=0,font=("Segoe UI",10),height=7,activestyle="none")
    listing.grid(row=0,column=0,sticky="nsew"); scroll=ttk.Scrollbar(list_wrap,orient="vertical",command=listing.yview); scroll.grid(row=0,column=1,sticky="ns"); listing.configure(yscrollcommand=scroll.set)
    def refresh():
        listing.delete(0,"end")
        for video in selected: listing.insert("end",f"  ◉  {video.name}")
        path.set(f"{len(selected)} video{'s' if len(selected)!=1 else ''} selected" if selected else "No videos selected")
        detail.set("Manual selection runs sequentially for every video." if len(selected)>1 else (selected[0].parent.as_posix() if selected else "Choose one or more local video files to begin."))
    def choose_one():
        value=filedialog.askopenfilename(title="Select video",filetypes=[("Video files","*.mp4 *.mov *.mkv *.avi"),("All files","*.*")])
        if value: selected[:]=[Path(value)]; refresh()
    def choose_many():
        values=filedialog.askopenfilenames(title="Select videos",filetypes=[("Video files","*.mp4 *.mov *.mkv *.avi"),("All files","*.*")])
        if values: selected[:]=[Path(v) for v in values]; refresh()
    actions=tk.Frame(workspace,bg=SURFACE); actions.grid(row=3,column=0,sticky="ew",padx=24,pady=(0,22)); actions.columnconfigure(0,weight=1); actions.columnconfigure(1,weight=1)
    _button(actions,"＋  Add Video",choose_one).grid(row=0,column=0,sticky="ew",padx=(0,6),pady=4); _button(actions,"＋  Add Multiple Videos",choose_many).grid(row=0,column=1,sticky="ew",padx=(6,0),pady=4)
    def monitor_progress():
        if progress_path.exists():
            try:
                data=json.loads(progress_path.read_text(encoding="utf-8"))
                if data.get("stage") in {"joining", "muxing"}:
                    if str(bar["mode"]) != "indeterminate":
                        bar.configure(mode="indeterminate")
                        bar.start(10)
                    status.set(str(data.get("message", "Finalizing output")))
                else:
                    bar.stop()
                    bar.configure(mode="determinate",maximum=100)
                    bar["value"]=float(data.get("percent",0))
                    status.set(f"{data.get('message','Processing')} · {data.get('percent',0)}%")
            except (OSError,json.JSONDecodeError,ValueError):
                pass
        if process is not None and process.poll() is None:
            root.after(500,monitor_progress)
        elif process is not None:
            bar.stop()
            if process.returncode != 0:
                status.set(f"Processing failed (exit {process.returncode}). Check the terminal log.")
                return
            if progress_path.exists():
                try:
                    bar.stop()
                    data=json.loads(progress_path.read_text(encoding="utf-8"))
                    status.set(str(data.get("message","Processing finished")))
                    bar["value"]=100 if data.get("stage")=="done" else bar["value"]
                except (OSError,json.JSONDecodeError):
                    status.set("Processing finished")
            else:
                bar.stop()
                status.set("Processing finished")

    def run(manual=False):
        nonlocal process
        if process is not None and process.poll() is None:
            messagebox.showwarning("Job running", "Wait for the current job to finish.")
            return
        if not selected: messagebox.showwarning("Select a video","Choose at least one video before starting."); return
        if not manual and len(selected) > 1:
            messagebox.showwarning("Select one video", "Automatic mode processes one video at a time.")
            return
        progress_path.parent.mkdir(parents=True,exist_ok=True)
        progress_path.unlink(missing_ok=True)
        command = [sys.executable] if getattr(sys, "frozen", False) else [sys.executable, "main.py"]
        if manual and len(selected)>1: args=[*command,"--batch-manual",*[str(v) for v in selected]]
        else:
            args=[*command,"--input",str(selected[0])];
            if manual: args.append("--manual")
        args.extend(["--progress-file",str(progress_path)])
        if config_path is not None:
            args.extend(["--config", str(config_path)])
        if model_path is not None and not manual:
            args.extend(["--model", str(model_path)])
        if device is not None:
            args.extend(["--device", device])
        args.extend(["--backend", backend_choice.get()])
        if lossless_choice.get():
            args.append("--lossless-intermediates")
        status.set("Starting local processing..."); bar.configure(mode="indeterminate"); bar.start(10)
        process=subprocess.Popen(args,cwd=application_root())
        root.after(500,monitor_progress)
        messagebox.showinfo("Processing started","The job is running in a separate local process.")
    _button(actions,"Remove Watermark",lambda:run(False),True).grid(row=1,column=0,sticky="ew",padx=(0,6),pady=4); _button(actions,"Manual Dynamic Selection",lambda:run(True)).grid(row=1,column=1,sticky="ew",padx=(6,0),pady=4)

    side=tk.Frame(body,bg=BG); side.grid(row=0,column=1,sticky="nsew"); side.columnconfigure(0,weight=1)
    info=tk.Frame(side,bg=CARD,highlightbackground=BORDER,highlightthickness=1); info.grid(row=0,column=0,sticky="ew",pady=(0,12)); tk.Label(info,text="WORKFLOW",bg=CARD,fg=MUTED,font=("Segoe UI Semibold",9)).pack(anchor="w",padx=20,pady=(18,8)); tk.Label(info,textvariable=path,bg=CARD,fg=TEXT,font=("Segoe UI Semibold",14),anchor="w",wraplength=280).pack(fill="x",padx=20); tk.Label(info,textvariable=detail,bg=CARD,fg=MUTED,font=("Segoe UI",9),anchor="w",wraplength=280).pack(fill="x",padx=20,pady=(5,18))
    progress=tk.Frame(side,bg=CARD,highlightbackground=BORDER,highlightthickness=1); progress.grid(row=1,column=0,sticky="ew",pady=(0,12)); tk.Label(progress,text="STATUS",bg=CARD,fg=MUTED,font=("Segoe UI Semibold",9)).pack(anchor="w",padx=20,pady=(18,8)); tk.Label(progress,textvariable=status,bg=CARD,fg=TEXT,font=("Segoe UI",10),wraplength=280,anchor="w").pack(fill="x",padx=20,pady=(0,16)); bar=ttk.Progressbar(progress,mode="indeterminate"); bar.pack(fill="x",padx=20,pady=(0,18))
    dataset=tk.Frame(side,bg=CARD,highlightbackground=BORDER,highlightthickness=1); dataset.grid(row=2,column=0,sticky="ew"); tk.Label(dataset,text="DATASET CAPTURE",bg=CARD,fg=MUTED,font=("Segoe UI Semibold",9)).pack(anchor="w",padx=20,pady=(18,7)); tk.Label(dataset,text="●  Enabled",bg=CARD,fg=SUCCESS,font=("Segoe UI Semibold",11)).pack(anchor="w",padx=20); tk.Label(dataset,text="Manual keyframes are saved as full-frame YOLO samples in dataset/review.",bg=CARD,fg=MUTED,font=("Segoe UI",9),wraplength=280,justify="left").pack(fill="x",padx=20,pady=(5,18))
    footer=tk.Frame(root,bg=BG); footer.grid(row=2,column=0,sticky="ew",padx=34,pady=(14,20)); tk.Label(footer,text="BobErase  ·  Local-only processing",bg=BG,fg=MUTED,font=("Segoe UI",9)).pack(side="left"); tk.Label(footer,text="Abdelrahman Mostafa",bg=BG,fg="#A998FF",font=("Segoe Script",10,"italic")).pack(side="right")
    tk.Label(progress, text="Removal engine", bg=CARD, fg=MUTED, font=("Segoe UI", 9)).pack(anchor="w", padx=20)
    ttk.Combobox(progress, textvariable=backend_choice, values=("opencv", "lama"), state="readonly").pack(fill="x", padx=20, pady=(4, 16))
    tk.Checkbutton(progress, text="Lossless intermediate files", variable=lossless_choice, bg=CARD, fg=TEXT, selectcolor=CARD_2, activebackground=CARD, activeforeground=TEXT).pack(anchor="w", padx=16, pady=(0, 12))
    root.mainloop()
