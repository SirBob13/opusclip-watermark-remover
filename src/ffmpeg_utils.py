"""FFmpeg probing and local audio-preserving mux operations."""
from __future__ import annotations
import json, shutil, subprocess
from pathlib import Path
from .utils import AppError
def _find_tool(name: str) -> str | None:
    exe = shutil.which(name)
    if exe:
        return exe
    candidates = [
        Path.home() / "AppData/Local/Microsoft/WinGet/Packages",
        Path("C:/Program Files"),
        Path("C:/Program Files (x86)"),
    ]
    for root in candidates:
        if not root.exists():
            continue
        matches = sorted(root.rglob(name), key=lambda item: len(str(item)))
        if matches:
            return str(matches[0])
    return None
def require_ffmpeg() -> str:
    exe=_find_tool("ffmpeg.exe")
    if not exe: raise AppError("FFmpeg was not found. On Windows run: winget install Gyan.FFmpeg, then reopen the terminal.")
    return exe
def probe(path: Path) -> dict:
    ffprobe=_find_tool("ffprobe.exe")
    if not ffprobe: return {}
    run=subprocess.run([ffprobe,"-v","error","-show_streams","-show_format","-of","json",str(path)],capture_output=True,text=True,check=False)
    return json.loads(run.stdout) if run.returncode==0 else {}
def mux_audio(video: Path, source: Path, output: Path, crf:int, preset:str) -> None:
    exe=require_ffmpeg(); output.parent.mkdir(parents=True,exist_ok=True)
    cmd=[exe,"-y","-i",str(video),"-i",str(source),"-map","0:v:0","-map","1:a?","-c:v","libx264","-crf",str(crf),"-preset",preset,"-c:a","aac","-movflags","+faststart","-shortest",str(output)]
    result=subprocess.run(cmd,capture_output=True,text=True)
    if result.returncode: raise AppError("FFmpeg could not encode/remux the result: "+result.stderr[-500:])
