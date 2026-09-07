"""FFmpeg probing and local audio-preserving mux operations."""
from __future__ import annotations
import json, shutil, subprocess
from pathlib import Path
from .utils import AppError
def _find_tool(name: str) -> str | None:
    bundled = Path(__file__).resolve().parents[1] / name
    if bundled.is_file():
        return str(bundled)
    if getattr(__import__("sys"), "frozen", False):
        beside_exe = Path(__import__("sys").executable).resolve().parent / name
        if beside_exe.is_file():
            return str(beside_exe)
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

def has_encoder(name: str) -> bool:
    exe = require_ffmpeg()
    result = subprocess.run([exe, "-hide_banner", "-encoders"], capture_output=True, text=True, check=False)
    return result.returncode == 0 and name in result.stdout

def resolve_video_encoder(requested: str, use_gpu: bool) -> str:
    if requested not in {"auto", ""}:
        return requested
    return "h264_nvenc" if use_gpu and has_encoder("h264_nvenc") else "libx264"

def _video_encode_args(codec: str, crf: int, preset: str) -> list[str]:
    if codec == "h264_nvenc":
        nvenc_preset = {
            "ultrafast": "p1", "superfast": "p1", "veryfast": "p2",
            "faster": "p3", "fast": "p3", "medium": "p4",
            "slow": "p5", "slower": "p6", "veryslow": "p7",
        }.get(preset, preset if preset.startswith("p") else "p4")
        return ["-c:v", codec, "-preset", nvenc_preset, "-rc", "vbr", "-cq:v", str(crf), "-b:v", "0"]
    return ["-c:v", codec, "-crf", str(crf), "-preset", preset]

def mux_audio(video: Path, source: Path, output: Path, crf:int, preset:str, codec: str = "libx264") -> None:
    exe=require_ffmpeg(); output.parent.mkdir(parents=True,exist_ok=True)
    cmd=[exe,"-y","-i",str(video),"-i",str(source),"-map","0:v:0","-map","1:a?"]
    cmd.extend(_video_encode_args(codec, crf, preset))
    cmd.extend(["-c:a","aac","-movflags","+faststart","-shortest",str(output)])
    result=subprocess.run(cmd,capture_output=True,text=True)
    if result.returncode and codec != "libx264":
        fallback=[exe,"-y","-i",str(video),"-i",str(source),"-map","0:v:0","-map","1:a?"]
        fallback.extend(_video_encode_args("libx264", crf, preset))
        fallback.extend(["-c:a","aac","-movflags","+faststart","-shortest",str(output)])
        result=subprocess.run(fallback,capture_output=True,text=True)
    if result.returncode: raise AppError("FFmpeg could not encode/remux the result: "+result.stderr[-500:])
