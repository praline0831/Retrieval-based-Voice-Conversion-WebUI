"""Miku fine-tune web demo.

Left panel: upload a Miku song -> background pipeline (separate -> postprocess
-> fine-tune -> extract model). Right panel: upload a song to convert with any
ready model. Middle: job stage display. Bottom: waveforms.

Heavy steps run inside systemd-run scopes (MemoryMax=100G), one job at a time
(serial queue, per server rules).
"""

import json
import os
import queue
import shutil
import subprocess
import threading
import uuid
from pathlib import Path

from fastapi import FastAPI, File, Form, UploadFile
from fastapi.responses import FileResponse, JSONResponse
import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parent
RVC_ROOT = ROOT.parents[1]
MIKU_ROOT = RVC_ROOT / "miku"
SVC_ROOT = RVC_ROOT.parent
UPLOADS = ROOT / "uploads"
SONGS_DIR = ROOT / "songs"
REGISTRY_PATH = ROOT / "registry.json"
PREVIEW_DIR = SVC_ROOT / "miku" / "preview"
MIKU = MIKU_ROOT

ALLOWED_AUDIO = {".wav", ".flac", ".mp3", ".m4a", ".ogg", ".opus", ".aac"}

app = FastAPI(title="Miku FT Demo")

job_queue = queue.Queue()
jobs = {}
worker_lock = threading.Lock()


def registry_path(value):
    p = Path(value)
    return p if p.is_absolute() else RVC_ROOT / p


def load_registry():
    return json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))


def save_registry(reg):
    REGISTRY_PATH.write_text(json.dumps(reg, ensure_ascii=False, indent=2), encoding="utf-8")


def run_stage_script(script, job_dir, args):
    cmd = [
        "systemd-run", "--user", "--scope",
        "-p", "MemoryMax=100G", "-p", "MemorySwapMax=0",
        script, job_dir, *args,
    ]
    subprocess.run(cmd, check=False)
    status = (Path(job_dir) / "status.txt").read_text(encoding="utf-8")
    return not status.rstrip().endswith("FAIL") and "ALL-DONE" in status


def parse_stages(job_dir):
    stages = []
    done = set()
    current = None
    failed = None
    all_done = False
    p = Path(job_dir) / "status.txt"
    if p.exists():
        for line in p.read_text(encoding="utf-8").splitlines():
            parts = line.split(None, 1)
            if not parts:
                continue
            tag, name = parts[0], parts[1] if len(parts) > 1 else ""
            if tag == "STAGE":
                current = name
                stages.append(name)
            elif tag == "DONE":
                done.add(name)
            elif tag == "FAIL":
                failed = name
            elif tag == "ALL-DONE":
                all_done = True
    return stages, done, current, failed, all_done


def log_tail(job_dir, limit=2000):
    p = Path(job_dir) / "log.txt"
    if not p.exists():
        return ""
    text = p.read_text(encoding="utf-8", errors="replace")
    lines = [ln for ln in text.splitlines() if "safe-delete" not in ln and "it/s]" not in ln]
    return "\n".join(lines[-limit:])


def worker_loop():
    while True:
        job_id = job_queue.get()
        job = jobs[job_id]
        try:
            if job["type"] == "train":
                ok = run_stage_script(
                    ROOT / "pipeline_train.sh",
                    job["job_dir"],
                    [job["name"], job["src"], str(job["epochs"])],
                )
                if ok:
                    reg = load_registry()
                    model_pth = RVC_ROOT / "assets" / "weights" / f"miku_{job['name']}_melrof_e{50 + job['epochs']}.pth"
                    voc = SONGS_DIR / job["name"] / "vocals_clean.wav"
                    index_files = list(
                        (SVC_ROOT / "miku" / "exp" / f"miku_official_40k_e50_ft_{job['name']}_melrof" / "indices").glob("*added*index")
                    )
                    reg["models"][job["name"]] = {
                        "display": job["display"],
                        "model": str(model_pth),
                        "index": str(index_files[0]) if index_files else "",
                        "vocals": str(voc),
                    }
                    save_registry(reg)
                job["ok"] = ok
            else:  # convert
                reg = load_registry()
                entry = reg["models"][job["model"]]
                ok = run_stage_script(
                    ROOT / "pipeline_convert.sh",
                    job["job_dir"],
                    [
                        str(registry_path(entry["model"])),
                        str(registry_path(entry["index"])) if entry.get("index") else "",
                        job["src"],
                    ],
                )
                job["ok"] = ok
                if ok:
                    job["result"] = str(Path(job["job_dir"]) / "converted.wav")
        except Exception as e:  # noqa: BLE001
            job["error"] = str(e)
            job["ok"] = False
        finally:
            job["finished"] = True
            job_queue.task_done()


threading.Thread(target=worker_loop, daemon=True).start()


def save_upload(upload: UploadFile, dest: Path):
    with dest.open("wb") as f:
        shutil.copyfileobj(upload.file, f)


@app.get("/")
def index():
    return FileResponse(ROOT / "static" / "index.html")


@app.get("/api/models")
def models():
    reg = load_registry()
    return [
        {
            "name": name,
            "display": m["display"],
            "vocals": str(registry_path(m["vocals"])) if m.get("vocals") else "",
        }
        for name, m in reg["models"].items()
    ]


@app.post("/api/train")
async def train(name: str = Form(...), epochs: int = Form(10), file: UploadFile = File(...)):
    name = "".join(c for c in name.strip() if c.isalnum() or c in "_-") or f"song{uuid.uuid4().hex[:6]}"
    job_id = uuid.uuid4().hex[:12]
    job_dir = UPLOADS / job_id
    job_dir.mkdir(parents=True, exist_ok=True)
    src = job_dir / f"upload{Path(file.filename or 'a.wav').suffix.lower()}"
    if src.suffix not in ALLOWED_AUDIO:
        return JSONResponse({"error": "unsupported audio format"}, status_code=400)
    save_upload(file, src)
    job = {
        "id": job_id, "type": "train", "name": name,
        "display": name, "epochs": epochs, "src": str(src),
        "job_dir": str(job_dir), "finished": False,
    }
    jobs[job_id] = job
    job_queue.put(job_id)
    return {"job_id": job_id}


@app.post("/api/convert")
async def convert(model: str = Form(...), file: UploadFile = File(...)):
    reg = load_registry()
    if model not in reg["models"]:
        return JSONResponse({"error": "unknown model"}, status_code=400)
    job_id = uuid.uuid4().hex[:12]
    job_dir = UPLOADS / job_id
    job_dir.mkdir(parents=True, exist_ok=True)
    src = job_dir / f"upload{Path(file.filename or 'a.wav').suffix.lower()}"
    if src.suffix not in ALLOWED_AUDIO:
        return JSONResponse({"error": "unsupported audio format"}, status_code=400)
    save_upload(file, src)
    job = {
        "id": job_id, "type": "convert", "model": model,
        "src": str(src), "job_dir": str(job_dir), "finished": False,
    }
    jobs[job_id] = job
    job_queue.put(job_id)
    return {"job_id": job_id}


@app.get("/api/job/{job_id}")
def job_status(job_id: str):
    job = jobs.get(job_id)
    if not job:
        return JSONResponse({"error": "unknown job"}, status_code=404)
    stages, done, current, failed, all_done = parse_stages(job["job_dir"])
    return {
        "id": job_id,
        "type": job["type"],
        "stages": stages,
        "done": sorted(done),
        "current": current,
        "failed": failed,
        "all_done": all_done,
        "finished": job.get("finished", False),
        "ok": job.get("ok"),
        "error": job.get("error"),
        "result": job.get("result"),
        "log_tail": log_tail(job["job_dir"]),
        "name": job.get("name") or job.get("model"),
    }


@app.get("/api/peaks")
def peaks(path: str, buckets: int = 900):
    p = Path(path).resolve()
    allowed = [SONGS_DIR, PREVIEW_DIR, MIKU / "mousou", MIKU / "senbonzakura", UPLOADS]
    if not any(str(p).startswith(str(a)) for a in allowed) or not p.is_file():
        return JSONResponse({"error": "path not allowed"}, status_code=403)
    try:
        data, fs = sf.read(str(p), dtype="float32")
    except Exception:
        return JSONResponse({"error": "cannot read audio"}, status_code=400)
    if data.ndim > 1:
        data = data.mean(axis=1)
    if buckets < 10:
        buckets = 10
    edges = np.linspace(0, len(data), buckets + 1).astype(int)
    peaks = []
    for i in range(buckets):
        seg = data[edges[i] : edges[i + 1]]
        if len(seg) == 0:
            peaks.append(0.0)
        else:
            peaks.append(float(np.abs(seg).max()))
    return {"peaks": peaks, "duration": len(data) / fs}


@app.get("/audio")
def audio(path: str):
    p = Path(path).resolve()
    allowed = [SONGS_DIR, PREVIEW_DIR, MIKU / "mousou", MIKU / "senbonzakura", UPLOADS]
    if not any(str(p).startswith(str(a)) for a in allowed) or not p.is_file():
        return JSONResponse({"error": "path not allowed"}, status_code=403)
    return FileResponse(str(p), media_type="audio/wav")
