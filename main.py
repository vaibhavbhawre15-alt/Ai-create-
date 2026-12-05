import os, json, uuid, subprocess, threading, time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import httpx
from fastapi import FastAPI, HTTPException, Header
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

ANTHROPIC_KEY = os.environ.get("ANTHROPIC_API_KEY", "")
FAL_KEY = os.environ.get("FAL_KEY", "")
OPENAI_KEY = os.environ.get("OPENAI_API_KEY", "")
APP_PASSWORD = os.environ.get("APP_PASSWORD", "")
CLAUDE_MODEL = os.environ.get("CLAUDE_MODEL", "claude-sonnet-4-6")
FAL_MODEL = os.environ.get("FAL_MODEL", "fal-ai/kling-video/v2.1/standard/text-to-video")
TTS_MODEL = os.environ.get("TTS_MODEL", "gpt-4o-mini-tts")
WORK = Path(os.environ.get("WORK_DIR", "/tmp/videobanva"))
WORK.mkdir(parents=True, exist_ok=True)
SCENE_SEC = 8

app = FastAPI()
jobs: dict = {}


class Req(BaseModel):
    script: str
    minutes: int = 1
    ratio: str = "9:16"
    voice: str = "nova"


def run(cmd):
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError(p.stderr[-600:])
    return p.stdout


def duration(path):
    return float(run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                      "-of", "csv=p=0", str(path)]).strip())


def make_segment(clip, audio, out, w, h):
    d = duration(audio) + 0.4
    run(["ffmpeg", "-y", "-stream_loop", "-1", "-i", str(clip), "-i", str(audio),
         "-t", f"{d:.2f}", "-map", "0:v:0", "-map", "1:a:0",
         "-vf", f"scale={w}:{h}:force_original_aspect_ratio=increase,crop={w}:{h},fps=30,format=yuv420p",
         "-af", "apad", "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
         "-c:a", "aac", "-b:a", "160k", "-ar", "44100", "-ac", "2", str(out)])


def retry(fn, tries=3):
    for i in range(tries):
        try:
            return fn()
        except Exception:
            if i == tries - 1:
                raise
            time.sleep(3)


def make_scenes(script, minutes):
    n = max(4, round(minutes * 60 / SCENE_SEC))
    words = round(SCENE_SEC * 2.5)
    prompt = (
        f"Turn this script into exactly {n} scenes for a {minutes}-minute video. "
        f"Each scene's narration is about {words} words, in the SAME language as the script. "
        "If the script is short, expand it naturally; if long, tighten it. "
        "Each scene also gets a 'visual': a vivid English prompt for an AI video model "
        "(subject, setting, camera movement, lighting). Keep one consistent visual style "
        "and the same characters across scenes. No text or logos in visuals.\n"
        'Return ONLY JSON: {"scenes":[{"narration":"...","visual":"..."}]}\n\nSCRIPT:\n' + script)
    r = httpx.post("https://api.anthropic.com/v1/messages",
                   headers={"x-api-key": ANTHROPIC_KEY, "anthropic-version": "2023-06-01"},
                   json={"model": CLAUDE_MODEL, "max_tokens": 12000,
                         "messages": [{"role": "user", "content": prompt}]}, timeout=300)
    r.raise_for_status()
    t = r.json()["content"][0]["text"]
    return json.loads(t[t.index("{"): t.rindex("}") + 1])["scenes"]


def fal_clip(prompt, ratio, out):
    h = {"Authorization": f"Key {FAL_KEY}"}
    r = httpx.post(f"https://queue.fal.run/{FAL_MODEL}", headers=h, timeout=60,
                   json={"prompt": prompt + ", cinematic, high quality, 4k", "duration": "10", "aspect_ratio": ratio})
    r.raise_for_status()
    q = r.json()
    for _ in range(150):
        time.sleep(5)
        s = httpx.get(q["status_url"], headers=h, timeout=30).json()
        if s.get("status") == "COMPLETED":
            break
        if s.get("status") in ("FAILED", "ERROR"):
            raise RuntimeError("clip generation failed")
    res = httpx.get(q["response_url"], headers=h, timeout=60).json()
    out.write_bytes(httpx.get(res["video"]["url"], timeout=180, follow_redirects=True).content)


def tts(text, voice, out):
    r = httpx.post("https://api.openai.com/v1/audio/speech",
                   headers={"Authorization": f"Bearer {OPENAI_KEY}"}, timeout=120,
                   json={"model": TTS_MODEL, "voice": voice, "input": text,
                         "instructions": "Clear, warm, natural storytelling voice.",
                         "response_format": "mp3"})
    r.raise_for_status()
    out.write_bytes(r.content)


def pipeline(jid, req: Req):
    job = jobs[jid]
    d = WORK / jid
    d.mkdir(exist_ok=True)
    w, h = (720, 1280) if req.ratio == "9:16" else (1280, 720)
    try:
        job.update(step="Writing scenes", progress=0.03)
        scenes = retry(lambda: make_scenes(req.script, req.minutes))
        n = len(scenes)
        done = {"c": 0}

        def work(i):
            s = scenes[i]
            retry(lambda: tts(s["narration"], req.voice, d / f"a{i}.mp3"))
            retry(lambda: fal_clip(s["visual"], req.ratio, d / f"c{i}.mp4"), 2)
            done["c"] += 1
            job.update(step=f"Making scenes {done['c']}/{n}", progress=0.05 + 0.8 * done["c"] / n)

        with ThreadPoolExecutor(4) as ex:
            list(ex.map(work, range(n)))
        job.update(step="Joining video + voice", progress=0.9)
        for i in range(n):
            make_segment(d / f"c{i}.mp4", d / f"a{i}.mp3", d / f"s{i}.mp4", w, h)
        (d / "list.txt").write_text("".join(f"file 's{i}.mp4'\n" for i in range(n)))
        run(["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(d / "list.txt"),
             "-c", "copy", "-movflags", "+faststart", str(d / "final.mp4")])
        job.update(step="Ready", progress=1.0, status="done")
    except Exception as e:
        job.update(status="error", error=str(e)[:300])


def check(pw):
    if APP_PASSWORD and pw != APP_PASSWORD:
        raise HTTPException(401, "Wrong password")


@app.get("/api/config")
def config():
    missing = [k for k, v in [("ANTHROPIC_API_KEY", ANTHROPIC_KEY), ("FAL_KEY", FAL_KEY),
                              ("OPENAI_API_KEY", OPENAI_KEY)] if not v]
    return {"password_required": bool(APP_PASSWORD), "missing_keys": missing}


@app.post("/api/generate")
def generate(req: Req, x_password: str = Header("")):
    check(x_password)
    if len(req.script.strip()) < 10:
        raise HTTPException(400, "Script is too short")
    req.minutes = min(max(req.minutes, 1), 10)
    jid = uuid.uuid4().hex
    jobs[jid] = {"status": "running", "step": "Starting", "progress": 0.0}
    threading.Thread(target=pipeline, args=(jid, req), daemon=True).start()
    return {"id": jid}


@app.get("/api/jobs/{jid}")
def job(jid: str):
    if jid not in jobs:
        raise HTTPException(404, "Not found")
    return jobs[jid]


@app.get("/api/video/{jid}")
def video(jid: str):
    p = WORK / Path(jid).name / "final.mp4"
    if not p.exists():
        raise HTTPException(404, "Not ready")
    return FileResponse(p, media_type="video/mp4", filename="video.mp4")


app.mount("/", StaticFiles(directory="static", html=True), name="static")
