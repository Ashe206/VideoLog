"""FastAPI backend for VideoLog — replaces the Streamlit app as the single
entry point (serves the frontend + the pipeline API from one process).

No pipeline logic lives here: this is a thin HTTP layer over the same
detection/tracking/reid/events/zones/reasoning functions main.py's CLI uses.
"""
import os
import sqlite3
import threading

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from detection.tracking import track_video
from detection.sampler import get_video_meta
from detection.visualize import render_annotated_video
from db.schema import init_db
from db.writer import get_or_create_video, write_detections, write_events
from db.events import derive_events
from zones.state_machine import analyze_zone_activity
from reid.merge import apply_reid
from reasoning.client import get_client, DEEPSEEK_MODEL
from reasoning.agent import run_agent_loop
from api.jobs import set_status, get_status, processing_lock

DB_PATH = "data/db/videolog.sqlite"
VIDEO_DIR = "data/video"
ZONE_NAME = "Restricted_Zone_A"
RESTRICTED_ZONE_COORDS = [(100, 150), (400, 150), (400, 450), (100, 450)]
CLASSES_OF_INTEREST = [0, 2, 3, 5, 7]  # person, car, motorcycle, bus, truck

os.makedirs(VIDEO_DIR, exist_ok=True)
os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)

app = FastAPI(title="VideoLog API")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


class ChatRequest(BaseModel):
    question: str


def _get_filename(video_id: int) -> str:
    conn = sqlite3.connect(DB_PATH)
    row = conn.execute("SELECT filename FROM video_meta WHERE video_id = ?", (video_id,)).fetchone()
    conn.close()
    if row is None:
        raise HTTPException(status_code=404, detail=f"No video with id {video_id}")
    return row[0]


def run_pipeline(video_id, video_path, fps_target):
    try:
        set_status(video_id, "detecting")
        detections = track_video(
            video_path,
            fps_target=fps_target,
            classes=CLASSES_OF_INTEREST,
            on_progress=lambda step, total: set_status(
                video_id, "tracking", f"Frame {step}/{total}" if total else f"Frame {step}"
            ),
        )

        set_status(video_id, "reid")
        detections = apply_reid(detections)

        set_status(video_id, "events")
        appearance_events = derive_events(detections)

        set_status(video_id, "zones")
        spatial_events = analyze_zone_activity(detections, ZONE_NAME, RESTRICTED_ZONE_COORDS)
        all_events = appearance_events + spatial_events

        conn = init_db(DB_PATH)
        # Clear any prior rows for this video_id first: /process can be
        # called more than once for the same video (retry, re-run), and
        # without this, re-processing silently duplicates every row instead
        # of replacing them.
        conn.execute("DELETE FROM detections WHERE video_id = ?", (video_id,))
        conn.execute("DELETE FROM events WHERE video_id = ?", (video_id,))
        write_detections(conn, video_id, detections)
        write_events(conn, video_id, all_events)
        conn.commit()
        conn.close()

        set_status(video_id, "rendering")
        annotated_path = os.path.join(VIDEO_DIR, f"annotated_{os.path.basename(video_path)}")
        render_annotated_video(video_path, detections, appearance_events, annotated_path)

        set_status(video_id, "done")
    except Exception as e:
        set_status(video_id, "error", message=str(e))


def run_pipeline_locked(video_id, video_path, fps_target):
    # See api/jobs.py: the YOLO model + ByteTrack tracker state is shared
    # module-level state, so only one video may process at a time.
    with processing_lock:
        run_pipeline(video_id, video_path, fps_target)


@app.post("/api/videos")
async def upload_video(file: UploadFile = File(...)):
    filename = os.path.basename(file.filename)
    path = os.path.join(VIDEO_DIR, filename)
    with open(path, "wb") as f:
        f.write(await file.read())

    meta = get_video_meta(path)
    conn = init_db(DB_PATH)
    video_id = get_or_create_video(conn, filename, duration=meta["duration"], fps=meta["fps"])
    conn.close()

    set_status(video_id, "uploaded")
    return {"video_id": video_id, "filename": filename}


@app.post("/api/videos/{video_id}/process")
def process_video(video_id: int, fps: int = 20):
    filename = _get_filename(video_id)
    video_path = os.path.join(VIDEO_DIR, filename)
    threading.Thread(target=run_pipeline_locked, args=(video_id, video_path, fps), daemon=True).start()
    return {"status": "started"}


@app.get("/api/videos/{video_id}/status")
def status(video_id: int):
    return get_status(video_id)


@app.get("/api/videos/{video_id}/summary")
def summary(video_id: int):
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    unique_people = conn.execute(
        "SELECT COUNT(DISTINCT COALESCE(canonical_id, track_id)) AS n FROM detections WHERE video_id=? AND class_name='person'",
        (video_id,),
    ).fetchone()["n"]
    meta = conn.execute("SELECT duration FROM video_meta WHERE video_id=?", (video_id,)).fetchone()
    event_count = conn.execute(
        "SELECT COUNT(*) AS n FROM events WHERE video_id=?", (video_id,)
    ).fetchone()["n"]
    conn.close()
    if meta is None:
        raise HTTPException(status_code=404, detail=f"No video with id {video_id}")
    return {"unique_people": unique_people, "duration_sec": meta["duration"], "event_count": event_count}


@app.get("/api/videos/{video_id}/events")
def events(video_id: int):
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    rows = conn.execute(
        """SELECT track_id, class_name, event_type, zone_name, start_ts, end_ts, duration_sec
           FROM events WHERE video_id=? ORDER BY start_ts""",
        (video_id,),
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


@app.get("/api/videos/{video_id}/annotated")
def annotated(video_id: int):
    filename = _get_filename(video_id)
    path = os.path.join(VIDEO_DIR, f"annotated_{filename}")
    if not os.path.exists(path):
        raise HTTPException(status_code=404, detail="Annotated video not ready yet")
    return FileResponse(path, media_type="video/mp4")


@app.post("/api/videos/{video_id}/chat")
def chat(video_id: int, body: ChatRequest):
    client = get_client()
    result = run_agent_loop(client, DEEPSEEK_MODEL, DB_PATH, video_id, body.question)
    sql = result["sql"] if result["sql"] != "BLOCKED" else None
    return {"answer": result["answer"], "sql": sql}


# Must be mounted last: Starlette matches routes in registration order, and a
# Mount at "/" would otherwise shadow every /api/* route defined after it.
app.mount("/", StaticFiles(directory="frontend", html=True), name="frontend")
