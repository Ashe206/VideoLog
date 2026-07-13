# VideoLog
Computer vision pipeline that tracks people/vehicles across video, logs zone entries and dwell time, and answers natural-language questions via text-to-SQL.
# VideoLog

VideoLog is a computer vision analytics pipeline built around an HSE (health, safety, environment) monitoring use case: detect and track people and vehicles across video footage, derive structured events (appearances, zone entries/exits, dwell time) from raw tracking data, and query the result with natural language instead of hand-writing SQL.

---

## How it works

```mermaid
graph LR
    A[Video Upload] --> B[Frame Sampler<br/>960px · 20fps]
    B --> C[YOLOv8s + ByteTrack<br/>Detection & Tracking]
    C --> D[Re-Identification<br/>HSV Histogram Matching]
    D --> E[Event Derivation<br/>appeared / disappeared]
    D --> F[Zone Analysis<br/>entry / exit, debounced]
    E --> G[(SQLite)]
    F --> G
    G --> H[Text-to-SQL Reasoning<br/>DeepSeek]
    D --> I[Annotated Video Render]
    H --> J[Web UI]
    I --> J
```

1. **Sample** the video at a target fps, resized for consistent detection quality.
2. **Detect + track** people and vehicles with YOLOv8s and ByteTrack — `persist=True` keeps a stable track ID per object across frames, which is what makes counting and dwell-time correct instead of just counting raw detections.
3. **Re-identify** tracks that briefly leave and re-enter frame (occlusion, walking behind an obstacle), so one physical person doesn't get logged as two.
4. **Derive events**: collapse raw per-frame detections into appeared/disappeared segments, and check zone polygon containment for restricted-area entry/exit with dwell time.
5. **Store** everything in SQLite — a granular per-frame `detections` table and a compact, LLM-facing `events` table.
6. **Ask questions** — a DeepSeek-backed reasoning layer translates natural language into validated, read-only SQL against the events table and synthesizes the result into a plain-English answer.
7. **Watch it back** — an annotated overlay video renders every native frame with interpolated, jitter-smoothed bounding boxes, per-class colors, confidence-scaled box thickness, motion trails, and live counters.

---

## Demo

*(add a screen recording / GIF here once available)*

---

## Setup

```bash
git clone <your-repo-url>
cd VideoLog
python -m venv .venv
source .venv/bin/activate      # .venv\Scripts\activate on Windows
pip install -r requirements.txt
cp .env.example .env           # add your DeepSeek API key
```

YOLOv8s weights (`yolov8s.pt`) download automatically on first run — requires network access once.

GPU (CUDA) acceleration is optional but recommended; the pipeline falls back to CPU automatically if CUDA isn't available. For a CUDA-enabled PyTorch build, see [pytorch.org](https://pytorch.org/get-started/locally/) and match the wheel to your driver's CUDA version.

## Usage

**Web app** (recommended):
```bash
uvicorn api.main:app --reload
```
Open `http://localhost:8000`, upload a video, run analysis, ask it questions.

**CLI** (headless, no web UI):
```bash
python main.py --video path/to/video.mp4 --fps 20
```

## Example questions

```
Q: How many unique people appeared in this video?
A: 57 unique people appeared in this video.

Q: When did the last person leave?
A: The last person left the video at 28.15 seconds.

Q: How many people were visible at the 26 second mark?
A: At the 26-second mark, there were 7 people visible in the video.

Q: Did more than one person ever appear at the same time?
A: Yes — the query confirmed at least one instance of two different
   people present in the video simultaneously.
```

Every answer is generated SQL executed against the actual tracking data, not an LLM guess — the query itself is shown alongside each answer.

---

## Tech stack

| Layer | Tool |
|---|---|
| Detection & tracking | YOLOv8s (Ultralytics) + ByteTrack |
| Re-identification | HSV color-histogram embeddings, cosine similarity |
| Zone geometry | Shapely (polygon containment) |
| Storage | SQLite |
| Reasoning | DeepSeek (OpenAI-compatible API), text-to-SQL |
| Backend | FastAPI, background threading for async processing |
| Video encoding | imageio-ffmpeg (guaranteed H.264 output, browser-playable) |
| Frontend | Vanilla HTML / CSS / JS (custom-designed, no framework) |
| GPU | CUDA via PyTorch, auto-detected with CPU fallback |

---

## Project structure

```
VideoLog/
├── api/
│   ├── main.py           # FastAPI app, all endpoints
│   └── jobs.py           # in-memory processing status tracking
├── frontend/
│   └── index.html        # web UI, served as a static file
├── detection/
│   ├── sampler.py         # frame sampling + resizing
│   ├── tracking.py        # YOLOv8s + ByteTrack
│   ├── bytetrack_tuned.yaml
│   └── visualize.py       # annotated overlay video rendering
├── reid/
│   ├── embedder.py        # HSV histogram embeddings
│   ├── gallery.py         # lost-track matching gallery
│   └── merge.py           # track_id remapping
├── db/
│   ├── schema.py
│   ├── writer.py
│   └── events.py          # appeared/disappeared derivation
├── zones/
│   ├── geometry.py         # polygon containment
│   └── state_machine.py    # entry/exit + time-based debounce
├── reasoning/
│   ├── client.py           # DeepSeek client
│   ├── agent.py            # SQL generation, validation, execution
│   └── prompts.py          # few-shot examples
├── main.py                # CLI entry point
├── requirements.txt
└── .env.example
```

---

## Design decisions worth calling out

- **Tracking, not just detection.** Per-frame detection alone double-counts anyone visible across multiple frames. `model.track(persist=True)` maintains a stable identity per object, which every downstream count and duration depends on.
- **Text-to-SQL over context-stuffing.** Feeding the LLM a raw event log as context breaks down past a couple of minutes of footage and produces unreliable counting. Letting the model write and execute SQL gives exact answers (`COUNT(DISTINCT track_id)`, not an LLM's arithmetic guess) and scales to arbitrarily long videos.
- **Bottom-center bbox for zone containment**, not box center — it approximates where someone's feet actually are, which is what "inside the zone" should mean.
- **Time-based zone debounce**, not frame-count-based. A debounce measured in frames is silently coupled to sampling rate — a threshold tuned at 3fps becomes far too weak at 20fps. Measuring in real elapsed seconds keeps it correct regardless of fps.
- **Deliberately conservative ReID threshold (0.9).** The HSV color-histogram embedding is coarse — people in similar clothing can score 0.7–0.9 similar to each other. A lower threshold reads as more "successful" re-identification but actually risks merging distinct people; 0.9 was chosen after verifying it preserves 5 visually near-identical but distinct people in testing.

---

## Known limitations

- **Track fragmentation on long occlusion.** ByteTrack can still assign a new ID if a person is fully occluded longer than the tracker's buffer window. Re-identification covers the common case but isn't a complete guarantee.
- **ReID is unverified for vehicles.** Person re-identification was confirmed correct against ground-truth footage; vehicle merging is plausible but hasn't been independently verified.
- **Single hardcoded zone**, calibrated to one test video's resolution — not resolution-agnostic, no zone-drawing UI.
- **Fixed-camera assumption.** Zone coordinates are static pixel polygons; a moving or panning camera would invalidate them. This matches the intended CCTV/fixed-angle use case rather than being an oversight.
- **Stock COCO classes only** — no fine-tuning, so detection is limited to COCO's 80 classes (no PPE/hardhat detection, for example).
- **Single video processed at a time** — the detection model is a shared, stateful instance; processing is deliberately serialized rather than parallelized to avoid tracker state corruption across concurrent jobs.

## Possible future work

- Zone-drawing UI (draw the polygon on a frame instead of hardcoding coordinates)
- Multi-zone support
- Swap the HSV histogram for a proper ReID embedding model (e.g. OSNet) for stronger re-identification
- Motion-compensated tracking for non-fixed cameras
- Domain-specific fine-tuning (e.g. PPE compliance detection) given labeled data
