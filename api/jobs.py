"""In-memory job status store.

Doesn't survive a server restart and won't work across multiple worker
processes — both fine for a single-process portfolio deployment. Not a DB
column or a job queue; not warranted at this scale.
"""
import threading

_status = {}  # video_id -> {"stage": str, "message": str | None}
_lock = threading.Lock()


def set_status(video_id, stage, message=None):
    with _lock:
        _status[video_id] = {"stage": stage, "message": message}


def get_status(video_id):
    with _lock:
        return _status.get(video_id, {"stage": "unknown", "message": None})


# Serializes pipeline runs: detection/tracking.py loads the YOLO model once at
# module level and model.track(persist=True, ...) keeps internal tracker state
# across calls. Two videos processed concurrently on separate threads would
# share that one model instance and corrupt each other's tracker state
# (silently — wrong track IDs, not a crash). This lock forces one video to
# process at a time regardless of how many upload/process requests overlap.
processing_lock = threading.Lock()
