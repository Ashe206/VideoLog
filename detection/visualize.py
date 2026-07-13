"""Render a bounding-box overlay video from stored detections.

Renders every native frame of the source video (not the sampled rate tracking
ran at), interpolating each track's bbox between its nearest sampled
detections so playback is smooth instead of choppy. Detections were computed
on 960px-resized frames, so native frames are resized identically before
drawing — bboxes align without rescaling.

Interpolation and jitter-smoothing never cross a real occlusion gap: they are
scoped to the visibility segments already computed by db.events.derive_events
(``appearance_events``), so a track that disappears and reappears is drawn as
genuinely absent in between, not sliding across the screen.
"""
import bisect
from collections import defaultdict, deque

import cv2
import numpy as np

from detection.sampler import get_video_meta

FONT = cv2.FONT_HERSHEY_SIMPLEX
FONT_SCALE = 0.5
FONT_THICKNESS = 1

LABEL_HEIGHT = 18
LABEL_PADDING = 4

TRAIL_WINDOW_SEC = 1.5
SMOOTHING_ALPHA = 0.3

# BGR (OpenCV convention) — chosen to be visually distinct and consistent
# frame to frame. Any class not listed (shouldn't occur for this pipeline's
# classes=[0,2,3,5,7]) falls back to DEFAULT_CLASS_COLOR.
CLASS_COLORS = {
    "person": (0, 200, 0),        # green
    "car": (0, 140, 255),         # orange
    "truck": (255, 140, 0),       # blue
    "bus": (200, 0, 200),         # magenta
    "motorcycle": (0, 220, 220),  # yellow
}
DEFAULT_CLASS_COLOR = (255, 255, 255)  # white
ZONE_COLOR = (0, 165, 255)              # orange
TEXT_COLOR = (255, 255, 255)            # white

# Live counter grouping: "person" -> People, everything else -> Vehicles.
_COUNTER_GROUPS = {"person": "People"}


def _count_group(class_name):
    return _COUNTER_GROUPS.get(class_name, "Vehicles")


# st.video renders through a browser <video> tag, and Chromium refuses OpenCV's
# default "mp4v" (MPEG-4 Part 2) with DEMUXER_ERROR_NO_SUPPORTED_STREAMS — the
# output must be H.264. imageio-ffmpeg bundles a static ffmpeg with libx264, so
# it produces a guaranteed-playable clip on any platform (incl. Streamlit Cloud,
# where OpenCV's openh264 encoder isn't available). We fall back to OpenCV only
# if imageio-ffmpeg is missing, so rendering never hard-fails.
try:
    import imageio_ffmpeg
    _HAS_IMAGEIO_FFMPEG = True
except ImportError:
    _HAS_IMAGEIO_FFMPEG = False

_CV2_CODECS = ("avc1", "mp4v")


class _FrameWriter:
    """Writes BGR frames to an H.264 mp4, preferring imageio-ffmpeg (bundled
    libx264) and falling back to OpenCV's VideoWriter."""

    def __init__(self, path, fps, size):
        self._gen = None
        self._cv2 = None
        if _HAS_IMAGEIO_FFMPEG:
            # macro_block_size=1 keeps the exact frame size (no padding to a
            # multiple of 16); 960xN with even N stays yuv420p-compatible.
            self._gen = imageio_ffmpeg.write_frames(
                path, size, pix_fmt_in="bgr24", codec="libx264",
                fps=fps, macro_block_size=1, quality=7,
            )
            self._gen.send(None)  # prime the generator
        else:
            for codec in _CV2_CODECS:
                w = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*codec), fps, size)
                if w.isOpened():
                    self._cv2 = w
                    break
                w.release()
            if self._cv2 is None:
                raise RuntimeError(f"No usable VideoWriter for {path} ({_CV2_CODECS})")

    def write(self, frame_bgr):
        if self._gen is not None:
            self._gen.send(np.ascontiguousarray(frame_bgr).tobytes())
        else:
            self._cv2.write(frame_bgr)

    def release(self):
        if self._gen is not None:
            self._gen.close()
        elif self._cv2 is not None:
            self._cv2.release()


def _resize_keep_width(frame, resized_width):
    """Matches detection.sampler.sample_frames' resize exactly, so native
    frames align with the coordinate space detections were computed in."""
    h, w = frame.shape[:2]
    new_h = int(resized_width * h / w)
    return cv2.resize(frame, (resized_width, new_h))


# ---------------------------------------------------------------------------
# Label collision avoidance
# ---------------------------------------------------------------------------

def resolve_label_positions(frame_detections, label_height=18, padding=4, frame_height=None):
    """Given all detections in one frame, return each one's label y-position
    (the label's bottom edge, i.e. its default spot just above the bbox)
    adjusted so no two label boxes overlap.

    ``frame_detections``: list of dicts with ``x1`` (label left edge),
    ``label_width`` (pixel width of the label text box), and ``anchor_y``
    (default label bottom = the bbox's top edge).

    Processes labels sorted by their default y (topmost first), and for each,
    if it collides with an already-placed label, pushes it up by
    ``label_height + padding`` and retries; if pushing up would leave the top
    of the frame, flips to pushing down from its original position instead.
    Returns a list of adjusted anchor_y values in the same order/index as
    the input.
    """
    step = label_height + padding
    order = sorted(range(len(frame_detections)), key=lambda i: frame_detections[i]["anchor_y"])
    placed = []  # (x1, x2, y_top, y_bottom) of already-resolved labels
    result = [None] * len(frame_detections)

    for i in order:
        d = frame_detections[i]
        x1 = d["x1"]
        x2 = x1 + d["label_width"]
        base_y = d["anchor_y"]
        y_bottom = base_y
        direction = -1  # -1 = push up (default), +1 = push down

        guard = 0
        while guard < 100:
            guard += 1
            y_top = y_bottom - label_height
            collided = any(
                x1 < px2 and x2 > px1 and y_top < py_bottom and y_bottom > py_top
                for (px1, px2, py_top, py_bottom) in placed
            )
            if not collided:
                break
            if direction == -1 and (y_bottom - step - label_height) < 0:
                # Next push-up would leave the top of the frame — flip to
                # pushing down from the original anchor instead.
                direction = 1
                y_bottom = base_y
            y_bottom += direction * step

        if frame_height is not None:
            y_bottom = min(y_bottom, frame_height)  # best-effort bottom clamp

        placed.append((x1, x2, y_bottom - label_height, y_bottom))
        result[i] = y_bottom

    return result


# ---------------------------------------------------------------------------
# Jitter smoothing + native-fps interpolation
# ---------------------------------------------------------------------------

def smooth_bbox(prev_smoothed, new_bbox, alpha=0.3):
    """Exponential moving average per coordinate:
    smoothed = (1-alpha)*prev_smoothed + alpha*new_bbox."""
    return tuple((1 - alpha) * p + alpha * n for p, n in zip(prev_smoothed, new_bbox))


def interpolate_bbox(track_samples, query_ts):
    """
    track_samples: sorted list of (timestamp, bbox) for one track_id, where
    bbox is a fixed-length numeric tuple (x1, y1, x2, y2).
    Finds the two samples bracketing query_ts and linearly interpolates each
    coordinate between them. Returns None if query_ts is before the first or
    after the last sample (not visible at this instant).

    (Generalizes to any fixed-length numeric tuple — used here for bbox
    alone, and internally for bbox+confidence combined, to share one
    bracket-search implementation.)
    """
    if not track_samples:
        return None
    if query_ts < track_samples[0][0] or query_ts > track_samples[-1][0]:
        return None
    if len(track_samples) == 1:
        return track_samples[0][1]

    times = [t for t, _ in track_samples]
    idx = bisect.bisect_right(times, query_ts) - 1
    idx = max(0, min(idx, len(track_samples) - 2))
    t0, b0 = track_samples[idx]
    t1, b1 = track_samples[idx + 1]
    if t1 == t0:
        return b0
    alpha = (query_ts - t0) / (t1 - t0)
    return tuple(b0[k] + alpha * (b1[k] - b0[k]) for k in range(len(b0)))


def _build_track_segments(detections, appearance_events, alpha=SMOOTHING_ALPHA):
    """Group detections per track_id into their visibility segments (from
    appearance_events' start_ts/end_ts), applying EMA smoothing to bbox and
    confidence within each segment.

    Smoothing and interpolation are both scoped to one segment: after ReID
    merging, a single track_id can carry a genuine occlusion gap, and
    smoothing (or interpolating) across it would blend a stale pre-gap
    position into the reappearance frame, or draw a box sliding through a
    period the object wasn't there. Resetting at each segment boundary avoids
    both.

    Returns {track_id: [{"start_ts", "end_ts", "samples": [(ts, (x1,y1,x2,y2,confidence)), ...]}, ...]}
    This is built fresh from the input detections — the shared detections
    list is only read, never mutated.
    """
    raw_by_track = defaultdict(list)
    for d in detections:
        raw_by_track[d["track_id"]].append(
            (d["timestamp"], tuple(d["bbox"]) + (float(d["confidence"]),))
        )
    for tid in raw_by_track:
        raw_by_track[tid].sort(key=lambda s: s[0])

    segs_by_track = defaultdict(list)
    for e in appearance_events or []:
        if e.get("event_type") != "appeared":
            continue
        segs_by_track[e["track_id"]].append({"start_ts": e["start_ts"], "end_ts": e["end_ts"]})
    for tid in segs_by_track:
        segs_by_track[tid].sort(key=lambda s: s["start_ts"])

    eps = 1e-6
    result = {}
    for tid, samples in raw_by_track.items():
        segments = segs_by_track.get(tid) or [
            {"start_ts": samples[0][0], "end_ts": samples[-1][0]}
        ]

        out_segments = []
        si = 0
        cur_samples = []
        prev_bbox = prev_conf = None

        for ts, vec in samples:
            while si < len(segments) - 1 and ts > segments[si]["end_ts"] + eps:
                if cur_samples:
                    out_segments.append({**segments[si], "samples": cur_samples})
                cur_samples = []
                prev_bbox = prev_conf = None
                si += 1

            raw_bbox, raw_conf = vec[:4], vec[4]
            if prev_bbox is None:
                sm_bbox, sm_conf = raw_bbox, raw_conf
            else:
                sm_bbox = smooth_bbox(prev_bbox, raw_bbox, alpha)
                sm_conf = (1 - alpha) * prev_conf + alpha * raw_conf
            prev_bbox, prev_conf = sm_bbox, sm_conf
            cur_samples.append((ts, sm_bbox + (sm_conf,)))

        if cur_samples:
            out_segments.append({**segments[si], "samples": cur_samples})

        result[tid] = out_segments

    return result


def _draw_trail(annotated, points, color, max_alpha=0.8):
    """Draw a short fading motion trail behind a box. Older segments are drawn
    at lower colour intensity, then the whole trail is composited onto the
    frame with a single alpha blend — one blend per track per frame, not one
    per point, to keep native-fps rendering cheap."""
    if len(points) < 2:
        return annotated
    overlay = annotated.copy()
    n = len(points)
    for i in range(1, n):
        fade = i / (n - 1)  # 0 = oldest segment, 1 = newest
        seg_color = tuple(int(c * (0.25 + 0.75 * fade)) for c in color)
        thickness = 1 if fade < 0.6 else 2
        cv2.line(overlay, points[i - 1], points[i], seg_color, thickness, cv2.LINE_AA)
    return cv2.addWeighted(overlay, max_alpha, annotated, 1 - max_alpha, 0)


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def render_annotated_video(
    video_path,
    detections,
    appearance_events,
    output_path,
    zone_polygon=None,
    resized_width=960,
    smoothing_alpha=SMOOTHING_ALPHA,
    trail_window_sec=TRAIL_WINDOW_SEC,
):
    """Render every native frame of ``video_path`` with interpolated,
    jitter-smoothed bounding boxes, per-class colours, confidence-scaled box
    thickness, fading motion trails, and a live per-frame class counter.

    Args:
        video_path: source video to read at full native fps.
        detections: list of dicts from ``track_video`` (after any ReID
            remapping) — each needs ``timestamp``, ``track_id``,
            ``class_name``, ``confidence`` and ``bbox`` [x1,y1,x2,y2].
        appearance_events: the "appeared" events from
            ``db.events.derive_events(detections)`` — defines each track's
            visibility segments so interpolation/smoothing never bridges a
            real occlusion gap.
        output_path: destination .mp4 path.
        zone_polygon: optional list of (x, y) points in resized-frame space.
        resized_width: must match the width detection ran at (default 960)
            so bboxes align without rescaling.

    Returns:
        output_path if at least one frame was written, else None.
    """
    class_by_track = {d["track_id"]: d["class_name"] for d in detections}
    track_segments = _build_track_segments(detections, appearance_events, alpha=smoothing_alpha)

    meta = get_video_meta(video_path)
    native_fps = meta["fps"] if meta["fps"] and meta["fps"] > 0 else 30.0

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return None

    zone_pts = None
    if zone_polygon:
        zone_pts = np.array(zone_polygon, dtype=np.int32).reshape((-1, 1, 2))

    writer = None
    seg_ptr = {tid: 0 for tid in track_segments}
    trails = defaultdict(deque)  # track_id -> deque of (ts, cx, cy)

    frame_idx = 0
    frames_written = 0
    eps = 1e-6

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        ts = frame_idx / native_fps
        frame_idx += 1

        frame = _resize_keep_width(frame, resized_width)
        if writer is None:
            h, w = frame.shape[:2]
            writer = _FrameWriter(output_path, native_fps, (w, h))

        annotated = frame.copy()
        if zone_pts is not None:
            cv2.polylines(annotated, [zone_pts], isClosed=True, color=ZONE_COLOR, thickness=2)

        # Resolve which tracks are visible at this instant, via interpolation
        # within the current visibility segment only.
        visible = {}  # track_id -> (bbox, confidence)
        for tid, segments in track_segments.items():
            idx = seg_ptr[tid]
            while idx < len(segments) - 1 and ts > segments[idx]["end_ts"] + eps:
                idx += 1
            seg_ptr[tid] = idx

            seg = segments[idx]
            if ts < seg["start_ts"] - eps or ts > seg["end_ts"] + eps:
                trails.pop(tid, None)  # not in this segment's window — no trail carried across
                continue

            vec = interpolate_bbox(seg["samples"], ts)
            if vec is None:
                trails.pop(tid, None)
                continue

            bbox, confidence = vec[:4], vec[4]
            visible[tid] = (bbox, confidence)

            cx, cy = (bbox[0] + bbox[2]) / 2.0, (bbox[1] + bbox[3]) / 2.0
            dq = trails[tid]
            dq.append((ts, cx, cy))
            while dq and ts - dq[0][0] > trail_window_sec:
                dq.popleft()

        # Trails first, so boxes/labels render on top of them.
        for tid in visible:
            pts = [(int(x), int(y)) for (_, x, y) in trails[tid]]
            color = CLASS_COLORS.get(class_by_track[tid], DEFAULT_CLASS_COLOR)
            annotated = _draw_trail(annotated, pts, color)

        # Resolve label placements for this frame before drawing anything.
        order_tids = list(visible.keys())
        label_inputs = []
        for tid in order_tids:
            bbox, _ = visible[tid]
            label = f"#{tid} {class_by_track[tid]}"
            (tw, _th), _ = cv2.getTextSize(label, FONT, FONT_SCALE, FONT_THICKNESS)
            label_inputs.append({"x1": bbox[0], "label_width": tw + 2, "anchor_y": bbox[1]})
        label_ys = resolve_label_positions(
            label_inputs, label_height=LABEL_HEIGHT, padding=LABEL_PADDING,
            frame_height=annotated.shape[0],
        )

        for i, tid in enumerate(order_tids):
            bbox, confidence = visible[tid]
            class_name = class_by_track[tid]
            color = CLASS_COLORS.get(class_name, DEFAULT_CLASS_COLOR)

            x1, y1, x2, y2 = (int(round(v)) for v in bbox)
            thickness = max(1, round(confidence * 3))
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, thickness)

            label = f"#{tid} {class_name}"
            (tw, _th), _ = cv2.getTextSize(label, FONT, FONT_SCALE, FONT_THICKNESS)
            y_bottom = int(round(label_ys[i]))
            cv2.rectangle(annotated, (x1, y_bottom - LABEL_HEIGHT), (x1 + tw + 2, y_bottom), color, -1)
            cv2.putText(
                annotated, label, (x1 + 1, y_bottom - 4),
                FONT, FONT_SCALE, TEXT_COLOR, FONT_THICKNESS, cv2.LINE_AA,
            )

        # Live per-class counters, computed from what's actually visible now.
        counts = defaultdict(int)
        for tid in visible:
            counts[_count_group(class_by_track[tid])] += 1
        counter_text = f"People: {counts.get('People', 0)}  Vehicles: {counts.get('Vehicles', 0)}"
        (ctw, cth), _ = cv2.getTextSize(counter_text, FONT, 0.6, 2)
        cv2.rectangle(annotated, (4, 4), (12 + ctw, 14 + cth), (0, 0, 0), -1)
        cv2.putText(annotated, counter_text, (8, 8 + cth), FONT, 0.6, TEXT_COLOR, 2, cv2.LINE_AA)

        writer.write(annotated)
        frames_written += 1

    cap.release()
    if writer is not None:
        writer.release()

    return output_path if frames_written > 0 else None
