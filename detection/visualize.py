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
import math

import cv2
import numpy as np

from detection.config import DEFAULT_CONFIG
from detection.sampler import get_video_meta

FONT = cv2.FONT_HERSHEY_SIMPLEX
FONT_SCALE = 0.5
FONT_THICKNESS = 1

LABEL_HEIGHT = 18
LABEL_PADDING = DEFAULT_CONFIG.vis_label_pad_px

TRAIL_WINDOW_SEC = 1.5
SMOOTHING_ALPHA = DEFAULT_CONFIG.vis_ema_alpha
STALE_TTL_FRAMES = DEFAULT_CONFIG.vis_stale_ttl_frames

# Deterministic high-contrast BGR palette indexed by track_id % len(TRACK_PALETTE).
TRACK_PALETTE = [
    (0, 200, 0),      # green
    (0, 140, 255),    # orange
    (255, 140, 0),    # blue
    (200, 0, 200),    # magenta
    (0, 220, 220),    # yellow
    (255, 80, 120),   # purple-blue
    (80, 220, 160),   # mint
    (180, 180, 255),  # coral
    (255, 200, 60),   # sky
    (60, 120, 255),   # red-orange
]

CLASS_COLORS = {
    "person": (0, 200, 0),
    "car": (0, 140, 255),
    "truck": (255, 140, 0),
    "bus": (200, 0, 200),
    "motorcycle": (0, 220, 220),
}
DEFAULT_CLASS_COLOR = (255, 255, 255)
ZONE_COLOR = (0, 165, 255)
TEXT_COLOR = (255, 255, 255)


def track_color(track_id):
    """Deterministic BGR color derived from track_id (never re-rolled)."""
    return TRACK_PALETTE[abs(int(track_id)) % len(TRACK_PALETTE)]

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
# Label collision avoidance & declutter
# ---------------------------------------------------------------------------

def _rects_overlap(a, b):
    return a[0] < b[2] and a[2] > b[0] and a[1] < b[3] and a[3] > b[1]


def declutter_labels(label_specs, frame_w, frame_h, pad=LABEL_PADDING, side_shift_pad=6, reserved_rects=None):
    """Per-frame label declutter pass.

    ``label_specs``: list of dicts with keys
        ``{track_id, text, text_w, text_h, anchor_x, anchor_y, box_xyxy, color}``.

    Sorts labels by quantized ``(anchor_y, anchor_x, track_id)``,
    clamps ``x`` inside ``[0, frame_w - text_w - pad]``, and resolves overlaps
    against ``placed_rects`` (seeded with ``reserved_rects``) by shifting
    upward first, then downward below the box / sideways if hitting the top edge.

    Returns a list of dicts (in the same order as ``label_specs``) with
    ``rect`` ``[x1, y1, x2, y2]`` and ``spec``.
    """
    if not label_specs:
        return []

    order = sorted(
        range(len(label_specs)),
        key=lambda i: (
            round(label_specs[i]["anchor_y"] / 12.0),
            round(label_specs[i]["anchor_x"] / 12.0),
            label_specs[i]["track_id"],
        ),
    )
    placed_rects = list(reserved_rects) if reserved_rects else []
    results = [None] * len(label_specs)

    for idx in order:
        spec = label_specs[idx]
        tw = float(spec["text_w"])
        th = float(spec["text_h"])
        max_x = max(0.0, float(frame_w) - tw - pad)
        x = min(max(0.0, float(spec["anchor_x"])), max_x)
        y = max(th + pad, float(spec["anchor_y"]) - 6.0)
        y = min(y, float(frame_h))

        box = spec["box_xyxy"]
        step_y = th + 4.0
        step_x = tw + side_shift_pad

        mode = "up"
        side_offset = 0
        guard = 0
        while guard < 200:
            guard += 1
            cand = [x, y - th, x + tw, y]
            if not any(_rects_overlap(cand, p) for p in placed_rects):
                break

            if mode == "up":
                next_y = y - step_y
                if next_y < th + pad:
                    mode = "down"
                    y = min(float(frame_h), max(th + pad, float(box[3]) + th + pad))
                else:
                    y = next_y
            elif mode == "down":
                next_y = y + step_y
                if next_y > float(frame_h):
                    mode = "side"
                    side_offset = 1
                    y = min(float(frame_h), max(th + pad, float(spec["anchor_y"]) - 6.0))
                    cand_x = x + step_x
                    if cand_x <= max_x:
                        x = cand_x
                    else:
                        x = max(0.0, x - step_x)
                else:
                    y = next_y
            else:
                sign = 1 if (side_offset % 2 == 1) else -1
                mult = (side_offset + 1) // 2
                cand_x = min(max(0.0, float(spec["anchor_x"]) + sign * mult * step_x), max_x)
                if cand_x == x:
                    y = min(float(frame_h), max(th + pad, y + step_y))
                    if y >= float(frame_h):
                        y = th + pad
                else:
                    x = cand_x
                side_offset += 1

        final_rect = [x, max(0.0, y - th), x + tw, min(float(frame_h), y)]
        placed_rects.append(final_rect)
        results[idx] = {"spec": spec, "rect": final_rect}

    return results


def resolve_label_positions(frame_detections, label_height=18, padding=4, frame_height=None, frame_width=960):
    """Backward-compatible wrapper around ``declutter_labels``."""
    specs = []
    for i, d in enumerate(frame_detections):
        x1 = d["x1"]
        w = d["label_width"]
        ay = d["anchor_y"]
        specs.append({
            "track_id": i,
            "text": "",
            "text_w": w,
            "text_h": label_height,
            "anchor_x": x1,
            "anchor_y": ay,
            "box_xyxy": (x1, ay, x1 + w, ay + label_height),
            "color": DEFAULT_CLASS_COLOR,
        })
    fh = frame_height if frame_height is not None else 1080
    placed = declutter_labels(specs, frame_w=frame_width, frame_h=fh, pad=padding)
    return [p["rect"][3] for p in placed]


# ---------------------------------------------------------------------------
# Jitter smoothing + native-fps interpolation
# ---------------------------------------------------------------------------

def smooth_bbox(prev_smoothed, new_bbox, alpha=SMOOTHING_ALPHA):
    """Exponential moving average per coordinate:
    smoothed = alpha * current_xyxy + (1 - alpha) * prev_xyxy."""
    return tuple(alpha * n + (1.0 - alpha) * p for p, n in zip(prev_smoothed, new_bbox))


class BoxSmoother:
    """Maintains per-track_id EMA smoothed boxes with stale TTL cleanup."""

    def __init__(self, alpha=SMOOTHING_ALPHA, stale_ttl_frames=STALE_TTL_FRAMES):
        self.alpha = alpha
        self.stale_ttl_frames = stale_ttl_frames
        self.smoothed_boxes = {}  # track_id -> (x1, y1, x2, y2)
        self._last_seen = {}      # track_id -> frame_idx

    def update(self, frame_idx, active_boxes):
        """Update EMA for all ``active_boxes`` ({track_id: xyxy}) and evict
        entries unseen for more than ``stale_ttl_frames``."""
        stale = [
            tid for tid, last_f in self._last_seen.items()
            if (frame_idx - last_f) > self.stale_ttl_frames
        ]
        for tid in stale:
            self._last_seen.pop(tid, None)
            self.smoothed_boxes.pop(tid, None)

        out = {}
        for tid, curr in active_boxes.items():
            curr_t = tuple(float(v) for v in curr)
            if tid in self.smoothed_boxes:
                sm = smooth_bbox(self.smoothed_boxes[tid], curr_t, alpha=self.alpha)
            else:
                sm = curr_t
            self.smoothed_boxes[tid] = sm
            self._last_seen[tid] = frame_idx
            out[tid] = sm
        return out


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
    track_hits = defaultdict(int)
    track_confirmed = defaultdict(bool)
    for d in detections:
        tid = d["track_id"]
        track_hits[tid] = max(track_hits[tid] + 1, int(d.get("hits", 0)))
        if d.get("is_confirmed"):
            track_confirmed[tid] = True

    track_segments = _build_track_segments(detections, appearance_events, alpha=1.0)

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
    smoother = BoxSmoother(alpha=smoothing_alpha, stale_ttl_frames=STALE_TTL_FRAMES)

    frame_idx = 0
    frames_written = 0
    eps = 1e-6

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        ts = frame_idx / native_fps
        current_frame = frame_idx
        frame_idx += 1

        frame = _resize_keep_width(frame, resized_width)
        if writer is None:
            h, w = frame.shape[:2]
            writer = _FrameWriter(output_path, native_fps, (w, h))

        annotated = frame.copy()
        frame_h, frame_w = annotated.shape[:2]
        if zone_pts is not None:
            cv2.polylines(annotated, [zone_pts], isClosed=True, color=ZONE_COLOR, thickness=2)

        # Resolve which tracks are visible at this instant, via interpolation
        # within the current visibility segment only.
        raw_visible_boxes = {}
        visible_confs = {}
        for tid, segments in track_segments.items():
            idx = seg_ptr[tid]
            while idx < len(segments) - 1 and ts > segments[idx]["end_ts"] + eps:
                idx += 1
            seg_ptr[tid] = idx

            seg = segments[idx]
            if ts < seg["start_ts"] - eps or ts > seg["end_ts"] + eps:
                trails.pop(tid, None)  # not in this segment's window — no trail carried across
                smoother.smoothed_boxes.pop(tid, None)
                continue

            vec = interpolate_bbox(seg["samples"], ts)
            if vec is None:
                trails.pop(tid, None)
                smoother.smoothed_boxes.pop(tid, None)
                continue

            bbox, confidence = vec[:4], vec[4]
            raw_visible_boxes[tid] = bbox
            visible_confs[tid] = confidence

        smoothed_visible = smoother.update(current_frame, raw_visible_boxes)
        visible = {tid: (smoothed_visible[tid], visible_confs[tid]) for tid in raw_visible_boxes}

        for tid, (bbox, _) in visible.items():
            cx, cy = (bbox[0] + bbox[2]) / 2.0, (bbox[1] + bbox[3]) / 2.0
            dq = trails[tid]
            dq.append((ts, cx, cy))
            while dq and ts - dq[0][0] > trail_window_sec:
                dq.popleft()

        # Trails first, so boxes/labels render on top of them.
        for tid in visible:
            pts = [(int(x), int(y)) for (_, x, y) in trails[tid]]
            color = track_color(tid)
            annotated = _draw_trail(annotated, pts, color)

        # Draw bounding boxes and collect label specs for tracks with hits >= 2 or is_confirmed.
        label_specs = []
        for tid, (bbox, confidence) in visible.items():
            class_name = class_by_track[tid]
            color = track_color(tid)
            x1, y1, x2, y2 = (int(round(v)) for v in bbox)
            thickness = max(1, round(confidence * 3))
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, thickness)

            if track_hits[tid] >= DEFAULT_CONFIG.vis_min_hits_to_render or track_confirmed[tid]:
                text = f"#{tid} {class_name}"
                (tw, _th), _ = cv2.getTextSize(text, FONT, FONT_SCALE, FONT_THICKNESS)
                label_specs.append({
                    "track_id": tid,
                    "text": text,
                    "text_w": tw + 2,
                    "text_h": LABEL_HEIGHT,
                    "anchor_x": bbox[0],
                    "anchor_y": bbox[1],
                    "box_xyxy": bbox,
                    "color": color,
                })

        placed_labels = declutter_labels(
            label_specs,
            frame_w=frame_w,
            frame_h=frame_h,
            pad=LABEL_PADDING,
            side_shift_pad=DEFAULT_CONFIG.vis_label_side_shift_pad_px,
            reserved_rects=[(0.0, 0.0, 260.0, 36.0)],
        )

        for item in placed_labels:
            spec = item["spec"]
            rx1, ry1, rx2, ry2 = item["rect"]
            color = spec["color"]
            box = spec["box_xyxy"]

            # Leader line if label bottom-center is > 12px away from box top-center
            label_bc_x = (rx1 + rx2) / 2.0
            label_bc_y = ry2
            box_tc_x = (box[0] + box[2]) / 2.0
            box_tc_y = box[1]
            if math.hypot(label_bc_x - box_tc_x, label_bc_y - box_tc_y) > DEFAULT_CONFIG.vis_leader_line_threshold_px:
                cv2.line(
                    annotated,
                    (int(round(label_bc_x)), int(round(label_bc_y))),
                    (int(round(box_tc_x)), int(round(box_tc_y))),
                    color,
                    1,
                    cv2.LINE_AA,
                )

            ix1, iy1, ix2, iy2 = int(round(rx1)), int(round(ry1)), int(round(rx2)), int(round(ry2))
            cv2.rectangle(annotated, (ix1, iy1), (ix2, iy2), color, -1)
            cv2.rectangle(annotated, (ix1, iy1), (ix2, iy2), (20, 20, 20), 1)
            cv2.putText(
                annotated, spec["text"], (ix1 + 1, iy2 - 4),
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
