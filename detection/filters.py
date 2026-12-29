"""Pre-tracking suppression, reflection filtering, confirmation gating, and
short-term tracklet re-association.
"""
from collections import deque
from dataclasses import dataclass, field
import math
import numpy as np

from detection.config import DEFAULT_CONFIG, PipelineConfig
from reid.embedder import compare


def stabilize_track_classes(detections):
    """Assign each track_id its confidence-weighted majority class_name.

    Prevents single-frame misclassifications (e.g. a car briefly flickering as
    'truck' or 'motorcycle' on frame 1 or frame N) from sticking to the track
    in events, SQLite, or visual overlays.
    """
    if not detections:
        return detections

    class_scores = {}  # track_id -> {class_name: sum_conf}
    for d in detections:
        tid = d["track_id"]
        scores = class_scores.setdefault(tid, {})
        cls = d["class_name"]
        scores[cls] = scores.get(cls, 0.0) + float(d.get("confidence", 1.0))

    winner_by_track = {
        tid: max(scores.items(), key=lambda kv: kv[1])[0]
        for tid, scores in class_scores.items()
    }
    for d in detections:
        d["class_name"] = winner_by_track[d["track_id"]]
    return detections


def box_area(box):
    """Compute [x1, y1, x2, y2] area, clamped at 0."""
    return max(0.0, float(box[2]) - float(box[0])) * max(0.0, float(box[3]) - float(box[1]))


def compute_iou(box_a, box_b):
    """Intersection over Union for two [x1, y1, x2, y2] boxes."""
    ix1 = max(float(box_a[0]), float(box_b[0]))
    iy1 = max(float(box_a[1]), float(box_b[1]))
    ix2 = min(float(box_a[2]), float(box_b[2]))
    iy2 = min(float(box_a[3]), float(box_b[3]))
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    union = box_area(box_a) + box_area(box_b) - inter
    return inter / union if union > 0.0 else 0.0


def compute_iom(box_a, box_b):
    """Intersection over Minimum area: area(A ∩ B) / min(area(A), area(B))."""
    ix1 = max(float(box_a[0]), float(box_b[0]))
    iy1 = max(float(box_a[1]), float(box_b[1]))
    ix2 = min(float(box_a[2]), float(box_b[2]))
    iy2 = min(float(box_a[3]), float(box_b[3]))
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    min_area = min(box_area(box_a), box_area(box_b))
    return inter / min_area if min_area > 0.0 else 0.0


def _classes_can_suppress(name_a, name_b, ambiguous_groups):
    if name_a == name_b:
        return True
    for group in ambiguous_groups:
        if name_a in group and name_b in group:
            return True
    return False


def suppress_nested_iom(boxes, confs, cls_ids, class_names, config: PipelineConfig = DEFAULT_CONFIG):
    """Class-agnostic / ambiguous-group IoM suppression before tracking.

    Drops smaller nested or overlapping duplicate detections when
    IoM(A, B) > config.iom_suppression_thresh and the two detections share a
    class or belong to an ambiguous group. Keeps the box with the higher
    ``confidence * (area ** config.iom_area_exponent)`` score.

    Returns indices of kept detections in descending score order.
    """
    n = len(boxes)
    if n <= 1:
        return list(range(n))

    scores = []
    for i in range(n):
        area = max(1.0, box_area(boxes[i]))
        scores.append(float(confs[i]) * (area ** config.iom_area_exponent))

    order = sorted(range(n), key=lambda i: scores[i], reverse=True)
    kept = []

    for idx in order:
        name_i = class_names.get(int(cls_ids[idx]), str(int(cls_ids[idx])))
        suppressed = False
        for k in kept:
            name_k = class_names.get(int(cls_ids[k]), str(int(cls_ids[k])))
            if not _classes_can_suppress(name_i, name_k, config.iom_ambiguous_groups):
                continue
            if compute_iom(boxes[idx], boxes[k]) > config.iom_suppression_thresh:
                suppressed = True
                break
        if not suppressed:
            kept.append(idx)

    return kept


def detect_reflection_suspects(frame_dets, config: PipelineConfig = DEFAULT_CONFIG):
    """Same-frame mirror-reflection heuristic.

    Compares high-confidence boxes (conf >= reflection_high_conf) against
    lower-confidence same-class boxes (conf < reflection_low_conf).
    Returns a set of indices in ``frame_dets`` that match reflection geometry.
    """
    suspects = set()
    high_indices = [
        i for i, d in enumerate(frame_dets)
        if d["confidence"] >= config.reflection_high_conf
    ]
    low_indices = [
        i for i, d in enumerate(frame_dets)
        if d["confidence"] < config.reflection_low_conf
    ]

    for j in low_indices:
        b = frame_dets[j]["bbox"]
        cls_b = frame_dets[j]["class_name"]
        bw = max(1e-6, float(b[2]) - float(b[0]))
        bh = max(1e-6, float(b[3]) - float(b[1]))
        bcx = (float(b[0]) + float(b[2])) / 2.0
        area_b = box_area(b)

        for i in high_indices:
            if frame_dets[i]["class_name"] != cls_b:
                continue
            a = frame_dets[i]["bbox"]
            area_a = box_area(a)
            if area_a <= 0.0:
                continue

            if compute_iou(a, b) >= config.reflection_max_iou:
                continue

            aw = max(1e-6, float(a[2]) - float(a[0]))
            ah = max(1e-6, float(a[3]) - float(a[1]))
            acx = (float(a[0]) + float(a[2])) / 2.0

            if abs(acx - bcx) / max(aw, bw) >= config.reflection_max_cx_ratio:
                continue

            vert_a_above_b = abs(float(a[3]) - float(b[1])) / max(ah, bh)
            vert_b_above_a = abs(float(b[3]) - float(a[1])) / max(ah, bh)
            if min(vert_a_above_b, vert_b_above_a) >= config.reflection_max_vert_ratio:
                continue

            size_ratio = area_b / area_a
            if not (config.reflection_min_area_ratio <= size_ratio <= config.reflection_max_area_ratio):
                continue

            suspects.add(j)
            break

    return suspects


@dataclass
class _TrackConfirmState:
    hits: int = 0
    hit_steps: deque = field(default_factory=deque)
    hit_confs: deque = field(default_factory=deque)
    is_confirmed: bool = False
    is_reflection_suspect: int = 0
    pending: list = field(default_factory=list)


class TrackConfirmationGate:
    """Separates tracking confidence from logging/confirmation confidence.

    A track is confirmed once it accumulates ``min_confirm_frames`` hits within
    a sliding window of ``confirm_window_frames`` frames with rolling mean
    confidence >= ``min_confirm_conf``. Tracks flagged by the reflection
    heuristic for >= ``reflection_suspect_frames`` frames are suppressed from
    database logging.
    """

    def __init__(self, config: PipelineConfig = DEFAULT_CONFIG):
        self.config = config
        self._states = {}

    def get_state(self, track_id):
        return self._states.get(track_id)

    def update(self, track_id, frame_step, conf, det_dict, is_ignored=False, is_reflection=False):
        """Record a hit for ``track_id`` and return newly loggable detections."""
        state = self._states.get(track_id)
        if state is None:
            state = _TrackConfirmState(
                hit_steps=deque(maxlen=self.config.min_confirm_frames),
                hit_confs=deque(maxlen=self.config.min_confirm_frames),
            )
            self._states[track_id] = state

        state.hits += 1
        state.hit_steps.append(frame_step)
        state.hit_confs.append(float(conf))

        if is_reflection:
            state.is_reflection_suspect += 1

        if (
            not state.is_confirmed
            and len(state.hit_steps) >= self.config.min_confirm_frames
            and (state.hit_steps[-1] - state.hit_steps[0]) < self.config.confirm_window_frames
        ):
            mean_conf = sum(state.hit_confs) / len(state.hit_confs)
            if mean_conf >= self.config.min_confirm_conf:
                state.is_confirmed = True

        det_dict["hits"] = state.hits
        det_dict["is_confirmed"] = state.is_confirmed
        det_dict["is_reflection_suspect"] = state.is_reflection_suspect

        if state.is_reflection_suspect >= self.config.reflection_suspect_frames and not state.is_confirmed:
            state.pending.clear()
            return []

        if is_ignored:
            return []

        if not state.is_confirmed:
            state.pending.append(det_dict)
            return []

        emitted = []
        if state.pending:
            for p in state.pending:
                p["is_confirmed"] = True
                emitted.append(p)
            state.pending.clear()
        emitted.append(det_dict)
        return emitted

    def is_suppressed_reflection(self, track_id):
        state = self._states.get(track_id)
        if state is None:
            return False
        return state.is_reflection_suspect >= self.config.reflection_suspect_frames and not state.is_confirmed


@dataclass
class _LostTrackEntry:
    last_xyxy: tuple
    last_frame_idx: int
    last_timestamp: float
    class_id: int
    class_name: str
    hsv_hist: object
    canonical_id: int


class ShortTermReassociator:
    """Short-term tracklet re-association layer.

    Maintains a ``recently_lost`` buffer of tracks that disappeared within the
    last ``max_lost_seconds`` (converted using video FPS). When a new
    ``track_id`` appears, matches it against compatible lost candidates by
    normalized center distance (< ``reassoc_max_dist_norm``) and appearance
    similarity (>= ``reassoc_min_sim``), mapping ``new_track_id -> canonical_id``
    in ``id_aliases``.
    """

    def __init__(self, fps, config: PipelineConfig = DEFAULT_CONFIG):
        self.config = config
        self.fps = fps if fps and fps > 0 else 20.0
        self.max_lost_frames = max(1, int(round(self.config.max_lost_seconds * self.fps)))
        self.id_aliases = {}  # raw_track_id -> canonical_id
        self.recently_lost = {}  # canonical_id -> _LostTrackEntry
        self._active = {}  # raw_track_id -> _LostTrackEntry
        self._seen_raw_ids = set()

    def _classes_compatible(self, entry_a_cls_id, entry_a_name, cls_id, class_name):
        if entry_a_cls_id == cls_id or entry_a_name == class_name:
            return True
        return (
            entry_a_name in self.config.reassoc_vehicle_group
            and class_name in self.config.reassoc_vehicle_group
        )

    @staticmethod
    def _center_and_diag(xyxy):
        x1, y1, x2, y2 = (float(v) for v in xyxy)
        cx = (x1 + x2) / 2.0
        cy = (y1 + y2) / 2.0
        diag = math.hypot(max(1.0, x2 - x1), max(1.0, y2 - y1))
        return cx, cy, diag

    def _expire_lost(self, current_frame_idx):
        expired = [
            cid for cid, entry in self.recently_lost.items()
            if (current_frame_idx - entry.last_frame_idx) > self.max_lost_frames
        ]
        for cid in expired:
            del self.recently_lost[cid]

    def process_frame(self, frame_idx, timestamp, frame_items):
        """Process all tracked detections on the current frame.

        ``frame_items`` is a list of dicts with keys:
        ``raw_track_id``, ``bbox``, ``class_id``, ``class_name``, ``hsv_hist``.

        Moves tracks absent from the current frame into ``recently_lost``,
        attempts re-association for newly seen ``raw_track_id``s, and returns
        the canonical_id for each item in ``frame_items``.
        """
        self._expire_lost(frame_idx)

        current_raw_ids = {item["raw_track_id"] for item in frame_items}

        # Move tracks that disappeared on this frame into recently_lost
        disappeared = [rid for rid in list(self._active.keys()) if rid not in current_raw_ids]
        for rid in disappeared:
            entry = self._active.pop(rid)
            self.recently_lost[entry.canonical_id] = entry

        resolved_ids = []
        for item in frame_items:
            raw_id = item["raw_track_id"]
            if raw_id in self.id_aliases:
                canonical_id = self.id_aliases[raw_id]
            elif raw_id not in self._seen_raw_ids:
                canonical_id = self._match_lost(frame_idx, item)
                if canonical_id is None:
                    canonical_id = raw_id
                self.id_aliases[raw_id] = canonical_id
                self.recently_lost.pop(canonical_id, None)
            else:
                canonical_id = raw_id

            self._seen_raw_ids.add(raw_id)
            self._active[raw_id] = _LostTrackEntry(
                last_xyxy=tuple(item["bbox"]),
                last_frame_idx=frame_idx,
                last_timestamp=timestamp,
                class_id=item["class_id"],
                class_name=item["class_name"],
                hsv_hist=item["hsv_hist"],
                canonical_id=canonical_id,
            )
            resolved_ids.append(canonical_id)

        return resolved_ids

    def _match_lost(self, frame_idx, item):
        cx_new, cy_new, diag_new = self._center_and_diag(item["bbox"])
        best_cid = None
        best_sim = self.config.reassoc_min_sim
        best_dist = float("inf")

        for cid, cand in self.recently_lost.items():
            gap = frame_idx - cand.last_frame_idx
            if gap < 0 or gap > self.max_lost_frames:
                continue
            if not self._classes_compatible(
                cand.class_id, cand.class_name, item["class_id"], item["class_name"]
            ):
                continue

            cx_old, cy_old, diag_old = self._center_and_diag(cand.last_xyxy)
            dist_norm = math.hypot(cx_new - cx_old, cy_new - cy_old) / max(diag_new, diag_old)
            if dist_norm >= self.config.reassoc_max_dist_norm:
                continue

            sim = compare(item["hsv_hist"], cand.hsv_hist)
            if sim >= self.config.reassoc_min_sim:
                if sim > best_sim or (sim == best_sim and dist_norm < best_dist):
                    best_sim = sim
                    best_dist = dist_norm
                    best_cid = cid

        return best_cid
