from types import SimpleNamespace
import numpy as np
import torch
import yaml
from ultralytics import YOLO
from ultralytics.trackers.byte_tracker import BYTETracker

from detection.config import DEFAULT_CONFIG, PipelineConfig
from detection.filters import (
    ShortTermReassociator,
    TrackConfirmationGate,
    box_area,
    detect_reflection_suspects,
    stabilize_track_classes,
    suppress_nested_iom,
)
from detection.sampler import get_video_meta, sample_frames
from reid.embedder import extract_embedding
from zones.geometry import is_in_ignore_zone

model = YOLO("yolov8s.pt")  # model name
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
TRACKER_CFG_PATH = "detection/bytetrack_tuned.yaml"


class _BoxesAdapter:
    """Minimal adapter matching the attributes BYTETracker.update() reads."""

    def __init__(self, xyxy: np.ndarray, conf: np.ndarray, cls: np.ndarray):
        self.conf = conf.astype(np.float32)
        self.cls = cls.astype(np.float32)
        if len(xyxy) == 0:
            self.xywh = np.empty((0, 4), dtype=np.float32)
        else:
            cx = (xyxy[:, 0] + xyxy[:, 2]) / 2.0
            cy = (xyxy[:, 1] + xyxy[:, 3]) / 2.0
            w = xyxy[:, 2] - xyxy[:, 0]
            h = xyxy[:, 3] - xyxy[:, 1]
            self.xywh = np.stack([cx, cy, w, h], axis=-1).astype(np.float32)


def _create_bytetracker(fps_target: float, config: PipelineConfig) -> BYTETracker:
    with open(TRACKER_CFG_PATH, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    cfg.setdefault("track_high_thresh", config.bytetrack_high_thresh)
    cfg.setdefault("track_low_thresh", config.bytetrack_low_thresh)
    cfg.setdefault("new_track_thresh", config.bytetrack_high_thresh)
    cfg.setdefault("track_buffer", 30)
    cfg.setdefault("match_thresh", 0.8)
    cfg.setdefault("fuse_score", True)
    return BYTETracker(SimpleNamespace(**cfg), frame_rate=int(round(fps_target)))


def track_video(video_path, fps_target=20, classes=None, config: PipelineConfig = None, zones=None, on_progress=None):
    """Runs detection + IoM suppression + ByteTrack + short-term re-association
    + reflection/ignore-zone/confirmation gating on ``video_path``.

    ``classes`` is a list of COCO class indices to detect (e.g. person=0,
    car=2, motorcycle=3, bus=5, truck=7); None detects all COCO classes.
    """
    cfg = config or DEFAULT_CONFIG
    active_zones = zones if zones is not None else cfg.zones

    meta = get_video_meta(video_path)
    native_fps = meta["fps"] if meta["fps"] and meta["fps"] > 0 else float(fps_target)
    effective_fps = min(float(fps_target), float(native_fps)) if fps_target else float(native_fps)
    sample_every_n = max(1, round(native_fps / fps_target)) if (native_fps > 0 and fps_target > 0) else 1
    est_sampled = max(1, (meta["frame_count"] // sample_every_n)) if meta["frame_count"] > 0 else 0
    print(f"[track_video] device={DEVICE}, native_fps={native_fps:.1f}, target_fps={fps_target}, est_frames={est_sampled}")

    tracker = _create_bytetracker(effective_fps, cfg)
    reassociator = ShortTermReassociator(fps=effective_fps, config=cfg)
    gate = TrackConfirmationGate(config=cfg)

    emitted_detections = []
    frame_step = 0

    for frame_idx, timestamp, frame in sample_frames(video_path, fps_target=fps_target):
        frame_h, frame_w = frame.shape[:2]
        result = model.predict(
            frame,
            classes=classes,
            verbose=False,
            conf=cfg.bytetrack_low_thresh,
            device=DEVICE,
        )[0]

        if result.boxes is None or len(result.boxes) == 0:
            tracker.update(_BoxesAdapter(np.empty((0, 4)), np.empty((0,)), np.empty((0,))), frame)
            reassociator.process_frame(frame_idx, float(timestamp), [])
            frame_step += 1
            if on_progress and (frame_step == 1 or frame_step % 10 == 0):
                on_progress(frame_step, est_sampled)
            if frame_step % 20 == 0:
                print(f"[track_video] processed {frame_step}/{est_sampled or '?'} frames")
            continue

        raw_xyxy = result.boxes.xyxy.cpu().numpy()
        raw_conf = result.boxes.conf.cpu().numpy()
        raw_cls = result.boxes.cls.cpu().numpy()

        # Drop tiny pixel noise before IoM & ByteTrack
        valid_mask = np.array([box_area(b) >= cfg.min_box_area for b in raw_xyxy], dtype=bool)
        if not np.any(valid_mask):
            tracker.update(_BoxesAdapter(np.empty((0, 4)), np.empty((0,)), np.empty((0,))), frame)
            reassociator.process_frame(frame_idx, float(timestamp), [])
            frame_step += 1
            continue
        raw_xyxy = raw_xyxy[valid_mask]
        raw_conf = raw_conf[valid_mask]
        raw_cls = raw_cls[valid_mask]

        kept_indices = suppress_nested_iom(raw_xyxy, raw_conf, raw_cls, model.names, config=cfg)
        adapter = _BoxesAdapter(raw_xyxy[kept_indices], raw_conf[kept_indices], raw_cls[kept_indices])
        tracks = tracker.update(adapter, frame)

        if tracks is None or len(tracks) == 0:
            reassociator.process_frame(frame_idx, float(timestamp), [])
            frame_step += 1
            continue

        frame_items = []
        raw_dets = []
        for trk in tracks:
            x1, y1, x2, y2, raw_tid, conf, cls_id = (
                float(trk[0]),
                float(trk[1]),
                float(trk[2]),
                float(trk[3]),
                int(trk[4]),
                float(trk[5]),
                int(trk[6]),
            )
            bbox = [x1, y1, x2, y2]
            class_name = model.names[cls_id]
            emb = extract_embedding(frame, bbox)
            frame_items.append({
                "raw_track_id": raw_tid,
                "bbox": bbox,
                "class_id": cls_id,
                "class_name": class_name,
                "hsv_hist": emb,
            })
            raw_dets.append({
                "frame_idx": frame_idx,
                "timestamp": round(float(timestamp), 3),
                "raw_track_id": raw_tid,
                "class_name": class_name,
                "confidence": conf,
                "bbox": bbox,
                "embedding": emb,
            })

        canonical_ids = reassociator.process_frame(frame_idx, float(timestamp), frame_items)
        for det, cid in zip(raw_dets, canonical_ids):
            det["track_id"] = cid
            det["canonical_id"] = cid
            det["alias_of_track_id"] = cid if cid != det["raw_track_id"] else None

        reflection_indices = detect_reflection_suspects(raw_dets, config=cfg)

        for idx, det in enumerate(raw_dets):
            is_ignored = is_in_ignore_zone(det["bbox"], active_zones, frame_w, frame_h)
            is_refl = idx in reflection_indices
            newly_loggable = gate.update(
                det["track_id"],
                frame_step,
                det["confidence"],
                det,
                is_ignored=is_ignored,
                is_reflection=is_refl,
            )
            emitted_detections.extend(newly_loggable)

        frame_step += 1
        if on_progress and (frame_step == 1 or frame_step % 10 == 0):
            on_progress(frame_step, est_sampled)
        if frame_step % 20 == 0:
            print(f"[track_video] processed {frame_step}/{est_sampled or '?'} frames")

    # Exclude any track that later accumulated >= reflection_suspect_frames
    filtered = [
        d for d in emitted_detections
        if not gate.is_suppressed_reflection(d["track_id"])
    ]
    return stabilize_track_classes(filtered)
