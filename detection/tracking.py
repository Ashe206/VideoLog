from ultralytics import YOLO
from detection.sampler import sample_frames
from reid.embedder import extract_embedding
import torch

model = YOLO("yolov8s.pt") # model name

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
def track_video(video_path, fps_target=20, classes=None):
    """Runs detection + tracking on video_path, sampled at fps_target.
    classes is a list of COCO class indices to detect (e.g. person=0, car=2,
    motorcycle=3, bus=5, truck=7); None detects all COCO classes."""
    detections = []
    for frame_idx, timestamp, frame in sample_frames(video_path, fps_target=fps_target):
        result = model.track(
            frame, persist=True, tracker="detection/bytetrack_tuned.yaml",
            classes=classes, verbose=False, conf=0.4, device=DEVICE
        )[0]
 
        if result.boxes is None or result.boxes.id is None:
            continue
 
        for box, track_id, cls, conf in zip(
            result.boxes.xyxy.cpu().numpy(),
            result.boxes.id.cpu().numpy(),
            result.boxes.cls.cpu().numpy(),
            result.boxes.conf.cpu().numpy(),
        ):
            detections.append({
                "frame_idx": frame_idx,
                "timestamp": round(float(timestamp), 3),
                "track_id": int(track_id),
                "class_name": model.names[int(cls)],
                "confidence": float(conf),
                "bbox": [float(x) for x in box],
                # Appearance embedding for re-identification (frame already in
                # memory here — no extra video read). Stripped before DB write.
                "embedding": extract_embedding(frame, box),
            })
    return detections