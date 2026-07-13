"""Lightweight appearance embedding for re-identification.

Uses an HSV colour histogram of the person crop — zero new dependencies and
near-zero compute. Good enough to distinguish people by clothing colour (the
test case); it will NOT reliably separate two people in near-identical outfits.
For stronger discrimination, swap in a real ReID model (e.g. torchreid OSNet).
"""
import cv2
import numpy as np

CROP_SIZE = (64, 128)   # (width, height) — person crops are taller than wide
HIST_BINS = (8, 8, 8)   # H, S, V bins


def extract_embedding(frame, bbox, size=CROP_SIZE, bins=HIST_BINS):
    """Crop the bbox from ``frame``, resize, and return a normalized, flattened
    HSV colour histogram. Returns ``None`` if the crop is empty/invalid."""
    if frame is None or bbox is None:
        return None

    h, w = frame.shape[:2]
    x1, y1, x2, y2 = (int(round(float(v))) for v in bbox)

    # Clamp to frame bounds so a bbox spilling past the edge still yields a crop.
    x1, x2 = max(0, min(x1, w)), max(0, min(x2, w))
    y1, y2 = max(0, min(y1, h)), max(0, min(y2, h))
    if x2 <= x1 or y2 <= y1:
        return None

    crop = frame[y1:y2, x1:x2]
    if crop.size == 0:
        return None

    crop = cv2.resize(crop, size)
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1, 2], None, bins, [0, 180, 0, 256, 0, 256])
    hist = cv2.normalize(hist, hist).flatten()
    return hist.astype(np.float32)
