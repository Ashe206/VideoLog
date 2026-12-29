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


def compute_appearance(crop, size=CROP_SIZE, bins=HIST_BINS):
    """Compute a normalized, spatially-split (upper + lower) HSV colour
    histogram from the central region of a BGR crop.

    Using the central 70% width / 80% height reduces background bleed at box
    edges, and splitting upper vs. lower halves separates shirt/pants or
    roof/body colours. Returns ``None`` if the crop is empty/invalid.
    """
    if crop is None or getattr(crop, "size", 0) == 0:
        return None

    resized = cv2.resize(crop, size)
    h, w = resized.shape[:2]
    # Focus on central foreground region when large enough
    x0, x1 = int(w * 0.15), max(int(w * 0.85), int(w * 0.15) + 1)
    y0, y1 = int(h * 0.10), max(int(h * 0.90), int(h * 0.10) + 2)
    core = resized[y0:y1, x0:x1]
    if core.size == 0:
        core = resized

    hsv = cv2.cvtColor(core, cv2.COLOR_BGR2HSV)
    mid = max(1, hsv.shape[0] // 2)
    parts = (hsv[:mid], hsv[mid:]) if hsv.shape[0] >= 2 else (hsv,)

    hists = []
    for part in parts:
        h_part = cv2.calcHist([part], [0, 1, 2], None, bins, [0, 180, 0, 256, 0, 256])
        h_part = cv2.normalize(h_part, h_part).flatten()
        hists.append(h_part)

    combined = np.concatenate(hists).astype(np.float32)
    norm = np.linalg.norm(combined)
    if norm > 0:
        combined = combined / norm
    return combined


def compare(emb_a, emb_b):
    """Compare two appearance descriptors and return similarity in [-1, 1].

    Uses ``cv2.HISTCMP_CORREL`` for HSV histograms (drop-in replaceable with
    cosine similarity for deep embeddings).
    """
    if emb_a is None or emb_b is None:
        return -1.0
    return float(cv2.compareHist(emb_a.astype(np.float32), emb_b.astype(np.float32), cv2.HISTCMP_CORREL))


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
    return compute_appearance(crop, size=size, bins=bins)
