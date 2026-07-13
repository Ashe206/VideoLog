"""Post-processing re-identification: merge re-appeared tracks back to their
original track_id using colour-histogram embeddings.

Runs between track_video() and derive_events(). Everything downstream sees
fewer, correctly-merged track IDs and needs no changes.
"""
import numpy as np

from reid.gallery import TrackGallery


def _average_embedding(embeddings):
    """Mean of the per-frame embeddings (ignoring None), re-normalized to unit
    length so cosine similarity stays well-behaved. None if none are valid."""
    valid = [e for e in embeddings if e is not None]
    if not valid:
        return None
    avg = np.mean(np.stack(valid).astype(np.float32), axis=0)
    norm = np.linalg.norm(avg)
    return avg / norm if norm > 0 else avg


def apply_reid(detections, max_gap=30, threshold=0.9):
    """Remap track_ids so a person/object that leaves and re-appears keeps its
    original id.

    Groups detections into tracks, then walks the tracks in start-time order:
    each track's average embedding is matched against already-ended tracks in
    the gallery (same class, within max_gap, cosine >= threshold). On a match,
    every detection of the current track is remapped to the older track_id.
    Each track is then registered as lost for future matches.

    The default threshold is deliberately high (0.9): the HSV-histogram
    embedding only captures coarse colour, so people in similar outfits score
    0.7-0.9 against each other. A lower threshold false-merges distinct people;
    for stronger separation swap in a deep ReID model (see reid/embedder.py).

    Returns the same detections list with ``track_id`` values remapped.
    """
    if not detections:
        return detections

    # 1. Group into tracks; collect embeddings and time span per track.
    tracks = {}  # track_id -> {"embeddings", "start_ts", "end_ts", "class_name"}
    for det in detections:
        tid = det["track_id"]
        t = tracks.get(tid)
        if t is None:
            tracks[tid] = {
                "embeddings": [det.get("embedding")],
                "start_ts": det["timestamp"],
                "end_ts": det["timestamp"],
                "class_name": det["class_name"],
            }
        else:
            t["embeddings"].append(det.get("embedding"))
            t["start_ts"] = min(t["start_ts"], det["timestamp"])
            t["end_ts"] = max(t["end_ts"], det["timestamp"])

    # 2. Process tracks chronologically by start, matching against ended ones.
    gallery = TrackGallery()
    remap = {}  # original track_id -> resolved track_id
    for tid in sorted(tracks, key=lambda k: (tracks[k]["start_ts"], k)):
        t = tracks[tid]
        avg_emb = _average_embedding(t["embeddings"])

        gallery.expire(t["start_ts"], max_gap)
        match = gallery.find_match(
            avg_emb, t["class_name"], t["start_ts"], max_gap=max_gap, threshold=threshold
        )
        resolved = match if match is not None else tid
        remap[tid] = resolved

        # Register this (possibly merged) identity as lost at its latest end.
        gallery.add_lost(resolved, avg_emb, t["end_ts"], t["class_name"])

    # 3. Apply the remap in place.
    for det in detections:
        det["track_id"] = remap.get(det["track_id"], det["track_id"])

    return detections
