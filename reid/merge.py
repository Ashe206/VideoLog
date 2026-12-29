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


def apply_reid(detections, max_gap=10, threshold=0.95):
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

    # 1. Group into tracks; collect embeddings, time span, and boundary boxes.
    tracks = {}  # track_id -> {"embeddings", "start_ts", "end_ts", "class_name", "first_bbox", "last_bbox"}
    for det in detections:
        tid = det["track_id"]
        t = tracks.get(tid)
        if t is None:
            tracks[tid] = {
                "embeddings": [det.get("embedding")],
                "start_ts": det["timestamp"],
                "end_ts": det["timestamp"],
                "class_name": det["class_name"],
                "first_bbox": det.get("bbox"),
                "last_bbox": det.get("bbox"),
            }
        else:
            t["embeddings"].append(det.get("embedding"))
            if det["timestamp"] < t["start_ts"]:
                t["start_ts"] = det["timestamp"]
                t["first_bbox"] = det.get("bbox")
            if det["timestamp"] > t["end_ts"]:
                t["end_ts"] = det["timestamp"]
                t["last_bbox"] = det.get("bbox")

    # 2. Process tracks chronologically by start, matching against ended ones.
    gallery = TrackGallery()
    last_bbox_by_id = {}
    remap = {}  # original track_id -> resolved track_id
    for tid in sorted(tracks, key=lambda k: (tracks[k]["start_ts"], k)):
        t = tracks[tid]
        avg_emb = _average_embedding(t["embeddings"])

        gallery.expire(t["start_ts"], max_gap)
        match = gallery.find_match(
            avg_emb, t["class_name"], t["start_ts"], max_gap=max_gap, threshold=threshold
        )
        # Spatial sanity check: reject long-range teleports between unrelated objects
        if match is not None and match in last_bbox_by_id and t["first_bbox"] and last_bbox_by_id[match]:
            b_old = last_bbox_by_id[match]
            b_new = t["first_bbox"]
            cx_old, cy_old = (b_old[0] + b_old[2]) / 2.0, (b_old[1] + b_old[3]) / 2.0
            cx_new, cy_new = (b_new[0] + b_new[2]) / 2.0, (b_new[1] + b_new[3]) / 2.0
            diag = max(
                1.0,
                float(np.hypot(b_old[2] - b_old[0], b_old[3] - b_old[1])),
                float(np.hypot(b_new[2] - b_new[0], b_new[3] - b_new[1])),
            )
            if float(np.hypot(cx_new - cx_old, cy_new - cy_old)) / diag > 2.5:
                match = None

        resolved = match if match is not None else tid
        remap[tid] = resolved

        # Register this (possibly merged) identity as lost at its latest end.
        gallery.add_lost(resolved, avg_emb, t["end_ts"], t["class_name"])
        if t["last_bbox"]:
            last_bbox_by_id[resolved] = t["last_bbox"]

    # 3. Apply the remap in place, keeping canonical_id & alias_of_track_id in sync.
    for det in detections:
        resolved = remap.get(det["track_id"], det["track_id"])
        det["track_id"] = resolved
        det["canonical_id"] = resolved
        raw_id = det.get("raw_track_id", resolved)
        det["alias_of_track_id"] = resolved if resolved != raw_id else None

    return detections
