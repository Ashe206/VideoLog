"""Gallery of recently-ended tracks awaiting a possible re-identification match."""
import numpy as np


def _cosine(a, b):
    na = np.linalg.norm(a)
    nb = np.linalg.norm(b)
    if na == 0 or nb == 0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


class TrackGallery:
    """Holds one embedding per ended track_id so a later track can be re-linked."""

    def __init__(self):
        self._store = {}  # track_id -> {embedding, last_seen_ts, class_name}

    def add_lost(self, track_id, embedding, last_seen_ts, class_name):
        """Register (or update) a track as lost. Updating an existing id lets a
        merged identity carry its latest end time forward for future matches."""
        if embedding is None:
            return
        self._store[track_id] = {
            "embedding": embedding,
            "last_seen_ts": last_seen_ts,
            "class_name": class_name,
        }

    def find_match(self, embedding, class_name, current_ts, max_gap=30, threshold=0.9):
        """Return the best same-class track_id whose gap to ``current_ts`` is in
        [0, max_gap] and whose cosine similarity is >= threshold, else None.

        The gap must be non-negative: a candidate that ended *after* the query
        track started is still on-screen (concurrent), so it is a different
        physical entity and must never be merged."""
        if embedding is None:
            return None

        best_id, best_sim = None, threshold
        for track_id, entry in self._store.items():
            if entry["class_name"] != class_name:
                continue
            gap = current_ts - entry["last_seen_ts"]
            if gap < 0 or gap > max_gap:
                continue
            sim = _cosine(embedding, entry["embedding"])
            if sim >= best_sim:
                best_sim, best_id = sim, track_id
        return best_id

    def expire(self, current_ts, max_gap=30):
        """Prune entries older than max_gap so the gallery stays bounded."""
        self._store = {
            track_id: entry
            for track_id, entry in self._store.items()
            if current_ts - entry["last_seen_ts"] <= max_gap
        }
