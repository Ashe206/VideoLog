from itertools import groupby
from operator import itemgetter

GAP_THRESHOLD_SEC = 2.0

def derive_events(detections, gap_threshold=GAP_THRESHOLD_SEC):
    """
    Groups raw detections chronologically by track_id. Splices occurrences 
    into unique events if an identity disappears longer than the threshold.
    """
    if not detections:
        return []
        
    events = []
    # Key change: Sort using 'timestamp' to exactly align with tracking dictionary keys
    sorted_dets = sorted(detections, key=lambda d: (d["track_id"], d["timestamp"]))

    for track_id, group in groupby(sorted_dets, key=itemgetter("track_id")):
        group = list(group)
        class_name = group[0]["class_name"]
        seg_start = seg_end = group[0]["timestamp"]

        for det in group[1:]:
            if det["timestamp"] - seg_end > gap_threshold:
                events.append(_event(track_id, class_name, seg_start, seg_end))
                seg_start = det["timestamp"]
            seg_end = det["timestamp"]

        events.append(_event(track_id, class_name, seg_start, seg_end))

    return events

def _event(track_id, class_name, start_ts, end_ts):
    return {
        "track_id": track_id,
        "canonical_id": track_id,
        "class_name": class_name,
        "event_type": "appeared",
        "zone_name": None,
        "start_ts": round(start_ts, 3),
        "end_ts": round(end_ts, 3),
        "duration_sec": round(end_ts - start_ts, 3),
    }