# zones/state_machine.py
from collections import defaultdict
from zones.geometry import is_in_zone


def analyze_zone_activity(detections, zone_name, zone_coordinates, debounce_sec=0.6):
    """
    Processes a timeline of raw frame logs to extract discrete zone presence events.
    Handles entries, exits, and tracking disappearances while inside a zone.

    Debounce: a bbox oscillating right at a zone boundary (checked per sampled
    frame with no smoothing) can otherwise emit spurious rapid entry/exit pairs.
    A state flip is only confirmed once the new state has held continuously for
    at least ``debounce_sec`` of real elapsed time — measured via each
    detection's timestamp, not a frame count, so the filter stays correct
    regardless of sampling fps (a frame-count debounce tuned at one fps
    silently becomes too weak at a higher fps; time doesn't drift like that).
    The event is then backdated to the moment the new state first began, so
    durations still reflect the true crossing.
    """
    zone_events = []

    if not detections:
        return zone_events

    # Group tracking frames by track_id chronologically
    track_history = defaultdict(list)
    sorted_dets = sorted(detections, key=lambda d: (d["track_id"], d["timestamp"]))
    for d in sorted_dets:
        track_history[d["track_id"]].append(d)

    # Evaluate states per track identity
    for track_id, frames in track_history.items():
        confirmed_inside = False   # stable, debounced state
        entry_timestamp = None     # ts a confirmed presence began
        class_name = frames[0]["class_name"]

        # A "pending" run is a span of detections disagreeing with confirmed_inside.
        pending_state = None       # the raw state being accumulated (bool), or None
        pending_since_ts = None    # ts when this pending state was first observed

        for frame in frames:
            ts = frame["timestamp"]
            raw_inside = is_in_zone(frame["bbox"], zone_coordinates)

            if raw_inside == confirmed_inside:
                # Reverted back to the stable state before confirming — noise.
                pending_state = None
                pending_since_ts = None
                continue

            if pending_state != raw_inside:
                # No pending change yet, or pending was tracking the other side —
                # a new pending run starts now.
                pending_state = raw_inside
                pending_since_ts = ts
                continue

            if ts - pending_since_ts < debounce_sec:
                continue

            # Debounce satisfied — commit the flip, backdated to when it began.
            if raw_inside:
                # OUT -> IN (Zone Entry): emit instantaneous appearance anchor.
                confirmed_inside = True
                entry_timestamp = pending_since_ts
                zone_events.append({
                    "track_id": track_id,
                    "class_name": class_name,
                    "event_type": "zone_entry",
                    "zone_name": zone_name,
                    "start_ts": round(entry_timestamp, 3),
                    "end_ts": round(entry_timestamp, 3),
                    "duration_sec": 0.0
                })
            else:
                # IN -> OUT (Zone Exit): duration spans the confirmed presence.
                confirmed_inside = False
                duration = pending_since_ts - entry_timestamp
                zone_events.append({
                    "track_id": track_id,
                    "class_name": class_name,
                    "event_type": "zone_exit",
                    "zone_name": zone_name,
                    "start_ts": round(entry_timestamp, 3),
                    "end_ts": round(pending_since_ts, 3),
                    "duration_sec": round(duration, 3)
                })
                entry_timestamp = None

            pending_state = None
            pending_since_ts = None

        # End of track with a change still pending: it never held for
        # debounce_sec — noise, drop it (no event committed, nothing to do).

        # Edge Case: Track vanished/video ended while still confirmed inside.
        if confirmed_inside and entry_timestamp is not None:
            last_ts = frames[-1]["timestamp"]
            duration = last_ts - entry_timestamp
            zone_events.append({
                "track_id": track_id,
                "class_name": class_name,
                "event_type": "zone_exit",
                "zone_name": zone_name,
                "start_ts": round(entry_timestamp, 3),
                "end_ts": round(last_ts, 3),
                "duration_sec": round(duration, 3)
            })

    return zone_events
