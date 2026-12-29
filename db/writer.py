def get_or_create_video(conn, filename, duration=0.0, fps=0.0):
    """Inserts video metadata if it doesn't exist and returns its internal video_id.
    If the video already exists (re-run on same file), clears its prior
    detections/events first so re-processing doesn't duplicate rows."""
    cur = conn.cursor()
    cur.execute(
        """INSERT OR IGNORE INTO video_meta (filename, duration, fps) 
           VALUES (?, ?, ?)""", 
        (filename, duration, fps)
    )
    conn.commit()
    
    cur.execute("SELECT video_id FROM video_meta WHERE filename = ?", (filename,))
    video_id = cur.fetchone()[0]

    cur.execute("DELETE FROM detections WHERE video_id = ?", (video_id,))
    cur.execute("DELETE FROM events WHERE video_id = ?", (video_id,))
    conn.commit()

    return video_id


def write_detections(conn, video_id, detections):
    """Batch insert via executemany."""
    rows = [
        (
            video_id,
            d["frame_idx"],
            d["timestamp"],
            d.get("canonical_id", d["track_id"]),
            d.get("raw_track_id", d["track_id"]),
            d.get("canonical_id", d["track_id"]),
            d.get("alias_of_track_id"),
            d["class_name"],
            d["confidence"],
            d["bbox"][0],
            d["bbox"][1],
            d["bbox"][2],
            d["bbox"][3],
        )
        for d in detections
    ]
    conn.executemany(
        """INSERT INTO detections
           (video_id, frame_idx, timestamp_sec, track_id, raw_track_id,
            canonical_id, alias_of_track_id, class_name, confidence,
            bbox_x1, bbox_y1, bbox_x2, bbox_y2)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        rows,
    )
    conn.commit()


def write_events(conn, video_id, events):
    """Batch insert via executemany."""
    rows = [
        (
            video_id,
            e.get("canonical_id", e["track_id"]),
            e.get("canonical_id", e["track_id"]),
            e.get("alias_of_track_id"),
            e["class_name"],
            e["event_type"],
            e.get("zone_name"),
            e["start_ts"],
            e["end_ts"],
            e["duration_sec"],
        )
        for e in events
    ]
    conn.executemany(
        """INSERT INTO events
           (video_id, track_id, canonical_id, alias_of_track_id, class_name,
            event_type, zone_name, start_ts, end_ts, duration_sec)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        rows,
    )
    conn.commit()