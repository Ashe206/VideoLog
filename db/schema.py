import sqlite3

def init_db(db_path):
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()

    # Force SQLite to honor foreign key relations
    cur.execute("PRAGMA foreign_keys = ON;")

    # One row per uploaded video
    cur.execute("""
        CREATE TABLE IF NOT EXISTS video_meta (
            video_id INTEGER PRIMARY KEY AUTOINCREMENT,
            filename TEXT UNIQUE NOT NULL,
            duration REAL,
            fps REAL,
            upload_ts TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)

    # Per-frame detections
    cur.execute("""
        CREATE TABLE IF NOT EXISTS detections (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            video_id INTEGER,
            frame_idx INTEGER,
            timestamp_sec REAL,
            track_id INTEGER,
            raw_track_id INTEGER,
            canonical_id INTEGER,
            alias_of_track_id INTEGER,
            class_name TEXT,
            confidence REAL,
            bbox_x1 REAL,
            bbox_y1 REAL,
            bbox_x2 REAL,
            bbox_y2 REAL,
            FOREIGN KEY (video_id) REFERENCES video_meta (video_id) ON DELETE CASCADE
        )
    """)

    # Derived visibility/zone events, queried by the reasoning layer
    cur.execute("""
        CREATE TABLE IF NOT EXISTS events (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            video_id INTEGER,
            track_id INTEGER,
            canonical_id INTEGER,
            alias_of_track_id INTEGER,
            class_name TEXT,
            event_type TEXT,
            zone_name TEXT,
            start_ts REAL,
            end_ts REAL,
            duration_sec REAL,
            FOREIGN KEY (video_id) REFERENCES video_meta (video_id) ON DELETE CASCADE
        )
    """)

    # Migrate existing tables created before canonical/alias columns existed
    det_cols = {row[1] for row in cur.execute("PRAGMA table_info(detections)").fetchall()}
    for col, col_type in (
        ("raw_track_id", "INTEGER"),
        ("canonical_id", "INTEGER"),
        ("alias_of_track_id", "INTEGER"),
    ):
        if col not in det_cols:
            cur.execute(f"ALTER TABLE detections ADD COLUMN {col} {col_type}")

    evt_cols = {row[1] for row in cur.execute("PRAGMA table_info(events)").fetchall()}
    for col, col_type in (
        ("canonical_id", "INTEGER"),
        ("alias_of_track_id", "INTEGER"),
    ):
        if col not in evt_cols:
            cur.execute(f"ALTER TABLE events ADD COLUMN {col} {col_type}")

    cur.execute("CREATE INDEX IF NOT EXISTS idx_det_video ON detections(video_id)")
    cur.execute("CREATE INDEX IF NOT EXISTS idx_det_track ON detections(track_id)")
    cur.execute("CREATE INDEX IF NOT EXISTS idx_det_canonical ON detections(canonical_id)")
    cur.execute("CREATE INDEX IF NOT EXISTS idx_det_ts ON detections(timestamp_sec)")

    cur.execute("CREATE INDEX IF NOT EXISTS idx_evt_video ON events(video_id)")
    cur.execute("CREATE INDEX IF NOT EXISTS idx_evt_track ON events(track_id)")
    cur.execute("CREATE INDEX IF NOT EXISTS idx_evt_canonical ON events(canonical_id)")
    cur.execute("CREATE INDEX IF NOT EXISTS idx_evt_ts ON events(start_ts, end_ts)")

    conn.commit()
    return conn