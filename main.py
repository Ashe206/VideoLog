import argparse
import os

from detection.tracking import track_video
from detection.sampler import get_video_meta
from db.schema import init_db
from db.writer import get_or_create_video, write_detections, write_events
from db.events import derive_events
from zones.state_machine import analyze_zone_activity
from reid.merge import apply_reid

DB_PATH = "data/db/videolog.sqlite"
ZONE_NAME = "Restricted_Zone_A"
RESTRICTED_ZONE_COORDS = [(100, 150), (400, 150), (400, 450), (100, 450)]
CLASSES_OF_INTEREST = [0, 2, 3, 5, 7]  # person, car, motorcycle, bus, truck


def process_video(video_path, fps_target=20):
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    meta = get_video_meta(video_path)
    filename = os.path.basename(video_path)

    detections = track_video(video_path, fps_target=fps_target, classes=CLASSES_OF_INTEREST)
    detections = apply_reid(detections)
    appearance_events = derive_events(detections)
    spatial_events = analyze_zone_activity(detections, ZONE_NAME, RESTRICTED_ZONE_COORDS)
    all_events = appearance_events + spatial_events

    conn = init_db(DB_PATH)
    video_id = get_or_create_video(conn, filename, duration=meta["duration"], fps=meta["fps"])
    write_detections(conn, video_id, detections)
    write_events(conn, video_id, all_events)
    conn.close()

    print(f"Processed: {filename}")
    print(f"Video ID: {video_id}")
    print(f"Detections: {len(detections)}")
    print(f"Events: {len(all_events)}")
    for e in all_events:
        zone_info = f" in {e['zone_name']}" if e.get("zone_name") else ""
        print(f"  track {e['track_id']} ({e['class_name']}): {e['event_type']}{zone_info} "
              f"{e['start_ts']}s -> {e['end_ts']}s ({e['duration_sec']}s)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Process a video through the VideoLog pipeline.")
    parser.add_argument("--video", required=True, help="Path to the input video file.")
    parser.add_argument("--fps", type=int, default=20, help="Target sampling fps (default: 20).")
    args = parser.parse_args()
    process_video(args.video, fps_target=args.fps)
