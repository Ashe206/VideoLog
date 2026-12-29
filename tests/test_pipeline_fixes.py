import os
import tempfile
import unittest

import cv2
import numpy as np

from db.events import derive_events
from db.schema import init_db
from db.writer import get_or_create_video, write_detections, write_events
from detection.config import DEFAULT_CONFIG
from detection.filters import (
    ShortTermReassociator,
    TrackConfirmationGate,
    compute_iom,
    detect_reflection_suspects,
    stabilize_track_classes,
    suppress_nested_iom,
)
from detection.visualize import (
    BoxSmoother,
    _rects_overlap,
    declutter_labels,
    render_annotated_video,
    track_color,
)
from reid.embedder import compare, compute_appearance
from reid.merge import apply_reid
from zones.geometry import is_in_ignore_zone


class TestFix1ReflectionFiltering(unittest.TestCase):
    def test_confirmation_gate_requires_5_hits_in_7_frames_and_conf_050(self):
        gate = TrackConfirmationGate(DEFAULT_CONFIG)
        emitted = []
        for step in range(4):
            det = {"track_id": 1, "frame_idx": step, "timestamp": step * 0.05, "confidence": 0.8}
            emitted.extend(gate.update(1, step, 0.8, det))
        self.assertEqual(len(emitted), 0)

        det5 = {"track_id": 1, "frame_idx": 4, "timestamp": 0.20, "confidence": 0.8}
        emitted.extend(gate.update(1, 4, 0.8, det5))
        self.assertEqual(len(emitted), 5)
        self.assertTrue(all(d["is_confirmed"] for d in emitted))

    def test_confirmation_gate_rejects_low_rolling_confidence(self):
        gate = TrackConfirmationGate(DEFAULT_CONFIG)
        emitted = []
        for step in range(6):
            det = {"track_id": 2, "frame_idx": step, "timestamp": step * 0.05, "confidence": 0.35}
            emitted.extend(gate.update(2, step, 0.35, det))
        self.assertEqual(len(emitted), 0)

    def test_confirmation_gate_sliding_window_7_frames(self):
        gate = TrackConfirmationGate(DEFAULT_CONFIG)
        steps = [0, 2, 4, 6, 8]
        emitted = []
        for s in steps:
            det = {"track_id": 3, "frame_idx": s, "timestamp": s * 0.05, "confidence": 0.75}
            emitted.extend(gate.update(3, s, 0.75, det))
        self.assertEqual(len(emitted), 0)

        for s in (9, 10):
            det = {"track_id": 3, "frame_idx": s, "timestamp": s * 0.05, "confidence": 0.75}
            emitted.extend(gate.update(3, s, 0.75, det))
        self.assertGreater(len(emitted), 0)

    def test_ignore_zone_normalized_across_resolutions(self):
        zones = [
            {
                "id": "glass_left",
                "type": "ignore",
                "points": [[0.0, 0.2], [0.25, 0.2], [0.25, 0.9], [0.0, 0.9]],
            },
            {
                "id": "restricted_area",
                "type": "restricted",
                "points": [[0.5, 0.5], [0.9, 0.5], [0.9, 0.9], [0.5, 0.9]],
            },
        ]
        self.assertTrue(is_in_ignore_zone([80, 150, 160, 300], zones, 960, 540))
        self.assertTrue(is_in_ignore_zone([160, 300, 320, 600], zones, 1920, 1080))
        self.assertFalse(is_in_ignore_zone([600, 300, 700, 400], zones, 960, 540))

    def test_mirror_reflection_heuristic_suppresses_after_3_frames(self):
        real = {"track_id": 10, "class_name": "person", "confidence": 0.85, "bbox": [100, 100, 180, 300]}
        refl = {"track_id": 11, "class_name": "person", "confidence": 0.42, "bbox": [105, 310, 175, 480]}
        suspects = detect_reflection_suspects([real, refl], DEFAULT_CONFIG)
        self.assertEqual(suspects, {1})

        gate = TrackConfirmationGate(DEFAULT_CONFIG)
        emitted = []
        for step in range(5):
            det_r = dict(refl, frame_idx=step, timestamp=step * 0.05)
            emitted.extend(gate.update(11, step, 0.42, det_r, is_reflection=True))
        self.assertEqual(len(emitted), 0)
        self.assertTrue(gate.is_suppressed_reflection(11))


class TestFix2VisualSmoothingAndDeclutter(unittest.TestCase):
    def test_box_smoother_ema_and_stale_ttl(self):
        smoother = BoxSmoother(alpha=0.35, stale_ttl_frames=15)
        out0 = smoother.update(0, {1: (100, 100, 200, 200)})
        self.assertEqual(out0[1], (100.0, 100.0, 200.0, 200.0))

        out1 = smoother.update(1, {1: (120, 100, 220, 200)})
        self.assertAlmostEqual(out1[1][0], 107.0, places=5)

        smoother.update(16, {})
        self.assertIn(1, smoother.smoothed_boxes)

        smoother.update(17, {})
        self.assertNotIn(1, smoother.smoothed_boxes)

    def test_declutter_crowded_frame_zero_overlaps_and_in_bounds(self):
        frame_w, frame_h = 640, 480
        specs = []
        coords = [
            (50, 30, 130, 150),
            (52, 32, 132, 152),
            (55, 34, 135, 154),
            (58, 36, 138, 156),
            (60, 10, 140, 130),
            (600, 20, 638, 140),
        ]
        for tid, box in enumerate(coords, start=1):
            specs.append({
                "track_id": tid,
                "text": f"#{tid} person",
                "text_w": 90,
                "text_h": 18,
                "anchor_x": box[0],
                "anchor_y": box[1],
                "box_xyxy": box,
                "color": track_color(tid),
            })

        placed = declutter_labels(specs, frame_w=frame_w, frame_h=frame_h)
        rects = [p["rect"] for p in placed]
        for i in range(len(rects)):
            x1, y1, x2, y2 = rects[i]
            self.assertGreaterEqual(x1, 0.0)
            self.assertGreaterEqual(y1, 0.0)
            self.assertLessEqual(x2, frame_w)
            self.assertLessEqual(y2, frame_h)
            for j in range(i + 1, len(rects)):
                self.assertFalse(_rects_overlap(rects[i], rects[j]), f"Overlap between {rects[i]} and {rects[j]}")

    def test_deterministic_track_color_and_render_smoke(self):
        self.assertEqual(track_color(7), track_color(7))
        with tempfile.TemporaryDirectory() as tmp:
            src = os.path.join(tmp, "in.mp4")
            out = os.path.join(tmp, "out.mp4")
            w = cv2.VideoWriter(src, cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (320, 240))
            for _ in range(5):
                w.write(np.zeros((240, 320, 3), dtype=np.uint8))
            w.release()

            dets = [
                {"frame_idx": 0, "timestamp": 0.0, "track_id": 1, "class_name": "person", "confidence": 0.9, "bbox": [50, 40, 120, 180], "hits": 1, "is_confirmed": False},
                {"frame_idx": 1, "timestamp": 0.1, "track_id": 1, "class_name": "person", "confidence": 0.9, "bbox": [52, 40, 122, 180], "hits": 2, "is_confirmed": True},
                {"frame_idx": 2, "timestamp": 0.2, "track_id": 1, "class_name": "person", "confidence": 0.9, "bbox": [54, 40, 124, 180], "hits": 3, "is_confirmed": True},
            ]
            events = derive_events(dets)
            res = render_annotated_video(src, dets, events, out, resized_width=320)
            self.assertEqual(res, out)
            self.assertTrue(os.path.exists(out))
            self.assertGreater(os.path.getsize(out), 0)


class TestFix3DuplicateEliminationAndDB(unittest.TestCase):
    def test_iom_suppression_drops_nested_and_ambiguous_vehicle_boxes(self):
        boxes = np.array([
            [100, 100, 220, 320],
            [110, 110, 190, 210],
            [300, 200, 500, 340],
            [305, 205, 495, 335],
            [105, 105, 215, 315],
        ], dtype=np.float32)
        confs = np.array([0.85, 0.80, 0.82, 0.65, 0.75], dtype=np.float32)
        cls_ids = np.array([0, 0, 2, 7, 2], dtype=np.int32)
        names = {0: "person", 2: "car", 7: "truck"}

        self.assertAlmostEqual(compute_iom(boxes[0], boxes[1]), 1.0, places=5)
        kept = suppress_nested_iom(boxes, confs, cls_ids, names, DEFAULT_CONFIG)
        self.assertIn(0, kept)
        self.assertNotIn(1, kept)
        self.assertIn(2, kept)
        self.assertNotIn(3, kept)
        self.assertIn(4, kept)

    def test_short_term_reassociation_and_appearance_interface(self):
        crop_a = np.full((64, 32, 3), (20, 200, 30), dtype=np.uint8)
        crop_b = np.full((64, 32, 3), (22, 198, 32), dtype=np.uint8)
        crop_diff = np.full((64, 32, 3), (240, 20, 200), dtype=np.uint8)

        emb_a = compute_appearance(crop_a)
        emb_b = compute_appearance(crop_b)
        emb_diff = compute_appearance(crop_diff)
        self.assertGreaterEqual(compare(emb_a, emb_b), 0.65)
        self.assertLess(compare(emb_a, emb_diff), 0.65)

        reassoc = ShortTermReassociator(fps=20.0, config=DEFAULT_CONFIG)
        cids0 = reassoc.process_frame(0, 0.0, [
            {"raw_track_id": 10, "bbox": [100, 100, 160, 220], "class_id": 0, "class_name": "person", "hsv_hist": emb_a}
        ])
        self.assertEqual(cids0, [10])

        reassoc.process_frame(1, 0.05, [])
        cids15 = reassoc.process_frame(15, 0.75, [
            {"raw_track_id": 25, "bbox": [110, 105, 170, 225], "class_id": 0, "class_name": "person", "hsv_hist": emb_b}
        ])
        self.assertEqual(cids15, [10])
        self.assertEqual(reassoc.id_aliases[25], 10)

        reassoc.process_frame(16, 0.80, [])
        cids70 = reassoc.process_frame(70, 3.50, [
            {"raw_track_id": 30, "bbox": [112, 105, 172, 225], "class_id": 0, "class_name": "person", "hsv_hist": emb_b}
        ])
        self.assertEqual(cids70, [30])

    def test_apply_reid_syncs_canonical_and_alias(self):
        emb = compute_appearance(np.full((64, 32, 3), (20, 200, 30), dtype=np.uint8))
        dets = [
            {"frame_idx": 0, "timestamp": 0.0, "track_id": 1, "raw_track_id": 1, "canonical_id": 1, "alias_of_track_id": None, "class_name": "person", "confidence": 0.9, "bbox": [0, 0, 10, 10], "embedding": emb},
            {"frame_idx": 100, "timestamp": 5.0, "track_id": 5, "raw_track_id": 5, "canonical_id": 5, "alias_of_track_id": None, "class_name": "person", "confidence": 0.9, "bbox": [0, 0, 10, 10], "embedding": emb},
        ]
        out = apply_reid(dets, max_gap=10, threshold=0.95)
        self.assertEqual(out[1]["track_id"], 1)
        self.assertEqual(out[1]["canonical_id"], 1)
        self.assertEqual(out[1]["alias_of_track_id"], 1)

    def test_car_and_motorcycle_do_not_cross_reassociate(self):
        emb = compute_appearance(np.full((64, 32, 3), (20, 200, 30), dtype=np.uint8))
        reassoc = ShortTermReassociator(fps=20.0, config=DEFAULT_CONFIG)
        reassoc.process_frame(0, 0.0, [
            {"raw_track_id": 4, "bbox": [100, 100, 160, 160], "class_id": 3, "class_name": "motorcycle", "hsv_hist": emb}
        ])
        reassoc.process_frame(1, 0.05, [])
        cids = reassoc.process_frame(10, 0.50, [
            {"raw_track_id": 9, "bbox": [105, 102, 185, 172], "class_id": 2, "class_name": "car", "hsv_hist": emb}
        ])
        self.assertEqual(cids, [9])

    def test_confirmed_static_track_not_suppressed_later(self):
        gate = TrackConfirmationGate(DEFAULT_CONFIG)
        for step in range(5):
            gate.update(7, step, 0.85, {"track_id": 7, "frame_idx": step, "timestamp": step * 0.05, "confidence": 0.85})
        for step in range(5, 9):
            gate.update(7, step, 0.45, {"track_id": 7, "frame_idx": step, "timestamp": step * 0.05, "confidence": 0.45}, is_reflection=True)
        self.assertFalse(gate.is_suppressed_reflection(7))

    def test_stabilize_track_classes_picks_confident_majority(self):
        dets = [
            {"track_id": 1, "class_name": "motorcycle", "confidence": 0.45},
            {"track_id": 1, "class_name": "car", "confidence": 0.85},
            {"track_id": 1, "class_name": "car", "confidence": 0.88},
        ]
        out = stabilize_track_classes(dets)
        self.assertTrue(all(d["class_name"] == "car" for d in out))

    def test_sqlite_canonical_and_alias_columns(self):
        with tempfile.TemporaryDirectory() as tmp:
            db_path = os.path.join(tmp, "test.sqlite")
            conn = init_db(db_path)
            vid = get_or_create_video(conn, "sample.mp4", duration=5.0, fps=20.0)
            dets = [
                {
                    "frame_idx": 0, "timestamp": 0.0, "track_id": 10,
                    "raw_track_id": 10, "canonical_id": 10, "alias_of_track_id": None,
                    "class_name": "person", "confidence": 0.9, "bbox": [10, 10, 50, 90],
                },
                {
                    "frame_idx": 15, "timestamp": 0.75, "track_id": 10,
                    "raw_track_id": 25, "canonical_id": 10, "alias_of_track_id": 10,
                    "class_name": "person", "confidence": 0.88, "bbox": [12, 10, 52, 90],
                },
            ]
            events = derive_events(dets)
            write_detections(conn, vid, dets)
            write_events(conn, vid, events)

            n_unique = conn.execute(
                "SELECT COUNT(DISTINCT canonical_id) FROM detections WHERE video_id=?", (vid,)
            ).fetchone()[0]
            self.assertEqual(n_unique, 1)

            raw_ids = [
                r[0] for r in conn.execute(
                    "SELECT raw_track_id FROM detections WHERE video_id=? ORDER BY frame_idx", (vid,)
                ).fetchall()
            ]
            self.assertEqual(raw_ids, [10, 25])
            alias = conn.execute(
                "SELECT alias_of_track_id FROM detections WHERE video_id=? AND raw_track_id=25", (vid,)
            ).fetchone()[0]
            self.assertEqual(alias, 10)
            conn.close()


if __name__ == "__main__":
    unittest.main()
