"""Central configuration for detection, tracking, reflection filtering,
visualization smoothing/declutter, and tracklet re-association.
"""
from dataclasses import dataclass, field


@dataclass
class PipelineConfig:
    # --- Fix 1: Tracking vs. confirmation confidence ---
    bytetrack_high_thresh: float = 0.25
    bytetrack_low_thresh: float = 0.10
    min_box_area: float = 200.0
    min_confirm_frames: int = 5
    confirm_window_frames: int = 7
    min_confirm_conf: float = 0.50

    # --- Fix 1: Ignore-zone polygons (normalized [0.0, 1.0]) ---
    # Each entry: {"id": str, "type": "ignore", "points": [[x, y], ...]}
    zones: list = field(default_factory=list)

    # --- Fix 1: Same-frame mirror-reflection heuristic ---
    reflection_high_conf: float = 0.60
    reflection_low_conf: float = 0.55
    reflection_max_iou: float = 0.15
    reflection_max_cx_ratio: float = 0.35
    reflection_max_vert_ratio: float = 0.40
    reflection_min_area_ratio: float = 0.45
    reflection_max_area_ratio: float = 1.15
    reflection_suspect_frames: int = 3

    # --- Fix 2: Visual tag smoothing & declutter ---
    vis_ema_alpha: float = 0.35
    vis_stale_ttl_frames: int = 15
    vis_min_hits_to_render: int = 2
    vis_leader_line_threshold_px: float = 12.0
    vis_label_pad_px: int = 4
    vis_label_side_shift_pad_px: int = 6

    # --- Fix 3: IoM suppression & short-term tracklet re-association ---
    iom_suppression_thresh: float = 0.75
    iom_area_exponent: float = 0.15
    iom_ambiguous_groups: tuple = (
        frozenset({"car", "truck", "bus", "van", "motorcycle"}),
        frozenset({"person"}),
    )
    max_lost_seconds: float = 2.0
    reassoc_max_dist_norm: float = 0.65
    reassoc_min_sim: float = 0.78
    reassoc_vehicle_group: frozenset = frozenset(
        {"car", "truck", "bus", "van"}
    )


DEFAULT_CONFIG = PipelineConfig()
