from collections import deque
from dataclasses import dataclass
import threading
import time

import numpy as np

try:
    from .utils import iou
except ImportError:
    try:
        from src.utils import iou
    except ImportError:
        from utils import iou


ZONES = ('LEFT', 'CENTRE', 'RIGHT')
NO_CLEAR_PATH = 'NO_CLEAR_PATH'

HIGH_PRIORITY_CLASSES = frozenset({
    'person', 'bicycle', 'car', 'motorcycle', 'bus',
    'truck', 'dog', 'fire hydrant', 'stop sign',
})


@dataclass(frozen=True)
class SpatialConfig:
    low_risk_max: float = 0.35
    medium_risk_max: float = 0.65
    min_corridor_free_ratio: float = 0.35
    corridor_top: float = 0.38
    corridor_bottom: float = 0.97
    obstacle_margin_x: float = 0.015
    obstacle_margin_y: float = 0.02
    enable_velocity_boost: bool = False
    enable_semantic_weights: bool = False
    approach_boost_max: float = 0.15
    semantic_boost_max: float = 0.08

    def __post_init__(self):
        if not 0.0 <= self.low_risk_max < self.medium_risk_max <= 1.0:
            raise ValueError('risk thresholds must satisfy 0 <= low < medium <= 1')
        if not 0.0 <= self.min_corridor_free_ratio <= 1.0:
            raise ValueError('min_corridor_free_ratio must be in [0, 1]')
        if not 0.0 <= self.corridor_top < self.corridor_bottom <= 1.0:
            raise ValueError('corridor bounds must satisfy 0 <= top < bottom <= 1')
        if not 0.0 <= self.approach_boost_max <= 0.5:
            raise ValueError('approach_boost_max must be in [0, 0.5]')
        if not 0.0 <= self.semantic_boost_max <= 0.5:
            raise ValueError('semantic_boost_max must be in [0, 0.5]')


def _detection_parts(detection):
    if isinstance(detection, dict):
        bbox = detection.get('bbox')
        confidence = detection.get('confidence', detection.get('conf'))
        class_id = detection.get('class_id', detection.get('class', -1))
        class_name = detection.get('class_name')
    else:
        if len(detection) < 4:
            raise ValueError('detections must include an xyxy bounding box')
        bbox = detection[:4]
        confidence = detection[4] if len(detection) > 4 else 1.0
        class_id = detection[5] if len(detection) > 5 else -1
        class_name = None

    if bbox is None or len(bbox) != 4:
        raise ValueError('detection bbox must contain four coordinates')
    coords = np.asarray(bbox, dtype=np.float64)
    if not np.isfinite(coords).all():
        raise ValueError('detection bbox must contain finite coordinates')
    confidence = float(confidence) if confidence is not None else 1.0
    if not np.isfinite(confidence):
        raise ValueError('detection confidence must be finite')
    confidence = float(np.clip(confidence, 0.0, 1.0))
    return coords, confidence, int(class_id), class_name


def _box_zone_data(x1, x2, width):
    zone_edges = (0.0, width / 3.0, 2.0 * width / 3.0, float(width))
    overlap = {
        zone: max(0.0, min(x2, zone_edges[i + 1]) - max(x1, zone_edges[i]))
        for i, zone in enumerate(ZONES)
    }
    center_x = (x1 + x2) / 2.0
    if center_x < zone_edges[1]:
        center_zone = 'LEFT'
    elif center_x < zone_edges[2]:
        center_zone = 'CENTRE'
    else:
        center_zone = 'RIGHT'

    max_overlap = max(overlap.values())
    primary_zone = next(
        zone for zone in ('CENTRE', 'LEFT', 'RIGHT')
        if np.isclose(overlap[zone], max_overlap)
    )
    box_width = max(x2 - x1, 1.0)
    touched_zones = [
        zone for zone in ZONES
        if overlap[zone] > 0 and overlap[zone] / box_width >= 0.1
    ]
    return center_zone, primary_zone, touched_zones, {
        zone: overlap[zone] / box_width for zone in ZONES
    }


class SpatialIntelligence:
    """Frame-relative object risk and obstacle-clear corridor analysis.

    MiDaS inverse depth is used only as a within-frame percentile rank. Corridor
    scores indicate regions with fewer model-detected obstacles, not semantic
    floor or genuinely traversable space.
    """

    def __init__(self, config=None):
        self.config = config or SpatialConfig()
        self._lock = threading.RLock()
        self._cached_depth_key = None
        self._cached_depth_values = None
        self._track_distance_history = {}

    def update_config(self, config: SpatialConfig) -> None:
        if not isinstance(config, SpatialConfig):
            raise TypeError('config must be a SpatialConfig instance')
        with self._lock:
            self.config = config

    def analyze(
        self,
        frame_shape,
        detections,
        depth_map=None,
        class_names=None,
        tracks=None,
        depth_version=None,
        depth_is_metric=False,
        walkable_info=None,
        timestamp=None,
    ):
        with self._lock:
            cfg = self.config

        ts = float(time.monotonic()) if timestamp is None else float(timestamp)
        with self._lock:
            stale_ids = []
            for tid, hist in self._track_distance_history.items():
                while hist and (ts - hist[0][0]) > 3.0:
                    hist.popleft()
                if not hist or (ts - hist[-1][0]) > 3.0:
                    stale_ids.append(tid)
            for tid in stale_ids:
                del self._track_distance_history[tid]

        height, width = frame_shape[:2]
        if height <= 0 or width <= 0:
            raise ValueError('frame_shape must have positive height and width')

        valid_depth = None
        depth_values = None
        if depth_map is None:
            depth_status = 'missing'
        else:
            try:
                depth_array = np.asarray(depth_map, dtype=np.float32)
            except (TypeError, ValueError):
                depth_array = None
            if depth_array is None or depth_array.shape != (height, width):
                depth_status = 'invalid'
            else:
                depth_map = depth_array
                valid_depth = np.isfinite(depth_array) & (depth_array > 0)
                if valid_depth.any():
                    if depth_version is not None:
                        cache_key = ('ver', depth_version, depth_array.shape)
                    else:
                        cache_key = (
                            id(depth_map),
                            depth_array.shape,
                            float(depth_array.flat[0]),
                            float(depth_array.flat[depth_array.size // 2]),
                            float(depth_array.flat[-1]),
                        )
                    with self._lock:
                        if self._cached_depth_key == cache_key and self._cached_depth_values is not None:
                            depth_values = self._cached_depth_values
                        else:
                            depth_values = np.sort(depth_array[valid_depth])
                            self._cached_depth_key = cache_key
                            self._cached_depth_values = depth_values
                    depth_status = 'valid'
                else:
                    depth_status = 'invalid'

        corridor_top = int(height * cfg.corridor_top)
        corridor_bottom = int(height * cfg.corridor_bottom)
        corridor_left = int(width * 0.15)
        corridor_right = int(width * 0.85)
        objects = []
        occupancy = np.zeros(
            (corridor_bottom - corridor_top, corridor_right - corridor_left),
            dtype=np.float32,
        )

        track_list = list(tracks) if tracks else []
        used_track_indices = set()

        for index, detection in enumerate(detections):
            raw_box, confidence, class_id, class_name = _detection_parts(detection)
            x1 = float(np.clip(raw_box[0], 0, width))
            y1 = float(np.clip(raw_box[1], 0, height))
            x2 = float(np.clip(raw_box[2], 0, width))
            y2 = float(np.clip(raw_box[3], 0, height))
            if x2 <= x1 or y2 <= y1:
                continue

            center_zone, primary_zone, zones, zone_shares = _box_zone_data(
                x1, x2, width
            )
            depth_median = None
            distance_m = None
            proximity = None
            depth_coverage = 0.0
            if valid_depth is not None:
                dx1, dy1 = int(np.floor(x1)), int(np.floor(y1))
                dx2, dy2 = int(np.ceil(x2)), int(np.ceil(y2))
                object_depth = depth_map[dy1:dy2, dx1:dx2]
                object_valid = valid_depth[dy1:dy2, dx1:dx2]
                depth_coverage = (
                    float(np.count_nonzero(object_valid) / object_valid.size)
                    if object_valid.size else 0.0
                )
                if object_valid.any():
                    depth_median = float(np.median(object_depth[object_valid]))
                    if depth_is_metric:
                        distance_m = round(max(0.05, depth_median), 2)
                        proximity = float(np.clip(1.0 - (distance_m / 6.0), 0.0, 1.0))
                    else:
                        depth_left = np.searchsorted(
                            depth_values, depth_median, side='left'
                        )
                        depth_right = np.searchsorted(
                            depth_values, depth_median, side='right'
                        )
                        proximity = float(
                            (depth_left + (depth_right - depth_left) / 2.0)
                            / depth_values.size
                        )

            box_area = (x2 - x1) * (y2 - y1)
            normalized_area = min(1.0, box_area / max(1.0, height * width * 0.15))
            vertical_position = float(
                np.clip(((y1 + y2) / 2.0) / height, 0.0, 1.0)
            )
            corridor_x1 = max(x1, corridor_left)
            corridor_y1 = max(y1, corridor_top)
            corridor_x2 = min(x2, corridor_right)
            corridor_y2 = min(y2, corridor_bottom)
            corridor_overlap = 0.0
            if corridor_x2 > corridor_x1 and corridor_y2 > corridor_y1:
                corridor_overlap = min(
                    1.0,
                    ((corridor_x2 - corridor_x1) * (corridor_y2 - corridor_y1))
                    / box_area,
                )
            central_presence = zone_shares['CENTRE']

            risk_terms = [
                (0.18, vertical_position),
                (0.14, normalized_area),
                (0.20, corridor_overlap),
                (0.10, central_presence),
                (0.06, confidence),
            ]
            if proximity is not None:
                risk_terms.append((0.32, proximity))
            total_weight = sum(weight for weight, _ in risk_terms)
            risk_score = sum(weight * value for weight, value in risk_terms) / total_weight

            label = class_name
            if label is None and class_names is not None:
                if isinstance(class_names, dict):
                    label = class_names.get(class_id, str(class_id))
                elif 0 <= class_id < len(class_names):
                    label = class_names[class_id]
            if label is None:
                label = str(class_id) if class_id >= 0 else 'object'

            matched_track = None
            if track_list:
                best_idx = None
                best_iou = 0.0
                box_coords = [x1, y1, x2, y2]
                for t_idx, trk in enumerate(track_list):
                    if t_idx in used_track_indices:
                        continue
                    overlap = iou(trk['bbox'], box_coords)
                    if overlap > best_iou:
                        best_iou = overlap
                        best_idx = t_idx
                if best_idx is not None and best_iou >= 0.1:
                    matched_track = track_list[best_idx]
                    used_track_indices.add(best_idx)

            velocity = list(matched_track.get('velocity', [0.0, 0.0])) if matched_track else [0.0, 0.0]
            area_growth = float(matched_track.get('area_growth', 0.0)) if matched_track else 0.0
            vy = float(velocity[1]) if len(velocity) >= 2 else 0.0

            approach_speed_mps = None
            ttc_s = None
            has_metric_velocity = False

            if (
                depth_is_metric
                and distance_m is not None
                and matched_track is not None
                and 'id' in matched_track
            ):
                track_id = int(matched_track['id'])
                with self._lock:
                    hist = self._track_distance_history.get(track_id)
                    if hist is None:
                        hist = deque(maxlen=8)
                        self._track_distance_history[track_id] = hist
                    if not hist or depth_version is None or depth_version != hist[-1][2]:
                        hist.append((ts, float(distance_m), depth_version))
                    samples = list(hist)

                if len(samples) >= 2 and (samples[-1][0] - samples[0][0]) >= 0.20:
                    t0 = samples[0][0]
                    t_arr = np.array([s[0] - t0 for s in samples], dtype=np.float64)
                    d_arr = np.array([s[1] for s in samples], dtype=np.float64)
                    t_mean = float(t_arr.mean())
                    d_mean = float(d_arr.mean())
                    denom = float(np.sum((t_arr - t_mean) ** 2))
                    if denom > 1e-12:
                        slope = float(np.sum((t_arr - t_mean) * (d_arr - d_mean)) / denom)
                        raw_speed = -slope
                        if abs(raw_speed) < 0.15:
                            raw_speed = 0.0
                        approach_speed_mps = float(np.clip(raw_speed, -15.0, 15.0))
                        has_metric_velocity = True
                        if approach_speed_mps >= 0.20:
                            raw_ttc = distance_m / approach_speed_mps
                            if raw_ttc <= 10.0:
                                ttc_s = round(raw_ttc, 2)

            if has_metric_velocity:
                approaching = bool(approach_speed_mps is not None and approach_speed_mps >= 0.25)
            else:
                approaching = bool(
                    matched_track is not None
                    and (area_growth > 0.02 or (vy > 2.0 and vertical_position >= 0.45))
                )

            if cfg.enable_velocity_boost:
                if ttc_s is not None and ttc_s <= 4.0:
                    scale = min(1.0, max(0.5, (4.0 - ttc_s) / 3.0))
                    risk_score += cfg.approach_boost_max * scale
                elif approaching:
                    scale = min(1.0, max(area_growth / 0.08, max(0.0, vy) / 10.0, 0.5))
                    risk_score += cfg.approach_boost_max * scale

            if cfg.enable_semantic_weights and str(label).lower() in HIGH_PRIORITY_CLASSES:
                risk_score += cfg.semantic_boost_max

            risk_score = float(np.clip(risk_score, 0.0, 1.0))

            if risk_score < cfg.low_risk_max:
                risk_level = 'LOW'
            elif risk_score < cfg.medium_risk_max:
                risk_level = 'MEDIUM'
            else:
                risk_level = 'HIGH'

            relative_proximity = None
            if distance_m is not None:
                if distance_m <= 1.5:
                    relative_proximity = 'NEARER_IN_FRAME'
                elif distance_m >= 4.0:
                    relative_proximity = 'FARTHER_IN_FRAME'
                else:
                    relative_proximity = 'MID_RANGE_IN_FRAME'
            elif proximity is not None:
                if proximity >= 0.8:
                    relative_proximity = 'NEARER_IN_FRAME'
                elif proximity <= 0.2:
                    relative_proximity = 'FARTHER_IN_FRAME'
                else:
                    relative_proximity = 'MID_RANGE_IN_FRAME'

            obj = {
                'detection_index': index,
                'bbox': [x1, y1, x2, y2],
                'center': [(x1 + x2) / 2.0, (y1 + y2) / 2.0],
                'zone': primary_zone,
                'center_zone': center_zone,
                'zones': zones,
                'zone_shares': zone_shares,
                'class_id': class_id,
                'class_name': str(label),
                'confidence': confidence,
                'relative_depth': depth_median,
                'distance_m': distance_m,
                'relative_proximity_score': proximity,
                'relative_proximity': relative_proximity,
                'depth_valid_fraction': depth_coverage,
                'corridor_overlap': corridor_overlap,
                'approaching': approaching,
                'approach_speed_mps': approach_speed_mps,
                'ttc_s': ttc_s,
                'ttc': ttc_s,
                'velocity': [float(velocity[0]), float(vy)],
                'risk_score': float(risk_score),
                'risk_level': risk_level,
            }
            if matched_track is not None and 'id' in matched_track:
                obj['track_id'] = int(matched_track['id'])
            objects.append(obj)

            margin_x = int(width * cfg.obstacle_margin_x)
            margin_y = int(height * cfg.obstacle_margin_y)
            ox1 = max(corridor_left, int(np.floor(x1)) - margin_x)
            oy1 = max(corridor_top, int(np.floor(y1)) - margin_y)
            ox2 = min(corridor_right, int(np.ceil(x2)) + margin_x)
            oy2 = min(corridor_bottom, int(np.ceil(y2)) + margin_y)
            if ox2 > ox1 and oy2 > oy1:
                local_x1, local_x2 = ox1 - corridor_left, ox2 - corridor_left
                local_y1, local_y2 = oy1 - corridor_top, oy2 - corridor_top
                occupancy[local_y1:local_y2, local_x1:local_x2] = np.maximum(
                    occupancy[local_y1:local_y2, local_x1:local_x2],
                    confidence,
                )

        zone_edges = (0, width // 3, (2 * width) // 3, width)
        corridor_scores = {}
        for index, zone in enumerate(ZONES):
            left = zone_edges[index]
            right = zone_edges[index + 1]
            local_left = max(0, left - corridor_left)
            local_right = min(occupancy.shape[1], right - corridor_left)
            zone_occupancy = occupancy[:, local_left:local_right]
            obstacle_clear = (
                float(np.clip(1.0 - zone_occupancy.mean(), 0.0, 1.0))
                if zone_occupancy.size else 0.0
            )
            if (
                isinstance(walkable_info, dict)
                and walkable_info.get('overall_coverage', 0.0) >= 0.05
                and zone in (walkable_info.get('zone_walkable') or {})
            ):
                floor_score = float(np.clip(walkable_info['zone_walkable'][zone], 0.0, 1.0))
                corridor_scores[zone] = float(np.clip(0.70 * obstacle_clear + 0.30 * floor_score, 0.0, 1.0))
            else:
                corridor_scores[zone] = obstacle_clear

        # Deterministic tie preference preserves the forward/centre direction.
        preferred = max(
            ('CENTRE', 'LEFT', 'RIGHT'),
            key=lambda zone: corridor_scores[zone],
        )
        if corridor_scores[preferred] < cfg.min_corridor_free_ratio:
            preferred = NO_CLEAR_PATH
            explanation = (
                'All candidate corridors overlap too much detected obstacle area.'
            )
        elif not objects:
            explanation = (
                f'{preferred} has the highest obstacle-clear image score; '
                'no detected objects does not verify that it is traversable.'
            )
        else:
            explanation = (
                f'{preferred} has the highest relative obstacle-clear score '
                f'({corridor_scores[preferred]:.2f}); scores are based on '
                'detections, not floor semantics.'
            )

        return {
            'depth_status': depth_status,
            'depth_convention': (
                'metric_depth_meters_smaller_is_closer'
                if depth_is_metric else 'relative_inverse_depth_higher_is_closer'
            ),
            'corridor_roi': [
                corridor_left,
                corridor_top,
                corridor_right,
                corridor_bottom,
            ],
            'corridor_scores': corridor_scores,
            'preferred_direction': preferred,
            'direction_explanation': explanation,
            'objects': objects,
            'walkable_coverage': (walkable_info.get('zone_walkable') if isinstance(walkable_info, dict) else None),
            'dropoff_warning': bool(walkable_info.get('dropoff_warning', False)) if isinstance(walkable_info, dict) else False,
            'dropoff_score': float(walkable_info.get('dropoff_score', 0.0)) if isinstance(walkable_info, dict) else 0.0,
        }
