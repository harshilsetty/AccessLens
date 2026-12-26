from dataclasses import dataclass
import cv2
import numpy as np


@dataclass(frozen=True)
class SegmentationConfig:
    floor_top_ratio: float = 0.45
    dropoff_grad_thresh_m: float = 0.65
    dropoff_grad_thresh_rel: float = 0.22
    min_floor_coverage: float = 0.12


class WalkableSurfaceSegmenter:
    """Fast real-time walkable-floor & depth drop-off/stair hazard segmenter (<2 ms/frame).

    Fuses lower-frame depth-gradient ground-plane smoothness with bottom-center floor
    appearance consistency and obstacle box exclusion to produce a pixel-level walkable
    surface mask and a drop-off/stair discontinuity caution flag.
    """

    def __init__(self, config: SegmentationConfig | None = None):
        self.config = config or SegmentationConfig()

    def segment(self, frame, depth_map=None, detections=None, depth_is_metric=False) -> dict:
        if frame is None or frame.ndim != 3:
            raise ValueError('frame must be a non-empty BGR image')

        h, w = frame.shape[:2]
        top = max(0, min(h - 1, int(h * self.config.floor_top_ratio)))
        roi = frame[top:, :]

        # 1. Appearance-based floor prior seeded from bottom-center walking patch
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        seed_y1 = int(h * 0.86)
        seed_x1, seed_x2 = int(w * 0.32), int(w * 0.68)
        seed = frame[seed_y1:, seed_x1:seed_x2]
        if seed.size >= 48:
            seed_hsv = cv2.cvtColor(seed, cv2.COLOR_BGR2HSV)
            med = np.median(seed_hsv.reshape(-1, 3), axis=0)
            lower = np.array([
                max(0, int(med[0] - 32)),
                max(0, int(med[1] - 75)),
                max(15, int(med[2] - 75)),
            ], dtype=np.uint8)
            upper = np.array([
                min(179, int(med[0] + 32)),
                min(255, int(med[1] + 75)),
                min(255, int(med[2] + 75)),
            ], dtype=np.uint8)
            floor_roi = cv2.inRange(hsv, lower, upper)
        else:
            floor_roi = np.full(roi.shape[:2], 255, dtype=np.uint8)

        # 2. Depth-plane smoothness & drop-off/stair discontinuity check
        dropoff_warning = False
        dropoff_score = 0.0
        if depth_map is not None:
            d_arr = np.asarray(depth_map, dtype=np.float32)
            if d_arr.shape == (h, w):
                d_roi = d_arr[top:, :]
                valid = np.isfinite(d_roi) & (d_roi > 0)
                if valid.any():
                    # Vertical gradient along walking direction (row-to-row)
                    grad_y = np.abs(np.gradient(np.where(valid, d_roi, 0.0), axis=0))
                    if depth_is_metric:
                        # Smooth indoor floors change gradually in metres/pixel; sudden jumps = step/curb/wall
                        smooth_plane = valid & (grad_y < 0.08) & (d_roi <= 5.5)
                        # Check centre walking band for abrupt drop-off / step jump
                        c_x1, c_x2 = int(w * 0.30), int(w * 0.70)
                        c_y1 = int(d_roi.shape[0] * 0.35)
                        band = d_roi[c_y1:, c_x1:c_x2]
                        if band.shape[0] >= 6:
                            row_med = np.median(band, axis=1)
                            max_jump = float(np.max(np.abs(np.diff(row_med))))
                            dropoff_score = min(1.0, max_jump / max(1e-3, self.config.dropoff_grad_thresh_m))
                            dropoff_warning = max_jump >= self.config.dropoff_grad_thresh_m
                    else:
                        d_vals = d_roi[valid]
                        d_lo, d_hi = float(np.percentile(d_vals, 5)), float(np.percentile(d_vals, 95))
                        span = max(1e-4, d_hi - d_lo)
                        norm_d = np.clip((d_roi - d_lo) / span, 0.0, 1.0)
                        norm_grad = np.abs(np.gradient(norm_d, axis=0))
                        smooth_plane = valid & (norm_grad < 0.06)
                        c_x1, c_x2 = int(w * 0.30), int(w * 0.70)
                        c_y1 = int(norm_d.shape[0] * 0.35)
                        band = norm_d[c_y1:, c_x1:c_x2]
                        if band.shape[0] >= 6:
                            row_med = np.median(band, axis=1)
                            max_jump = float(np.max(np.abs(np.diff(row_med))))
                            dropoff_score = min(1.0, max_jump / max(1e-3, self.config.dropoff_grad_thresh_rel))
                            dropoff_warning = max_jump >= self.config.dropoff_grad_thresh_rel

                    plane_mask = (smooth_plane.astype(np.uint8) * 255)
                    # Fuse appearance and depth plane (require plane smoothness where depth exists)
                    floor_roi = cv2.bitwise_and(floor_roi, plane_mask)

        # Clean mask morphologically
        kernel = np.ones((5, 5), dtype=np.uint8)
        floor_roi = cv2.morphologyEx(floor_roi, cv2.MORPH_CLOSE, kernel, iterations=1)
        floor_roi = cv2.morphologyEx(floor_roi, cv2.MORPH_OPEN, kernel, iterations=1)

        mask = np.zeros((h, w), dtype=np.uint8)
        mask[top:, :] = floor_roi

        # Subtract detected obstacle footprints
        if detections:
            for det in detections:
                bbox = det['bbox'] if isinstance(det, dict) else det[:4]
                x1, y1, x2, y2 = map(int, bbox)
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(w, x2), min(h, y2)
                if x2 > x1 and y2 > y1:
                    mask[y1:y2, x1:x2] = 0

        # Compute per-zone walkable coverage in lower ROI
        zone_edges = (0, w // 3, (2 * w) // 3, w)
        zone_walkable = {}
        for idx, zone in enumerate(('LEFT', 'CENTRE', 'RIGHT')):
            sub = mask[top:, zone_edges[idx]:zone_edges[idx + 1]]
            zone_walkable[zone] = round(float(np.count_nonzero(sub) / max(1, sub.size)), 4)

        overall_coverage = round(float(np.count_nonzero(mask[top:, :]) / max(1, mask[top:, :].size)), 4)
        return {
            'walkable_mask': mask,
            'zone_walkable': zone_walkable,
            'overall_coverage': overall_coverage,
            'dropoff_warning': bool(dropoff_warning),
            'dropoff_score': round(float(dropoff_score), 3),
        }
