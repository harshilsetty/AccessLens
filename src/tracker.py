from collections import deque
import numpy as np

try:
    from .utils import xyxy_to_xywh, iou
except ImportError:
    try:
        from src.utils import xyxy_to_xywh, iou
    except ImportError:
        from utils import xyxy_to_xywh, iou


class KalmanBoxTracker:
    count = 0

    def __init__(self, bbox, frame_idx, track_id=None, score=1.0, class_id=-1):
        if track_id is not None:
            self.id = int(track_id)
        else:
            self.id = KalmanBoxTracker.count
            KalmanBoxTracker.count += 1
        cx, cy, w, h = xyxy_to_xywh(bbox)
        self.x = np.array([cx, cy, 0., 0., w, h], dtype=float)
        self.P = np.eye(6) * 5.0
        dt = 1.0
        self.F = np.eye(6)
        self.F[0, 2] = dt
        self.F[1, 3] = dt
        self.Q = np.eye(6) * 0.5
        self.R = np.eye(4) * 2.0
        self.time_since_update = 0
        self.age = 0
        self.hits = 1
        self.last_frame = frame_idx
        self.score = float(score)
        self.class_id = int(class_id)
        self.trace = deque(maxlen=30)
        self.area_trace = deque(maxlen=10)
        self.area_trace.append((frame_idx, max(1.0, float(w * h))))

    def predict(self):
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q
        self.age += 1
        self.time_since_update += 1
        return self.get_state()

    def update(self, bbox, frame_idx, score=None, class_id=None):
        meas = xyxy_to_xywh(bbox)
        z = np.array([meas[0], meas[1], meas[2], meas[3]])
        H = np.zeros((4, 6))
        H[0, 0] = 1
        H[1, 1] = 1
        H[2, 4] = 1
        H[3, 5] = 1
        S = H @ self.P @ H.T + self.R
        K = self.P @ H.T @ np.linalg.inv(S)
        y = z - H @ self.x
        self.x = self.x + K @ y
        self.P = (np.eye(6) - K @ H) @ self.P
        self.time_since_update = 0
        self.hits += 1
        self.last_frame = frame_idx
        if score is not None:
            self.score = float(score)
        if class_id is not None:
            self.class_id = int(class_id)
        cx, cy, w, h = self.x[0], self.x[1], self.x[4], self.x[5]
        self.trace.append((frame_idx, cx, cy))
        self.area_trace.append((frame_idx, max(1.0, float(max(0.0, w) * max(0.0, h)))))

    def get_state(self):
        cx, cy, _, _, w, h = self.x
        x1 = cx - w / 2
        y1 = cy - h / 2
        x2 = cx + w / 2
        y2 = cy + h / 2
        return np.array([x1, y1, x2, y2])

    def estimate_velocity(self):
        if len(self.trace) >= 2:
            f1, x1, y1 = self.trace[-2]
            f2, x2, y2 = self.trace[-1]
            dt = max(1, f2 - f1)
            vx = (x2 - x1) / dt
            vy = (y2 - y1) / dt
            return vx, vy
        return 0.0, 0.0

    def estimate_area_growth(self):
        if len(self.area_trace) >= 2:
            f1, a1 = self.area_trace[0]
            f2, a2 = self.area_trace[-1]
            dt = max(1, f2 - f1)
            return float((a2 - a1) / max(1.0, a1) / dt)
        return 0.0


class TrackerManager:
    """ByteTrack-style two-stage Kalman + Hungarian IoU multi-object tracker.

    Stage 1 matches active tracks against high-confidence detections.
    Stage 2 recovers occluded tracks by matching remaining active tracks against
    low-confidence detections with a relaxed IoU threshold, without spawning
    false tracks from low-confidence noise.
    """

    def __init__(
        self,
        iou_threshold=0.25,
        max_age=20,
        high_conf_thresh=0.40,
        low_conf_thresh=0.10,
        second_stage_iou=0.15,
    ):
        self.trackers = []
        self.iou_threshold = float(iou_threshold)
        self.max_age = int(max_age)
        self.high_conf_thresh = float(high_conf_thresh)
        self.low_conf_thresh = float(low_conf_thresh)
        self.second_stage_iou = float(second_stage_iou)
        self._next_id = 0

    def reset(self):
        self.trackers.clear()
        self._next_id = 0

    def update(self, detections, frame_idx=0):
        trks = [t.predict() for t in self.trackers]

        high_dets = []
        low_dets = []
        for det in detections:
            conf = float(det[4]) if len(det) > 4 else 1.0
            if conf >= self.high_conf_thresh:
                high_dets.append(det)
            elif conf >= self.low_conf_thresh:
                low_dets.append(det)

        # Stage 1: Match all tracks against high-confidence detections
        matched_hi, unmatched_hi_dets, unmatched_trk_indices = self.associate(
            high_dets, trks, iou_threshold=self.iou_threshold
        )
        for t_idx, d_idx in matched_hi:
            det = high_dets[d_idx]
            score = float(det[4]) if len(det) > 4 else 1.0
            cls_id = int(det[5]) if len(det) > 5 else -1
            self.trackers[t_idx].update(det[:4], frame_idx, score=score, class_id=cls_id)

        # Stage 2 (ByteTrack): Recover remaining tracks using low-confidence detections
        if low_dets and unmatched_trk_indices:
            rem_trks = [trks[i] for i in unmatched_trk_indices]
            matched_lo, _unmatched_lo_dets, _still_unmatched = self.associate(
                low_dets, rem_trks, iou_threshold=self.second_stage_iou
            )
            for local_t_idx, d_idx in matched_lo:
                orig_t_idx = unmatched_trk_indices[local_t_idx]
                det = low_dets[d_idx]
                score = float(det[4]) if len(det) > 4 else self.low_conf_thresh
                cls_id = int(det[5]) if len(det) > 5 else -1
                self.trackers[orig_t_idx].update(det[:4], frame_idx, score=score, class_id=cls_id)

        # Only spawn new tracks from unmatched high-confidence detections
        for d in unmatched_hi_dets:
            det = high_dets[d]
            score = float(det[4]) if len(det) > 4 else 1.0
            cls_id = int(det[5]) if len(det) > 5 else -1
            new_trk = KalmanBoxTracker(
                det[:4], frame_idx, track_id=self._next_id, score=score, class_id=cls_id
            )
            self._next_id += 1
            self.trackers.append(new_trk)

        survivors = []
        results = []
        for trk in self.trackers:
            if trk.time_since_update < self.max_age and trk.hits >= 2:
                survivors.append(trk)
                state = trk.get_state()
                vx, vy = trk.estimate_velocity()
                area_growth = trk.estimate_area_growth()
                results.append({
                    'id': trk.id,
                    'bbox': state.tolist(),
                    'velocity': [float(vx), float(vy)],
                    'speed': float(np.hypot(vx, vy)),
                    'area_growth': float(area_growth),
                    'score': float(trk.score),
                    'age': trk.age,
                    'last_frame': trk.last_frame,
                })
            elif trk.time_since_update < self.max_age:
                survivors.append(trk)
        self.trackers = survivors
        return results

    def associate(self, detections, trks, iou_threshold=None):
        thresh = self.iou_threshold if iou_threshold is None else float(iou_threshold)
        if len(trks) == 0:
            return [], list(range(len(detections))), []
        if len(detections) == 0:
            return [], [], list(range(len(trks)))

        cost_matrix = np.zeros((len(trks), len(detections)), dtype=float)
        for t, trk in enumerate(trks):
            for d, det in enumerate(detections):
                cost_matrix[t, d] = 1.0 - iou(trk, det[:4])
        try:
            from scipy.optimize import linear_sum_assignment
            row_ind, col_ind = linear_sum_assignment(cost_matrix)
            matched = []
            matched_rows = set()
            matched_cols = set()
            for r, c in zip(row_ind, col_ind):
                if cost_matrix[r, c] <= (1.0 - thresh):
                    matched.append((r, c))
                    matched_rows.add(r)
                    matched_cols.add(c)
            unmatched_trks = [i for i in range(len(trks)) if i not in matched_rows]
            unmatched_dets = [j for j in range(len(detections)) if j not in matched_cols]
            return matched, unmatched_dets, unmatched_trks
        except Exception:
            matched = []
            matched_dets = set()
            for t in range(cost_matrix.shape[0]):
                c = int(cost_matrix[t].argmin())
                if cost_matrix[t, c] <= (1.0 - thresh) and c not in matched_dets:
                    matched.append((t, c))
                    matched_dets.add(c)
            matched_rows = {m[0] for m in matched}
            matched_cols = {m[1] for m in matched}
            unmatched_trks = [i for i in range(len(trks)) if i not in matched_rows]
            unmatched_dets = [j for j in range(len(detections)) if j not in matched_cols]
            return matched, unmatched_dets, unmatched_trks
