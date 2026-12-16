from collections import Counter
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import threading
import time
from typing import Optional, Tuple
import uuid

import cv2


logger = logging.getLogger(__name__)


def save_snapshot_bytes(frame, quality: int = 90) -> Optional[bytes]:
    """Encode a BGR frame as JPEG bytes."""
    if frame is None:
        return None
    q = max(1, min(100, int(quality)))
    ok, buf = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, q])
    return buf.tobytes() if ok else None


def save_snapshot_file(
    frame,
    output_dir='outputs/snapshots',
    quality: int = 90,
) -> Optional[Path]:
    """Encode and write a single JPEG snapshot to disk."""
    data = save_snapshot_bytes(frame, quality=quality)
    if data is None:
        return None
    target_dir = Path(output_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime('%Y%m%d_%H%M%S_%f')[:-3]
    out_path = target_dir / f'snapshot_{stamp}.jpg'
    out_path.write_bytes(data)
    return out_path


class SessionRecorder:
    """Thread-safe recorder writing annotated MP4 video, JSONL events, and session summary."""

    def __init__(self, base_dir='outputs/sessions', codec: str = 'mp4v', fps: float = 25.0):
        self.base_dir = Path(base_dir)
        self.codec = str(codec or 'mp4v')
        self.fps = max(1.0, float(fps))
        self._lock = threading.RLock()
        self._active = False
        self._session_dir: Optional[Path] = None
        self._writer = None
        self._frame_size: Optional[Tuple[int, int]] = None
        self._events_file = None
        self._started_at: Optional[str] = None
        self._started_monotonic: Optional[float] = None
        self._frames_recorded = 0
        self._events_recorded = 0
        self._alerts_recorded = 0
        self._class_counts: Counter = Counter()
        self._error: Optional[str] = None
        self._last_summary: Optional[dict] = None

    def start(self) -> Path:
        with self._lock:
            if self._active and self._session_dir is not None:
                return self._session_dir
            self.base_dir.mkdir(parents=True, exist_ok=True)
            stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            session_id = f'session_{stamp}_{uuid.uuid4().hex[:6]}'
            session_dir = self.base_dir / session_id
            session_dir.mkdir(parents=True, exist_ok=True)

            self._session_dir = session_dir
            self._writer = None
            self._frame_size = None
            self._events_file = (session_dir / 'events.jsonl').open('w', encoding='utf-8')
            self._started_at = datetime.now(timezone.utc).isoformat(timespec='seconds')
            self._started_monotonic = time.monotonic()
            self._frames_recorded = 0
            self._events_recorded = 0
            self._alerts_recorded = 0
            self._class_counts = Counter()
            self._error = None
            self._last_summary = None
            self._active = True
            logger.info('Started session recording in %s', session_dir)
            return session_dir

    def write_frame(self, frame) -> bool:
        if frame is None:
            return False
        with self._lock:
            if not self._active or self._session_dir is None:
                return False
            h, w = frame.shape[:2]
            if w <= 0 or h <= 0:
                return False
            if self._writer is None and self._error is None:
                video_path = self._session_dir / 'annotated.mp4'
                fourcc = cv2.VideoWriter_fourcc(*self.codec)
                writer = cv2.VideoWriter(str(video_path), fourcc, self.fps, (w, h))
                if not writer.isOpened():
                    self._error = f'Unable to open VideoWriter at {video_path}'
                    logger.error(self._error)
                    return False
                self._writer = writer
                self._frame_size = (w, h)

            if self._writer is None:
                return False

            frame_to_write = frame
            if self._frame_size is not None and (w, h) != self._frame_size:
                frame_to_write = cv2.resize(frame, self._frame_size, interpolation=cv2.INTER_AREA)

            try:
                self._writer.write(frame_to_write)
                self._frames_recorded += 1
                return True
            except Exception as exc:
                self._error = f'{type(exc).__name__}: {exc}'
                logger.exception('Failed to write recorded video frame')
                return False

    def write_event(self, event_dict: dict) -> bool:
        if not isinstance(event_dict, dict):
            return False
        with self._lock:
            if not self._active or self._events_file is None:
                return False
            try:
                self._events_file.write(json.dumps(event_dict, default=str) + '\n')
                self._events_file.flush()
                self._events_recorded += 1
                if event_dict.get('alert'):
                    self._alerts_recorded += 1
                obj_name = event_dict.get('object')
                if obj_name:
                    self._class_counts[str(obj_name)] += 1
                return True
            except Exception as exc:
                self._error = f'{type(exc).__name__}: {exc}'
                logger.exception('Failed to write recorded event')
                return False

    def stop(self) -> Optional[dict]:
        with self._lock:
            if not self._active:
                return self._last_summary
            self._active = False
            session_dir = self._session_dir
            if self._writer is not None:
                try:
                    self._writer.release()
                except Exception:
                    logger.exception('Error releasing VideoWriter')
                self._writer = None
            if self._events_file is not None:
                try:
                    self._events_file.close()
                except Exception:
                    pass
                self._events_file = None

            ended_at = datetime.now(timezone.utc).isoformat(timespec='seconds')
            duration = (
                round(max(0.0, time.monotonic() - self._started_monotonic), 2)
                if self._started_monotonic is not None else 0.0
            )
            video_file = session_dir / 'annotated.mp4' if session_dir else None
            events_file = session_dir / 'events.jsonl' if session_dir else None
            summary = {
                'session_dir': str(session_dir) if session_dir else None,
                'started_at': self._started_at,
                'ended_at': ended_at,
                'duration_seconds': duration,
                'frames_recorded': self._frames_recorded,
                'events_recorded': self._events_recorded,
                'alerts_recorded': self._alerts_recorded,
                'class_counts': dict(self._class_counts),
                'video_path': str(video_file) if video_file and video_file.exists() else None,
                'events_path': str(events_file) if events_file and events_file.exists() else None,
                'error': self._error,
            }
            if session_dir is not None:
                try:
                    (session_dir / 'summary.json').write_text(
                        json.dumps(summary, indent=2),
                        encoding='utf-8',
                    )
                except Exception:
                    logger.exception('Unable to write session summary.json')
            self._last_summary = summary
            logger.info('Stopped session recording (%s frames)', self._frames_recorded)
            return summary

    def status(self) -> dict:
        with self._lock:
            return {
                'active': self._active,
                'session_dir': str(self._session_dir) if self._session_dir else None,
                'frames_recorded': self._frames_recorded,
                'events_recorded': self._events_recorded,
                'error': self._error,
            }
