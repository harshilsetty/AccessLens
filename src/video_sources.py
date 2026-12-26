"""
Scalable Pluggable Video Source Abstraction
Provides a unified OpenCV-compatible capture interface across mobile browser
camera streams, local webcams, RTSP/HTTP live streams, and local video files.
"""
from __future__ import annotations

import inspect
import sys
import threading
from typing import Any, Protocol, runtime_checkable

import cv2
import numpy as np


_STREAM_SCHEMES = ('rtsp://', 'rtsps://', 'http://', 'https://', 'rtmp://', 'udp://')


@runtime_checkable
class VideoSourceAdapter(Protocol):
    """OpenCV-compatible protocol for pluggable video sources."""

    source_kind: str

    def isOpened(self) -> bool:
        ...

    def read(self) -> tuple[bool, np.ndarray | None]:
        ...

    def release(self) -> None:
        ...

    def set(self, prop: int, val: Any) -> bool:
        ...


def classify_source(source: Any) -> str:
    """Classify a video source specifier into 'mobile', 'webcam', 'stream', or 'file'."""
    if isinstance(source, int) and not isinstance(source, bool):
        return 'webcam'
    text = str(source).strip()
    low = text.lower()
    if low == 'mobile' or low.startswith('mobile://'):
        return 'mobile'
    if text.isdigit():
        return 'webcam'
    if low.startswith(_STREAM_SCHEMES):
        return 'stream'
    return 'file'


class MobileCameraCapture:
    """OpenCV-compatible capture adapter reading latest frames from MobileServer.

    Always delivers the newest decoded BGR frame and drops any stale
    intermediate frames to keep end-to-end latency minimal.
    """

    source_kind: str = 'mobile'

    def __init__(self, mobile_server: Any, timeout_s: float = 2.0):
        if mobile_server is None:
            raise ValueError('mobile_server is required for MobileCameraCapture')
        self._mobile_server = mobile_server
        self.timeout_s = max(0.0, float(timeout_s))
        self._last_seq = 0
        self._released = threading.Event()
        self._last_shape: tuple[int, int] | None = None
        self._supports_stop_event = self._check_stop_event_support(mobile_server)

    @staticmethod
    def _check_stop_event_support(mobile_server: Any) -> bool:
        wait_fn = getattr(mobile_server, 'wait_for_frame', None)
        if wait_fn is None:
            return False
        try:
            sig = inspect.signature(wait_fn)
            return 'stop_event' in sig.parameters or any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
            )
        except (TypeError, ValueError):
            return False

    def isOpened(self) -> bool:
        return not self._released.is_set() and self._mobile_server is not None

    def read(self) -> tuple[bool, np.ndarray | None]:
        if self._released.is_set() or self._mobile_server is None:
            return False, None
        if self._supports_stop_event:
            seq, frame = self._mobile_server.wait_for_frame(
                self._last_seq,
                timeout=self.timeout_s,
                stop_event=self._released,
            )
        else:
            seq, frame = self._mobile_server.wait_for_frame(
                self._last_seq,
                timeout=self.timeout_s,
            )
        if self._released.is_set() or frame is None:
            return False, None
        self._last_seq = seq
        if hasattr(frame, 'shape') and len(frame.shape) >= 2:
            self._last_shape = (int(frame.shape[0]), int(frame.shape[1]))
        return True, frame

    def release(self) -> None:
        self._released.set()
        notifier = getattr(self._mobile_server, 'notify_frame_waiters', None)
        if callable(notifier):
            notifier()

    def set(self, prop: int, val: Any) -> bool:
        return False

    def get(self, prop: int) -> float:
        if self._last_shape is not None:
            if prop == cv2.CAP_PROP_FRAME_HEIGHT:
                return float(self._last_shape[0])
            if prop == cv2.CAP_PROP_FRAME_WIDTH:
                return float(self._last_shape[1])
        return 0.0


def _configure_webcam(capture: Any) -> None:
    """Apply low-latency MJPG webcam defaults when supported by the capture."""
    if capture is not None and hasattr(capture, 'set'):
        capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        capture.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
        capture.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        capture.set(cv2.CAP_PROP_FPS, 30)


def create_capture(
    source: Any,
    capture_factory=cv2.VideoCapture,
    mobile_server: Any = None,
    mobile_timeout_s: float = 2.0,
):
    """Instantiate an OpenCV-compatible capture for mobile, webcam, stream, or file."""
    kind = classify_source(source)
    if kind == 'mobile':
        if mobile_server is None:
            raise ValueError('mobile_server must be provided for mobile video sources')
        return MobileCameraCapture(mobile_server, timeout_s=mobile_timeout_s)

    if kind == 'webcam':
        index = int(source)
        if capture_factory is cv2.VideoCapture and sys.platform == 'win32':
            cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
            if cap.isOpened():
                _configure_webcam(cap)
                return cap
            cap.release()
        cap = capture_factory(index)
        _configure_webcam(cap)
        return cap

    cap = capture_factory(str(source))
    if kind == 'stream' and cap is not None and hasattr(cap, 'set'):
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return cap
