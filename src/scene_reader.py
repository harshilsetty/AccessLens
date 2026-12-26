"""On-demand deterministic scene description, object search, and lazy OCR sign reader."""

from __future__ import annotations

import re
import threading
from typing import Any

import cv2
import numpy as np

try:
    from .spatial import NO_CLEAR_PATH
except ImportError:
    try:
        from src.spatial import NO_CLEAR_PATH
    except ImportError:
        NO_CLEAR_PATH = 'NO_CLEAR_PATH'


_ZONE_PHRASES = {
    'LEFT': 'on your left',
    'CENTRE': 'ahead',
    'RIGHT': 'on your right',
}

_DIRECTION_PHRASES = {
    'LEFT': 'to your left',
    'CENTRE': 'straight ahead',
    'RIGHT': 'to your right',
}

_RISK_ORDER = {
    'HIGH': 0,
    'MEDIUM': 1,
    'LOW': 2,
}


def _zone_phrase(zone: str | None) -> str:
    return _ZONE_PHRASES.get(str(zone or '').upper(), 'nearby')


def _format_object_phrase(obj: dict[str, Any]) -> str:
    name = str(obj.get('class_name') or 'object').strip() or 'object'
    loc = _zone_phrase(obj.get('zone'))
    dist_m = obj.get('distance_m')
    if dist_m is not None:
        try:
            dist_val = float(dist_m)
            if np.isfinite(dist_val):
                return f'{name} {loc} at {dist_val:.1f} meters'
        except (TypeError, ValueError):
            pass
    return f'{name} {loc}'


def _join_natural(items: list[str]) -> str:
    if not items:
        return ''
    if len(items) == 1:
        return items[0]
    if len(items) == 2:
        return f'{items[0]} and {items[1]}'
    return ', '.join(items[:-1]) + f', and {items[-1]}'


def describe_scene(scene: dict[str, Any] | None, max_objects: int = 3) -> str:
    """Return a deterministic, concise 1-2 sentence spoken overview of the scene."""
    if not scene or not isinstance(scene, dict):
        return 'No scene data available yet.'

    max_objects = max(1, int(max_objects))
    objects = scene.get('objects') or []
    preferred = str(scene.get('preferred_direction') or '')
    corridor_scores = scene.get('corridor_scores') or {}
    dropoff_warning = bool(scene.get('dropoff_warning', False))

    relevant = [
        obj for obj in objects
        if isinstance(obj, dict) and str(obj.get('risk_level') or '').upper() in ('HIGH', 'MEDIUM')
    ]
    relevant.sort(
        key=lambda obj: (
            _RISK_ORDER.get(str(obj.get('risk_level') or '').upper(), 3),
            -float(obj.get('risk_score') or 0.0),
            float(obj['distance_m']) if obj.get('distance_m') is not None else float('inf'),
        )
    )
    top_obstacles = relevant[:max_objects]
    obstacle_summary = _join_natural([_format_object_phrase(o) for o in top_obstacles])

    sentences: list[str] = []

    if dropoff_warning and preferred == NO_CLEAR_PATH:
        if obstacle_summary:
            sentences.append(
                f'Caution, possible drop-off ahead and no clear path, with {obstacle_summary}.'
            )
        else:
            sentences.append('Caution, possible drop-off ahead and no clear path.')
    elif dropoff_warning:
        if obstacle_summary:
            sentences.append(
                f'Caution, possible step or drop-off ahead, with {obstacle_summary}.'
            )
        else:
            sentences.append('Caution, possible step or drop-off ahead.')
    elif preferred == NO_CLEAR_PATH:
        if obstacle_summary:
            sentences.append(f'No clear path ahead, with {obstacle_summary}.')
        else:
            sentences.append('No clear path ahead; please pause and reassess.')
    elif obstacle_summary:
        sentences.append(f'Ahead I see {obstacle_summary}.')
    else:
        sentences.append('No close obstacles detected.')

    if preferred != NO_CLEAR_PATH and preferred in corridor_scores:
        try:
            pref_score = float(corridor_scores[preferred])
        except (TypeError, ValueError):
            pref_score = 0.0
        if pref_score >= 0.55 and preferred in _DIRECTION_PHRASES:
            sentences.append(f'Clearest path is {_DIRECTION_PHRASES[preferred]}.')

    return ' '.join(sentences)


def find_object_in_scene(scene: dict[str, Any] | None, query: str) -> str:
    """Find the closest matching object by case-insensitive substring or word match."""
    clean_query = ' '.join(str(query or '').strip().split())
    if not clean_query:
        return 'Please specify an object to look for.'
    if not scene or not isinstance(scene, dict):
        return f'No {clean_query} found in view.'

    objects = [o for o in (scene.get('objects') or []) if isinstance(o, dict)]
    if not objects:
        return f'No {clean_query} found in view.'

    q_lower = clean_query.lower()
    q_words = [w for w in re.findall(r'[a-z0-9]+', q_lower) if w]

    matches: list[tuple[int, float, float, float, dict[str, Any]]] = []
    for obj in objects:
        cname = str(obj.get('class_name') or '').strip().lower()
        if not cname:
            continue
        c_words = set(re.findall(r'[a-z0-9]+', cname))

        if cname == q_lower:
            match_rank = 0
        elif q_lower in cname or cname in q_lower:
            match_rank = 1
        elif q_words and any(w in c_words or w in cname for w in q_words):
            match_rank = 2
        else:
            continue

        dist_m = obj.get('distance_m')
        try:
            dist_sort = float(dist_m) if dist_m is not None else float('inf')
            if not np.isfinite(dist_sort):
                dist_sort = float('inf')
        except (TypeError, ValueError):
            dist_sort = float('inf')

        prox = obj.get('relative_proximity_score')
        prox_sort = -float(prox) if prox is not None else 0.0
        risk_sort = -float(obj.get('risk_score') or 0.0)
        matches.append((match_rank, dist_sort, prox_sort, risk_sort, obj))

    if not matches:
        return f'No {clean_query} found in view.'

    matches.sort(key=lambda item: (item[0], item[1], item[2], item[3]))
    best = matches[0][4]
    name = str(best.get('class_name') or clean_query).strip()
    loc = _zone_phrase(best.get('zone'))
    dist_m = best.get('distance_m')
    if dist_m is not None:
        try:
            dist_val = float(dist_m)
            if np.isfinite(dist_val):
                return f'Found {name} {loc}, about {dist_val:.1f} meters away.'
        except (TypeError, ValueError):
            pass
    return f'Found {name} {loc}.'


class SignTextReader:
    """Lazy-loading OCR sign reader using RapidOCR ONNX Runtime."""

    def __init__(
        self,
        ocr_engine: Any = None,
        min_confidence: float = 0.60,
        max_width: int = 960,
    ):
        self._engine = ocr_engine
        self._load_attempted = ocr_engine is not None
        self._load_error: str | None = None
        self._lock = threading.Lock()
        self.min_confidence = float(min_confidence)
        self.max_width = int(max_width)

    def _ensure_engine(self) -> Any:
        with self._lock:
            if self._engine is not None:
                return self._engine
            if self._load_attempted:
                return None
            self._load_attempted = True
            try:
                from rapidocr_onnxruntime import RapidOCR

                self._engine = RapidOCR()
                self._load_error = None
            except Exception as exc:
                self._engine = None
                self._load_error = str(exc)
            return self._engine

    def _prepare_frame(self, frame: np.ndarray) -> np.ndarray:
        height, width = frame.shape[:2]
        if width > self.max_width > 0:
            scale = self.max_width / float(width)
            new_h = max(1, int(round(height * scale)))
            return cv2.resize(frame, (self.max_width, new_h), interpolation=cv2.INTER_AREA)
        return frame

    def read_text(self, frame: np.ndarray | None) -> dict[str, Any]:
        """Extract high-confidence readable text from a BGR camera frame."""
        if frame is None or not isinstance(frame, np.ndarray) or frame.size == 0 or frame.ndim < 2:
            return {
                'ok': False,
                'texts': [],
                'summary': 'No camera frame available to read text.',
            }

        engine = self._ensure_engine()
        if engine is None:
            return {
                'ok': False,
                'texts': [],
                'summary': 'Sign reading is unavailable because RapidOCR is not installed.',
            }

        prepared = self._prepare_frame(frame)
        try:
            raw_output = engine(prepared)
        except Exception as exc:
            return {
                'ok': False,
                'texts': [],
                'summary': f'Could not read text: {exc}',
            }

        if isinstance(raw_output, tuple) and len(raw_output) >= 1:
            items = raw_output[0]
        else:
            items = raw_output

        texts: list[str] = []
        seen: set[str] = set()
        for item in items or []:
            if not isinstance(item, (list, tuple)) or len(item) < 3:
                continue
            raw_text = str(item[1] or '').strip()
            try:
                conf = float(item[2])
            except (TypeError, ValueError):
                continue
            if conf < self.min_confidence:
                continue
            cleaned = ' '.join(raw_text.split())
            alnum_count = sum(1 for ch in cleaned if ch.isalnum())
            if alnum_count < 2:
                continue
            key = cleaned.lower()
            if key not in seen:
                seen.add(key)
                texts.append(cleaned)

        if not texts:
            return {
                'ok': True,
                'texts': [],
                'summary': 'No readable text found in view.',
            }

        return {
            'ok': True,
            'texts': texts,
            'summary': f"Sign reads: {', '.join(texts)}.",
        }
