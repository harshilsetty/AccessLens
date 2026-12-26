import logging
import sys
import threading

try:
    from .depth import DepthEstimator
    from .detection import YoloDetector
except ImportError:
    from depth import DepthEstimator
    from detection import YoloDetector


logger = logging.getLogger(__name__)


class ModelCache:
    """Thread-safe GPU/CPU model cache preventing reload stalls between runs."""

    def __init__(self, detector_factory=None, depth_factory=None):
        self._detector_factory = detector_factory or YoloDetector
        self._depth_factory = depth_factory or DepthEstimator
        self._lock = threading.RLock()
        self._detectors = {}
        self._depths = {}
        self._hits = 0
        self._misses = 0

    def get_detector(
        self,
        weights='yolov8n.pt',
        imgsz=320,
        conf=0.20,
        device='auto',
        precision='fp16',
        allowed_classes=None,
        warmup=True,
    ):
        key = (str(weights), int(imgsz), str(device or 'auto'), str(precision or 'fp16').lower())
        with self._lock:
            detector = self._detectors.get(key)
            if detector is not None:
                self._hits += 1
                if hasattr(detector, 'set_conf'):
                    detector.set_conf(conf)
                else:
                    detector.conf = float(conf)
                if hasattr(detector, 'set_allowed_classes'):
                    detector.set_allowed_classes(allowed_classes)
                return detector

            self._misses += 1
            logger.info('Loading YOLOv8 detector for cache key %s', key)
            detector = self._detector_factory(
                weights=weights,
                imgsz=int(imgsz),
                conf=float(conf),
                device=device,
                precision=precision,
                allowed_classes=allowed_classes,
                warmup=warmup,
            )
            self._detectors[key] = detector
            return detector

    def get_depth_estimator(self, device=None, backend='midas_small'):
        key = (str(device or 'auto'), str(backend or 'midas_small').lower())
        with self._lock:
            estimator = self._depths.get(key)
            if estimator is not None:
                self._hits += 1
                return estimator

            self._misses += 1
            logger.info('Loading depth estimator for cache key %s', key)
            dev_arg = device if device not in (None, 'auto') else None
            if self._depth_factory is DepthEstimator:
                estimator = self._depth_factory(device=dev_arg, backend=key[1])
            else:
                estimator = self._depth_factory(device=dev_arg)
            if hasattr(estimator, 'warmup'):
                estimator.warmup()
            self._depths[key] = estimator
            return estimator

    def clear(self) -> None:
        with self._lock:
            self._detectors.clear()
            self._depths.clear()
        torch_mod = sys.modules.get('torch')
        if torch_mod is not None:
            try:
                if torch_mod.cuda.is_available():
                    torch_mod.cuda.empty_cache()
            except Exception:
                pass

    def stats(self) -> dict:
        with self._lock:
            return {
                'detectors_cached': len(self._detectors),
                'depths_cached': len(self._depths),
                'detector_keys': [list(k) for k in self._detectors.keys()],
                'depth_keys': [list(k) for k in self._depths.keys()],
                'hits': self._hits,
                'misses': self._misses,
            }


default_model_cache = ModelCache()
