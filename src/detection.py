import logging
import threading
from typing import Iterable, Optional, Set

import numpy as np
from ultralytics import YOLO
import torch


logger = logging.getLogger(__name__)


class YoloDetector:
    """Thread-safe YOLOv8 object detector with FP16 CUDA acceleration and filtering."""

    def __init__(
        self,
        weights='yolov8n.pt',
        imgsz=320,
        conf=0.25,
        iou=0.5,
        device='auto',
        precision='fp16',
        allowed_classes: Optional[Iterable] = None,
        warmup: bool = False,
    ):
        self.weights = weights
        self.model = YOLO(weights)
        self.imgsz = int(imgsz)
        self.conf = float(conf)
        self.iou = float(iou)
        self.precision = str(precision).lower() if precision else 'fp16'
        if self.precision not in ('fp16', 'fp32'):
            self.precision = 'fp16'

        if device in (None, 'auto'):
            self.device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
        else:
            self.device = str(device)
            if self.device.startswith('cuda') and not torch.cuda.is_available():
                logger.warning('Requested CUDA device %s is unavailable; using cpu', self.device)
                self.device = 'cpu'

        if self.device.startswith('cuda') and hasattr(torch.backends, 'cudnn'):
            torch.backends.cudnn.benchmark = True

        self._lock = threading.RLock()
        self._allowed_class_ids: Optional[Set[int]] = None
        self._allowed_class_names: Optional[Set[str]] = None
        self.set_allowed_classes(allowed_classes)

        if warmup and self.device.startswith('cuda'):
            self.warmup()

    def set_conf(self, conf: float) -> None:
        val = float(conf)
        if not 0.0 <= val <= 1.0:
            raise ValueError('conf must be in [0, 1]')
        with self._lock:
            self.conf = val

    def set_allowed_classes(self, classes: Optional[Iterable]) -> None:
        with self._lock:
            if classes is None:
                self._allowed_class_ids = None
                self._allowed_class_names = None
                return

            names = getattr(self.model, 'names', None)
            name_to_id = {}
            if isinstance(names, dict):
                name_to_id = {str(v).lower(): int(k) for k, v in names.items()}
            elif isinstance(names, (list, tuple)):
                name_to_id = {str(v).lower(): int(k) for k, v in enumerate(names)}

            ids: Set[int] = set()
            unresolved_names: Set[str] = set()
            for item in classes:
                if isinstance(item, int) and not isinstance(item, bool):
                    ids.add(int(item))
                else:
                    key = str(item).strip().lower()
                    if not key:
                        continue
                    if key.isdigit():
                        ids.add(int(key))
                    elif key in name_to_id:
                        ids.add(name_to_id[key])
                    else:
                        unresolved_names.add(key)

            self._allowed_class_ids = ids
            self._allowed_class_names = unresolved_names or None

    def warmup(self) -> None:
        dummy = np.zeros((self.imgsz, self.imgsz, 3), dtype=np.uint8)
        try:
            self.detect(dummy)
        except Exception as exc:
            logger.debug('Detector warmup skipped: %s', exc)

    def _class_allowed(self, cls_id: int, names) -> bool:
        if self._allowed_class_ids is None and self._allowed_class_names is None:
            return True
        if self._allowed_class_ids is not None and cls_id in self._allowed_class_ids:
            return True
        if self._allowed_class_names is not None and names is not None:
            label = None
            if isinstance(names, dict):
                label = names.get(cls_id)
            elif 0 <= cls_id < len(names):
                label = names[cls_id]
            if label is not None and str(label).lower() in self._allowed_class_names:
                return True
        return False

    def detect(self, frame):
        if frame is None:
            return []

        with self._lock:
            conf_thresh = self.conf
            allowed_ids = self._allowed_class_ids
            allowed_names = self._allowed_class_names
            infer_kwargs = {
                'imgsz': self.imgsz,
                'device': self.device,
                'verbose': False,
                'conf': 0.15,
                'iou': self.iou,
            }
            if self.device.startswith('cuda') and self.precision == 'fp16':
                infer_kwargs['quantize'] = 'fp16'

            try:
                results = self.model(frame, **infer_kwargs)
            except RuntimeError as exc:
                if not self.device.startswith('cuda'):
                    raise
                logger.warning('YOLO CUDA inference failed; retrying on CPU: %s', exc)
                self.device = 'cpu'
                infer_kwargs['device'] = self.device
                infer_kwargs.pop('quantize', None)
                results = self.model(frame, **infer_kwargs)

        r = results[0]
        dets = []
        model_names = getattr(self.model, 'names', None)

        if hasattr(r, 'boxes') and r.boxes is not None and len(r.boxes) > 0:
            boxes_obj = r.boxes
            if (
                hasattr(boxes_obj, 'xyxy')
                and hasattr(boxes_obj, 'conf')
                and hasattr(boxes_obj, 'cls')
                and hasattr(boxes_obj.xyxy, 'cpu')
            ):
                xyxy_arr = boxes_obj.xyxy.cpu().numpy().astype(float)
                conf_arr = boxes_obj.conf.cpu().numpy().astype(float)
                cls_arr = boxes_obj.cls.cpu().numpy().astype(int)
                for coords, score, cls_id in zip(xyxy_arr, conf_arr, cls_arr):
                    c = float(score)
                    cid = int(cls_id)
                    if c < conf_thresh:
                        continue
                    if (allowed_ids is not None or allowed_names is not None) and not self._class_allowed(cid, model_names):
                        continue
                    dets.append([float(coords[0]), float(coords[1]), float(coords[2]), float(coords[3]), c, cid])
            else:
                for box in boxes_obj:
                    xyxy = box.xyxy.cpu().numpy().astype(float).tolist()[0]
                    c = float(box.conf.item()) if hasattr(box, 'conf') else 1.0
                    cid = int(box.cls.item()) if hasattr(box, 'cls') else -1
                    if c < conf_thresh:
                        continue
                    if (allowed_ids is not None or allowed_names is not None) and not self._class_allowed(cid, model_names):
                        continue
                    dets.append([xyxy[0], xyxy[1], xyxy[2], xyxy[3], c, cid])

        return dets
