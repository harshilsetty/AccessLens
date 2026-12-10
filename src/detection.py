import logging

from ultralytics import YOLO
import torch


logger = logging.getLogger(__name__)


class YoloDetector:
    def __init__(self, weights='yolov8n.pt', imgsz=320, conf=0.25):
        self.model = YOLO(weights)
        self.imgsz = imgsz
        self.conf = conf
        self.device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
        if self.device.startswith('cuda') and hasattr(torch.backends, 'cudnn'):
            torch.backends.cudnn.benchmark = True

    def detect(self, frame):
        if frame is None:
            return []
        
        # Use conf=0.15 for YOLO internal threshold, with iou=0.5 for NMS to remove duplicates
        infer_kwargs = {
            'imgsz': self.imgsz,
            'device': self.device,
            'verbose': False,
            'conf': 0.15,
            'iou': 0.5,
        }
        if self.device.startswith('cuda'):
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
        
        if hasattr(r, 'boxes') and len(r.boxes) > 0:
            for box in r.boxes:
                xyxy = box.xyxy.cpu().numpy().astype(float).tolist()[0]
                conf = float(box.conf.item()) if hasattr(box, 'conf') else 1.0
                cls = int(box.cls.item()) if hasattr(box, 'cls') else -1
                if conf < self.conf:
                    continue
                dets.append([xyxy[0], xyxy[1], xyxy[2], xyxy[3], conf, cls])
            
        return dets
