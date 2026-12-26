import hashlib
import logging
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import torch


logger = logging.getLogger(__name__)

VALID_DEPTH_BACKENDS = ('midas_small', 'depth_anything_v2_metric')
DEPTH_ANYTHING_METRIC_MODEL_ID = 'depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf'

MIDAS_REPOSITORY = 'https://github.com/isl-org/MiDaS.git'
MIDAS_REVISION = '454597711a62eabcbf7d1e89f3fb9f569051ac9b'
EFFICIENTNET_REPOSITORY = 'https://github.com/rwightman/gen-efficientnet-pytorch.git'
EFFICIENTNET_REVISION = '771ce082b2ce6d033f55b3d47c1f77389ad3c180'
MIDAS_CHECKPOINT_URL = (
    'https://github.com/isl-org/MiDaS/releases/download/v2_1/'
    'midas_v21_small_256.pt'
)
MIDAS_CHECKPOINT_SHA256 = (
    '70d6b9c891758c67f974a6097fb0c608c7ee67fb81ac3e5588847d5596d56fca'
)


def _ensure_checkout(repository, revision, destination):
    destination = Path(destination)
    if destination.exists():
        if not (destination / '.git').is_dir():
            raise RuntimeError(
                f'Model source path exists but is not a Git checkout: {destination}'
            )
        current_revision = subprocess.run(
            ['git', '-C', str(destination), 'rev-parse', 'HEAD'],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        if current_revision != revision:
            raise RuntimeError(
                f'Unexpected model source revision in {destination}: '
                f'{current_revision}; expected {revision}'
            )
        return destination

    destination.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ['git', 'clone', '--quiet', repository, str(destination)],
        check=True,
        capture_output=True,
        text=True,
    )
    subprocess.run(
        ['git', '-C', str(destination), 'checkout', '--quiet', '--detach', revision],
        check=True,
        capture_output=True,
        text=True,
    )
    return destination


def colorize_depth(depth_map, colormap=cv2.COLORMAP_INFERNO, is_metric=False):
    """Convert a 2D depth map into a false-color BGR visualization (brighter = closer)."""
    if depth_map is None:
        return None
    arr = np.asarray(depth_map, dtype=np.float32)
    if arr.ndim != 2 or arr.size == 0:
        return None
    valid = np.isfinite(arr) & (arr > 0)
    if not valid.any():
        return np.zeros((arr.shape[0], arr.shape[1], 3), dtype=np.uint8)
    vis_arr = (1.0 / np.clip(arr, 0.1, 20.0)) if is_metric else arr
    valid_vals = vis_arr[valid]
    lo = float(np.percentile(valid_vals, 2))
    hi = float(np.percentile(valid_vals, 98))
    if hi <= lo:
        norm = np.full(arr.shape, 128, dtype=np.uint8)
        norm[~valid] = 0
    else:
        scaled = np.clip((vis_arr - lo) / (hi - lo), 0.0, 1.0)
        scaled[~valid] = 0.0
        norm = (scaled * 255.0).astype(np.uint8)
    colored = cv2.applyColorMap(norm, colormap)
    colored[~valid] = 0
    return colored


class DepthEstimator:
    """Monocular depth estimator supporting MiDaS Small (relative) and Depth Anything V2 Metric (metres)."""

    def __init__(self, device=None, backend='midas_small', model_id=None):
        self.backend = str(backend or 'midas_small').lower()
        if self.backend not in VALID_DEPTH_BACKENDS:
            raise ValueError(f'backend must be one of {VALID_DEPTH_BACKENDS}')
        self.is_metric = self.backend == 'depth_anything_v2_metric'
        self.device = torch.device(
            device or ('cuda:0' if torch.cuda.is_available() else 'cpu')
        )
        if self.device.type == 'cuda' and hasattr(torch.backends, 'cudnn'):
            torch.backends.cudnn.benchmark = True

        self._hf_processor = None
        self._hf_model = None
        self.midas = None
        self.transforms = None

        if self.backend == 'depth_anything_v2_metric':
            self._init_depth_anything_v2(model_id or DEPTH_ANYTHING_METRIC_MODEL_ID)
        else:
            self._init_midas_small()

    def _init_depth_anything_v2(self, model_id: str):
        try:
            from transformers import AutoImageProcessor, AutoModelForDepthEstimation

            self._hf_processor = AutoImageProcessor.from_pretrained(model_id)
            model = AutoModelForDepthEstimation.from_pretrained(model_id)
            try:
                self._hf_model = model.to(self.device).eval()
            except RuntimeError as exc:
                if self.device.type != 'cuda':
                    raise
                logger.warning('Depth Anything V2 CUDA init failed; retrying on CPU: %s', exc)
                self.device = torch.device('cpu')
                self._hf_model = model.to(self.device).eval()
        except Exception as exc:
            raise RuntimeError(
                f'Unable to load Depth Anything V2 Metric model {model_id}: {exc}'
            ) from exc

    def _init_midas_small(self):
        project_root = Path(__file__).resolve().parents[1]
        cache_root = project_root / '.cache'
        hub_dir = cache_root / 'torch' / 'hub'
        checkpoints_dir = hub_dir / 'checkpoints'
        midas_source = cache_root / 'MiDaS'
        efficientnet_source = (
            hub_dir / 'rwightman_gen-efficientnet-pytorch_master'
        )
        try:
            _ensure_checkout(MIDAS_REPOSITORY, MIDAS_REVISION, midas_source)
            _ensure_checkout(
                EFFICIENTNET_REPOSITORY,
                EFFICIENTNET_REVISION,
                efficientnet_source,
            )
            torch.hub.set_dir(str(hub_dir))
            if str(midas_source) not in sys.path:
                sys.path.append(str(midas_source))

            from midas.midas_net_custom import MidasNet_small

            torch.hub.load_state_dict_from_url(
                MIDAS_CHECKPOINT_URL,
                map_location='cpu',
                model_dir=str(checkpoints_dir),
                progress=True,
                check_hash=False,
            )
            checkpoint_path = checkpoints_dir / 'midas_v21_small_256.pt'
            if not checkpoint_path.is_file():
                raise RuntimeError(
                    f'MiDaS checkpoint was not saved to {checkpoint_path}'
                )
            digest = hashlib.sha256()
            with checkpoint_path.open('rb') as checkpoint_file:
                for chunk in iter(lambda: checkpoint_file.read(1024 * 1024), b''):
                    digest.update(chunk)
            if digest.hexdigest() != MIDAS_CHECKPOINT_SHA256:
                raise RuntimeError(
                    f'MiDaS checkpoint SHA-256 mismatch: {digest.hexdigest()}'
                )

            model = MidasNet_small(
                str(checkpoint_path),
                features=64,
                backbone='efficientnet_lite3',
                exportable=True,
                non_negative=True,
                blocks={'expand': True},
            )
            try:
                self.midas = model.to(self.device).eval()
            except RuntimeError as exc:
                if self.device.type != 'cuda':
                    raise
                logger.warning('MiDaS CUDA initialization failed; retrying on CPU: %s', exc)
                self.device = torch.device('cpu')
                self.midas = model.to(self.device).eval()
            transforms = torch.hub.load(
                str(midas_source),
                'transforms',
                source='local',
                verbose=False,
            )
            self.transforms = transforms.small_transform
        except Exception as exc:
            raise RuntimeError(
                'Unable to load MiDaS Small from pinned upstream revision '
                f'{MIDAS_REVISION}: {exc}'
            ) from exc

    def warmup(self):
        """Run one dummy inference pass so CUDA/cuDNN kernels compile before frame 1."""
        if self.device.type != 'cuda':
            return
        try:
            self.estimate(np.zeros((256, 256, 3), dtype=np.uint8), [])
        except Exception as exc:
            logger.debug('Depth warmup skipped: %s', exc)

    def _estimate_depth_anything_v2(self, image_rgb):
        inputs = self._hf_processor(images=image_rgb, return_tensors='pt')
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        def infer():
            with torch.inference_mode(), torch.amp.autocast(
                'cuda', enabled=(self.device.type == 'cuda')
            ):
                outputs = self._hf_model(**inputs)
                predicted = outputs.predicted_depth
                return torch.nn.functional.interpolate(
                    predicted.unsqueeze(1).float(),
                    size=image_rgb.shape[:2],
                    mode='bicubic',
                    align_corners=False,
                )[0, 0].cpu().numpy()

        try:
            return infer()
        except RuntimeError as exc:
            if self.device.type != 'cuda':
                raise
            logger.warning('Depth Anything V2 CUDA inference failed; retrying on CPU: %s', exc)
            self.device = torch.device('cpu')
            self._hf_model.to(self.device)
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            return infer()

    def estimate(self, frame, bboxes):
        if frame is None or frame.ndim != 3:
            raise ValueError('frame must be a non-empty BGR image')

        image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        if getattr(self, 'backend', 'midas_small') == 'depth_anything_v2_metric':
            prediction = self._estimate_depth_anything_v2(image)
        else:
            model_input = self.transforms(image).to(self.device)
            if model_input.ndim != 4 or model_input.shape[0] != 1:
                raise RuntimeError(
                    f'Unexpected MiDaS transform shape {tuple(model_input.shape)}'
                )

            def infer():
                with torch.inference_mode(), torch.amp.autocast(
                    'cuda', enabled=(self.device.type == 'cuda')
                ):
                    output = self.midas(model_input)
                    return torch.nn.functional.interpolate(
                        output.unsqueeze(1).float(),
                        size=image.shape[:2],
                        mode='bicubic',
                        align_corners=False,
                    )[0, 0].cpu().numpy()

            try:
                prediction = infer()
            except RuntimeError as exc:
                if self.device.type != 'cuda':
                    raise
                logger.warning('MiDaS CUDA inference failed; retrying on CPU: %s', exc)
                self.device = torch.device('cpu')
                self.midas.to(self.device)
                model_input = model_input.to(self.device)
                prediction = infer()

        if prediction.shape != image.shape[:2]:
            raise RuntimeError(
                f'Unexpected depth output shape {prediction.shape}; '
                f'expected {image.shape[:2]}'
            )
        if not np.isfinite(prediction).all():
            raise RuntimeError('Depth model returned non-finite values')

        if not bboxes:
            return prediction.astype(np.float32, copy=False)

        height, width = image.shape[:2]
        depths = []
        for box in bboxes:
            x1, y1, x2, y2 = map(int, box)
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(width, x2), min(height, y2)
            crop = prediction[y1:y2, x1:x2]
            if crop.size == 0:
                raise ValueError(f'bbox does not overlap the frame: {box}')
            depths.append(float(np.median(crop)))
        return depths
