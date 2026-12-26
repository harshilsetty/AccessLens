from dataclasses import dataclass, field, fields
import os
from pathlib import Path
from typing import Any, Mapping, Optional, Tuple

import yaml

try:
    from .audio_guidance import AudioConfig
    from .spatial import SpatialConfig
except ImportError:
    from audio_guidance import AudioConfig
    from spatial import SpatialConfig


DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[1] / 'config' / 'default.yaml'

VALID_PRECISIONS = ('fp16', 'fp32')
VALID_OVERLAY_MODES = ('spatial', 'depth', 'split', 'minimal')
VALID_LOG_LEVELS = ('DEBUG', 'INFO', 'WARNING', 'ERROR', 'CRITICAL')

RISK_PRESETS = {
    'Conservative': (0.45, 0.75),
    'Balanced': (0.35, 0.65),
    'High Alert': (0.25, 0.52),
}

CLASS_PRESETS = {
    'All Obstacles': None,
    'Navigation Priority': (
        'person', 'bicycle', 'car', 'motorcycle', 'bus', 'truck',
        'dog', 'chair', 'couch', 'sofa', 'bed', 'table', 'dining table',
        'wardrobe', 'door', 'lamp', 'bench', 'potted plant',
        'suitcase', 'backpack', 'fire hydrant', 'stop sign',
    ),
    'People & Vehicles': (
        'person', 'bicycle', 'car', 'motorcycle', 'bus', 'truck',
    ),
}

ENVIRONMENT_PROFILES = {
    'Indoor Room': {
        'yolo_weights': 'yolov8s.pt',
        'fallback_weights': 'yolov8n.pt',
        'imgsz': 384,
        'conf': 0.25,
        'depth_backend': 'depth_anything_v2_metric',
        'skip_depth': 2,
        'risk_preset': 'Balanced',
        'class_preset': 'Navigation Priority',
        'velocity_boost': True,
        'semantic_weights': True,
        'audio_cooldowns': {
            'low_cooldown': 14.0,
            'medium_cooldown': 6.0,
            'high_cooldown': 2.0,
            'no_path_cooldown': 2.5,
            'natural_repeat_cooldown': 12.0,
            'natural_min_gap': 2.5,
        },
    },
    'Outdoor Street': {
        'yolo_weights': 'yolov8s.pt',
        'fallback_weights': 'yolov8n.pt',
        'imgsz': 416,
        'conf': 0.22,
        'depth_backend': 'midas_small',
        'skip_depth': 2,
        'risk_preset': 'High Alert',
        'class_preset': 'People & Vehicles',
        'velocity_boost': True,
        'semantic_weights': True,
        'audio_cooldowns': {
            'low_cooldown': 10.0,
            'medium_cooldown': 4.0,
            'high_cooldown': 1.2,
            'no_path_cooldown': 1.5,
            'natural_repeat_cooldown': 8.0,
            'natural_min_gap': 1.8,
        },
    },
    'Crowded Hallway': {
        'yolo_weights': 'yolov8n.pt',
        'fallback_weights': 'yolov8n.pt',
        'imgsz': 320,
        'conf': 0.28,
        'depth_backend': 'midas_small',
        'skip_depth': 3,
        'risk_preset': 'Conservative',
        'class_preset': 'Navigation Priority',
        'velocity_boost': True,
        'semantic_weights': True,
        'audio_cooldowns': {
            'low_cooldown': 16.0,
            'medium_cooldown': 7.5,
            'high_cooldown': 2.5,
            'no_path_cooldown': 3.0,
            'natural_repeat_cooldown': 14.0,
            'natural_min_gap': 3.0,
        },
    },
}


@dataclass(frozen=True)
class PipelineConfig:
    """Inference pipeline and video stream configuration."""

    yolo_weights: str = 'yolov8n.pt'
    imgsz: int = 320
    conf: float = 0.20
    iou: float = 0.50
    device: str = 'auto'
    precision: str = 'fp16'
    process_every: int = 1
    skip_depth: int = 3
    max_frame_width: int = 640
    jpeg_quality: int = 80
    overlay_mode: str = 'spatial'
    allowed_classes: Optional[Tuple[str, ...]] = None
    reconnect_attempts: int = 5
    reconnect_delay_s: float = 0.5
    use_model_cache: bool = True

    def __post_init__(self):
        if self.allowed_classes is not None and not isinstance(self.allowed_classes, tuple):
            object.__setattr__(self, 'allowed_classes', tuple(self.allowed_classes))
        if int(self.imgsz) < 64:
            raise ValueError('imgsz must be >= 64')
        if not 0.0 <= float(self.conf) <= 1.0:
            raise ValueError('conf must be in [0, 1]')
        if not 0.0 < float(self.iou) <= 1.0:
            raise ValueError('iou must be in (0, 1]')
        if self.precision not in VALID_PRECISIONS:
            raise ValueError(f'precision must be one of {VALID_PRECISIONS}')
        if int(self.process_every) < 1 or int(self.skip_depth) < 1:
            raise ValueError('process_every and skip_depth must be positive')
        if int(self.max_frame_width) < 64:
            raise ValueError('max_frame_width must be >= 64')
        if not 1 <= int(self.jpeg_quality) <= 100:
            raise ValueError('jpeg_quality must be in [1, 100]')
        if self.overlay_mode not in VALID_OVERLAY_MODES:
            raise ValueError(f'overlay_mode must be one of {VALID_OVERLAY_MODES}')
        if int(self.reconnect_attempts) < 0:
            raise ValueError('reconnect_attempts must be non-negative')
        if float(self.reconnect_delay_s) < 0.0:
            raise ValueError('reconnect_delay_s must be non-negative')


@dataclass(frozen=True)
class ServerConfig:
    """MJPEG, REST API, and Mobile Companion server configuration."""

    mjpeg_host: str = '127.0.0.1'
    mjpeg_port: int = 0
    mobile_enabled: bool = False
    mobile_host: str = '0.0.0.0'
    mobile_port: int = 8765
    api_token: Optional[str] = None

    def __post_init__(self):
        if not self.mjpeg_host or not self.mobile_host:
            raise ValueError('server host addresses cannot be empty')
        if not 0 <= int(self.mjpeg_port) <= 65535:
            raise ValueError('mjpeg_port must be in [0, 65535]')
        if not 0 <= int(self.mobile_port) <= 65535:
            raise ValueError('mobile_port must be in [0, 65535]')


@dataclass(frozen=True)
class RecordingConfig:
    """Session video and telemetry recording configuration."""

    output_dir: str = 'outputs/sessions'
    auto_record: bool = False
    codec: str = 'mp4v'

    def __post_init__(self):
        if not self.output_dir:
            raise ValueError('recording output_dir cannot be empty')
        if not self.codec:
            raise ValueError('recording codec cannot be empty')


@dataclass(frozen=True)
class LoggingConfig:
    """Application logging configuration."""

    level: str = 'INFO'
    json_format: bool = False
    log_file: Optional[str] = 'logs/accesslens.log'
    max_bytes: int = 5242880
    backup_count: int = 3

    def __post_init__(self):
        normalized = str(self.level).upper()
        object.__setattr__(self, 'level', normalized)
        if normalized not in VALID_LOG_LEVELS:
            raise ValueError(f'logging level must be one of {VALID_LOG_LEVELS}')
        if int(self.max_bytes) < 0 or int(self.backup_count) < 0:
            raise ValueError('max_bytes and backup_count must be non-negative')


@dataclass(frozen=True)
class AppConfig:
    """Top-level AccessLens configuration bundle."""

    pipeline: PipelineConfig = field(default_factory=PipelineConfig)
    spatial: SpatialConfig = field(default_factory=SpatialConfig)
    audio: AudioConfig = field(default_factory=AudioConfig)
    server: ServerConfig = field(default_factory=ServerConfig)
    recording: RecordingConfig = field(default_factory=RecordingConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)


def _parse_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in ('1', 'true', 'yes', 'on'):
        return True
    if text in ('0', 'false', 'no', 'off', ''):
        return False
    raise ValueError(f'Invalid boolean value: {value!r}')


def _read_yaml_file(path: Path) -> dict:
    raw = yaml.safe_load(path.read_text(encoding='utf-8')) or {}
    if not isinstance(raw, Mapping):
        raise ValueError(f'Configuration root in {path} must be a mapping')
    return {str(k): dict(v) for k, v in raw.items() if isinstance(v, Mapping)}


def _merge_sections(base: dict, override: Mapping[str, Any]) -> dict:
    merged = {k: dict(v) for k, v in base.items()}
    for section, values in override.items():
        if isinstance(values, Mapping):
            target = merged.setdefault(section, {})
            target.update(values)
    return merged


def _build_section(cls, values: Mapping[str, Any]):
    valid_names = {f.name for f in fields(cls)}
    filtered = {k: v for k, v in values.items() if k in valid_names}
    return cls(**filtered)


def load_config(
    config_path: Optional[os.PathLike | str] = None,
    env: Optional[Mapping[str, str]] = None,
) -> AppConfig:
    """Load configuration from default YAML, optional override YAML, and env vars."""
    data: dict = {}
    if DEFAULT_CONFIG_PATH.is_file():
        data = _read_yaml_file(DEFAULT_CONFIG_PATH)

    if config_path is not None:
        override_path = Path(config_path)
        if not override_path.is_file():
            raise FileNotFoundError(f'Config file not found: {override_path}')
        data = _merge_sections(data, _read_yaml_file(override_path))

    env_map = os.environ if env is None else env
    env_overrides = {
        'pipeline': {},
        'server': {},
        'logging': {},
        'recording': {},
    }
    if env_map.get('ACCESSLENS_YOLO_WEIGHTS'):
        env_overrides['pipeline']['yolo_weights'] = env_map['ACCESSLENS_YOLO_WEIGHTS']
    if env_map.get('ACCESSLENS_IMGSZ'):
        env_overrides['pipeline']['imgsz'] = int(env_map['ACCESSLENS_IMGSZ'])
    if env_map.get('ACCESSLENS_CONF'):
        env_overrides['pipeline']['conf'] = float(env_map['ACCESSLENS_CONF'])
    if env_map.get('ACCESSLENS_DEVICE'):
        env_overrides['pipeline']['device'] = env_map['ACCESSLENS_DEVICE']
    if env_map.get('ACCESSLENS_PRECISION'):
        env_overrides['pipeline']['precision'] = env_map['ACCESSLENS_PRECISION'].lower()
    if env_map.get('ACCESSLENS_OVERLAY_MODE'):
        env_overrides['pipeline']['overlay_mode'] = env_map['ACCESSLENS_OVERLAY_MODE'].lower()
    if env_map.get('ACCESSLENS_MJPEG_HOST'):
        env_overrides['server']['mjpeg_host'] = env_map['ACCESSLENS_MJPEG_HOST']
    if env_map.get('ACCESSLENS_MJPEG_PORT'):
        env_overrides['server']['mjpeg_port'] = int(env_map['ACCESSLENS_MJPEG_PORT'])
    if 'ACCESSLENS_API_TOKEN' in env_map:
        token = env_map['ACCESSLENS_API_TOKEN'].strip()
        env_overrides['server']['api_token'] = token or None
    if env_map.get('ACCESSLENS_LOG_LEVEL'):
        env_overrides['logging']['level'] = env_map['ACCESSLENS_LOG_LEVEL'].upper()
    if env_map.get('ACCESSLENS_JSON_LOGS'):
        env_overrides['logging']['json_format'] = _parse_bool(env_map['ACCESSLENS_JSON_LOGS'])
    if env_map.get('ACCESSLENS_OUTPUT_DIR'):
        env_overrides['recording']['output_dir'] = env_map['ACCESSLENS_OUTPUT_DIR']

    data = _merge_sections(data, env_overrides)

    return AppConfig(
        pipeline=_build_section(PipelineConfig, data.get('pipeline', {})),
        spatial=_build_section(SpatialConfig, data.get('spatial', {})),
        audio=_build_section(AudioConfig, data.get('audio', {})),
        server=_build_section(ServerConfig, data.get('server', {})),
        recording=_build_section(RecordingConfig, data.get('recording', {})),
        logging=_build_section(LoggingConfig, data.get('logging', {})),
    )
