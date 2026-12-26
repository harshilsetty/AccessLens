import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from config import (
    CLASS_PRESETS,
    DEFAULT_CONFIG_PATH,
    ENVIRONMENT_PROFILES,
    RISK_PRESETS,
    LoggingConfig,
    PipelineConfig,
    ServerConfig,
    load_config,
)
from logging_config import configure_logging


def test_load_default_yaml_config():
    cfg = load_config()
    assert cfg.pipeline.yolo_weights == 'yolov8n.pt'
    assert cfg.pipeline.imgsz == 320
    assert cfg.pipeline.precision == 'fp16'
    assert cfg.pipeline.overlay_mode == 'spatial'
    assert cfg.spatial.enable_velocity_boost is True
    assert cfg.spatial.enable_semantic_weights is True
    assert cfg.server.mjpeg_host == '127.0.0.1'


def test_load_config_yaml_and_env_overrides(tmp_path):
    custom_yaml = tmp_path / 'custom.yaml'
    custom_yaml.write_text(
        'pipeline:\n  imgsz: 416\n  conf: 0.35\n',
        encoding='utf-8',
    )
    cfg = load_config(
        config_path=custom_yaml,
        env={
            'ACCESSLENS_IMGSZ': '640',
            'ACCESSLENS_PRECISION': 'fp32',
            'ACCESSLENS_OVERLAY_MODE': 'split',
            'ACCESSLENS_API_TOKEN': 'secret-123',
            'ACCESSLENS_JSON_LOGS': 'true',
            'ACCESSLENS_OUTPUT_DIR': str(tmp_path / 'out'),
        },
    )
    assert cfg.pipeline.imgsz == 640
    assert cfg.pipeline.conf == pytest.approx(0.35)
    assert cfg.pipeline.precision == 'fp32'
    assert cfg.pipeline.overlay_mode == 'split'
    assert cfg.server.api_token == 'secret-123'
    assert cfg.logging.json_format is True


def test_invalid_config_values_are_rejected():
    with pytest.raises(ValueError):
        PipelineConfig(imgsz=32)
    with pytest.raises(ValueError):
        PipelineConfig(conf=1.2)
    with pytest.raises(ValueError):
        PipelineConfig(precision='int8')
    with pytest.raises(ValueError):
        PipelineConfig(overlay_mode='wireframe')
    with pytest.raises(ValueError):
        ServerConfig(mjpeg_port=70000)
    with pytest.raises(ValueError):
        LoggingConfig(level='VERBOSE')


def test_presets_and_logging_setup(tmp_path):
    assert 'Balanced' in RISK_PRESETS
    assert 'All Obstacles' in CLASS_PRESETS
    log_file = tmp_path / 'logs' / 'app.log'
    logger = configure_logging(
        LoggingConfig(level='DEBUG', json_format=True, log_file=str(log_file)),
        force=True,
    )
    logger.info('structured log check')
    assert log_file.is_file()
    assert 'structured log check' in log_file.read_text(encoding='utf-8')
    configure_logging(LoggingConfig(level='INFO', json_format=False, log_file=None), force=True)


def test_environment_profiles_schema_and_yaml_mirror():
    import yaml
    from audio_guidance import COOLDOWN_KEYS
    from depth import VALID_DEPTH_BACKENDS

    expected_profiles = {'Indoor Room', 'Outdoor Street', 'Crowded Hallway'}
    required_fields = {
        'yolo_weights',
        'fallback_weights',
        'imgsz',
        'conf',
        'depth_backend',
        'skip_depth',
        'risk_preset',
        'class_preset',
        'velocity_boost',
        'semantic_weights',
        'audio_cooldowns',
    }

    assert set(ENVIRONMENT_PROFILES.keys()) == expected_profiles

    for name, profile in ENVIRONMENT_PROFILES.items():
        assert required_fields.issubset(profile.keys()), f'{name} missing required fields'
        assert profile['imgsz'] >= 64
        assert 0.0 <= profile['conf'] <= 1.0
        assert profile['depth_backend'] in VALID_DEPTH_BACKENDS
        assert profile['skip_depth'] >= 1
        assert profile['risk_preset'] in RISK_PRESETS
        assert profile['class_preset'] in CLASS_PRESETS
        assert isinstance(profile['velocity_boost'], bool)
        assert isinstance(profile['semantic_weights'], bool)
        cooldowns = profile['audio_cooldowns']
        assert set(cooldowns.keys()) == set(COOLDOWN_KEYS)
        assert all(val >= 0 for val in cooldowns.values())

    yaml_data = yaml.safe_load(DEFAULT_CONFIG_PATH.read_text(encoding='utf-8'))
    assert 'profiles' in yaml_data
    assert yaml_data['profiles'] == ENVIRONMENT_PROFILES
