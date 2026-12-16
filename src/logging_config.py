from datetime import datetime, timezone
import json
import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any, Mapping, Optional

try:
    from .config import LoggingConfig
except ImportError:
    from config import LoggingConfig


_CONFIGURED = False


class JsonFormatter(logging.Formatter):
    """Structured single-line JSON log formatter."""

    def format(self, record: logging.LogRecord) -> str:
        payload = {
            'timestamp': datetime.fromtimestamp(record.created, tz=timezone.utc).isoformat(timespec='milliseconds'),
            'level': record.levelname,
            'logger': record.name,
            'message': record.getMessage(),
        }
        if record.exc_info:
            payload['exception'] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False)


def _coerce_config(config: Optional[LoggingConfig | Mapping[str, Any]]) -> LoggingConfig:
    if config is None:
        return LoggingConfig()
    if isinstance(config, LoggingConfig):
        return config
    return LoggingConfig(**dict(config))


def configure_logging(
    config: Optional[LoggingConfig | Mapping[str, Any]] = None,
    force: bool = False,
) -> logging.Logger:
    """Configure console and optional rotating file handlers idempotently."""
    global _CONFIGURED
    if _CONFIGURED and not force:
        return logging.getLogger('accesslens')

    cfg = _coerce_config(config)
    root = logging.getLogger()
    level = getattr(logging, cfg.level, logging.INFO)

    if force:
        for handler in list(root.handlers):
            if getattr(handler, '_accesslens_handler', False):
                root.removeHandler(handler)
                try:
                    handler.close()
                except Exception:
                    pass

    existing_accesslens = any(
        getattr(handler, '_accesslens_handler', False) for handler in root.handlers
    )
    if not existing_accesslens:
        formatter: logging.Formatter
        if cfg.json_format:
            formatter = JsonFormatter()
        else:
            formatter = logging.Formatter(
                '%(asctime)s | %(levelname)-8s | %(name)s | %(message)s',
                datefmt='%Y-%m-%d %H:%M:%S',
            )

        stream_handler = logging.StreamHandler()
        stream_handler.setLevel(level)
        stream_handler.setFormatter(formatter)
        stream_handler._accesslens_handler = True  # type: ignore[attr-defined]
        root.addHandler(stream_handler)

        if cfg.log_file:
            log_path = Path(cfg.log_file)
            log_path.parent.mkdir(parents=True, exist_ok=True)
            file_handler = RotatingFileHandler(
                log_path,
                maxBytes=int(cfg.max_bytes),
                backupCount=int(cfg.backup_count),
                encoding='utf-8',
            )
            file_handler.setLevel(level)
            file_handler.setFormatter(formatter)
            file_handler._accesslens_handler = True  # type: ignore[attr-defined]
            root.addHandler(file_handler)

    if root.level == logging.NOTSET or root.level > level or force:
        root.setLevel(level)

    _CONFIGURED = True
    return logging.getLogger('accesslens')
