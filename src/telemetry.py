from collections import deque
from datetime import datetime, timezone
import sys
import threading
import time
from typing import Dict, Optional

import psutil


STAGES = (
    'capture',
    'detection',
    'depth',
    'tracking',
    'spatial',
    'overlay',
    'encode',
    'total',
)


class RuntimeTelemetry:
    """Thread-safe rolling latency, hardware, and Prometheus telemetry tracker."""

    def __init__(self, latency_window: int = 120, fps_window: int = 90):
        self._lock = threading.RLock()
        self._latency_samples: Dict[str, deque] = {
            stage: deque(maxlen=latency_window) for stage in STAGES
        }
        self._fps_history: deque = deque(maxlen=fps_window)
        self.frames_processed = 0
        self.frames_dropped = 0
        self.reconnects = 0
        self.objects_detected = 0
        self.high_risk_alerts = 0
        self.started_monotonic = time.monotonic()
        self.started_at = datetime.now(timezone.utc).isoformat(timespec='seconds')

    def record_stage(self, stage: str, ms: float) -> None:
        val = max(0.0, float(ms))
        with self._lock:
            if stage not in self._latency_samples:
                self._latency_samples[stage] = deque(maxlen=120)
            self._latency_samples[stage].append(val)

    def record_frame(
        self,
        total_ms: float,
        fps: float,
        object_count: int = 0,
        high_risk: bool = False,
    ) -> None:
        with self._lock:
            self.frames_processed += 1
            self.objects_detected += max(0, int(object_count))
            if high_risk:
                self.high_risk_alerts += 1
            self._latency_samples['total'].append(max(0.0, float(total_ms)))
            self._fps_history.append(round(max(0.0, float(fps)), 2))

    def record_drop(self) -> None:
        with self._lock:
            self.frames_dropped += 1

    def record_reconnect(self) -> None:
        with self._lock:
            self.reconnects += 1

    def stage_summary(self) -> dict:
        with self._lock:
            summary = {}
            for stage, samples in self._latency_samples.items():
                if not samples:
                    summary[stage] = {'mean_ms': 0.0, 'p95_ms': 0.0, 'count': 0}
                    continue
                ordered = sorted(samples)
                count = len(ordered)
                mean_ms = sum(ordered) / count
                p95_idx = min(count - 1, max(0, int(round(0.95 * (count - 1)))))
                summary[stage] = {
                    'mean_ms': round(mean_ms, 2),
                    'p95_ms': round(ordered[p95_idx], 2),
                    'count': count,
                }
            return summary

    def get_system_metrics(self) -> dict:
        metrics: Dict[str, Optional[float]] = {
            'cpu_percent': 0.0,
            'rss_mb': 0.0,
            'gpu_vram_allocated_mb': None,
            'gpu_vram_reserved_mb': None,
            'gpu_util_percent': None,
            'gpu_temp_c': None,
        }
        try:
            proc = psutil.Process()
            metrics['cpu_percent'] = round(float(psutil.cpu_percent(interval=None)), 1)
            metrics['rss_mb'] = round(proc.memory_info().rss / (1024 * 1024), 1)
        except Exception:
            pass

        torch_mod = sys.modules.get('torch')
        if torch_mod is not None:
            try:
                if torch_mod.cuda.is_available():
                    metrics['gpu_vram_allocated_mb'] = round(
                        torch_mod.cuda.memory_allocated(0) / (1024 * 1024), 1
                    )
                    metrics['gpu_vram_reserved_mb'] = round(
                        torch_mod.cuda.memory_reserved(0) / (1024 * 1024), 1
                    )
            except Exception:
                pass

        pynvml = sys.modules.get('pynvml')
        if pynvml is None and torch_mod is not None:
            try:
                import pynvml as _pynvml
                pynvml = _pynvml
            except Exception:
                pynvml = None

        if pynvml is not None:
            initialized = False
            try:
                pynvml.nvmlInit()
                initialized = True
                handle = pynvml.nvmlDeviceGetHandleByIndex(0)
                util = pynvml.nvmlDeviceGetUtilizationRates(handle)
                temp = pynvml.nvmlDeviceGetTemperature(
                    handle, pynvml.NVML_TEMPERATURE_GPU
                )
                metrics['gpu_util_percent'] = float(util.gpu)
                metrics['gpu_temp_c'] = float(temp)
            except Exception:
                pass
            finally:
                if initialized:
                    try:
                        pynvml.nvmlShutdown()
                    except Exception:
                        pass

        return metrics

    def to_dict(self, include_system: bool = True) -> dict:
        with self._lock:
            fps_hist = list(self._fps_history)
            current_fps = fps_hist[-1] if fps_hist else 0.0
            payload = {
                'started_at': self.started_at,
                'uptime_seconds': round(max(0.0, time.monotonic() - self.started_monotonic), 2),
                'frames_processed': self.frames_processed,
                'frames_dropped': self.frames_dropped,
                'reconnects': self.reconnects,
                'objects_detected': self.objects_detected,
                'high_risk_alerts': self.high_risk_alerts,
                'current_fps': current_fps,
                'fps_history': fps_hist,
                'stages': self.stage_summary(),
            }
        if include_system:
            payload['system'] = self.get_system_metrics()
        return payload

    def to_prometheus(self) -> str:
        snap = self.to_dict(include_system=True)
        sys_metrics = snap.get('system', {})
        lines = [
            '# HELP accesslens_frames_processed_total Total frames processed by runtime.',
            '# TYPE accesslens_frames_processed_total counter',
            f'accesslens_frames_processed_total {snap["frames_processed"]}',
            '# HELP accesslens_frames_dropped_total Total frames dropped or skipped.',
            '# TYPE accesslens_frames_dropped_total counter',
            f'accesslens_frames_dropped_total {snap["frames_dropped"]}',
            '# HELP accesslens_reconnects_total Total live-stream reconnect attempts.',
            '# TYPE accesslens_reconnects_total counter',
            f'accesslens_reconnects_total {snap["reconnects"]}',
            '# HELP accesslens_objects_detected_total Cumulative detected objects across frames.',
            '# TYPE accesslens_objects_detected_total counter',
            f'accesslens_objects_detected_total {snap["objects_detected"]}',
            '# HELP accesslens_high_risk_alerts_total Frames containing high-risk obstacles.',
            '# TYPE accesslens_high_risk_alerts_total counter',
            f'accesslens_high_risk_alerts_total {snap["high_risk_alerts"]}',
            '# HELP accesslens_fps Current smoothed frames per second.',
            '# TYPE accesslens_fps gauge',
            f'accesslens_fps {snap["current_fps"]}',
            '# HELP accesslens_uptime_seconds Runtime uptime in seconds.',
            '# TYPE accesslens_uptime_seconds gauge',
            f'accesslens_uptime_seconds {snap["uptime_seconds"]}',
            '# HELP accesslens_stage_latency_ms Stage latency statistics in milliseconds.',
            '# TYPE accesslens_stage_latency_ms gauge',
        ]
        for stage, stats in snap['stages'].items():
            lines.append(
                f'accesslens_stage_latency_ms{{stage="{stage}",stat="mean"}} {stats["mean_ms"]}'
            )
            lines.append(
                f'accesslens_stage_latency_ms{{stage="{stage}",stat="p95"}} {stats["p95_ms"]}'
            )
        if sys_metrics.get('rss_mb') is not None:
            lines.extend([
                '# HELP accesslens_process_rss_mb Process resident set size in megabytes.',
                '# TYPE accesslens_process_rss_mb gauge',
                f'accesslens_process_rss_mb {sys_metrics["rss_mb"]}',
            ])
        if sys_metrics.get('gpu_vram_allocated_mb') is not None:
            lines.extend([
                '# HELP accesslens_gpu_vram_allocated_mb Allocated CUDA VRAM in megabytes.',
                '# TYPE accesslens_gpu_vram_allocated_mb gauge',
                f'accesslens_gpu_vram_allocated_mb {sys_metrics["gpu_vram_allocated_mb"]}',
            ])
        return '\n'.join(lines) + '\n'
