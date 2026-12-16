import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from telemetry import RuntimeTelemetry


def test_telemetry_stage_stats_and_counters():
    tel = RuntimeTelemetry()
    for val in (10.0, 12.0, 14.0, 20.0, 100.0):
        tel.record_stage('detection', val)
    tel.record_frame(total_ms=22.0, fps=45.4, object_count=3, high_risk=True)
    tel.record_drop()
    tel.record_reconnect()

    snap = tel.to_dict(include_system=True)
    assert snap['frames_processed'] == 1
    assert snap['frames_dropped'] == 1
    assert snap['reconnects'] == 1
    assert snap['objects_detected'] == 3
    assert snap['high_risk_alerts'] == 1
    assert snap['fps_history'] == [45.4]
    assert snap['stages']['detection']['count'] == 5
    assert snap['stages']['detection']['mean_ms'] == 31.2
    assert snap['stages']['detection']['p95_ms'] >= 20.0
    assert snap['system']['rss_mb'] >= 0.0


def test_telemetry_prometheus_exposition():
    tel = RuntimeTelemetry()
    tel.record_stage('spatial', 0.8)
    tel.record_frame(total_ms=20.0, fps=50.0, object_count=2, high_risk=False)

    prom = tel.to_prometheus()
    assert '# HELP accesslens_frames_processed_total' in prom
    assert '# TYPE accesslens_fps gauge' in prom
    assert 'accesslens_frames_processed_total 1' in prom
    assert 'accesslens_stage_latency_ms{stage="spatial",stat="mean"} 0.8' in prom
