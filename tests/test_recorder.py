import json
from pathlib import Path
import sys

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from recorder import SessionRecorder, save_snapshot_bytes, save_snapshot_file


def test_session_recorder_writes_video_events_and_summary(tmp_path):
    rec = SessionRecorder(base_dir=tmp_path, fps=20.0)
    session_dir = rec.start()
    assert rec.status()['active'] is True

    frame_small = np.full((120, 160, 3), 64, dtype=np.uint8)
    frame_split = np.full((120, 320, 3), 90, dtype=np.uint8)
    assert rec.write_frame(frame_small)
    assert rec.write_frame(frame_split)  # Tests resize guard when switching overlay mid-recording
    assert rec.write_event({'object': 'person', 'risk': 'HIGH', 'alert': 'Obstacle ahead'})

    summary = rec.stop()
    assert rec.status()['active'] is False
    assert summary['frames_recorded'] == 2
    assert summary['events_recorded'] == 1
    assert summary['alerts_recorded'] == 1
    assert summary['class_counts']['person'] == 1

    video_path = Path(summary['video_path'])
    assert video_path.is_file()
    cap = cv2.VideoCapture(str(video_path))
    assert cap.isOpened()
    read_frames = 0
    while cap.read()[0]:
        read_frames += 1
    cap.release()
    assert read_frames == 2

    events_lines = (session_dir / 'events.jsonl').read_text(encoding='utf-8').strip().splitlines()
    assert len(events_lines) == 1
    assert json.loads(events_lines[0])['object'] == 'person'
    assert (session_dir / 'summary.json').is_file()


def test_snapshot_helpers(tmp_path):
    frame = np.zeros((64, 64, 3), dtype=np.uint8)
    raw = save_snapshot_bytes(frame, quality=85)
    assert raw is not None and raw[:2] == b'\xff\xd8'
    saved = save_snapshot_file(frame, output_dir=tmp_path)
    assert saved is not None and saved.is_file()
    assert save_snapshot_bytes(None) is None
