 
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from tracker import TrackerManager


def test_tracker_confirms_and_preserves_track_id():
    tracker = TrackerManager()
    detection = [10, 10, 30, 30, 0.9, 0]

    assert tracker.update([detection], frame_idx=1) == []
    tracks = tracker.update([detection], frame_idx=2)

    assert len(tracks) == 1
    assert tracks[0]['id'] == 0
    assert tracks[0]['bbox'] == [10.0, 10.0, 30.0, 30.0]
