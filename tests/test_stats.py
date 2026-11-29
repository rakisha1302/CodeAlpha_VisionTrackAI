import numpy as np

from visiontrack.annotator import annotate, color_for
from visiontrack.stats import Detection, TrackingStats


def det(tid, label, y, cid=2):
    return Detection(tid, cid, label, 0.9, (10, y - 10, 50, y + 10))


def test_unique_counting():
    s = TrackingStats(fps=10)
    for f in range(5):
        s.update(f, [det(1, "car", 50), det(2, "person", 60, 0)], 100)
    assert s.total_unique == 2
    assert s.unique_counts() == {"car": 1, "person": 1} or s.unique_counts() == {"person": 1, "car": 1}
    assert s.track_records()[0]["visible_seconds"] == 0.5


def test_line_crossing():
    s = TrackingStats(fps=10, line_ratio=0.5)
    s.update(0, [det(1, "car", 20)], 100)   # above line
    s.update(1, [det(1, "car", 80)], 100)   # crossed downward -> IN
    s.update(2, [det(1, "car", 20)], 100)   # crossed upward   -> OUT
    assert sum(s.line_in.values()) == 1 and sum(s.line_out.values()) == 1


def test_annotate_runs():
    img = np.zeros((120, 200, 3), np.uint8)
    s = TrackingStats()
    d = [det(1, "car", 60)]
    s.update(0, d, 120)
    out = annotate(img, d, s, line_ratio=0.5)
    assert out.shape == img.shape and out.sum() > 0
    assert len(color_for(3)) == 3
