import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.heatmap import cell_index
from app.dwell import DwellTracker
from app.zones import ZoneSet
from app.entryexit import LineCounter


def test_cell_index_basic():
    assert cell_index([0, 0, 10, 10], 100, 100) == (0, 1)  # centroid -> grid_x=1
    assert cell_index([90, 90, 100, 100], 100, 100) == (17, 30)
    assert cell_index(None, 100, 100) is None
    assert cell_index([1,2,3], 100, 100) is None


def test_dwell_moves_cell():
    d = DwellTracker(stale_s=100)
    f = (100, 100)
    dets = [{"class": "person", "id": 1, "xyxy": [10, 10, 20, 20]}]
    ev = d.update(dets, f)
    assert 1 in ev
    # move to a different cell
    dets2 = [{"class": "person", "id": 1, "xyxy": [80, 80, 90, 90]}]
    ev2 = d.update(dets2, f)
    assert ev2[1] < 1.0  # reset


def test_zone_point_in_poly():
    zs = ZoneSet.__new__(ZoneSet)
    zs.zones = [{"name": "z", "polygon": [(0.2, 0.2), (0.8, 0.2), (0.8, 0.8), (0.2, 0.8)]}]
    zs.lock = __import__("threading").Lock()
    zs.path = None
    counts = zs.count([{"class": "person", "xyxy": [30, 30, 40, 40]}], (100, 100))
    assert counts["z"] == 1
    counts2 = zs.count([{"class": "person", "xyxy": [5, 5, 10, 10]}], (100, 100))
    assert counts2["z"] == 0


def test_line_counter_entry():
    lc = LineCounter(axis="y", position=0.5)
    # first frame above line
    lc.update([{"class": "person", "id": 1, "xyxy": [10, 10, 20, 20]}], (100, 100))
    # second frame below line -> entry
    lc.update([{"class": "person", "id": 1, "xyxy": [10, 80, 20, 90]}], (100, 100))
    s = lc.snapshot()
    assert s["entries"] == 1


def test_config_auto_device():
    import os
    os.environ.pop("RVA_DEVICE", None)
    from app.config import load_settings
    s = load_settings()
    assert s.device in ("0", "cpu", "mps")
