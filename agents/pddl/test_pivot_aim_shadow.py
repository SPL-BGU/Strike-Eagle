"""
Test script for PivotAimShadow (log-only learned launch pivot).

Run from the project root:
    venv/Scripts/python.exe agents/pddl/test_pivot_aim_shadow.py
"""

import math
import os
import sys
import tempfile

script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(os.path.dirname(script_dir))
sys.path[:0] = [project_root, os.path.join(project_root, "src")]
os.chdir(project_root)

from agents.pddl.pivot_aim_shadow import PivotAimShadow, MIN_SAMPLES

TRUE_A, TRUE_B = 0.158, 0.150


class _Sling:
    def __init__(self, x, y, h):
        self.X, self.Y, self.height = x, y, h


def _shot(sling, pull_deg, mag=90.0):
    """Integer release pixel aimed through the true pivot, and the angle the game flies."""
    px, py = sling.X + TRUE_A * sling.height, sling.Y + TRUE_B * sling.height
    th = math.radians(pull_deg)
    rx, ry = round(px - mag * math.cos(th)), round(py + mag * math.sin(th))
    return rx, ry, math.degrees(math.atan2(ry - py, px - rx))


def _fresh(path):
    if os.path.exists(path):
        os.remove(path)
    return PivotAimShadow(path)


def _feed(shadow, sling, pulls):
    for pull in pulls:
        rx, ry, theta = _shot(sling, pull)
        shadow.log_pre_shot(sling, rx, ry, theta, theta, 90.0)
        shadow.observe(theta, fit_frames=50)


def test_learns_pivot_across_zoom():
    path = os.path.join(tempfile.gettempdir(), "_test_pivot_shadow.json")
    shadow = _fresh(path)
    _feed(shadow, _Sling(92, 248, 38.0), [15, 30, 45, 60, 75])
    _feed(shadow, _Sling(140, 300, 25.0), [20, 50, 80])
    assert shadow.ready
    print(f"  a={shadow.a:.4f} b={shadow.b:.4f} rms={shadow.rms_deg:.3f}°")
    assert abs(shadow.a - TRUE_A) < 0.01 and abs(shadow.b - TRUE_B) < 0.01
    # Unseen zoom: prediction must hold to pixel-rounding accuracy.
    rx, ry, theta = _shot(_Sling(60, 220, 50.0), 37)
    assert abs(shadow.predict_theta(rx, ry, 60, 220, 50.0) - theta) < 0.5


def test_release_for_inverts_predict():
    path = os.path.join(tempfile.gettempdir(), "_test_pivot_shadow.json")
    shadow = _fresh(path)
    _feed(shadow, _Sling(92, 248, 38.0), [15, 30, 45, 60, 75, 85])
    for theta in (14.0, 33.0, 58.0, 81.0):
        rx, ry = shadow.release_for(theta, 92, 248, 38.0, 90.0)
        assert abs(shadow.predict_theta(rx, ry, 92, 248, 38.0) - theta) < 0.6, theta


def test_warmup_and_outlier_and_persistence():
    path = os.path.join(tempfile.gettempdir(), "_test_pivot_shadow.json")
    shadow = _fresh(path)
    sling = _Sling(92, 248, 38.0)
    _feed(shadow, sling, [20, 40][:MIN_SAMPLES - 1])
    assert not shadow.ready
    _feed(shadow, sling, [30, 50, 70, 80])
    rx, ry, _ = _shot(sling, 45)
    shadow.log_pre_shot(sling, rx, ry, 45.0, 45.0, 90.0)
    shadow.observe(10.0, fit_frames=50)  # bounced off something: wrong label
    assert abs(shadow.a - TRUE_A) < 0.01, shadow.a
    shadow.log_pre_shot(sling, rx, ry, 45.0, 45.0, 90.0)
    shadow.observe(45.0, fit_frames=None)  # no full-segment fit → not learned
    reloaded = PivotAimShadow(path)
    assert len(reloaded.samples) == len(shadow.samples) and abs(reloaded.a - shadow.a) < 1e-9
    os.remove(path)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            print(name)
            fn()
    print("ALL PASSED")
