"""
Test script for AngleDialCompleteLR (angle dial complete LR aim model).

Run from the project root:
    venv/Scripts/python.exe agents/pddl/test_angle_dial_complete_lr.py
"""

import math
import os
import sys
import tempfile

script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(os.path.dirname(script_dir))
sys.path[:0] = [project_root, os.path.join(project_root, "src")]
os.chdir(project_root)

from agents.pddl.angle_dial_complete_lr import AngleDialCompleteLR, MIN_SAMPLES

TRUE_A, TRUE_B = 0.158, 0.150
# Game pulls 2% further vertically than asked: the pivot model cannot express this.
SIN_SCALE = 1.02


class _Sling:
    def __init__(self, x, y, h):
        self.X, self.Y, self.height = x, y, h


def _flies(sling, rx, ry):
    """Flight angle the synthetic game produces for release pixel (rx, ry)."""
    px, py = sling.X + TRUE_A * sling.height, sling.Y + TRUE_B * sling.height
    return math.degrees(math.atan2((ry - py) / SIN_SCALE, px - rx))


def _shot(sling, flight_deg, mag=90.0):
    """Integer release pixel for a flight angle, and the angle the game actually flies."""
    px, py = sling.X + TRUE_A * sling.height, sling.Y + TRUE_B * sling.height
    th = math.radians(flight_deg)
    rx = round(px - mag * math.cos(th))
    ry = round(py + SIN_SCALE * mag * math.sin(th))
    return rx, ry, _flies(sling, rx, ry)


def _fresh(path):
    if os.path.exists(path):
        os.remove(path)
    return AngleDialCompleteLR(path, bootstrap_path=None)


def _feed(model, sling, flights, mag=90.0):
    for flight in flights:
        rx, ry, theta = _shot(sling, flight, mag)
        model.log_pre_shot(sling, rx, ry, theta, mag)
        model.observe(theta, fit_frames=50)


def test_learns_pull_scaling():
    path = os.path.join(tempfile.gettempdir(), "_test_dial_lr.json")
    model = _fresh(path)
    sling = _Sling(92, 248, 38.0)
    _feed(model, sling, [12, 20, 28, 36, 44, 52, 60, 68, 76, 84])
    _feed(model, sling, [25, 50, 75], mag=72.0)
    assert model.ready
    print(f"  {model._coef_summary()}  rms={model.rms_deg:.3f}°")
    assert abs(model.W[0, 0] + 1.0) < 0.02 and abs(model.W[1, 1] - SIN_SCALE) < 0.02
    for theta in (14.0, 33.0, 58.0, 81.0):
        rx, ry = model.release_for(theta, 92, 248, 38.0, 90.0)
        flown = _flies(sling, rx, ry)
        assert abs(flown - theta) < 0.6, (theta, flown)  # 90 px pull: ~0.6°/px rounding
        assert abs(model.predict_theta(rx, ry, 92, 248, 38.0) - flown) < 0.1, theta
    os.remove(path)


def test_warmup_and_persistence():
    path = os.path.join(tempfile.gettempdir(), "_test_dial_lr.json")
    model = _fresh(path)
    sling = _Sling(92, 248, 38.0)
    _feed(model, sling, list(range(15, 15 + 5 * (MIN_SAMPLES - 1), 5)))
    assert not model.ready
    _feed(model, sling, [70, 80])
    assert model.ready
    rx, ry, _ = _shot(sling, 45)
    model.log_pre_shot(sling, rx, ry, 45.0, 90.0)
    model.observe(45.0, fit_frames=None)  # no full-segment fit → not learned
    reloaded = AngleDialCompleteLR(path, bootstrap_path=None)
    assert len(reloaded.samples) == len(model.samples)
    assert abs(reloaded.W - model.W).max() < 1e-9
    os.remove(path)


def test_aim_model_selection():
    from types import SimpleNamespace
    import importlib.util
    # pddl_agent pulls TF via agents/__init__; read the selector and choices without importing it.
    src = open(os.path.join(script_dir, "pddl_agent.py"), encoding="utf-8").read()
    assert 'AIM_MODELS = ("calibrator", "pivot", "dial_lr")' in src
    ns = {}
    start = src.index("    def _aim_model_shadow(self):")
    end = src.index("    def _gap_clearance_execution_nudge")
    exec("class _A:\n" + src[start:end], ns)
    agent = SimpleNamespace(pivot_shadow="P", dial_lr_shadow="L")
    pick = ns["_A"]._aim_model_shadow
    assert [pick(SimpleNamespace(**vars(agent), aim_model=m)) for m in ("calibrator", "pivot", "dial_lr")] \
        == [None, "P", "L"]


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            print(name)
            fn()
    print("ALL PASSED")
