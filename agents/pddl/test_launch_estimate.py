"""
Test script for estimate_launch_from_trajectory (full-segment ballistic fit).

GT positions are integer pixels, so a fit over only the first few frames
reads shallow launches several degrees off. These checks pin the estimator
to the true launch angle on rounded synthetic flights, including a flight
that hits something mid-segment.

Run from the project root:
    venv/Scripts/python.exe agents/pddl/test_launch_estimate.py
"""

import math
import os
import sys

script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(os.path.dirname(script_dir))
sys.path[:0] = [project_root, os.path.join(project_root, "src")]
os.chdir(project_root)

import numpy as np

from agents.pddl.trajectory_parser import estimate_launch_from_trajectory

DT = 0.02
G = 86.0
SPEED = 180.0


def _flight(theta_deg, n_frames, x0=84.0, y0=387.0):
    """Integer-pixel ballistic GT segment in the Y-up PDDL frame."""
    t = np.arange(n_frames) * DT
    th = math.radians(theta_deg)
    x = x0 + SPEED * math.cos(th) * t
    y = y0 + SPEED * math.sin(th) * t - 0.5 * G * t ** 2
    return np.round(np.column_stack([x, y]))


def test_angles_across_range():
    for theta in (8.0, 14.0, 20.0, 33.0, 45.0, 60.0, 75.0, 84.0):
        est = estimate_launch_from_trajectory(_flight(theta, 90))
        err = est["theta_deg"] - theta
        print(f"  θ={theta:5.1f}°  est={est['theta_deg']:6.2f}°  err={err:+.2f}°  |v|={est['v_meas']:.1f}")
        assert abs(err) < 0.7, f"θ={theta}: estimate {est['theta_deg']:.2f} off by {err:+.2f}"
        assert abs(est["v_meas"] - SPEED) < 6.0, f"θ={theta}: |v| {est['v_meas']:.1f}"


def test_ignores_frames_after_mid_flight_contact():
    clean = _flight(14.0, 39)
    # Bird clips an object at frame 39: pops up 2 px, then slides flat.
    after = np.column_stack([clean[-1, 0] + 3.5 * np.arange(1, 52), np.full(51, clean[-1, 1] + 2.0)])
    est = estimate_launch_from_trajectory(np.vstack([clean, after]))
    print(f"  kinked 14° flight → est={est['theta_deg']:.2f}°")
    assert abs(est["theta_deg"] - 14.0) < 0.7


def test_release_is_launch_point():
    est = estimate_launch_from_trajectory(_flight(45.0, 60, x0=90.0, y0=380.0))
    assert math.hypot(est["release"][0] - 90.0, est["release"][1] - 380.0) < 1.0, est["release"]


def test_short_segment_still_returns_estimate():
    est = estimate_launch_from_trajectory(_flight(45.0, 6))
    assert abs(est["theta_deg"] - 45.0) < 10.0


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            print(name)
            fn()
    print("ALL PASSED")
