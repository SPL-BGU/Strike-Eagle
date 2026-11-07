"""
Shadow (log-only) slingshot aim model: learned launch pivot.

Science Birds launches the bird straight from its release position toward a
fixed pivot (ABBird.LaunchBird: velocity ∝ pivot − bird). So the launch angle
is pure geometry once the pivot is known. Each shot (release pixel R, measured
flight angle θ) says "the pivot lies on the line through R at angle θ", which is
linear in the pivot:

    n·P = n·R,   n = (sin θ, cos θ)          (screen coords, y down)

The pivot is expressed relative to the vision slingshot box so it carries across
camera zoom: P = (sling.X + a·h, sling.Y + b·h), h = sling.height. That stays
linear in (a, b) and is solved by least squares after every shot.

This module is a sidecar: PDDLAgent only logs what it would send and how far
that is from what the actuator chose. It never changes the release point.
"""

import json
import math
import os

import numpy as np

DEFAULT_PATH = "pivot_aim_shadow.json"
MIN_SAMPLES = 5
MAX_SAMPLES = 2000
# Refit drops the worst sample while any is this far (deg) from the fit:
# contact-corrupted or mislabelled launches would otherwise drag the pivot.
OUTLIER_DEG = 2.0


class PivotAimShadow:
    def __init__(self, path: str = DEFAULT_PATH):
        self.path = path
        self.samples = []  # dicts: rx, ry, theta, sx, sy, h  (screen px, deg)
        self.a = None
        self.b = None
        self.rms_deg = None
        self.n_used = 0
        self._pending = None
        self._load()
        self.fit()

    # ---- persistence -------------------------------------------------------

    def _load(self):
        if not os.path.exists(self.path):
            return
        try:
            with open(self.path) as fh:
                self.samples = json.load(fh).get("samples", [])[-MAX_SAMPLES:]
        except (OSError, ValueError) as e:
            print(f"[PIVOT SHADOW] could not load {self.path}: {e}")
            self.samples = []

    def _save(self):
        payload = {
            "a": self.a, "b": self.b, "rms_deg": self.rms_deg,
            "n_used": self.n_used, "samples": self.samples[-MAX_SAMPLES:],
        }
        try:
            with open(self.path, "w") as fh:
                json.dump(payload, fh)
        except OSError as e:
            print(f"[PIVOT SHADOW] could not save {self.path}: {e}")

    # ---- model ---------------------------------------------------------------

    @property
    def ready(self) -> bool:
        return self.a is not None

    def _arrays(self, samples):
        th = np.radians([s["theta"] for s in samples])
        n = np.column_stack([np.sin(th), np.cos(th)])
        h = np.array([s["h"] for s in samples], dtype=float)
        rel = np.array([[s["rx"] - s["sx"], s["ry"] - s["sy"]] for s in samples], dtype=float)
        return n, h, rel

    def _solve(self, samples):
        n, h, rel = self._arrays(samples)
        A = n * h[:, None]
        target = (n * rel).sum(axis=1)
        (a, b), *_ = np.linalg.lstsq(A, target, rcond=None)
        return float(a), float(b)

    def _residuals(self, samples, a, b):
        return np.array([
            self.predict_theta(s["rx"], s["ry"], s["sx"], s["sy"], s["h"], a=a, b=b) - s["theta"]
            for s in samples
        ])

    def fit(self):
        if len(self.samples) < MIN_SAMPLES:
            return
        kept = list(self.samples)
        while True:
            a, b = self._solve(kept)
            res = self._residuals(kept, a, b)
            worst = int(np.argmax(np.abs(res)))
            if abs(res[worst]) <= OUTLIER_DEG or len(kept) <= MIN_SAMPLES:
                break
            kept.pop(worst)
        self.a, self.b = a, b
        self.n_used = len(kept)
        self.rms_deg = float(np.sqrt(np.mean(res ** 2)))

    def pivot(self, sx: float, sy: float, h: float, a: float = None, b: float = None):
        a = self.a if a is None else a
        b = self.b if b is None else b
        return sx + a * h, sy + b * h

    def predict_theta(self, rx, ry, sx, sy, h, a=None, b=None) -> float:
        """Flight angle (deg, y up) the game produces for release pixel (rx, ry)."""
        px, py = self.pivot(sx, sy, h, a=a, b=b)
        return math.degrees(math.atan2(ry - py, px - rx))

    def release_for(self, theta_deg: float, sx, sy, h, mag_px: float):
        """Integer screen release pixel for flight angle θ at pullback ``mag_px``."""
        px, py = self.pivot(sx, sy, h)
        th = math.radians(theta_deg)
        return int(round(px - mag_px * math.cos(th))), int(round(py + mag_px * math.sin(th)))

    # ---- agent hooks (log only) ---------------------------------------------

    def log_pre_shot(self, sling, sent_x, sent_y, planned_flight_deg, exec_flight_deg, mag_px):
        """Log the shadow's release pixel for the PDDL flight angle vs the pixel sent."""
        sx, sy, h = float(sling.X), float(sling.Y), float(sling.height)
        self._pending = {"rx": float(sent_x), "ry": float(sent_y), "sx": sx, "sy": sy, "h": h,
                         "planned": float(planned_flight_deg)}
        if not self.ready:
            print(f"[PIVOT SHADOW] warming up ({len(self.samples)}/{MIN_SAMPLES} samples) — no prediction")
            return
        px, py = self.pivot(sx, sy, h)
        wx, wy = self.release_for(planned_flight_deg, sx, sy, h, mag_px)
        pred_sent = self.predict_theta(sent_x, sent_y, sx, sy, h)
        self._pending["pred_sent"] = pred_sent
        print(
            f"[PIVOT SHADOW] pivot=({px:.2f}, {py:.2f}) a={self.a:.4f} b={self.b:.4f} "
            f"(n={self.n_used}, rms={self.rms_deg:.2f}°)\n"
            f"[PIVOT SHADOW]   PDDL flight {planned_flight_deg:.2f}° → shadow would send ({wx}, {wy}); "
            f"chosen ({sent_x}, {sent_y}) Δ=({sent_x - wx:+d}, {sent_y - wy:+d})px\n"
            f"[PIVOT SHADOW]   chosen pixel predicted to fly {pred_sent:.2f}° "
            f"(vs PDDL {pred_sent - planned_flight_deg:+.2f}°, vs exec target "
            f"{exec_flight_deg:.2f}° {pred_sent - exec_flight_deg:+.2f}°)"
        )

    def observe(self, measured_theta_deg, fit_frames=None):
        """After the shot: score the shadow prediction, then learn from the shot."""
        p, self._pending = self._pending, None
        if p is None:
            return
        if fit_frames is None or not np.isfinite(measured_theta_deg):
            print("[PIVOT SHADOW] skip learn: no full-segment launch fit for this shot")
            return
        line = f"[PIVOT SHADOW] measured {measured_theta_deg:.2f}°"
        if "pred_sent" in p:
            line += (f" | shadow predicted {p['pred_sent']:.2f}° (err {p['pred_sent'] - measured_theta_deg:+.2f}°)"
                     f" | PDDL wanted {p['planned']:.2f}° (miss {measured_theta_deg - p['planned']:+.2f}°)")
        print(line)
        self.samples.append({"rx": p["rx"], "ry": p["ry"], "theta": float(measured_theta_deg),
                             "sx": p["sx"], "sy": p["sy"], "h": p["h"]})
        self.samples = self.samples[-MAX_SAMPLES:]
        self.fit()
        self._save()
