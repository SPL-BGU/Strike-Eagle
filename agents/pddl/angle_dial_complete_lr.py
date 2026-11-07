"""
Shadow (log-only) slingshot aim model: "angle dial complete LR".

Unconstrained linear regression from aim features to the release pixel:

    rx = w1·(mag·cos θ) + w2·(mag·sin θ) + w3·sx + w4·sy + w5·h + w0
    ry = u1·(mag·cos θ) + u2·(mag·sin θ) + u3·sx + u4·sy + u5·h + u0

θ = flight angle (deg, y up), mag = commanded pullback (px), (sx, sy, h) =
vision slingshot box (screen px, y down). PivotAimShadow is the special case
w1=-1, u2=+1, w3=u4=1, cross terms 0, w5=a, u5=b, w0=u0=0; this model lets
every coefficient float so systematic pull scaling / box offsets show up.

Fitted from (pixel sent, measured θ) pairs by least squares (min-norm when a
column is constant, e.g. a single camera → sx/sy/h fold into the intercept).
The pixel → θ direction (to score a shot) inverts the 2×2 pull block.

Sidecar only: PDDLAgent logs what it would send and how well it predicts the
measured angle. It never changes the release point.
"""

import json
import math
import os

import numpy as np

DEFAULT_PATH = "angle_dial_complete_lr.json"
PIVOT_BOOTSTRAP_PATH = "pivot_aim_shadow.json"
MIN_SAMPLES = 8
MAX_SAMPLES = 2000
# Same outlier rule as PivotAimShadow so the two are compared on equal terms.
OUTLIER_DEG = 2.0
FEATURE_NAMES = ("mag·cosθ", "mag·sinθ", "sx", "sy", "h", "1")


def _features(theta_deg, mag, sx, sy, h):
    th = math.radians(theta_deg)
    return [mag * math.cos(th), mag * math.sin(th), sx, sy, h, 1.0]


class AngleDialCompleteLR:
    def __init__(self, path: str = DEFAULT_PATH, bootstrap_path: str = PIVOT_BOOTSTRAP_PATH):
        self.path = path
        self.samples = []  # dicts: rx, ry, theta, mag, sx, sy, h  (screen px, deg)
        self.W = None      # (6, 2): column 0 → rx, column 1 → ry
        self.rms_deg = None
        self.n_used = 0
        self.constant_cols = []
        self._pending = None
        self._load(bootstrap_path)
        self.fit()

    # ---- persistence -------------------------------------------------------

    def _load(self, bootstrap_path):
        if os.path.exists(self.path):
            try:
                with open(self.path) as fh:
                    self.samples = json.load(fh).get("samples", [])[-MAX_SAMPLES:]
                return
            except (OSError, ValueError) as e:
                print(f"[ANGLE DIAL LR] could not load {self.path}: {e}")
                self.samples = []
        self._bootstrap_from_pivot(bootstrap_path)

    def _bootstrap_from_pivot(self, bootstrap_path):
        """Seed from PivotAimShadow samples; their mag is recovered as |R − pivot|."""
        if not bootstrap_path or not os.path.exists(bootstrap_path):
            return
        try:
            with open(bootstrap_path) as fh:
                payload = json.load(fh)
        except (OSError, ValueError) as e:
            print(f"[ANGLE DIAL LR] could not read bootstrap {bootstrap_path}: {e}")
            return
        a, b = payload.get("a"), payload.get("b")
        if a is None or b is None:
            return
        for s in payload.get("samples", [])[-MAX_SAMPLES:]:
            px, py = s["sx"] + a * s["h"], s["sy"] + b * s["h"]
            mag = math.hypot(s["rx"] - px, s["ry"] - py)
            self.samples.append({**s, "mag": mag})
        print(f"[ANGLE DIAL LR] bootstrapped {len(self.samples)} samples from {bootstrap_path}")

    def _save(self):
        payload = {
            "W": None if self.W is None else self.W.tolist(),
            "features": list(FEATURE_NAMES),
            "rms_deg": self.rms_deg, "n_used": self.n_used,
            "samples": self.samples[-MAX_SAMPLES:],
        }
        try:
            with open(self.path, "w") as fh:
                json.dump(payload, fh)
        except OSError as e:
            print(f"[ANGLE DIAL LR] could not save {self.path}: {e}")

    # ---- model ---------------------------------------------------------------

    @property
    def ready(self) -> bool:
        return self.W is not None

    def _solve(self, samples):
        X = np.array([_features(s["theta"], s["mag"], s["sx"], s["sy"], s["h"]) for s in samples])
        Y = np.array([[s["rx"], s["ry"]] for s in samples], dtype=float)
        W, *_ = np.linalg.lstsq(X, Y, rcond=None)
        return W

    def _residuals(self, samples, W):
        return np.array([
            self.predict_theta(s["rx"], s["ry"], s["sx"], s["sy"], s["h"], W=W) - s["theta"]
            for s in samples
        ])

    def fit(self):
        if len(self.samples) < MIN_SAMPLES:
            return
        kept = list(self.samples)
        while True:
            W = self._solve(kept)
            res = self._residuals(kept, W)
            worst = int(np.argmax(np.abs(res)))
            if abs(res[worst]) <= OUTLIER_DEG or len(kept) <= MIN_SAMPLES:
                break
            kept.pop(worst)
        self.W = W
        self.n_used = len(kept)
        self.rms_deg = float(np.sqrt(np.mean(res ** 2)))
        ctx = np.array([[s["sx"], s["sy"], s["h"]] for s in kept])
        self.constant_cols = [n for n, col in zip(("sx", "sy", "h"), ctx.T) if np.ptp(col) < 1e-6]

    def predict_theta(self, rx, ry, sx, sy, h, W=None) -> float:
        """Flight angle (deg, y up) the model expects for release pixel (rx, ry)."""
        W = self.W if W is None else W
        ctx = np.array([sx, sy, h, 1.0]) @ W[2:]
        C, S = np.linalg.solve(W[:2].T, np.array([rx, ry], dtype=float) - ctx)
        return math.degrees(math.atan2(S, C))

    def release_for(self, theta_deg: float, sx, sy, h, mag_px: float):
        """Integer screen release pixel for flight angle θ at pullback ``mag_px``."""
        rx, ry = np.array(_features(theta_deg, mag_px, sx, sy, h)) @ self.W
        return int(round(rx)), int(round(ry))

    def _coef_summary(self) -> str:
        parts = [f"{n}: ({self.W[i, 0]:+.3f}, {self.W[i, 1]:+.3f})" for i, n in enumerate(FEATURE_NAMES)]
        note = (f" [constant → folded into intercept: {', '.join(self.constant_cols)}]"
                if self.constant_cols else "")
        return "  ".join(parts) + note

    # ---- agent hooks (log only) ---------------------------------------------

    def log_pre_shot(self, sling, sent_x, sent_y, planned_flight_deg, mag_px):
        """Log the model's release pixel for the PDDL flight angle vs the pixel sent."""
        sx, sy, h = float(sling.X), float(sling.Y), float(sling.height)
        self._pending = {"rx": float(sent_x), "ry": float(sent_y), "sx": sx, "sy": sy, "h": h,
                         "mag": float(mag_px), "planned": float(planned_flight_deg)}
        if not self.ready:
            print(f"[ANGLE DIAL LR] warming up ({len(self.samples)}/{MIN_SAMPLES} samples) — no prediction")
            return
        wx, wy = self.release_for(planned_flight_deg, sx, sy, h, mag_px)
        would_fly = self.predict_theta(wx, wy, sx, sy, h)
        pred_sent = self.predict_theta(sent_x, sent_y, sx, sy, h)
        self._pending["pred_sent"] = pred_sent
        print(
            f"[ANGLE DIAL LR] coef (rx, ry) {self._coef_summary()} "
            f"(n={self.n_used}, rms={self.rms_deg:.2f}°)\n"
            f"[ANGLE DIAL LR]   PDDL flight {planned_flight_deg:.2f}° → dial-LR would send ({wx}, {wy}); "
            f"chosen ({sent_x}, {sent_y}) Δ=({sent_x - wx:+d}, {sent_y - wy:+d})px; "
            f"would-send pixel flies {would_fly:.2f}° (rounding {would_fly - planned_flight_deg:+.2f}°)\n"
            f"[ANGLE DIAL LR]   chosen pixel predicted to fly {pred_sent:.2f}° "
            f"(vs PDDL {pred_sent - planned_flight_deg:+.2f}°)"
        )

    def observe(self, measured_theta_deg, fit_frames=None):
        """After the shot: score the prediction, then learn from the shot."""
        p, self._pending = self._pending, None
        if p is None:
            return
        if fit_frames is None or not np.isfinite(measured_theta_deg):
            print("[ANGLE DIAL LR] skip learn: no full-segment launch fit for this shot")
            return
        line = f"[ANGLE DIAL LR] measured {measured_theta_deg:.2f}°"
        if "pred_sent" in p:
            line += (f" | dial-LR predicted {p['pred_sent']:.2f}° (err {p['pred_sent'] - measured_theta_deg:+.2f}°)"
                     f" | PDDL wanted {p['planned']:.2f}° (miss {measured_theta_deg - p['planned']:+.2f}°)")
        print(line)
        self.samples.append({"rx": p["rx"], "ry": p["ry"], "theta": float(measured_theta_deg),
                             "mag": p["mag"], "sx": p["sx"], "sy": p["sy"], "h": p["h"]})
        self.samples = self.samples[-MAX_SAMPLES:]
        self.fit()
        self._save()
