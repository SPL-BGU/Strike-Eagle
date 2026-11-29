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

With ``--aim-model dial_lr`` the agent fires the pixel chosen by
``best_release``: every integer pixel near the nominal release is scored by the
arc it is predicted to fly — θ from the inverted LR plus a pull-length bias
term, |v| from the pull-length speed model — against the planned arc. At partial
force (13-17 px pull) one pixel moves θ by 3-4° and |v| by ~10 px/s, so plain
rounding missed 0.5-1.5° windows (run_20261115_*).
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

# Launch speed vs effective pull length (px, recovered from the release pixel by the
# inverted LR). run_20261115_102819 + _141211 (275 shots): below saturation
# |v| = 9.80·mag + 3.77 (resid sd 0.57 px/s; the force-fraction fit had sd 3.9),
# saturating at |v|≈181 for pulls ≥ ~18 px (Mode-B full force pulls 90 px).
SPEED_K_PRIOR = 9.80
SPEED_C_PRIOR = 3.77
SPEED_SAT_PRIOR = 181.0
SATURATED_PULL_PX = 25.0   # pulls above this count as saturated-speed samples (θ-bias split)
# |v| stops rising at ~18 px of pull. The linear speed fit must only see pulls below
# this knee: the flat ~181 samples between 18 and 25 px flattened the line to
# k≈6.6, c≈54 (run_20261122_105245), under-predicting force 0.9 (17.1 px) by ~5 px/s
# and sending those shots over the target. Fit on pulls < 18 px: k≈10.0, c≈0.1, sd 0.3.
SPEED_KNEE_PX = 18.0
# Launch-speed reads outside this band are segment-fit junk (0, 5, 504, 1245 px/s
# were stored) and are dropped from the speed fits.
SPEED_VALID_MIN = 50.0
SPEED_VALID_MAX = 200.0
SPEED_MIN_SAMPLES = 6
# θ bias of the LR at short pulls (its fit is dominated by 90 px full-force samples):
# measured − predicted ≈ −0.66° @13 px, −0.56° @15 px, −0.45° @17 px. Fitted linearly
# in pull length from short-pull samples once there are enough of them.
BIAS_MIN_SAMPLES = 8
# Release-pixel search radius around the nominal pixel (px, Chebyshev).
LATTICE_RADIUS_PX = 3
MIN_PULL_PX = 5.0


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
        self.bias_coef = None          # (slope, intercept) of θ_meas − θ_LR vs pull px
        self.bias_n = 0
        self.speed_k, self.speed_c = SPEED_K_PRIOR, SPEED_C_PRIOR
        self.speed_sat = SPEED_SAT_PRIOR
        self.speed_n = 0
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
            "bias_coef": None if self.bias_coef is None else [float(x) for x in self.bias_coef],
            "speed": {"k": self.speed_k, "c": self.speed_c, "sat": self.speed_sat, "n": self.speed_n},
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
        self._fit_short_pull_models()

    def _fit_short_pull_models(self):
        """θ bias and |v| vs effective pull length, from the pixel actually sent."""
        short, sat = [], []
        for s in self.samples:
            try:
                th, mag = self.predict_theta_mag(s["rx"], s["ry"], s["sx"], s["sy"], s["h"])
            except np.linalg.LinAlgError:
                continue
            (short if mag < SATURATED_PULL_PX else sat).append((mag, th, s))
        bias_rows = [(m, s["theta"] - th) for m, th, s in short if abs(s["theta"] - th) <= OUTLIER_DEG]
        if len(bias_rows) >= BIAS_MIN_SAMPLES:
            m = np.array([r[0] for r in bias_rows])
            r = np.array([r[1] for r in bias_rows])
            if np.ptp(m) > 1.0:
                self.bias_coef = tuple(float(x) for x in np.polyfit(m, r, 1))
            else:
                self.bias_coef = (0.0, float(np.median(r)))
            self.bias_n = len(bias_rows)
        def _v_ok(s):
            v = s.get("v")
            return v is not None and SPEED_VALID_MIN <= v <= SPEED_VALID_MAX
        rows = short + sat
        v_short = [(m, s["v"]) for m, _, s in rows if m < SPEED_KNEE_PX and _v_ok(s)]
        v_sat = [s["v"] for m, _, s in rows if m >= SPEED_KNEE_PX and _v_ok(s)]
        if len(v_sat) >= 3:
            self.speed_sat = float(np.median(v_sat))
        if len(v_short) >= SPEED_MIN_SAMPLES:
            m = np.array([r[0] for r in v_short])
            v = np.array([r[1] for r in v_short])
            if np.ptp(m) > 1.0:
                k, c = np.polyfit(m, v, 1)
                if 4.0 <= k <= 16.0:
                    self.speed_k, self.speed_c = float(k), float(c)
            self.speed_n = len(v_short)

    def predict_theta(self, rx, ry, sx, sy, h, W=None) -> float:
        """Flight angle (deg, y up) the model expects for release pixel (rx, ry)."""
        W = self.W if W is None else W
        ctx = np.array([sx, sy, h, 1.0]) @ W[2:]
        C, S = np.linalg.solve(W[:2].T, np.array([rx, ry], dtype=float) - ctx)
        return math.degrees(math.atan2(S, C))

    def predict_theta_mag(self, rx, ry, sx, sy, h, W=None):
        """(raw LR flight angle °, effective pull length px) for release pixel (rx, ry)."""
        W = self.W if W is None else W
        ctx = np.array([sx, sy, h, 1.0]) @ W[2:]
        C, S = np.linalg.solve(W[:2].T, np.array([rx, ry], dtype=float) - ctx)
        return math.degrees(math.atan2(S, C)), math.hypot(C, S)

    def theta_bias(self, mag: float) -> float:
        if self.bias_coef is None or mag >= SATURATED_PULL_PX:
            return 0.0
        a, b = self.bias_coef
        return float(np.clip(a * mag + b, -2.0, 2.0))

    def speed_for_pull(self, mag: float, v_full: float = None) -> float:
        v_sat = float(v_full) if v_full else self.speed_sat
        return float(min(self.speed_k * mag + self.speed_c, v_sat))

    def predict_launch(self, rx, ry, sx, sy, h, v_full: float = None):
        """(θ °, |v|, pull px) the game is expected to launch for release pixel (rx, ry)."""
        th, mag = self.predict_theta_mag(rx, ry, sx, sy, h)
        return th + self.theta_bias(mag), self.speed_for_pull(mag, v_full), mag

    def best_release(self, theta_deg, speed, sx, sy, h, mag_px, launch_xy, target_x,
                     gravity, v_full=None, radius=LATTICE_RADIUS_PX):
        """Integer release pixel whose predicted arc best matches the planned arc.

        Planned arc: launch at ``launch_xy`` (PDDL y-up) with (θ, |v|). Each pixel in a
        ±radius box around the nominal pixel is scored by the max vertical gap between
        its predicted arc and the planned one over x ∈ [launch_x, target_x].
        Returns (rx, ry, info): predicted θ, |v|, pull px and arc miss px.
        """
        x0, y0 = float(launch_xy[0]), float(launch_xy[1])
        g = float(gravity)
        span = max(float(target_x) - x0, 20.0)
        xs = x0 + span * np.linspace(0.1, 1.0, 24)

        def arc(th, v):
            t = math.radians(th)
            vx, vy = v * math.cos(t), v * math.sin(t)
            if vx <= 1e-6:
                return None
            tt = (xs - x0) / vx
            return y0 + vy * tt - 0.5 * g * tt * tt

        ref = arc(theta_deg, speed)
        cx, cy = np.array(_features(theta_deg, mag_px, sx, sy, h)) @ self.W
        best = None
        if ref is not None:
            for dx in range(-radius, radius + 1):
                for dy in range(-radius, radius + 1):
                    rx, ry = int(round(cx)) + dx, int(round(cy)) + dy
                    try:
                        th, v, mag = self.predict_launch(rx, ry, sx, sy, h, v_full)
                    except np.linalg.LinAlgError:
                        continue
                    if mag < MIN_PULL_PX or abs(th - theta_deg) > 6.0:
                        continue
                    cand = arc(th, v)
                    if cand is None:
                        continue
                    miss = float(np.max(np.abs(cand - ref)))
                    key = (round(miss, 2), abs(th - theta_deg))  # tie-break: closest angle
                    if best is None or key < best[0]:
                        best = (key, rx, ry, dict(theta=th, speed=v, mag=mag, miss=miss))
        if best is None:
            rx, ry = self.release_for(theta_deg, sx, sy, h, mag_px)
            th, v, mag = self.predict_launch(rx, ry, sx, sy, h, v_full)
            return rx, ry, dict(theta=th, speed=v, mag=mag, miss=float("nan"))
        return best[1], best[2], best[3]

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
        pred_sent, v_sent, mag_sent = self.predict_launch(sent_x, sent_y, sx, sy, h)
        self._pending["pred_sent"] = pred_sent
        print(
            f"[ANGLE DIAL LR] coef (rx, ry) {self._coef_summary()} "
            f"(n={self.n_used}, rms={self.rms_deg:.2f}°)\n"
            f"[ANGLE DIAL LR]   PDDL flight {planned_flight_deg:.2f}° → dial-LR would send ({wx}, {wy}); "
            f"chosen ({sent_x}, {sent_y}) Δ=({sent_x - wx:+d}, {sent_y - wy:+d})px; "
            f"would-send pixel flies {would_fly:.2f}° (rounding {would_fly - planned_flight_deg:+.2f}°)\n"
            f"[ANGLE DIAL LR]   chosen pixel predicted to fly {pred_sent:.2f}° "
            f"(vs PDDL {pred_sent - planned_flight_deg:+.2f}°, bias {self.theta_bias(mag_sent):+.2f}°) "
            f"|v|≈{v_sent:.1f} pull {mag_sent:.2f}px"
        )

    def observe(self, measured_theta_deg, fit_frames=None, v_meas=None):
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
        sample = {"rx": p["rx"], "ry": p["ry"], "theta": float(measured_theta_deg),
                  "mag": p["mag"], "sx": p["sx"], "sy": p["sy"], "h": p["h"]}
        if v_meas is not None and np.isfinite(v_meas) and v_meas > 0:
            sample["v"] = float(v_meas)
            if self.ready:
                try:
                    _, v_pred, mag = self.predict_launch(p["rx"], p["ry"], p["sx"], p["sy"], p["h"])
                    print(f"[ANGLE DIAL LR] |v| measured {v_meas:.1f} | pull {mag:.2f}px → "
                          f"predicted {v_pred:.1f} (err {v_pred - v_meas:+.1f})")
                except np.linalg.LinAlgError:
                    pass
        self.samples.append(sample)
        self.samples = self.samples[-MAX_SAMPLES:]
        self.fit()
        self._save()
