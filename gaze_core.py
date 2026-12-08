"""Core gaze logic (no GUI, no camera): features, calibration model,
stable classifier, monitor detection and config I/O.

Kept separate from the GUI so it can be tested on its own and reused when
we add the focus-switching stage.
"""

import json
import os
import time

import numpy as np

CONFIG_FILE = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "eyeswitch_config.json"
)

# MediaPipe face landmark indices (the model outputs 478 points, incl. irises 468+)
L_IRIS, R_IRIS = 468, 473
L_OUTER, L_INNER = 33, 133
R_INNER, R_OUTER = 362, 263
L_TOP, L_BOTTOM = 159, 145
R_TOP, R_BOTTOM = 386, 374
NOSE_TIP, L_CHEEK, R_CHEEK = 1, 234, 454
FOREHEAD, CHIN = 10, 152

# Where the calibration dots appear on each monitor (fractions of w/h).
CAL_POINTS = [(0.5, 0.5), (0.15, 0.15), (0.85, 0.15), (0.15, 0.85), (0.85, 0.85)]

EMA_ALPHA = 0.3        # feature smoothing: lower = smoother but laggier
SWITCH_MARGIN = 0.4    # challenger must beat current monitor by this much
DWELL_SECONDS = 0.25   # ...and hold the lead for this long
MIN_STD = 0.01         # floor on per-feature spread (features are ~0..1)
BLINK_OPENING = 0.10   # eye-opening / eye-width below this = blink, skip frame


def extract_features(lm):
    """Return np.array([iris_h, yaw, iris_v, pitch]) or None during a blink.

    lm: MediaPipe face landmarks (normalized x/y, indexable by landmark id).
    """
    def x(i):
        return lm[i].x

    def y(i):
        return lm[i].y

    l_w = x(L_INNER) - x(L_OUTER) + 1e-6
    r_w = x(R_OUTER) - x(R_INNER) + 1e-6

    # Blink / closed-eye guard
    l_open = (y(L_BOTTOM) - y(L_TOP)) / l_w
    r_open = (y(R_BOTTOM) - y(R_TOP)) / r_w
    if (l_open + r_open) / 2.0 < BLINK_OPENING:
        return None

    # Horizontal iris position within each eye, averaged
    iris_h = (
        (x(L_IRIS) - x(L_OUTER)) / l_w + (x(R_IRIS) - x(R_INNER)) / r_w
    ) / 2.0

    # Vertical iris position between the eyelids, averaged
    iris_v = (
        (y(L_IRIS) - y(L_TOP)) / (y(L_BOTTOM) - y(L_TOP) + 1e-6)
        + (y(R_IRIS) - y(R_TOP)) / (y(R_BOTTOM) - y(R_TOP) + 1e-6)
    ) / 2.0

    # Head turn (yaw) and tilt (pitch)
    yaw = (x(NOSE_TIP) - x(L_CHEEK)) / (x(R_CHEEK) - x(L_CHEEK) + 1e-6)
    pitch = (y(NOSE_TIP) - y(FOREHEAD)) / (y(CHIN) - y(FOREHEAD) + 1e-6)

    return np.array([iris_h, yaw, iris_v, pitch])


class GazeModel:
    """Per-monitor mean and variance of gaze features from calibration."""

    def __init__(self):
        self.means = {}
        self.vars = {}

    def set_from_samples(self, idx, samples):
        arr = np.array(samples)
        self.means[idx] = arr.mean(axis=0)
        self.vars[idx] = arr.var(axis=0)

    def has(self, idx):
        return idx in self.means

    def ready(self, n_monitors):
        return n_monitors >= 2 and all(i in self.means for i in range(n_monitors))

    def pooled_std(self):
        v = np.mean([self.vars[i] for i in self.vars], axis=0)
        return np.maximum(np.sqrt(v), MIN_STD)

    def distances(self, feat):
        """Distance from feat to each monitor's centroid, in std units."""
        std = self.pooled_std()
        return {
            i: float(np.linalg.norm((feat - m) / std)) for i, m in self.means.items()
        }

    def to_dict(self):
        return {
            "means": {str(i): v.tolist() for i, v in self.means.items()},
            "vars": {str(i): v.tolist() for i, v in self.vars.items()},
        }

    def from_dict(self, d):
        self.means = {int(i): np.array(v) for i, v in d["means"].items()}
        self.vars = {int(i): np.array(v) for i, v in d["vars"].items()}


class StableClassifier:
    """Smooths features and picks a monitor with hysteresis + dwell time,
    so the result doesn't flicker when you look near a boundary."""

    def __init__(self, model):
        self.model = model
        self.reset()

    def reset(self):
        self.smooth = None
        self.current = None
        self.candidate = None
        self.since = 0.0

    def update(self, feat, now=None):
        """Feed one feature vector. Returns (current_monitor, distances)."""
        now = time.time() if now is None else now
        if self.smooth is None:
            self.smooth = feat.copy()
        else:
            self.smooth = EMA_ALPHA * feat + (1 - EMA_ALPHA) * self.smooth

        d = self.model.distances(self.smooth)
        best = min(d, key=d.get)

        if self.current is None:
            self.current = best
        elif best != self.current and d[self.current] - d[best] > SWITCH_MARGIN:
            if self.candidate != best:
                self.candidate, self.since = best, now
            elif now - self.since >= DWELL_SECONDS:
                self.current, self.candidate = best, None
        else:
            self.candidate = None
        return self.current, d


def detect_monitors():
    """Return monitors sorted left-to-right (then top-to-bottom) so
    'Monitor 1' is stable between runs."""
    from screeninfo import get_monitors

    mons = [
        {
            "name": m.name or "",
            "x": m.x,
            "y": m.y,
            "w": m.width,
            "h": m.height,
            "primary": bool(getattr(m, "is_primary", False)),
        }
        for m in get_monitors()
    ]
    mons.sort(key=lambda m: (m["x"], m["y"]))
    return mons


def monitor_signature(monitors):
    """Used to tell whether the saved calibration matches the current setup."""
    return [[m["x"], m["y"], m["w"], m["h"]] for m in monitors]


def save_config(model, signature, camera_index, path=CONFIG_FILE):
    with open(path, "w") as f:
        json.dump(
            {
                "signature": signature,
                "camera_index": camera_index,
                "model": model.to_dict(),
            },
            f,
            indent=2,
        )


def load_config(path=CONFIG_FILE):
    if not os.path.exists(path):
        return None
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None
