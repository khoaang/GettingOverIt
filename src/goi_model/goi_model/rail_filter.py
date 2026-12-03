"""EKF on (s, eta): rail position and stroke efficiency (carriage motion per meter of commanded
stroke). Predict with the commanded stroke, update with the tag rail_position.

    f = RailFilter(s0=0.0)
    f.predict(0.03); f.update(0.026)
    u = f.next_stroke(target, stroke_max)
"""
import numpy as np

from goi_model import config


class RailFilter:
    def __init__(self, s0=0.0, cfg=None):
        c = (cfg or config.load('model.yaml'))['filter']
        self.meas_var = c['meas_sigma'] ** 2
        self.stroke_frac = c['stroke_sigma_frac']
        self.eta_drift = c['eta_drift']
        self.gate = c['gate']
        self.x = np.array([s0, c['eta0']], float)
        self.P = np.diag([self.meas_var, c['eta0_sigma'] ** 2])

    @property
    def s(self):
        return float(self.x[0])

    @property
    def eta(self):
        return float(self.x[1])

    def predict(self, u):
        F = np.array([[1.0, u], [0.0, 1.0]])
        self.x = np.array([self.x[0] + self.x[1] * u, self.x[1]])
        Q = np.diag([(self.stroke_frac * u) ** 2, self.eta_drift ** 2])
        self.P = F @ self.P @ F.T + Q

    def update(self, z):
        """Fuse a rail_position measurement. Returns False (and ignores it) if it's an outlier."""
        H = np.array([[1.0, 0.0]])
        y = z - self.x[0]
        S = (H @ self.P @ H.T).item() + self.meas_var
        if y * y > self.gate ** 2 * S:
            return False
        K = (self.P @ H.T / S).ravel()
        self.x = self.x + K * y
        self.P = (np.eye(2) - np.outer(K, H)) @ self.P
        self.x[1] = min(max(self.x[1], 0.05), 1.5)  # keep eta physical
        return True

    def next_stroke(self, target, stroke_max):
        """Commanded stroke expected to land on target (clipped to +-stroke_max)."""
        return float(np.clip((target - self.s) / max(self.eta, 0.05), -stroke_max, stroke_max))
