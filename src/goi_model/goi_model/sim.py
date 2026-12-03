"""1-D rail sim: each stroke u moves the carriage eta * u (noisy), clamped to the end stops; the
tag reading is sometimes missing or wrong.

    ros2 run goi_model rail_sim --eta 0.6 --target 0.4
"""
import argparse

import numpy as np

from goi_model.rail_filter import RailFilter


class RailSim:
    def __init__(self, s0=0.0, eta=0.7, eta_noise=0.1, meas_sigma=0.002, dropout=0.2,
                 outlier=0.02, s_min=0.0, s_max=0.80, seed=0):
        self.s, self.eta, self.eta_noise = s0, eta, eta_noise
        self.meas_sigma, self.dropout, self.outlier = meas_sigma, dropout, outlier
        self.s_min, self.s_max = s_min, s_max
        self.rng = np.random.RandomState(seed)

    def stroke(self, u):
        e = max(0.0, self.eta * (1 + self.eta_noise * self.rng.randn()))
        self.s = min(max(self.s + e * u, self.s_min), self.s_max)

    def measure(self):
        """Tag-based rail position, or None if the tag wasn't seen."""
        r = self.rng.rand()
        if r < self.dropout:
            return None
        if r < self.dropout + self.outlier:
            return self.s + self.rng.uniform(-0.1, 0.1)  # misdetection
        return self.s + self.meas_sigma * self.rng.randn()


def move_base(sim, target, tol=0.01, stroke_max=0.05, max_strokes=40, use_filter=True, cfg=None,
              on_stroke=None):
    """The locomotion_node loop, with (use_filter) or without the EKF. Stops on the controller's own
    estimate. on_stroke(n, u, s_before, s_after, measurement or None, accepted, filter) is called
    after every stroke. Returns (ok, strokes, true final error, log)."""
    z = None
    while z is None:
        z = sim.measure()
    f = RailFilter(z, cfg)
    log, fresh = [], True
    for n in range(max_strokes):
        est = f.s if use_filter else z
        if fresh and abs(target - est) < tol:  # like locomotion_node: only stop on a fresh tag
            return True, n, abs(target - sim.s), log
        if use_filter:
            u = f.next_stroke(target, stroke_max)
        else:
            u = float(np.clip(target - z, -stroke_max, stroke_max))
        s_before = sim.s
        sim.stroke(u)
        f.predict(u)
        z_new = sim.measure()
        fresh = z_new is not None
        accepted = fresh and f.update(z_new)
        if fresh:
            z = z_new
        if on_stroke:
            on_stroke(n, u, s_before, sim.s, z_new, accepted, f)
        log.append((n, u, sim.s, f.s, f.eta, z_new))
    return False, max_strokes, abs(target - sim.s), log


def main(argv=None):
    ap = argparse.ArgumentParser(description='Simulate move_base on the rail.')
    ap.add_argument('--eta', type=float, default=0.6, help='true stroke efficiency')
    ap.add_argument('--target', type=float, default=0.40, help='m, from s = 0')
    ap.add_argument('--trials', type=int, default=200)
    a = ap.parse_args(argv)
    for use in (False, True):
        res = [move_base(RailSim(eta=a.eta, seed=i), a.target, use_filter=use) for i in range(a.trials)]
        ok = [r for r in res if r[0]]
        strokes = np.mean([r[1] for r in ok]) if ok else float('nan')
        miss = sum(r[2] > 0.01 for r in ok)
        err = np.mean([r[2] for r in ok]) * 1000 if ok else float('nan')
        print(f'{"EKF  " if use else "naive"}: {len(ok)}/{a.trials} stopped, mean strokes {strokes:.1f}, '
              f'mean true error {err:.1f} mm, {miss} stopped > 1 cm off')


if __name__ == '__main__':
    main()
