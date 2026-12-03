"""Push-stroke geometry, shared by locomotion_node, the statics check and the visualizer."""
import numpy as np


def stroke_points(delta, dir_base, pad_r, n):
    """Base-frame (x, y) pad path for one push stroke that moves the base by `delta` m along the
    rail. The planted pad sweeps the opposite way relative to the base, centred `pad_r` ahead.
    dir_base: the rail's +s direction in the base frame (2-vector)."""
    centre = np.array([pad_r, 0.0])
    start = centre + 0.5 * delta * np.asarray(dir_base, float)
    end = centre - 0.5 * delta * np.asarray(dir_base, float)
    return [tuple(start + (end - start) * i / (n - 1)) for i in range(n)]
