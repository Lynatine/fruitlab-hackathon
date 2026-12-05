"""Apply a bounded brightness correction to underexposed photos."""

import numpy as np


DEFAULT_DARK_EXPOSURE = {"median_max": 0.26, "p90_max": 0.69, "gamma": 0.74}


def correct_if_dark(photo, *, median_max, p90_max, gamma):
    preview = np.asarray(photo.convert("L").resize((96, 96)))
    median, p90 = np.quantile(preview, [0.50, 0.90]) / 255
    if median < median_max and p90 < p90_max:
        lut = [round(255 * (value / 255) ** gamma) for value in range(256)]
        return photo.point(lut * 3), True
    return photo, False
