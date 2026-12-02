"""Controlled RGB changes for camera robustness evaluations."""

from math import isfinite

import numpy as np


def adjust_rgb(frames, *, brightness=0.0, contrast=1.0):
    """Apply an 8-bit offset and scale contrast around mid-gray in every view."""
    if not isfinite(brightness) or not isfinite(contrast) or contrast <= 0:
        raise ValueError("Brightness and contrast must be finite, with contrast greater than zero.")
    if frames.dtype != np.uint8 or frames.shape[-1:] != (3,):
        raise ValueError("Expected uint8 RGB frames.")
    if brightness == 0 and contrast == 1:
        return frames
    values = np.arange(256, dtype=np.float64)
    # Clip after the combined change to avoid wrapping or double quantization.
    table = np.rint((values - 128) * contrast + 128 + brightness).clip(0, 255).astype(np.uint8)
    return table[frames]
