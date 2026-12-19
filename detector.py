"""Watermark extraction from an RGB image using the supplied secret key."""

from __future__ import annotations

import cv2
import numpy as np

from dwt_preprocessing import apply_4level_dwt
from embedder import extract_bits_from_ll4
from key_manager import validate_key


def extract_watermark(image_rgb: np.ndarray, key: dict) -> np.ndarray:
    """Extract and return the 32x32 (or key-defined size) uint8 watermark."""
    image = np.asarray(image_rgb)

    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("image_rgb must have shape (height, width, 3)")
    if image.dtype != np.uint8:
        raise TypeError("image_rgb must have dtype uint8")
    if image.size == 0:
        raise ValueError("image_rgb must not be empty")

    # Validate the complete key and preserve key_manager's readable errors.
    validate_key(key)

    # The project convention is RGB uint8; OpenCV performs RGB -> YCrCb here.
    y_channel = cv2.cvtColor(image, cv2.COLOR_RGB2YCrCb)[:, :, 0]
    y_channel = y_channel.astype(np.float64)

    ll4, _ = apply_4level_dwt(y_channel)

    # Keep the project's single, canonical extraction and de-whitening rule.
    watermark = extract_bits_from_ll4(
        ll4,
        key["Q"],
        key["S1"],
        key["S2"],
        key["seed"],
        key["wm_side"],
    )

    return np.asarray(watermark, dtype=np.uint8)
