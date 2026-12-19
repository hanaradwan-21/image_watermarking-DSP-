"""Watermark similarity metrics and ownership decision."""

from __future__ import annotations

import numpy as np

from detector import extract_watermark
from key_manager import b64_to_bits, validate_key


# Set this only after measuring genuine-key and wrong-key BER distributions
# on the official saved PNG test images. Do not guess a threshold.
OWNERSHIP_BER_THRESHOLD: float | None = 0.2519531250


def _as_binary_array(bits: np.ndarray, name: str) -> np.ndarray:
    array = np.asarray(bits)
    if array.size == 0:
        raise ValueError(f"{name} must not be empty")
    if not np.isin(array, (0, 1)).all():
        raise ValueError(f"{name} must contain only binary values 0 and 1")
    return array.astype(np.uint8, copy=False)


def compute_ber(a: np.ndarray, b: np.ndarray) -> float:
    """Return the bit error rate between two equally shaped binary arrays."""
    first = _as_binary_array(a, "a")
    second = _as_binary_array(b, "b")
    if first.shape != second.shape:
        raise ValueError(
            f"Watermark shapes must match; got {first.shape} and {second.shape}"
        )
    return float(np.mean(first != second))


def compute_nc(a: np.ndarray, b: np.ndarray) -> float:
    """Return normalized correlation using bipolar (+1/-1) bit values."""
    ber = compute_ber(a, b)
    return float(1.0 - 2.0 * ber)


def verify_ownership(image_rgb: np.ndarray, key: dict) -> tuple[float, float, bool]:
    """Extract the watermark and compare it with the watermark stored in key.

    The ownership threshold intentionally remains unset until it is calibrated
    from real genuine-key and wrong-key experiments.
    """
    validate_key(key)

    extracted = extract_watermark(image_rgb, key)
    original = b64_to_bits(key["watermark_bits_b64"], key["wm_side"])

    ber = compute_ber(extracted, original)
    nc = float(1.0 - 2.0 * ber)

    if OWNERSHIP_BER_THRESHOLD is None:
        raise RuntimeError(
            "Ownership threshold has not been calibrated. "
            "Measure BER for genuine keys under the supported attacks and "
            "for wrong keys/unmarked images, then set "
            "OWNERSHIP_BER_THRESHOLD in verify.py."
        )

    if not 0.0 <= OWNERSHIP_BER_THRESHOLD < 0.5:
        raise ValueError("OWNERSHIP_BER_THRESHOLD must be in [0.0, 0.5)")

    is_owner = ber <= OWNERSHIP_BER_THRESHOLD
    return nc, ber, bool(is_owner)
