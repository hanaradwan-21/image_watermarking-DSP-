"""Image attacks used by the genetic algorithm and evaluation pipeline."""

from __future__ import annotations

import cv2
import numpy as np


ATTACK_NAMES = {
    "baseline",
    "gaussian_noise",
    "jpeg_q35",
    "rescale_50",
    "box_blur_3x3",
}


def apply_attack(image_rgb: np.ndarray, name: str, seed: int = 0) -> np.ndarray:
    """Apply one supported attack and return an RGB uint8 image of the same shape."""
    image = np.asarray(image_rgb)

    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("image_rgb must have shape (height, width, 3)")
    if image.dtype != np.uint8:
        raise TypeError("image_rgb must have dtype uint8")
    if image.size == 0:
        raise ValueError("image_rgb must not be empty")

    # Always work on a copy so the caller's input is never modified.
    image = image.copy()
    height, width = image.shape[:2]

    if name == "baseline":
        result = image

    elif name == "gaussian_noise":
        rng = np.random.default_rng(seed)
        noise = rng.normal(0.0, 3.0, image.shape)
        result = np.clip(
            np.round(image.astype(np.float64) + noise), 0, 255
        ).astype(np.uint8)

    elif name == "jpeg_q35":
        image_bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        success, encoded = cv2.imencode(
            ".jpg", image_bgr, [cv2.IMWRITE_JPEG_QUALITY, 35]
        )
        if not success:
            raise RuntimeError("OpenCV failed to encode the JPEG attack")
        decoded_bgr = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
        if decoded_bgr is None:
            raise RuntimeError("OpenCV failed to decode the JPEG attack")
        result = cv2.cvtColor(decoded_bgr, cv2.COLOR_BGR2RGB)

    elif name == "rescale_50":
        small = cv2.resize(
            image, (max(1, width // 2), max(1, height // 2)),
            interpolation=cv2.INTER_AREA,
        )
        result = cv2.resize(
            small, (width, height), interpolation=cv2.INTER_CUBIC
        )

    elif name == "box_blur_3x3":
        result = cv2.blur(image, (3, 3))

    else:
        raise ValueError(
            f"Unknown attack: {name}. Supported attacks: {sorted(ATTACK_NAMES)}"
        )

    if result.shape != image_rgb.shape or result.dtype != np.uint8:
        raise RuntimeError("Attack output must preserve shape and uint8 dtype")

    return np.ascontiguousarray(result)
