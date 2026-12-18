"""embedder.py - hide a binary watermark inside the LL4 band by quantisation.

Embedding rule (quantisation index modulation on a lattice of step Q):
    bit 1 -> coefficient is moved to the nearest value congruent to S1 (mod Q)
    bit 0 -> coefficient is moved to the nearest value congruent to S2 (mod Q)
Extraction rule:
    r = c mod Q, then pick the closer of S1 / S2 using CIRCULAR distance on [0, Q).
"""
from __future__ import annotations

import secrets
from pathlib import Path

import numpy as np
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

from dwt_preprocessing import (
    apply_4level_dwt,
    load_and_binarize_watermark,
    load_and_prepare_cover,
    reconstruct_from_4level_dwt,
    reconstruct_rgb_from_ycrcb,
)
from key_manager import make_key, save_key

DEFAULT_S1_RATIO = 0.75  # S1 = 0.75 * Q  (symmetric margins around the decision point)
DEFAULT_S2_RATIO = 0.25  # S2 = 0.25 * Q
DEFAULT_Q = 48.0         # starting value only, the GA will tune it per image


def permutation_from_seed(seed: int, n: int = 1024) -> np.ndarray:
    """Secret pseudo-random order: bit i of the watermark goes to coefficient perm[i]."""
    return np.random.default_rng(int(seed)).permutation(n)


def whitening_mask(seed: int, n: int) -> np.ndarray:
    """Secret 0/1 mask derived from the seed. Bits are XOR-ed with it before embedding (and after
    extraction) so the embedded pattern is balanced (~50% ones) whatever the watermark looks like."""
    return np.random.default_rng([int(seed), 1]).integers(0, 2, n, dtype=np.uint8)


def _check_params(Q: float, S1: float, S2: float) -> None:
    if not (0 < S2 < S1 < Q):
        raise ValueError("Parameters must satisfy 0 < S2 < S1 < Q")


def embed_into_ll4(ll4, wm_bits, Q, S1, S2, seed) -> np.ndarray:
    """Embed wm_bits (side x side, 0/1) into ll4 and return the modified LL4 (float64)."""
    _check_params(Q, S1, S2)
    flat = np.asarray(ll4, dtype=np.float64).ravel().copy()
    bits = np.asarray(wm_bits, dtype=np.uint8).ravel()
    bits = bits ^ whitening_mask(seed, bits.size)   # whiten before embedding
    if bits.size > flat.size:
        raise ValueError("Watermark has more bits than LL4 has coefficients")
    perm = permutation_from_seed(seed, flat.size)

    # Coefficient that carries bit i
    idx = perm[: bits.size]
    c = flat[idx]
    # Target offset inside the quantisation cell for every bit
    target = np.where(bits == 1, S1, S2).astype(np.float64)
    # Nearest lattice point  k*Q + target  (smaller distortion than always using floor)
    k = np.round((c - target) / Q)
    flat[idx] = k * Q + target
    return flat.reshape(np.asarray(ll4).shape)


def _circular_distance(r: np.ndarray, s: float, Q: float) -> np.ndarray:
    """Distance between r and s on a circle of circumference Q."""
    d = np.abs(r - s)
    return np.minimum(d, Q - d)


def extract_bits_from_ll4(ll4, Q, S1, S2, seed, wm_side: int = 32) -> np.ndarray:
    """THE single extraction rule of the project. Returns (wm_side, wm_side) uint8."""
    _check_params(Q, S1, S2)
    flat = np.asarray(ll4, dtype=np.float64).ravel()
    n_bits = wm_side * wm_side
    perm = permutation_from_seed(seed, flat.size)
    c = flat[perm[:n_bits]]
    r = np.mod(c, Q)
    bits = (_circular_distance(r, S1, Q) < _circular_distance(r, S2, Q)).astype(np.uint8)
    bits = bits ^ whitening_mask(seed, n_bits)      # undo the whitening
    return bits.reshape(wm_side, wm_side)


def default_params(Q: float = DEFAULT_Q) -> tuple[float, float, float]:
    """Return (Q, S1, S2) with symmetric margins."""
    return Q, DEFAULT_S1_RATIO * Q, DEFAULT_S2_RATIO * Q


def build_watermarked_image(y, cr, cb, coeffs, wm_bits, Q, S1, S2, seed) -> np.ndarray:
    """Embed in LL4 -> IDWT -> merge with Cr/Cb -> uint8 RGB (512, 512, 3)."""
    ll4, _ = apply_4level_dwt(y)  # fresh LL4 (coeffs already available, kept for clarity)
    ll4_wm = embed_into_ll4(ll4, wm_bits, Q, S1, S2, seed)
    y_wm = reconstruct_from_4level_dwt(ll4_wm, coeffs)
    return reconstruct_rgb_from_ycrcb(y_wm, cr, cb)


def embed_watermark(
    cover_path,
    wm_path,
    owner: str = "",
    seed: int | None = None,
    use_ga: bool = True,
    ga_params: dict | None = None,
    key_path=None,
    fixed_params: tuple[float, float, float] | None = None,
    history_out: list | None = None,
):
    """Full embedding pipeline. Returns (watermarked_rgb uint8, key_dict).

    seed=None -> a fresh random seed is generated (normal app behaviour).
    Pass seed=42 explicitly for repeatable experiments.
    fixed_params=(Q, S1, S2) skips the GA (used for tests).
    history_out: optional list that receives the per-generation GA history (for plots).
    """
    if seed is None:
        seed = secrets.randbits(32)

    y, cr, cb, cover_rgb = load_and_prepare_cover(cover_path, target_size=(512, 512))
    wm_bits, _ = load_and_binarize_watermark(wm_path, wm_side=32)
    ll4, coeffs = apply_4level_dwt(y)

    if fixed_params is not None:
        Q, S1, S2 = fixed_params
    elif use_ga:
        try:
            from ga_optimizer import run_ga  # written later; imported lazily
        except ImportError as exc:
            raise ImportError("ga_optimizer.py is not available yet; use use_ga=False") from exc
        (Q, S1, S2), ga_history = run_ga(
            ll4=ll4, y=y, cr=cr, cb=cb, coeffs=coeffs, wm_bits=wm_bits,
            cover_rgb=cover_rgb, seed=seed, **(ga_params or {}),
        )
        if history_out is not None:
            history_out.extend(ga_history)
    else:
        Q, S1, S2 = default_params()

    watermarked = build_watermarked_image(y, cr, cb, coeffs, wm_bits, Q, S1, S2, seed)

    # Real measured quality against the resized cover (cover_rgb)
    metrics = {
        "psnr": float(peak_signal_noise_ratio(cover_rgb, watermarked, data_range=255)),
        "ssim": float(structural_similarity(cover_rgb, watermarked, channel_axis=2, data_range=255)),
    }
    key = make_key(Q, S1, S2, seed, wm_bits, owner=owner, embed_metrics=metrics)
    if key_path is not None:
        save_key(key, Path(key_path))
    return watermarked, key