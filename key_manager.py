"""key_manager.py - create, save, load and validate the ownership key (key.json).

The key is the secret of the system: without it nothing can be extracted.
Only standard library + numpy are used here.
"""
from __future__ import annotations

import base64
import json
from datetime import datetime
from pathlib import Path

import numpy as np

KEY_VERSION = 1
LL_SIDE = 32  # 512 / 2**4: side of the LL4 band (fixed by the project design)

# Required fields and the Python types we accept for each one
_REQUIRED_FIELDS: dict[str, tuple[type, ...]] = {
    "version": (int,),
    "Q": (int, float),
    "S1": (int, float),
    "S2": (int, float),
    "seed": (int,),
    "wm_side": (int,),
    "watermark_bits_b64": (str,),
}


def bits_to_b64(bits: np.ndarray) -> str:
    """Pack a binary (0/1) array into bytes and encode as base64 text."""
    flat = np.asarray(bits, dtype=np.uint8).ravel()
    if not np.isin(flat, (0, 1)).all():
        raise ValueError("bits must contain only 0 and 1")
    return base64.b64encode(np.packbits(flat).tobytes()).decode("ascii")


def b64_to_bits(text: str, side: int = 32) -> np.ndarray:
    """Decode base64 text back to a (side, side) uint8 array of 0/1."""
    try:
        raw = base64.b64decode(text.encode("ascii"), validate=True)
    except Exception as exc:
        raise ValueError("watermark_bits_b64 is not valid base64") from exc
    bits = np.unpackbits(np.frombuffer(raw, dtype=np.uint8))
    if bits.size < side * side:
        raise ValueError("watermark_bits_b64 is too short for the given wm_side")
    return bits[: side * side].reshape(side, side).astype(np.uint8)


def make_key(
    Q: float,
    S1: float,
    S2: float,
    seed: int,
    wm_bits: np.ndarray,
    owner: str = "",
    embed_metrics: dict | None = None,
    wm_side: int = 32,
) -> dict:
    """Build the key dictionary (plain JSON-serialisable Python types only)."""
    key = {
        "version": KEY_VERSION,
        "Q": float(Q),
        "S1": float(S1),
        "S2": float(S2),
        "seed": int(seed),
        "wm_side": int(wm_side),
        "watermark_bits_b64": bits_to_b64(wm_bits),
        "owner": str(owner),
        "created": datetime.now().replace(microsecond=0).isoformat(),
        "embed_metrics": {k: float(v) for k, v in (embed_metrics or {}).items()},
    }
    validate_key(key)
    return key


def validate_key(key: dict) -> None:
    """Raise ValueError with a clear message if the key is missing fields or malformed."""
    if not isinstance(key, dict):
        raise ValueError("Key file must contain a JSON object")
    for name, types in _REQUIRED_FIELDS.items():
        if name not in key:
            raise ValueError(f"Key is missing required field: '{name}'")
        # bool is a subclass of int in Python, so reject it explicitly
        if isinstance(key[name], bool) or not isinstance(key[name], types):
            raise ValueError(f"Key field '{name}' has the wrong type")
    if key["version"] != KEY_VERSION:
        raise ValueError(f"Unsupported key version: {key['version']}")
    if not (0 < key["S2"] < key["S1"] < key["Q"]):
        raise ValueError("Key must satisfy 0 < S2 < S1 < Q")
    if not (0 < key["wm_side"] <= LL_SIDE):
        raise ValueError(f"Key wm_side must be between 1 and {LL_SIDE}")
    # Make sure the stored watermark can be decoded
    b64_to_bits(key["watermark_bits_b64"], key["wm_side"])


def save_key(key: dict, path: str | Path) -> None:
    """Validate and write the key to a JSON file."""
    validate_key(key)
    Path(path).write_text(json.dumps(key, indent=2, ensure_ascii=False), encoding="utf-8")


def load_key(path: str | Path) -> dict:
    """Read a key file and validate it. Raises ValueError with a readable message."""
    try:
        text = Path(path).read_text(encoding="utf-8")
        key = json.loads(text)
    except FileNotFoundError as exc:
        raise ValueError(f"Key file not found: {path}") from exc
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise ValueError("Key file is not valid JSON") from exc
    validate_key(key)
    return key