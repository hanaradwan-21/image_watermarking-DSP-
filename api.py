from __future__ import annotations

import base64
import json
import tempfile
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from attacks import apply_attack
from detector import extract_watermark
from embedder import embed_watermark
from key_manager import validate_key
from verify import OWNERSHIP_BER_THRESHOLD, verify_ownership

BASE_DIR = Path(__file__).resolve().parent
WEB_DIR = BASE_DIR / "web"

app = FastAPI(title="Image Watermarking API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

if WEB_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")


def _encode_png_base64(image_rgb: np.ndarray) -> str:
    arr = np.asarray(image_rgb, dtype=np.uint8)
    if arr.ndim == 2:
        bgr_or_gray = arr
    elif arr.ndim == 3 and arr.shape[2] == 3:
        bgr_or_gray = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
    else:
        raise ValueError(f"Unsupported image shape for PNG encoding: {arr.shape}")

    ok, encoded = cv2.imencode(".png", bgr_or_gray)
    if not ok:
        raise RuntimeError("Failed to encode image as PNG.")
    return base64.b64encode(encoded.tobytes()).decode("ascii")


def _decode_image_rgb(raw_bytes: bytes, label: str) -> np.ndarray:
    if not raw_bytes:
        raise HTTPException(status_code=400, detail=f"{label} file is empty.")
    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is None:
        raise HTTPException(status_code=400, detail=f"Invalid {label} image format.")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def _parse_key_bytes(raw_bytes: bytes) -> dict:
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="key.json file is empty.")
    try:
        key_dict = json.loads(raw_bytes.decode("utf-8"))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid JSON in key file: {exc}") from exc

    if not isinstance(key_dict, dict):
        raise HTTPException(status_code=400, detail="key.json must contain a JSON object.")

    try:
        validate_key(key_dict)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid key schema: {exc}") from exc

    return key_dict


@app.get("/")
def serve_frontend():
    index_path = WEB_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="web/index.html not found.")
    return FileResponse(str(index_path))


@app.get("/api/health")
def health_check():
    return {
        "status": "ok",
        "message": "Watermarking backend is ready",
        "ownership_ber_threshold": OWNERSHIP_BER_THRESHOLD,
        "attacks": [
            "baseline",
            "gaussian_noise",
            "jpeg_q35",
            "rescale_50",
            "box_blur_3x3",
        ],
    }


@app.post("/api/embed")
async def embed_endpoint(
    cover: UploadFile = File(...),
    watermark: UploadFile = File(...),
    owner: str = Form(""),
    seed: int | None = Form(None),
    use_ga: bool = Form(True),
):
    try:
        cover_bytes = await cover.read()
        wm_bytes = await watermark.read()
        cover_rgb = _decode_image_rgb(cover_bytes, "cover")
        _ = _decode_image_rgb(wm_bytes, "watermark")

        cover_suffix = Path(cover.filename or "cover.png").suffix or ".png"
        wm_suffix = Path(watermark.filename or "wm.png").suffix or ".png"

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            cover_path = tmp_path / f"cover{cover_suffix}"
            wm_path = tmp_path / f"wm{wm_suffix}"
            cover_path.write_bytes(cover_bytes)
            wm_path.write_bytes(wm_bytes)

            watermarked_rgb, key_dict = embed_watermark(
                cover_path=cover_path,
                wm_path=wm_path,
                owner=owner,
                seed=seed,
                use_ga=use_ga,
            )

        cover_512 = cv2.resize(cover_rgb, (512, 512), interpolation=cv2.INTER_AREA)
        metrics = key_dict.get("embed_metrics", {})

        return {
            "cover_png_base64": _encode_png_base64(cover_512),
            "watermarked_png_base64": _encode_png_base64(watermarked_rgb),
            "key": key_dict,
            "metrics": metrics,
        }
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/api/verify")
async def verify_endpoint(
    suspect: UploadFile = File(...),
    key_file: UploadFile = File(...),
    attack: str = Form("baseline"),
    attack_seed: int = Form(0),
):
    try:
        suspect_bytes = await suspect.read()
        key_bytes = await key_file.read()

        image_rgb = _decode_image_rgb(suspect_bytes, "suspect")
        key_dict = _parse_key_bytes(key_bytes)

        if attack != "baseline":
            image_rgb = apply_attack(image_rgb, attack, seed=attack_seed)

        nc, ber, is_owner = verify_ownership(image_rgb, key_dict)
        extracted = np.asarray(extract_watermark(image_rgb, key_dict), dtype=np.uint8)

        # Upscale 32x32 binary watermark so it is clearly visible in the browser.
        wm_vis = np.repeat(np.repeat(extracted * 255, 10, axis=0), 10, axis=1)

        return {
            "attack_applied": attack,
            "attack_seed": int(attack_seed),
            "nc": float(nc),
            "ber": float(ber),
            "threshold": float(OWNERSHIP_BER_THRESHOLD),
            "is_owner": bool(is_owner),
            "owner": key_dict.get("owner", ""),
            "key_summary": {
                "Q": key_dict.get("Q"),
                "S1": key_dict.get("S1"),
                "S2": key_dict.get("S2"),
                "seed": key_dict.get("seed"),
                "wm_side": key_dict.get("wm_side"),
            },
            "extracted_wm_base64": _encode_png_base64(wm_vis),
            "tested_image_base64": _encode_png_base64(image_rgb),
        }
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc