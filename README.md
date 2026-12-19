```markdown
# Invisible Image Watermarking

Invisible, robust image watermarking with a FastAPI backend and interactive web UI. A 32x32 binary watermark (star) is hidden in a 512x512 colour image and recovered after attacks. Only the holder of `key.json` can extract it.

Pipeline: RGB -> YCrCb -> embed in Y -> 4-level Haar DWT -> LL4 (32x32 = 1024 coefficients = 1024 bits)
-> quantisation embedding. A Genetic Algorithm (GA) picks `(Q, S1, S2)` per image.

## Repo layout
```text
data/cover/            lena_512x512.png, baboon_mandrill _512x512.jpeg (really 447x447)
data/watermark/        ONE square star image only
web/                   index.html (interactive Embed / Verify & Attacks UI)
api.py                 FastAPI backend (/, /api/health, /api/embed, /api/verify)
dwt_preprocessing.py   4-level DWT & YCrCb helpers
key_manager.py         key creation, validation, save/load, base64 bit helpers
embedder.py            GA-assisted embedding + canonical extraction rule
ga_optimizer.py        GA parameter search for (Q, S1, S2)
run_demo.py            CLI demo & report generator (python run_demo.py [--seed 42] [--report])
attacks.py             attack suite (baseline, gaussian_noise, jpeg_q35, rescale_50, box_blur_3x3)
detector.py            watermark extraction from RGB image + key
verify.py              BER, NC, and ownership verification (OWNERSHIP_BER_THRESHOLD = 0.2519531250)
README.md              project documentation and benchmark results

```

`venv/`, `results/`, `key.json`, `watermarked*.png`, `__pycache__/` are gitignored.

## Data flow

```text
Embed:  cover + watermark + owner (+ optional seed, use_ga)
        -> load_and_prepare_cover / load_and_binarize_watermark -> Y, Cr, Cb, cover_rgb, wm_bits
        -> apply_4level_dwt(Y) -> LL4, coeffs
        -> run_ga -> (Q, S1, S2) -> embed_into_ll4 -> modified LL4
        -> reconstruct_from_4level_dwt -> Y' -> reconstruct_rgb_from_ycrcb
        => watermarked RGB uint8 (PNG) + key.json

Verify: suspect image + key.json (+ optional attack & attack_seed)
        -> optional apply_attack(image_rgb, attack, seed=attack_seed)
        -> RGB -> YCrCb -> Y -> apply_4level_dwt -> LL4*
        -> extract_bits_from_ll4(LL4*, Q, S1, S2, seed, wm_side) -> 32x32 bits
        -> verify_ownership(image_rgb, key) -> (nc, ber, is_owner)

```

## Files and contracts

**dwt_preprocessing.py**
`load_and_prepare_cover(path) -> y, cr, cb (float64), cover_rgb (uint8)` |
`load_and_binarize_watermark(path, wm_side=32) -> wm_binary (uint8 0/1), wm_gray` |
`apply_4level_dwt(y) -> ll4, coeffs` | `reconstruct_from_4level_dwt(ll4, coeffs) -> y` |
`reconstruct_rgb_from_ycrcb(y, cr, cb) -> RGB uint8`

**key_manager.py**
`make_key(...)`, `save_key(key, path)`, `load_key(path)`, `validate_key(key)`,
`bits_to_b64(bits)`, `b64_to_bits(text, side=32)`

**embedder.py**

* `permutation_from_seed(seed, n=1024)`; `whitening_mask(seed, n)` (XOR mask, balances the bits)
* `embed_into_ll4(ll4, wm_bits, Q, S1, S2, seed)`: moves each coefficient to the nearest `k*Q + S` (S1 = bit 1, S2 = bit 0)
* `extract_bits_from_ll4(ll4, Q, S1, S2, seed, wm_side=32)`: **the only extraction rule in the project**
(`r = c mod Q`, nearest circular distance to S1/S2, undo whitening). Everyone must call it, never copy it.
* `embed_watermark(cover_path, wm_path, owner="", seed=None, use_ga=True, ga_params=None, key_path=None, fixed_params=None, history_out=None)`
`-> (watermarked_rgb uint8 (512,512,3), key_dict)`. Takes FILE PATHS. `seed=None` = random seed.

**ga_optimizer.py**
`compute_q_range`, `repair_chromosome` (keeps 0 < S2 < S1 < Q with margins),
`run_ga(...) -> ((Q, S1, S2), history)`.
Fitness = 0.4 * PSNR_norm (35-42 dB) + 0.6 * mean NC(+-1) over 5 attacks; penalties if BER without attack != 0 or PSNR < 38.
Early stopping (patience 4). Uses `attacks.apply_attack` when available.

**attacks.py**
`apply_attack(image_rgb, name, seed=0) -> RGB uint8, same shape`, input never modified, fast, no file I/O.
Names (exact): `baseline`, `gaussian_noise` (sigma 3), `jpeg_q35`, `rescale_50`, `box_blur_3x3`.

**detector.py / verify.py**
`extract_watermark(image_rgb, key) -> 32x32 uint8` (calls `extract_bits_from_ll4`)
`compute_nc(a, b)` (on +-1 values), `compute_ber(a, b)`, `verify_ownership(image_rgb, key) -> (nc, ber, is_owner)`
`OWNERSHIP_BER_THRESHOLD = 0.2519531250`

**api.py & web/index.html**

* `GET /` — serves `web/index.html`
* `GET /api/health` — returns API status, ownership threshold, and supported attack names
* `POST /api/embed` — multipart upload (`cover`, `watermark`, `owner`, `seed`, `use_ga`) -> cover/watermarked PNG base64, `key`, `metrics`
* `POST /api/verify` — multipart upload (`suspect`, `key_file`, `attack`, `attack_seed`) -> `nc`, `ber`, `threshold`, `is_owner`, extracted 32x32 watermark & tested image base64

**run_demo.py**: finds images in `data/`, runs GA + embedding, saves `watermarked.png` + `key.json` per image
(`--report` adds `overview.png`, `ga_history.png`, `results.csv`), evaluates seen/held-out attacks and wrong-key tests.

## key.json

```json
{
  "version": 1,
  "Q": 102.38,
  "S1": 80.28,
  "S2": 24.21,
  "seed": 42,
  "wm_side": 32,
  "watermark_bits_b64": "...",
  "owner": "",
  "created": "2026-12-18T22:29:23",
  "embed_metrics": {"psnr": 42.2, "ssim": 0.991}
}

```

Required: `version, Q, S1, S2, seed, wm_side, watermark_bits_b64`. Values above are one example run.

## Design decisions

* Random seed per embedding, stored in the key (seed 42 only for experiments).
* Q >= 32: smaller changes are erased by uint8 rounding even with no attack (measured).
* Whitening: the star is ~77% ones, so without it a wrong seed gives BER ~0.35 instead of ~0.5.
* NC on +-1 values (= 1 - 2*BER): plain 0/1 NC is biased by the 77% ones.
* Watermark image cropped to a square: the original became 49 pixels after resizing to 32x32.
* Output is always PNG (JPEG would be an attack).

## Measured results (seed 42 reference run)

|  | lena | baboon |
| --- | --- | --- |
| Q / PSNR / SSIM | 102.4 / 42.2 dB / 0.991 | 106.1 / 42.2 dB / 0.996 |
| BER: none, JPEG35, noise s=3, rescale 50% | 0 | 0 |
| BER: blur 3x3 | 0 | 0.020 |
| BER (held-out): JPEG25 / salt&pepper 1% / median 3x3 | 0.013 / 0.115 / 0.013 | 0.006 / 0.080 / 0.050 |
| BER (held-out): brightness +15 | **0.946** | **0.561** |
| BER: wrong seed / unmarked image | 0.488 / 0.485 | 0.488 / 0.504 |

## Known limits

* A brightness change breaks extraction (it shifts all LL4 coefficients).
* Cropping and resizing to a non-512 size are untested.
* No key = no extraction and no recovery. Marks from other tools cannot be read. A second mark may destroy the first.
* All images are resized to 512x512 (non-square ones get stretched).

## Run

### CLI demo

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python run_demo.py --seed 42

```

### FastAPI backend + Web UI

```powershell
python -m pip install fastapi uvicorn python-multipart
uvicorn api:app --reload --port 8000

```

Open `http://127.0.0.1:8000/` for the Web UI or `http://127.0.0.1:8000/docs` for Swagger UI.

## Rules

Do not edit others' files without telling them. Images between modules are RGB uint8 (OpenCV is BGR).
Paths via `pathlib`. Every reported number must come from a real run.

```

```
