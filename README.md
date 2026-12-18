# Invisible Image Watermarking

Invisible, robust image watermarking. A 32x32 binary watermark (star) is hidden in a 512x512 colour image
and recovered after attacks. Only the holder of `key.json` can extract it.

Pipeline: RGB -> YCrCb -> embed in Y -> 4-level Haar DWT -> LL4 (32x32 = 1024 coefficients = 1024 bits)
-> quantisation embedding. A Genetic Algorithm (GA) picks `(Q, S1, S2)` per image.

## Repo layout
```
data/cover/            lena_512x512.png, baboon_mandrill _512x512.jpeg (really 447x447)
data/watermark/        ONE square star image only
dwt_preprocessing.py   member 1  (done, do not edit)
key_manager.py         member 2  (done)
embedder.py            member 2  (done)
ga_optimizer.py        member 2  (done)
run_demo.py            member 2  (done)   python run_demo.py [--seed 42] [--report]
attacks.py             member 3  (todo)
detector.py            member 3  (todo)
verify.py              member 3  (todo)
app.py                 member 4  (todo)   streamlit run app.py
evaluate.py            member 4  (todo)
README.md              this file; member 4 extends it with final results
```
`results/`, `key.json`, `__pycache__/` are gitignored.

## Data flow
```
Embed:  cover + watermark + owner
        -> load_and_prepare_cover / load_and_binarize_watermark -> Y, Cr, Cb, cover_rgb, wm_bits
        -> apply_4level_dwt(Y) -> LL4, coeffs
        -> run_ga -> (Q, S1, S2) -> embed_into_ll4 -> modified LL4
        -> reconstruct_from_4level_dwt -> Y' -> reconstruct_rgb_from_ycrcb
        => watermarked RGB uint8 (save as PNG) + key.json

Verify: suspect image + key.json
        -> RGB -> YCrCb -> Y -> apply_4level_dwt -> LL4*
        -> extract_bits_from_ll4(LL4*, Q, S1, S2, seed) -> 32x32 bits
        -> compare with watermark stored in key (NC / BER) -> decision
```

## Files and contracts
**dwt_preprocessing.py** (member 1)
`load_and_prepare_cover(path) -> y, cr, cb (float64), cover_rgb (uint8)` |
`load_and_binarize_watermark(path, wm_side=32) -> wm_binary (uint8 0/1), wm_gray` |
`apply_4level_dwt(y) -> ll4, coeffs` | `reconstruct_from_4level_dwt(ll4, coeffs) -> y` |
`reconstruct_rgb_from_ycrcb(y, cr, cb) -> RGB uint8`

**key_manager.py**
`make_key(...)`, `save_key(key, path)`, `load_key(path)` (validates, raises `ValueError` with a clear message),
`bits_to_b64(bits)`, `b64_to_bits(text, side=32)`

**embedder.py**
- `permutation_from_seed(seed, n=1024)`; `whitening_mask(seed, n)` (XOR mask, balances the bits)
- `embed_into_ll4(ll4, wm_bits, Q, S1, S2, seed)`: moves each coefficient to the nearest `k*Q + S` (S1 = bit 1, S2 = bit 0)
- `extract_bits_from_ll4(ll4, Q, S1, S2, seed, wm_side=32)`: **the only extraction rule in the project**
  (`r = c mod Q`, nearest circular distance to S1/S2, undo whitening). Everyone must call it, never copy it.
- `embed_watermark(cover_path, wm_path, owner="", seed=None, use_ga=True, ga_params=None, key_path=None, fixed_params=None, history_out=None)`
  `-> (watermarked_rgb uint8 (512,512,3), key_dict)`. Takes FILE PATHS. `seed=None` = random seed (app behaviour).

**ga_optimizer.py**
`compute_q_range`, `repair_chromosome` (keeps 0 < S2 < S1 < Q with margins),
`run_ga(...) -> ((Q, S1, S2), history)`.
Fitness = 0.4 * PSNR_norm (35-42 dB) + 0.6 * mean NC(+-1) over 5 attacks; penalties if BER without attack != 0 or PSNR < 38.
Early stopping (patience 4). Uses `attacks.apply_attack` if the file exists, otherwise built-in temporary attacks.

**attacks.py** (member 3, required contract)
`apply_attack(image_rgb, name, seed=0) -> RGB uint8, same shape`, input never modified, fast, no file I/O.
Names (exact): `baseline`, `gaussian_noise` (sigma 3), `jpeg_q35`, `rescale_50`, `box_blur_3x3`.

**detector.py / verify.py** (member 3, required contract)
`extract_watermark(image_rgb, key) -> 32x32 uint8` (calls `extract_bits_from_ll4`)
`compute_nc(a, b)` (on +-1 values), `compute_ber(a, b)`, `verify_ownership(image_rgb, key) -> (nc, ber, is_owner)`

**run_demo.py**: finds images in `data/`, runs GA + embedding, saves `watermarked.png` + `key.json` per image
(`--report` adds `overview.png`, `ga_history.png`, `results.csv`), measures "seen" attacks (used by the GA)
and "held-out" attacks (not used by the GA), plus wrong-key tests. Uses `detector.py` if present.

## key.json
```json
{"version": 1, "Q": 102.38, "S1": 80.28, "S2": 24.21, "seed": 42, "wm_side": 32,
 "watermark_bits_b64": "...", "owner": "", "created": "2026-12-18T22:29:23",
 "embed_metrics": {"psnr": 42.2, "ssim": 0.991}}
```
Required: `version, Q, S1, S2, seed, wm_side, watermark_bits_b64`. Values above are one example run.

## Design decisions
- Random seed per embedding, stored in the key (seed 42 only for experiments).
- Q >= 32: smaller changes are erased by uint8 rounding even with no attack (measured).
- Whitening: the star is ~77% ones, so without it a wrong seed gives BER ~0.35 instead of ~0.5.
- NC on +-1 values (= 1 - 2*BER): plain 0/1 NC is biased by the 77% ones.
- Watermark image cropped to a square: the original became 49 pixels after resizing to 32x32.
- Output is always PNG (JPEG would be an attack).

## Measured results (member 2, seed 42, temporary attacks; re-measure with the official attacks.py)
| | lena | baboon |
|---|---|---|
| Q / PSNR / SSIM | 102.4 / 42.2 dB / 0.991 | 106.1 / 42.2 dB / 0.996 |
| BER: none, JPEG35, noise s=3, rescale 50% | 0 | 0 |
| BER: blur 3x3 | 0 | 0.020 |
| BER (held-out): JPEG25 / salt&pepper 1% / median 3x3 | 0.013 / 0.115 / 0.013 | 0.006 / 0.080 / 0.050 |
| BER (held-out): brightness +15 | **0.946** | **0.561** |
| BER: wrong seed / unmarked image | 0.488 / 0.485 | 0.488 / 0.504 |

## Known limits
- A brightness change breaks extraction (it shifts all LL4 coefficients).
- Cropping and resizing to a non-512 size are untested.
- No key = no extraction and no recovery. Marks from other tools cannot be read. A second mark may destroy the first.
- All images are resized to 512x512 (non-square ones get stretched).

## Test inputs for attacks / detector / verify / app
After `git pull` and `pip install -r requirements.txt`, run `python run_demo.py --seed 42` (about 10 seconds).
It creates `results/<image name>/watermarked.png` and `results/<image name>/key.json` for lena and baboon.
An image and its key must come from the same run. Wrong-key tests: use another seed, another Q,
or the key of the other image. `results/` is gitignored: everyone generates their own copy.

## Run
```
pip install -r requirements.txt     # Python 3.10+
python run_demo.py --seed 42
```

## Rules
Do not edit others' files without telling them. Images between modules are RGB uint8 (OpenCV is BGR).
Paths via `pathlib`. Every reported number must come from a real run.
