"""run_demo.py - run the whole member-2 pipeline on the images found in data/.

    python run_demo.py                 # embed + test, saves only watermarked.png + key.json per image
    python run_demo.py --seed 42       # repeatable experiment (default seed is random)
    python run_demo.py --report        # also save overview.png, ga_history.png, results.csv

Two attack groups are measured:
  * "seen"      : the attacks the GA optimises against (numbers are optimistic by construction)
  * "held-out"  : attacks the GA never saw (a more honest estimate of robustness)
Every printed number is measured, nothing is assumed.
"""
from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from dwt_preprocessing import apply_4level_dwt, load_and_binarize_watermark, load_and_prepare_cover
from embedder import embed_watermark, extract_bits_from_ll4
from ga_optimizer import DEFAULT_ATTACKS, get_attack_function
from key_manager import load_key

ROOT = Path(__file__).resolve().parent
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp"}


# ---------------------------------------------------------------- held-out attacks (never used by the GA)
def heldout_attack(img: np.ndarray, name: str) -> np.ndarray:
    """Attacks that are NOT in the GA fitness. Fixed seeds so results repeat."""
    rng = np.random.default_rng(123)
    if name.startswith("jpeg_q"):
        q = int(name[6:])
        ok, enc = cv2.imencode(".jpg", cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, q])
        return cv2.cvtColor(cv2.imdecode(enc, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    if name == "gaussian_sigma5":
        return np.clip(np.round(img + rng.normal(0, 5.0, img.shape)), 0, 255).astype(np.uint8)
    if name == "salt_pepper_1pct":
        out = img.copy()
        mask = rng.random(img.shape[:2])
        out[mask < 0.005] = 0
        out[mask > 0.995] = 255
        return out
    if name == "median_3x3":
        return cv2.medianBlur(img, 3)
    if name == "rescale_75":
        h, w = img.shape[:2]
        small = cv2.resize(img, (int(w * 0.75), int(h * 0.75)), interpolation=cv2.INTER_AREA)
        return cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)
    if name == "brightness_plus15":
        return np.clip(img.astype(np.int16) + 15, 0, 255).astype(np.uint8)
    raise ValueError(name)


HELDOUT = ["jpeg_q50", "jpeg_q25", "gaussian_sigma5", "salt_pepper_1pct", "median_3x3", "rescale_75", "brightness_plus15"]


# ---------------------------------------------------------------- helpers
def find_images(folder: Path) -> list[Path]:
    return sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)


def pick_watermark(folder: Path) -> Path:
    found = find_images(folder)
    if not found:
        raise FileNotFoundError(f"No watermark image found in {folder}")
    if len(found) > 1:
        print(f"WARNING: {len(found)} images in {folder}; using {found[0].name}. Keep only one watermark file.")
    return found[0]


def get_extractor():
    """Use member 3's detector.py if present, otherwise the local equivalent."""
    try:
        from detector import extract_watermark  # type: ignore
        return extract_watermark, "detector.py"
    except ImportError:
        def local_extract(img_rgb: np.ndarray, key: dict) -> np.ndarray:
            y = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2YCrCb)[:, :, 0].astype(np.float64)
            ll4, _ = apply_4level_dwt(y)
            return extract_bits_from_ll4(ll4, key["Q"], key["S1"], key["S2"], key["seed"], key["wm_side"])
        return local_extract, "built-in extractor"


def ber(a, b) -> float:
    return float(np.mean(a != b))


def save_rgb(path: Path, img_rgb: np.ndarray) -> None:
    cv2.imwrite(str(path), cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR))


def process_one(cover_path: Path, wm_path: Path, out_root: Path, seed, fast: bool, owner: str, report: bool):
    out = out_root / cover_path.stem.replace(" ", "_")
    out.mkdir(parents=True, exist_ok=True)
    print(f"\n=== {cover_path.name} ===")

    ga_params = {"pop_size": 8, "generations": 12} if fast else {}
    history: list = []
    t0 = time.time()
    img, key = embed_watermark(cover_path, wm_path, owner=owner, seed=seed, use_ga=True,
                               ga_params=ga_params, key_path=out / "key.json", history_out=history)
    save_rgb(out / "watermarked.png", img)       # PNG only: JPEG would itself be an attack
    print(f"GA stopped after {len(history)} generation(s); total time {time.time() - t0:.1f} s")

    # From here on use the files on disk, exactly like a real user would
    key = load_key(out / "key.json")
    img_disk = cv2.cvtColor(cv2.imread(str(out / "watermarked.png")), cv2.COLOR_BGR2RGB)
    _, _, _, cover_rgb = load_and_prepare_cover(cover_path)
    wm_bits, _ = load_and_binarize_watermark(wm_path)
    extract, extractor_name = get_extractor()
    apply_attack, attack_source = get_attack_function()

    rows, extracted = [], {}
    def run(group, label, image, k=key):
        bits = extract(image, k)
        extracted[label] = bits
        rows.append((group, label, ber(bits, wm_bits), 1.0 - 2.0 * ber(bits, wm_bits)))

    for atk in DEFAULT_ATTACKS:                       # same attacks as the GA, but a different noise seed
        run("seen", atk, apply_attack(img_disk, atk, 1))
    for atk in HELDOUT:
        run("held-out", atk, heldout_attack(img_disk, atk))
    run("wrong key", "wrong_seed", img_disk, dict(key, seed=key["seed"] + 1))
    run("wrong key", "wrong_Q", img_disk, dict(key, Q=key["Q"] * 1.1, S1=key["S1"] * 1.1, S2=key["S2"] * 1.1))
    run("wrong key", "unmarked_cover", cover_rgb)

    m = key["embed_metrics"]
    print(f"Q={key['Q']:.2f}  S1={key['S1']:.2f}  S2={key['S2']:.2f}  seed={key['seed']}")
    print(f"PSNR={m['psnr']:.2f} dB  SSIM={m['ssim']:.4f}   (extractor: {extractor_name}; GA attacks: {attack_source})")
    print(f"{'group':<10}{'test':<20}{'BER':>8}{'NC(+-1)':>10}")
    for g, label, b, n in rows:
        print(f"{g:<10}{label:<20}{b:8.4f}{n:10.4f}")

    if report:
        with open(out / "results.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["image", "Q", "S1", "S2", "seed", "psnr", "ssim", "group", "test", "ber", "nc_pm1"])
            for g, label, b, n in rows:
                w.writerow([cover_path.name, key["Q"], key["S1"], key["S2"], key["seed"], m["psnr"], m["ssim"], g, label, b, n])
        show = [r for r in rows if r[0] != "wrong key"][:8]
        fig, ax = plt.subplots(2, 5, figsize=(17, 7))
        ax[0, 0].imshow(cover_rgb); ax[0, 0].set_title("cover (512x512)")
        ax[0, 1].imshow(img_disk); ax[0, 1].set_title(f"watermarked\nPSNR {m['psnr']:.1f} dB, SSIM {m['ssim']:.4f}")
        ax[0, 2].imshow(np.clip(np.abs(cover_rgb.astype(int) - img_disk.astype(int)).sum(axis=2) * 20, 0, 255), cmap="gray")
        ax[0, 2].set_title("difference x20")
        ax[0, 3].imshow(wm_bits, cmap="gray", vmin=0, vmax=1); ax[0, 3].set_title("original watermark")
        ax[0, 4].imshow(extracted["wrong_seed"], cmap="gray", vmin=0, vmax=1); ax[0, 4].set_title("wrong seed")
        for i, (g, label, b, n) in enumerate(show[:5]):
            ax[1, i].imshow(extracted[label], cmap="gray", vmin=0, vmax=1); ax[1, i].set_title(f"{label}\nBER {b:.3f}")
        for a in ax.ravel():
            a.set_xticks([]); a.set_yticks([])
        fig.tight_layout(); fig.savefig(out / "overview.png", dpi=110); plt.close(fig)
        if history:
            fig, a = plt.subplots(figsize=(6, 4))
            a.plot([h["best_fitness"] for h in history], label="best so far")
            a.plot([h["mean_fitness"] for h in history], label="mean")
            a.set_xlabel("generation"); a.set_ylabel("fitness"); a.legend(); a.set_title("GA convergence")
            fig.tight_layout(); fig.savefig(out / "ga_history.png", dpi=110); plt.close(fig)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=None, help="fixed secret seed (default: random)")
    ap.add_argument("--fast", action="store_true", help="smaller GA")
    ap.add_argument("--report", action="store_true", help="also save overview.png, ga_history.png, results.csv")
    ap.add_argument("--owner", default="")
    ap.add_argument("--out", default=str(ROOT / "results"))
    args = ap.parse_args()

    covers = find_images(ROOT / "data" / "cover")
    if not covers:
        raise FileNotFoundError("No cover images found in data/cover")
    wm_path = pick_watermark(ROOT / "data" / "watermark")
    print("Watermark:", wm_path.name, "| Covers:", ", ".join(p.name for p in covers))
    for c in covers:
        process_one(c, wm_path, Path(args.out), args.seed, args.fast, args.owner, args.report)
    print(f"\nDone. Files saved under: {args.out}")


if __name__ == "__main__":
    main()