from pathlib import Path
import cv2
import numpy as np
import pywt


def load_and_prepare_cover(cover_path: str | Path, target_size: tuple[int, int] = (512, 512)):
    """Load a cover image, resize it for 4-level DWT, and extract YCrCb channels."""
    # Read the cover image from disk in BGR format (default in OpenCV)
    bgr = cv2.imread(str(cover_path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"Could not load cover image from: {cover_path}")

    # Resize image to (512, 512) so 4-level DWT yields a clean (32, 32) approximation band
    bgr_resized = cv2.resize(bgr, target_size, interpolation=cv2.INTER_AREA)

    # Convert BGR to RGB for standard color ordering
    cover_rgb = cv2.cvtColor(bgr_resized, cv2.COLOR_BGR2RGB)

    # Convert RGB to YCrCb to separate luminance (Y) from chrominance (Cr, Cb)
    ycrcb = cv2.cvtColor(cover_rgb, cv2.COLOR_RGB2YCrCb)

    # Cast channels to float64 to avoid precision loss or overflow in later math operations
    y_channel = ycrcb[:, :, 0].astype(np.float64)
    cr_channel = ycrcb[:, :, 1].astype(np.float64)
    cb_channel = ycrcb[:, :, 2].astype(np.float64)

    return y_channel, cr_channel, cb_channel, cover_rgb


def reconstruct_rgb_from_ycrcb(
    y_channel: np.ndarray, cr_channel: np.ndarray, cb_channel: np.ndarray
) -> np.ndarray:
    """Merge Y, Cr, and Cb channels back into an 8-bit RGB image."""
    # Round, clip to valid [0, 255] pixel range, and convert each channel to uint8
    y_u8 = np.clip(np.round(y_channel), 0, 255).astype(np.uint8)
    cr_u8 = np.clip(np.round(cr_channel), 0, 255).astype(np.uint8)
    cb_u8 = np.clip(np.round(cb_channel), 0, 255).astype(np.uint8)

    # Stack channels along the third axis and convert back to RGB
    ycrcb_merged = np.dstack((y_u8, cr_u8, cb_u8))
    return cv2.cvtColor(ycrcb_merged, cv2.COLOR_YCrCb2RGB)


def load_and_binarize_watermark(wm_path: str | Path, wm_side: int = 32):
    """Load a watermark image, resize it to (wm_side x wm_side), and binarize via Otsu."""
    # Read the watermark image directly in grayscale
    gray = cv2.imread(str(wm_path), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise FileNotFoundError(f"Could not load watermark image from: {wm_path}")

    # Resize watermark to (wm_side x wm_side) using INTER_AREA to reduce aliasing
    wm_resized = cv2.resize(gray, (wm_side, wm_side), interpolation=cv2.INTER_AREA)

    # Compute Otsu's optimal threshold automatically and binarize into {0, 255}
    _, wm_binary_255 = cv2.threshold(
        wm_resized, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    # Convert binary mask strictly to {0, 1} as uint8 bits
    wm_binary = (wm_binary_255 > 0).astype(np.uint8)

    return wm_binary, wm_resized


def apply_4level_dwt(y_channel: np.ndarray, wavelet: str = "haar"):
    """Apply 4-level 2D Discrete Wavelet Transform on the Y channel and return LL4 and full coeffs."""
    # Decompose the Y channel into 4 wavelet levels:
    # [LL4, (LH4, HL4, HH4), (LH3, HL3, HH3), (LH2, HL2, HH2), (LH1, HL1, HH1)]
    coeffs = pywt.wavedec2(y_channel, wavelet=wavelet, level=4)

    # Copy the 4th-level approximation subband (LL4), expected to be (32, 32) for a (512, 512) cover
    ll4 = coeffs[0].copy()

    return ll4, coeffs


def reconstruct_from_4level_dwt(
    modified_ll4: np.ndarray, original_coeffs: list, wavelet: str = "haar"
) -> np.ndarray:
    """Insert modified LL4 back into wavelet coefficients and reconstruct the Y channel via IDWT."""
    # Copy the coefficient list so the original structure is not mutated unexpectedly
    updated_coeffs = list(original_coeffs)

    # Replace the approximation band (index 0) with the updated LL4 subband
    updated_coeffs[0] = modified_ll4

    # Reconstruct the spatial Y channel using 4-level inverse 2D DWT
    reconstructed_y = pywt.waverec2(updated_coeffs, wavelet=wavelet)

    return reconstructed_y


if __name__ == "__main__":
    # Cover image path inside data/cover
    cover_file = Path(r"data\cover\lena_512x512.png")

    # Automatically pick the first image file inside data/watermark to avoid filename mismatches
    wm_candidates = [
        p
        for p in Path(r"data\watermark").iterdir()
        if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp"}
    ]
    if not wm_candidates:
        raise FileNotFoundError(r"No watermark image found inside data\watermark")
    wm_file = wm_candidates[0]
    print("Using watermark file:", wm_file)

    # 1. Load and prepare cover + watermark
    y, cr, cb, cover_rgb = load_and_prepare_cover(cover_file, target_size=(512, 512))
    wm_bin, wm_gray = load_and_binarize_watermark(wm_file, wm_side=32)

    # 2. Apply 4-level DWT and reconstruct Y via 4-level IDWT
    ll4, coeffs = apply_4level_dwt(y, wavelet="haar")
    y_reconstructed = reconstruct_from_4level_dwt(ll4, coeffs, wavelet="haar")
    rebuilt_rgb = reconstruct_rgb_from_ycrcb(y_reconstructed, cr, cb)

    # Print verification metrics
    print("Cover RGB shape:", cover_rgb.shape, "| dtype:", cover_rgb.dtype)
    print("Y channel shape:", y.shape, "| dtype:", y.dtype)
    print(
        "LL4 shape:",
        ll4.shape,
        "| min/max/std:",
        round(ll4.min(), 2),
        round(ll4.max(), 2),
        round(ll4.std(), 2),
    )
    print("Watermark binary shape:", wm_bin.shape, "| unique values:", np.unique(wm_bin))
    print(
        "Max Y reconstruction error (DWT -> IDWT):",
        np.max(np.abs(y - y_reconstructed)),
    )
    print(
        "Max RGB reconstruction error (RGB -> YCrCb -> DWT/IDWT -> RGB):",
        np.max(np.abs(cover_rgb.astype(int) - rebuilt_rgb.astype(int))),
    )