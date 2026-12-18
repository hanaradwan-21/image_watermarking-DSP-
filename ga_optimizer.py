"""ga_optimizer.py - Genetic Algorithm that picks the best (Q, S1, S2) for one cover image.

Chromosome : c = [Q, S1, S2]   (Q = quantisation step, S1 = offset of bit 1, S2 = offset of bit 0)
Constraint : 0 < S2 < S1 < Q with a safety margin (see repair_chromosome)
Fitness    : w1 * PSNR_norm + w2 * mean(NC over attacks), with penalties (see evaluate_chromosome)
"""
from __future__ import annotations

import cv2
import numpy as np
from skimage.metrics import peak_signal_noise_ratio

from dwt_preprocessing import apply_4level_dwt, reconstruct_from_4level_dwt, reconstruct_rgb_from_ycrcb
from embedder import default_params, embed_into_ll4, extract_bits_from_ll4

# ---- tunable constants (to be adjusted by experiment on the real images) ----
Q_FLOOR = 32.0          # below this the embedding is erased by uint8 rounding (measured in tests)
Q_CEIL = 160.0          # above this PSNR gets too low
MARGIN_RATIO = 0.10     # min distance (as a fraction of Q) between S-values and the cell edges
PSNR_LOW, PSNR_HIGH = 35.0, 42.0   # PSNR >= 42 dB counts as "invisible enough" (score 1); below 35 scores 0
DEFAULT_ATTACKS = ["baseline", "gaussian_noise", "jpeg_q35", "rescale_50", "box_blur_3x3"]


# ----------------------------------------------------------------------------
# Attacks: use member 3's attacks.py when it exists, otherwise a temporary copy
# ----------------------------------------------------------------------------
def _temp_attack(img_rgb: np.ndarray, name: str, seed: int = 0) -> np.ndarray:
    """Temporary stand-in for attacks.apply_attack (same signature, RGB uint8 in/out)."""
    if name == "baseline":
        return img_rgb.copy()
    if name == "gaussian_noise":
        noise = np.random.default_rng(seed).normal(0.0, 3.0, img_rgb.shape)
        return np.clip(np.round(img_rgb.astype(np.float64) + noise), 0, 255).astype(np.uint8)
    if name == "jpeg_q35":
        bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
        ok, enc = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 35])
        return cv2.cvtColor(cv2.imdecode(enc, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    if name == "rescale_50":
        h, w = img_rgb.shape[:2]
        small = cv2.resize(img_rgb, (w // 2, h // 2), interpolation=cv2.INTER_AREA)
        return cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)
    if name == "box_blur_3x3":
        return cv2.blur(img_rgb, (3, 3))
    raise ValueError(f"Unknown attack: {name}")


def get_attack_function():
    """Return (apply_attack, source_name). Prefers the real attacks.py of member 3."""
    try:
        from attacks import apply_attack  # type: ignore
        return apply_attack, "attacks.py"
    except ImportError:
        return _temp_attack, "temporary built-in attacks"


# ----------------------------------------------------------------------------
# Search space helpers
# ----------------------------------------------------------------------------
def compute_q_range(ll4: np.ndarray) -> tuple[float, float]:
    """Adaptive [Qmin, Qmax] from LL4 statistics (std and dynamic range)."""
    sigma = float(np.std(ll4))
    dyn_range = float(np.max(ll4) - np.min(ll4))
    q_min = max(Q_FLOOR, 0.05 * sigma)
    q_max = min(Q_CEIL, max(0.5 * sigma, 0.1 * dyn_range))
    q_max = max(q_max, q_min + 32.0)  # always leave some room to search
    return q_min, q_max


def repair_chromosome(c, q_range: tuple[float, float]) -> np.ndarray:
    """Force c = [Q, S1, S2] to satisfy: Q in range, 0 < S2 < S1 < Q, with safe margins."""
    q_min, q_max = q_range
    Q = float(np.clip(c[0], q_min, q_max))
    m = MARGIN_RATIO * Q
    s1 = float(np.clip(c[1], m, Q - m))
    s2 = float(np.clip(c[2], m, Q - m))
    if s1 < s2:                      # keep the order S2 < S1
        s1, s2 = s2, s1
    if s1 - s2 < 2 * m:              # keep both circular gaps >= 2m
        s1 = s2 + 2 * m
        if s1 > Q - m:
            s1 = Q - m
            s2 = s1 - 2 * m
    return np.array([Q, s1, s2], dtype=np.float64)


# ----------------------------------------------------------------------------
# Fitness
# ----------------------------------------------------------------------------
def _bits_from_rgb(img_rgb, Q, S1, S2, seed, wm_side=32):
    """uint8 RGB -> YCrCb -> Y -> 4-level DWT -> LL4 -> bits (same path as the detector)."""
    y = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2YCrCb)[:, :, 0].astype(np.float64)
    ll4, _ = apply_4level_dwt(y)
    return extract_bits_from_ll4(ll4, Q, S1, S2, seed, wm_side)


def _nc_bipolar(a: np.ndarray, b: np.ndarray) -> float:
    """NC on +/-1 values = 1 - 2*BER. (Avoids the bias of plain 0/1 NC when most bits are 1.)"""
    return 1.0 - 2.0 * float(np.mean(a != b))


def evaluate_chromosome(c, ctx: dict) -> dict:
    """Embed with c, measure PSNR and the extraction quality under every attack."""
    Q, S1, S2 = c
    ll4_wm = embed_into_ll4(ctx["ll4"], ctx["wm_bits"], Q, S1, S2, ctx["seed"])
    y_wm = reconstruct_from_4level_dwt(ll4_wm, ctx["coeffs"])
    img = reconstruct_rgb_from_ycrcb(y_wm, ctx["cr"], ctx["cb"])
    psnr = float(peak_signal_noise_ratio(ctx["cover_rgb"], img, data_range=255))

    ncs, bers = {}, {}
    for name in ctx["attacks"]:
        attacked = ctx["apply_attack"](img, name, 0)           # fixed attack seed -> repeatable
        bits = _bits_from_rgb(attacked, Q, S1, S2, ctx["seed"], ctx["wm_bits"].shape[0])
        ncs[name] = _nc_bipolar(bits, ctx["wm_bits"])
        bers[name] = float(np.mean(bits != ctx["wm_bits"]))

    w1, w2 = ctx["weights"]
    psnr_norm = float(np.clip((psnr - PSNR_LOW) / (PSNR_HIGH - PSNR_LOW), 0.0, 1.0))
    mean_nc = float(np.mean([max(v, 0.0) for v in ncs.values()]))
    fitness = w1 * psnr_norm + w2 * mean_nc
    if "baseline" in bers and bers["baseline"] > 0:             # must survive with no attack
        fitness -= 1.0 + bers["baseline"]
    if psnr < ctx["min_psnr"]:                                   # visible distortion penalty
        fitness -= (ctx["min_psnr"] - psnr) / 10.0
    return {"fitness": fitness, "psnr": psnr, "nc": ncs, "ber": bers}


# ----------------------------------------------------------------------------
# GA operators
# ----------------------------------------------------------------------------
def _init_population(n, q_range, rng):
    pop = []
    for _ in range(n):
        Q = rng.uniform(*q_range)
        pop.append(repair_chromosome([Q, rng.uniform(0.5 * Q, Q), rng.uniform(0, 0.5 * Q)], q_range))
    # one sensible individual (symmetric S values) so the search always has a safe candidate
    q_mid = 0.5 * (q_range[0] + q_range[1])
    pop[0] = repair_chromosome(default_params(q_mid), q_range)
    return pop


def _tournament(pop, fit, rng, k=3):
    idx = rng.choice(len(pop), size=min(k, len(pop)), replace=False)
    return pop[idx[np.argmax([fit[i] for i in idx])]]


def _crossover(p1, p2, rng):
    """Arithmetic crossover: each gene is a random blend of the two parents."""
    a = rng.uniform(0, 1, size=3)
    return a * p1 + (1 - a) * p2


def _mutate(c, q_range, rng, rate=0.3):
    """Gaussian mutation, step size = 10% of the Q search range."""
    c = c.copy()
    step = 0.10 * (q_range[1] - q_range[0])
    for g in range(3):
        if rng.random() < rate:
            c[g] += rng.normal(0, step if g == 0 else step * 0.5)
    return c


def run_ga(
    ll4, y=None, cr=None, cb=None, coeffs=None, wm_bits=None, cover_rgb=None, seed=0,
    pop_size: int = 12, generations: int = 20, attacks: list[str] | None = None,
    weights: tuple[float, float] = (0.4, 0.6), min_psnr: float = 38.0,
    elite: int = 2, mutation_rate: float = 0.3, ga_seed: int | None = None, verbose: bool = False,
    patience: int = 4, min_delta: float = 1e-3,
):
    """Run the GA. Returns ((Q, S1, S2), history). history = list of dicts per generation.

    Early stopping: stop when the best fitness improved by less than min_delta for `patience`
    generations in a row (set patience=0 to always run all generations).
    """
    apply_attack, attack_source = get_attack_function()
    ctx = {
        "ll4": ll4, "coeffs": coeffs, "cr": cr, "cb": cb, "wm_bits": wm_bits, "cover_rgb": cover_rgb,
        "seed": seed, "attacks": attacks or DEFAULT_ATTACKS, "apply_attack": apply_attack,
        "weights": weights, "min_psnr": min_psnr,
    }
    rng = np.random.default_rng(ga_seed if ga_seed is not None else (int(seed) ^ 0x9E3779B9))
    q_range = compute_q_range(ll4)
    pop = _init_population(pop_size, q_range, rng)
    history, best, stale = [], None, 0

    for gen in range(generations):
        results = [evaluate_chromosome(c, ctx) for c in pop]
        fit = [r["fitness"] for r in results]
        order = np.argsort(fit)[::-1]
        improved = best is None or fit[order[0]] > best["fitness"] + min_delta
        if best is None or fit[order[0]] > best["fitness"]:
            best = {**results[order[0]], "c": pop[order[0]].copy()}
        stale = 0 if improved else stale + 1
        history.append({
            "generation": gen, "best_fitness": float(best["fitness"]),
            "gen_best_fitness": float(fit[order[0]]), "mean_fitness": float(np.mean(fit)),
            "best_Q": float(best["c"][0]), "best_psnr": best["psnr"],
        })
        if verbose:
            print(f"  gen {gen:2d}  best fitness {best['fitness']:.4f}  Q={best['c'][0]:.1f}  "
                  f"PSNR={best['psnr']:.2f}  [{attack_source}]")
        if patience and stale >= patience:   # early stop: no meaningful progress
            break
        # next generation: elitism + tournament selection + crossover + mutation + repair
        nxt = [pop[i].copy() for i in order[:elite]]
        while len(nxt) < pop_size:
            child = _crossover(_tournament(pop, fit, rng), _tournament(pop, fit, rng), rng)
            nxt.append(repair_chromosome(_mutate(child, q_range, rng, mutation_rate), q_range))
        pop = nxt

    Q, S1, S2 = (float(v) for v in best["c"])
    return (Q, S1, S2), history