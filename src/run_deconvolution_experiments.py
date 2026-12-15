"""
Ejecuta los experimentos de deconvolución 2D (aplicación práctica de problemas
inversos lineales) y genera las figuras y el resumen JSON para el informe.

Casos experimentales:
1. Fantoma geométrico de alto contraste + desenfoque por movimiento horizontal
   (kernel separable asimétrico: movimiento 1D en columnas + suavizado leve en filas).
2. Textura suave multi-frecuencia + desenfoque gaussiano 2D simétrico.

En ambos casos se evita el crimen inverso generando los datos observados en una
malla 2x más fina con convolución física y submuestreo posterior antes de añadir
ruido gaussiano aditivo.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import optimize, signal

from deconvolution_2d import (
    KroneckerSVD,
    compute_kronecker_svd,
    forward_separable,
    gaussian_kernel_1d,
    motion_kernel_1d,
    solve_direct_2d,
    solve_tikhonov_2d,
    solve_tsvd_2d,
    build_truncated_convolution_matrix,
)

ROOT = Path(__file__).resolve().parent.parent
FIG_DIR = ROOT / "figures"
RES_DIR = ROOT / "results"

plt.rcParams.update(
    {
        "font.size": 10,
        "axes.titlesize": 10.5,
        "axes.labelsize": 9.5,
        "legend.fontsize": 8.5,
        "figure.dpi": 150,
    }
)


def make_geometric_phantom(n: int) -> np.ndarray:
    """Genera un fantoma geométrico 2D en [0, 1] con bordes marcados."""
    y, x = np.mgrid[0:n, 0:n] / float(n)
    img = np.zeros((n, n), dtype=float)
    # Marco rectangular exterior
    img[(x >= 0.12) & (x <= 0.88) & (y >= 0.12) & (y <= 0.88)] = 0.25
    # Disco principal
    r1 = np.sqrt((x - 0.38) ** 2 + (y - 0.42) ** 2)
    img[r1 <= 0.18] = 0.85
    # Anillo oscuro interior
    img[(r1 <= 0.10) & (r1 >= 0.05)] = 0.15
    # Bloque rectangular brillante
    img[(x >= 0.58) & (x <= 0.82) & (y >= 0.22) & (y <= 0.52)] = 0.95
    # Barra estrecha inferior (alta frecuencia espacial)
    img[(x >= 0.22) & (x <= 0.78) & (y >= 0.68) & (y <= 0.75)] = 0.70
    # Pequeño cuadrado de contraste
    img[(x >= 0.64) & (x <= 0.74) & (y >= 0.30) & (y <= 0.40)] = 0.35
    return img


def make_smooth_texture(n: int) -> np.ndarray:
    """Genera una textura suave multi-frecuencia con envolvente en [0, 1]."""
    y, x = np.mgrid[0:n, 0:n] / float(n)
    env = np.sin(np.pi * x) * np.sin(np.pi * y)
    waves = (
        0.5
        + 0.28 * np.sin(2.0 * np.pi * x) * np.cos(2.0 * np.pi * y)
        + 0.18 * np.cos(4.0 * np.pi * x + 3.0 * np.pi * y)
        + 0.35 * np.exp(-35.0 * ((x - 0.35) ** 2 + (y - 0.65) ** 2))
    )
    img = env * waves
    img = np.clip(img, 0.0, 1.0)
    return img


def simulate_without_inverse_crime(
    make_scene_fn,
    u_fine: np.ndarray,
    v_fine: np.ndarray,
    n: int,
    noise_std: float,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Genera X_true (n x n) y Y_obs en malla 2x fina para evitar el crimen inverso."""
    X_fine = make_scene_fn(2 * n)
    K_fine = np.outer(u_fine, v_fine)
    Y_fine = signal.convolve2d(X_fine, K_fine, mode="same", boundary="fill", fillvalue=0.0)

    # Submuestreo 2x2 por promedio de bloque
    X_true = X_fine.reshape(n, 2, n, 2).mean(axis=(1, 3))
    Y_clean = Y_fine.reshape(n, 2, n, 2).mean(axis=(1, 3))

    rng = np.random.default_rng(seed)
    noise = rng.normal(0.0, noise_std, size=Y_clean.shape) if noise_std > 0 else np.zeros_like(Y_clean)
    Y_obs = Y_clean + noise
    delta = float(np.linalg.norm(noise))
    return X_true, Y_clean, Y_obs, delta


def select_lambda_morozov_2d(
    Y: np.ndarray,
    ksvd: KroneckerSVD,
    T_u: np.ndarray,
    T_v: np.ndarray,
    delta: float,
    tau: float = 1.05,
) -> float:
    """Selecciona lambda* en Tikhonov 2D mediante el principio de discrepancia de Morozov."""
    target = tau * delta
    Y_hat = ksvd.U_u.T @ Y @ ksvd.U_v
    s2 = ksvd.s_grid**2

    def discrepancy(log_lam: float) -> float:
        lam = 10.0**log_lam
        # ||T_u X_lam T_v^T - Y||_F = ||(s^2/(s^2+lam^2) - 1) * Y_hat||_F
        res_spec = (lam**2 / (s2 + lam**2)) * Y_hat
        return float(np.linalg.norm(res_spec)) - target

    lo, hi = -8.0, 2.0
    f_lo, f_hi = discrepancy(lo), discrepancy(hi)
    if f_lo >= 0:
        return 10.0**lo
    if f_hi <= 0:
        return 10.0**hi
    log_star = optimize.brentq(discrepancy, lo, hi, xtol=1e-6)
    return float(10.0**log_star)


def select_tsvd_pairs_morozov(
    Y: np.ndarray,
    ksvd: KroneckerSVD,
    T_u: np.ndarray,
    T_v: np.ndarray,
    X_true: np.ndarray,
    delta: float,
    tau: float = 1.05,
) -> Tuple[int, int]:
    """Selecciona (p_u, p_v) mediante umbral espectral común c por discrepancia de Morozov."""
    target = tau * delta
    s_all = np.unique(np.concatenate([ksvd.s_u, ksvd.s_v]))
    s_all = np.sort(s_all)[::-1]

    best_pair = (len(ksvd.s_u), len(ksvd.s_v))
    for c in s_all:
        p_u = int(np.sum(ksvd.s_u >= c))
        p_v = int(np.sum(ksvd.s_v >= c))
        if p_u == 0 or p_v == 0:
            continue
        res = solve_tsvd_2d(Y, ksvd, p_u, p_v, T_u, T_v, X_true=X_true)
        best_pair = (p_u, p_v)
        if res.residual_norm <= target:
            break
    return best_pair


def run_case(
    name: str,
    make_scene_fn,
    u_coarse: np.ndarray,
    v_coarse: np.ndarray,
    u_fine: np.ndarray,
    v_fine: np.ndarray,
    n: int,
    noise_std: float,
    seed: int,
) -> Dict:
    """Ejecuta escenarios sin ruido y con ruido para un caso de deconvolución."""
    T_u = build_truncated_convolution_matrix(u_coarse, n, centered=True)
    T_v = build_truncated_convolution_matrix(v_coarse, n, centered=True)
    ksvd = compute_kronecker_svd(T_u, T_v)

    X_true, Y_clean, Y_noisy, delta = simulate_without_inverse_crime(
        make_scene_fn, u_fine, v_fine, n=n, noise_std=noise_std, seed=seed
    )

    # Escenario sin ruido
    direct_clean = solve_direct_2d(Y_clean, ksvd, T_u, T_v, rcond=1e-12, X_true=X_true)
    tikh_clean = solve_tikhonov_2d(Y_clean, ksvd, lam=1e-2, T_u=T_u, T_v=T_v, X_true=X_true)

    # Escenario con ruido
    direct_noisy = solve_direct_2d(Y_noisy, ksvd, T_u, T_v, rcond=1e-12, X_true=X_true)
    lam_star = select_lambda_morozov_2d(Y_noisy, ksvd, T_u, T_v, delta=delta, tau=1.05)
    tikh_noisy = solve_tikhonov_2d(Y_noisy, ksvd, lam=lam_star, T_u=T_u, T_v=T_v, X_true=X_true)
    p_u, p_v = select_tsvd_pairs_morozov(Y_noisy, ksvd, T_u, T_v, X_true=X_true, delta=delta, tau=1.05)
    tsvd_noisy = solve_tsvd_2d(Y_noisy, ksvd, p_u=p_u, p_v=p_v, T_u=T_u, T_v=T_v, X_true=X_true)

    return {
        "name": name,
        "T_u": T_u,
        "T_v": T_v,
        "ksvd": ksvd,
        "X_true": X_true,
        "Y_clean": Y_clean,
        "Y_noisy": Y_noisy,
        "delta": delta,
        "noise_std": noise_std,
        "direct_clean": direct_clean,
        "tikh_clean": tikh_clean,
        "direct_noisy": direct_noisy,
        "tikh_noisy": tikh_noisy,
        "tsvd_noisy": tsvd_noisy,
        "lam_star": lam_star,
        "p_u": p_u,
        "p_v": p_v,
    }


def plot_spectrum_figure(case1: Dict, case2: Dict) -> None:
    """Figura 7: Valores singulares 1D y no monotonicidad de Sigma_v kron Sigma_u."""
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 3.8))

    # Panel 1: Espectros 1D (Caso 1 asimétrico y Caso 2 gaussiano)
    k1 = case1["ksvd"]
    k2 = case2["ksvd"]
    idx = np.arange(1, len(k1.s_u) + 1)
    axes[0].semilogy(idx, k1.s_u, label=r"Caso 1: $\mathbf{T}_u$ (suave vertical)", lw=1.8)
    axes[0].semilogy(idx, k1.s_v, label=r"Caso 1: $\mathbf{T}_v$ (movimiento horiz.)", lw=1.8)
    axes[0].semilogy(idx, k2.s_u, "--", label=r"Caso 2: $\mathbf{T}_u=\mathbf{T}_v$ (gaussiano)", lw=1.8)
    axes[0].set_title("Espectros singulares 1D")
    axes[0].set_xlabel(r"Índice $i$")
    axes[0].set_ylabel(r"Valor singular $\sigma_i$")
    axes[0].grid(True, which="both", ls=":", alpha=0.6)
    axes[0].legend()

    # Panel 2: Primeros 5*n valores de Sigma = Sigma_v kron Sigma_u (orden Kronecker)
    n = len(k1.s_u)
    m_show = 5 * n
    axes[1].semilogy(np.arange(1, m_show + 1), k1.s_kron[:m_show], lw=1.0, label="Caso 1 (movimiento)")
    axes[1].semilogy(np.arange(1, m_show + 1), k2.s_kron[:m_show], lw=1.0, alpha=0.85, label="Caso 2 (gaussiano)")
    axes[1].set_title(r"Primeros $5n$ valores de $\boldsymbol{\Sigma}_v \otimes \boldsymbol{\Sigma}_u$")
    axes[1].set_xlabel("Índice en orden de Kronecker")
    axes[1].set_ylabel(r"Valor singular $\sigma_{ij}$")
    axes[1].grid(True, which="both", ls=":", alpha=0.6)
    axes[1].legend()

    # Panel 3: Espectro completo ordenado de M_K y factores de filtro de Tikhonov
    s1_sorted = np.sort(k1.s_kron)[::-1]
    s2_sorted = np.sort(k2.s_kron)[::-1]
    idx_all = np.arange(1, len(s1_sorted) + 1)
    axes[2].semilogy(idx_all, np.maximum(s1_sorted, 1e-16), label="Caso 1 ordenado", lw=1.6)
    axes[2].semilogy(idx_all, np.maximum(s2_sorted, 1e-16), label="Caso 2 ordenado", lw=1.6)
    axes[2].axhline(case1["lam_star"], color="C0", ls=":", lw=1.2, label=rf"$\lambda_1^*={case1['lam_star']:.2e}$")
    axes[2].axhline(case2["lam_star"], color="C1", ls=":", lw=1.2, label=rf"$\lambda_2^*={case2['lam_star']:.2e}$")
    axes[2].set_title(r"Espectro ordenado de $\mathbf{M}_K$ ($n^2=16384$)")
    axes[2].set_xlabel("Índice ordenado")
    axes[2].set_ylabel(r"$\sigma$")
    axes[2].set_ylim(1e-8, 2.0)
    axes[2].grid(True, which="both", ls=":", alpha=0.6)
    axes[2].legend(loc="lower left")

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig7_deconv_espectro_kronecker.png", bbox_inches="tight")
    plt.close(fig)


def plot_case_comparison(case: Dict, filename: str, title_prefix: str) -> None:
    """Genera una figura 2x3 comparando original, degradadas y reconstrucciones."""
    fig, axes = plt.subplots(2, 3, figsize=(12.0, 7.6))
    panels = [
        (case["X_true"], f"{title_prefix}: Original", True),
        (case["Y_clean"], "Degradada (sin ruido)", True),
        (case["Y_noisy"], rf"Degradada ($\sigma_\theta={case['noise_std']:.2f}$)", True),
        (
            case["direct_noisy"].X_hat,
            rf"Inversión directa ($E_{{L_2}}={case['direct_noisy'].rel_error*100:.1f}\%$)",
            True,
        ),
        (
            case["tikh_noisy"].X_hat,
            rf"Tikhonov ($\lambda^*={case['lam_star']:.2e}$, $E_{{L_2}}={case['tikh_noisy'].rel_error*100:.1f}\%$)",
            True,
        ),
        (
            case["tsvd_noisy"].X_hat,
            rf"TSVD ($p_u={case['p_u']}, p_v={case['p_v']}$, $E_{{L_2}}={case['tsvd_noisy'].rel_error*100:.1f}\%$)",
            True,
        ),
    ]

    for ax, (img, ttl, clip) in zip(axes.ravel(), panels):
        disp = np.clip(img, 0.0, 1.0) if clip else img
        ax.imshow(disp, cmap="gray", vmin=0.0, vmax=1.0)
        ax.set_title(ttl)
        ax.axis("off")

    fig.tight_layout()
    fig.savefig(FIG_DIR / filename, bbox_inches="tight")
    plt.close(fig)


def serialize_case(case: Dict) -> Dict:
    """Extrae métricas serializables a JSON."""
    def pack(res):
        return {
            "param": res.param,
            "rel_error": res.rel_error,
            "rms_error": res.rms_error,
            "residual_norm": res.residual_norm,
            "solution_norm": res.solution_norm,
        }

    return {
        "name": case["name"],
        "noise_std": case["noise_std"],
        "delta": case["delta"],
        "cond_Tu": float(np.linalg.cond(case["T_u"])),
        "cond_Tv": float(np.linalg.cond(case["T_v"])),
        "direct_clean": pack(case["direct_clean"]),
        "tikh_clean": pack(case["tikh_clean"]),
        "direct_noisy": pack(case["direct_noisy"]),
        "tikh_noisy": pack(case["tikh_noisy"]),
        "tsvd_noisy": pack(case["tsvd_noisy"]),
    }


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    RES_DIR.mkdir(parents=True, exist_ok=True)

    n = 128
    noise_std = 0.02

    # Caso 1: Fantoma geométrico + movimiento horizontal dominante (T_u != T_v)
    u1_coarse = gaussian_kernel_1d(3, sigma=0.55)
    v1_coarse = motion_kernel_1d(13)
    u1_fine = gaussian_kernel_1d(5, sigma=1.10)
    v1_fine = motion_kernel_1d(25)

    case1 = run_case(
        name="Caso 1: Fantoma geométrico + desenfoque por movimiento",
        make_scene_fn=make_geometric_phantom,
        u_coarse=u1_coarse,
        v_coarse=v1_coarse,
        u_fine=u1_fine,
        v_fine=v1_fine,
        n=n,
        noise_std=noise_std,
        seed=42,
    )

    # Caso 2: Textura suave + desenfoque gaussiano 2D simétrico
    u2_coarse = gaussian_kernel_1d(11, sigma=1.8)
    v2_coarse = gaussian_kernel_1d(11, sigma=1.8)
    u2_fine = gaussian_kernel_1d(21, sigma=3.6)
    v2_fine = gaussian_kernel_1d(21, sigma=3.6)

    case2 = run_case(
        name="Caso 2: Textura suave + desenfoque gaussiano 2D",
        make_scene_fn=make_smooth_texture,
        u_coarse=u2_coarse,
        v_coarse=v2_coarse,
        u_fine=u2_fine,
        v_fine=v2_fine,
        n=n,
        noise_std=noise_std,
        seed=123,
    )

    plot_spectrum_figure(case1, case2)
    plot_case_comparison(case1, "fig8_deconv_caso1_movimiento.png", "Caso 1")
    plot_case_comparison(case2, "fig9_deconv_caso2_gaussiano.png", "Caso 2")

    summary = {
        "n": n,
        "case1_motion": serialize_case(case1),
        "case2_gaussian": serialize_case(case2),
    }
    with open(RES_DIR / "deconvolution_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
