"""
Script principal de experimentos numéricos para el proyecto:
'Problema inverso lineal: recuperación de una función a partir de su integral'.

Genera las figuras en figures/ y guarda los resultados cuantitativos en results/summary.json.
"""

from __future__ import annotations

import json
from pathlib import Path
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.special import erf

from inverse_integral import (
    build_diff_matrix,
    build_exact_inverse,
    build_integration_matrix,
    compute_errors,
    compute_svd,
    generate_synthetic_data,
    make_grid,
    select_k_morozov,
    select_lambda_lcurve,
    select_lambda_morozov,
    solve_direct_inverse,
    solve_gaussian_no_pivot,
    solve_lu_pivoting,
    solve_tikhonov,
    solve_tsvd,
)

ROOT = Path(__file__).resolve().parent.parent
FIG_DIR = ROOT / "figures"
RES_DIR = ROOT / "results"
FIG_DIR.mkdir(exist_ok=True)
RES_DIR.mkdir(exist_ok=True)

plt.rcParams.update(
    {
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "legend.fontsize": 9,
        "figure.dpi": 150,
        "axes.grid": True,
        "grid.alpha": 0.3,
    }
)


def m1_func(x: np.ndarray) -> np.ndarray:
    return np.sin(2.0 * np.pi * x) + 0.5 * np.cos(4.0 * np.pi * x)


def d1_exact(x: np.ndarray) -> np.ndarray:
    return (1.0 - np.cos(2.0 * np.pi * x)) / (2.0 * np.pi) + np.sin(
        4.0 * np.pi * x
    ) / (8.0 * np.pi)


def m2_func(x: np.ndarray) -> np.ndarray:
    return np.exp(-60.0 * (x - 0.35) ** 2) + 0.6 * ((x >= 0.6) & (x <= 0.85))


def d2_exact(x: np.ndarray) -> np.ndarray:
    c = np.sqrt(60.0)
    term1 = 0.5 * np.sqrt(np.pi / 60.0) * (erf(c * (x - 0.35)) - erf(-0.35 * c))
    term2 = 0.6 * np.maximum(0.0, np.minimum(x, 0.85) - 0.6)
    return term1 + term2


def experiment_conditioning() -> dict:
    """Experimento 1: Número de condición y espectro de valores singulares."""
    Ns = [16, 32, 64, 128, 256, 512]
    kappas = []
    hs = []
    sigma_min = []
    sigma_max = []
    spectra = {}

    for n in Ns:
        G, h = build_integration_matrix(n)
        _, s, _ = compute_svd(G)
        kappas.append(float(s[0] / s[-1]))
        hs.append(float(h))
        sigma_max.append(float(s[0]))
        sigma_min.append(float(s[-1]))
        if n in (32, 64, 128, 256):
            spectra[n] = s

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))

    # (a) kappa_2(G) vs N
    ax = axes[0]
    Ns_arr = np.array(Ns, dtype=float)
    ax.loglog(Ns_arr, kappas, "o-", linewidth=2, label=r"$\kappa_2(\mathbf{G})$ numérica")
    ax.loglog(
        Ns_arr,
        (2.0 / np.pi) * Ns_arr,
        "--",
        linewidth=1.5,
        label=r"Asintótica $\frac{2}{\pi}N = \frac{2}{\pi h}$",
    )
    ax.set_xlabel(r"Dimensión de la malla $N = 1/h$")
    ax.set_ylabel(r"Número de condición $\kappa_2(\mathbf{G})$")
    ax.set_title(r"Crecimiento de $\kappa_2(\mathbf{G}) \sim \mathcal{O}(1/h)$")
    ax.legend()

    # (b) Espectro de valores singulares
    ax = axes[1]
    for n, s in spectra.items():
        ax.semilogy(np.arange(1, n + 1), s, linewidth=1.6, label=f"N = {n}")
    ax.set_xlabel(r"Índice $i$")
    ax.set_ylabel(r"Valor singular $\sigma_i$")
    ax.set_title("Espectro de valores singulares de $\\mathbf{G}$")
    ax.legend()

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig1_condicionamiento_espectro.png", bbox_inches="tight")
    plt.close(fig)

    return {
        "Ns": Ns,
        "hs": hs,
        "kappas": kappas,
        "sigma_max": sigma_max,
        "sigma_min": sigma_min,
    }


def experiment_direct_failure() -> dict:
    """Experimento 2: Fallo de la inversión directa y cota O(h) + O(eps/h)."""
    n_demo = 100
    noise_demo = 5e-3
    x, m_true, d_clean, d_noisy, _ = generate_synthetic_data(
        m1_func, d1_exact, n_demo, noise_demo, seed=42, avoid_inverse_crime=True
    )
    G, _ = build_integration_matrix(n_demo)
    G_inv = build_exact_inverse(n_demo)

    m_inv_clean = solve_direct_inverse(G_inv, d_clean)
    m_inv_noisy = solve_direct_inverse(G_inv, d_noisy)
    m_lu_noisy = solve_lu_pivoting(G, d_noisy)
    m_nopiv_noisy = solve_gaussian_no_pivot(G, d_noisy)

    err_clean = compute_errors(m_inv_clean, m_true)
    err_inv_noisy = compute_errors(m_inv_noisy, m_true)
    err_lu_noisy = compute_errors(m_lu_noisy, m_true)
    err_nopiv_noisy = compute_errors(m_nopiv_noisy, m_true)

    # Barrido de malla N para observar competencia O(h) vs O(eps/h)
    Ns_sweep = [10, 20, 40, 60, 80, 100, 150, 200, 300, 500]
    noise_levels = [0.0, 1e-4, 1e-3, 5e-3]
    sweep_errors = {str(nl): [] for nl in noise_levels}
    hs_sweep = [1.0 / n for n in Ns_sweep]

    for nl in noise_levels:
        for n in Ns_sweep:
            _, m_t, d_c, d_n, _ = generate_synthetic_data(
                m1_func, d1_exact, n, nl, seed=42, avoid_inverse_crime=True
            )
            G_n, _ = build_integration_matrix(n)
            m_rec = solve_lu_pivoting(G_n, d_n if nl > 0 else d_c)
            rel_e, _ = compute_errors(m_rec, m_t)
            sweep_errors[str(nl)].append(rel_e)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))

    ax = axes[0]
    ax.plot(x, m_lu_noisy, color="tab:red", alpha=0.85, linewidth=1.2, label=r"Inversión directa ($\mathbf{PA}=\mathbf{LU}$)")
    ax.plot(x, m_inv_clean, "--", color="tab:green", linewidth=1.5, label="Directa sin ruido")
    ax.plot(x, m_true, "k-", linewidth=2.0, label=r"$m_{\mathrm{ver}}(x)$")
    ax.set_xlabel("x")
    ax.set_ylabel("m(x)")
    ax.set_title(f"Amplificación del ruido ($N={n_demo}$, $\\sigma_{{\\eta}}={noise_demo}$)")
    ax.legend()

    ax = axes[1]
    for nl in noise_levels:
        lbl = "Sin ruido" if nl == 0.0 else f"$\\sigma_{{\\eta}} = {nl:.0e}$"
        ax.loglog(hs_sweep, sweep_errors[str(nl)], "o-", linewidth=1.6, label=lbl)
    ax.invert_xaxis()
    ax.set_xlabel(r"Paso de malla $h = 1/N$ (refinamiento $\rightarrow$)")
    ax.set_ylabel(r"Error relativo $L_2$")
    ax.set_title(r"Error directo vs. $h$: compromiso $\mathcal{O}(h) + \mathcal{O}(\epsilon/h)$")
    ax.legend()

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig2_inversion_directa_fallo.png", bbox_inches="tight")
    plt.close(fig)

    return {
        "n_demo": n_demo,
        "noise_demo": noise_demo,
        "rel_err_clean": err_clean[0],
        "rel_err_inv_noisy": err_inv_noisy[0],
        "rel_err_lu_noisy": err_lu_noisy[0],
        "rel_err_nopiv_noisy": err_nopiv_noisy[0],
        "lu_vs_nopiv_max_diff": float(np.max(np.abs(m_lu_noisy - m_nopiv_noisy))),
        "Ns_sweep": Ns_sweep,
        "sweep_errors": sweep_errors,
    }


def experiment_picard_and_filters() -> None:
    """Experimento 3: Condición discreta de Picard y factores de filtro."""
    n = 100
    noise = 5e-3
    _, _, d_clean, d_noisy, _ = generate_synthetic_data(
        m1_func, d1_exact, n, noise, seed=42, avoid_inverse_crime=True
    )
    G, _ = build_integration_matrix(n)
    U, s, _ = compute_svd(G)
    ut_d_clean = np.abs(U.T @ d_clean)
    ut_d_noisy = np.abs(U.T @ d_noisy)
    ratio_noisy = ut_d_noisy / s

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))

    ax = axes[0]
    idx = np.arange(1, n + 1)
    ax.semilogy(idx, s, "k-", linewidth=2, label=r"$\sigma_i$")
    ax.semilogy(idx, ut_d_clean, "g--", linewidth=1.4, label=r"$|\mathbf{u}_i^T \mathbf{d}_{\mathrm{limpio}}|$")
    ax.semilogy(idx, ut_d_noisy, "b.", markersize=4, label=r"$|\mathbf{u}_i^T \mathbf{d}_{\mathrm{ruidoso}}|$")
    ax.semilogy(idx, ratio_noisy, "r-", alpha=0.75, linewidth=1.1, label=r"$|\mathbf{u}_i^T \mathbf{d}_{\mathrm{ruidoso}}| / \sigma_i$")
    ax.set_xlabel(r"Índice singular $i$")
    ax.set_ylabel("Magnitud")
    ax.set_title("Gráfica de Picard discreta ($N=100, \\sigma_\\eta=5\\times 10^{-3}$)")
    ax.legend(fontsize=8)

    ax = axes[1]
    for lam in [1e-1, 3e-2, 1e-2]:
        f_tik = (s ** 2) / (s ** 2 + lam ** 2)
        ax.plot(idx, f_tik, linewidth=1.7, label=f"Tikhonov ($\\lambda={lam:.0e}$)")
    f_tsvd = np.zeros_like(s)
    f_tsvd[:12] = 1.0
    ax.step(idx, f_tsvd, "k--", where="mid", linewidth=1.7, label="TSVD ($k=12$)")
    ax.set_xlabel(r"Índice singular $i$")
    ax.set_ylabel(r"Factor de filtro $f_i$")
    ax.set_title("Factores de filtro espectrales: Tikhonov vs. TSVD")
    ax.legend()

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig3_picard_y_filtros.png", bbox_inches="tight")
    plt.close(fig)


def run_all_methods_on_case(
    m_func, d_exact_func, n: int, noise_std: float, seed: int = 42
) -> dict:
    """Ejecuta todos los métodos sobre un caso de prueba y retorna resultados."""
    x, m_true, d_clean, d_noisy, eta = generate_synthetic_data(
        m_func, d_exact_func, n, noise_std, seed=seed, avoid_inverse_crime=True
    )
    G, h = build_integration_matrix(n)
    G_inv = build_exact_inverse(n)
    L_d1 = build_diff_matrix(n, order=1, h=h)
    U, s, Vt = compute_svd(G)
    delta = float(np.linalg.norm(eta))

    results = {}

    # 1. Directa PA=LU
    t0 = time.perf_counter()
    m_lu = solve_lu_pivoting(G, d_noisy)
    t_lu = time.perf_counter() - t0
    rel, rms = compute_errors(m_lu, m_true)
    results["direct_lu"] = {
        "m_hat": m_lu,
        "rel_error": rel,
        "rms_error": rms,
        "residual": float(np.linalg.norm(G @ m_lu - d_noisy)),
        "norm": float(np.linalg.norm(m_lu)),
        "time_s": t_lu,
    }

    # 2. TSVD (Morozov)
    t0 = time.perf_counter()
    k_star = select_k_morozov(U, s, Vt, d_noisy, delta, tau=1.05)
    m_tsvd = solve_tsvd(U, s, Vt, d_noisy, k_star)
    t_tsvd = time.perf_counter() - t0
    rel, rms = compute_errors(m_tsvd, m_true)
    results["tsvd"] = {
        "m_hat": m_tsvd,
        "k_star": int(k_star),
        "rel_error": rel,
        "rms_error": rms,
        "residual": float(np.linalg.norm(G @ m_tsvd - d_noisy)),
        "norm": float(np.linalg.norm(m_tsvd)),
        "time_s": t_tsvd,
    }

    # 3. Tikhonov L = I (L-curve y Morozov)
    t0 = time.perf_counter()
    lam_lc_I, lams_I, res_I, sol_I, curv_I = select_lambda_lcurve(G, d_noisy, L=None)
    m_tik_I_lc = solve_tikhonov(G, d_noisy, lam_lc_I, L=None, svd_tuple=(U, s, Vt))
    t_tik_I_lc = time.perf_counter() - t0
    rel, rms = compute_errors(m_tik_I_lc, m_true)
    results["tikhonov_I_lcurve"] = {
        "m_hat": m_tik_I_lc,
        "lam": lam_lc_I,
        "rel_error": rel,
        "rms_error": rms,
        "residual": float(np.linalg.norm(G @ m_tik_I_lc - d_noisy)),
        "norm": float(np.linalg.norm(m_tik_I_lc)),
        "time_s": t_tik_I_lc,
        "lcurve_data": (lams_I, res_I, sol_I, curv_I),
    }

    lam_mor_I = select_lambda_morozov(G, d_noisy, delta, L=None, tau=1.05)
    m_tik_I_mor = solve_tikhonov(G, d_noisy, lam_mor_I, L=None, svd_tuple=(U, s, Vt))
    rel, rms = compute_errors(m_tik_I_mor, m_true)
    results["tikhonov_I_morozov"] = {
        "m_hat": m_tik_I_mor,
        "lam": lam_mor_I,
        "rel_error": rel,
        "rms_error": rms,
        "residual": float(np.linalg.norm(G @ m_tik_I_mor - d_noisy)),
        "norm": float(np.linalg.norm(m_tik_I_mor)),
    }

    # 4. Tikhonov L = D1 (L-curve y Morozov)
    t0 = time.perf_counter()
    lam_lc_D, lams_D, res_D, sol_D, curv_D = select_lambda_lcurve(
        G, d_noisy, L=L_d1, lam_min=1e-7, lam_max=1e1
    )
    m_tik_D_lc = solve_tikhonov(G, d_noisy, lam_lc_D, L=L_d1)
    t_tik_D_lc = time.perf_counter() - t0
    rel, rms = compute_errors(m_tik_D_lc, m_true)
    results["tikhonov_D1_lcurve"] = {
        "m_hat": m_tik_D_lc,
        "lam": lam_lc_D,
        "rel_error": rel,
        "rms_error": rms,
        "residual": float(np.linalg.norm(G @ m_tik_D_lc - d_noisy)),
        "norm": float(np.linalg.norm(L_d1 @ m_tik_D_lc)),
        "time_s": t_tik_D_lc,
        "lcurve_data": (lams_D, res_D, sol_D, curv_D),
    }

    lam_mor_D = select_lambda_morozov(G, d_noisy, delta, L=L_d1, tau=1.05)
    m_tik_D_mor = solve_tikhonov(G, d_noisy, lam_mor_D, L=L_d1)
    rel, rms = compute_errors(m_tik_D_mor, m_true)
    results["tikhonov_D1_morozov"] = {
        "m_hat": m_tik_D_mor,
        "lam": lam_mor_D,
        "rel_error": rel,
        "rms_error": rms,
        "residual": float(np.linalg.norm(G @ m_tik_D_mor - d_noisy)),
        "norm": float(np.linalg.norm(L_d1 @ m_tik_D_mor)),
    }

    results["meta"] = {"x": x, "m_true": m_true, "delta": delta, "G": G, "d_noisy": d_noisy}
    return results


def experiment_regularization_m1() -> dict:
    """Experimento 4 y 5: Reconstrucciones, Curva en L y Morozov para m1."""
    n = 100
    noise = 5e-3
    res = run_all_methods_on_case(m1_func, d1_exact, n, noise, seed=42)
    x = res["meta"]["x"]
    m_true = res["meta"]["m_true"]

    # Figura 4: Reconstrucciones de m1
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))

    ax = axes[0]
    ax.plot(x, m_true, "k-", linewidth=2.2, label=r"$m_{\mathrm{ver}}(x)$")
    ax.plot(
        x,
        res["tsvd"]["m_hat"],
        "--",
        linewidth=1.8,
        label=f"TSVD (Morozov, $k^*={res['tsvd']['k_star']}$)",
    )
    ax.plot(
        x,
        res["tikhonov_I_lcurve"]["m_hat"],
        "-.",
        linewidth=1.8,
        label=f"Tikhonov $\\mathbf{{L}}=\\mathbf{{I}}$ ($\\lambda^*={res['tikhonov_I_lcurve']['lam']:.2e}$)",
    )
    ax.plot(
        x,
        res["tikhonov_D1_lcurve"]["m_hat"],
        ":",
        linewidth=2.2,
        label=f"Tikhonov $\\mathbf{{L}}=\\mathbf{{D}}_1$ ($\\lambda^*={res['tikhonov_D1_lcurve']['lam']:.2e}$)",
    )
    ax.set_xlabel("x")
    ax.set_ylabel("m(x)")
    ax.set_title(r"Recuperación de $m_1(x)$ con regularización ($N=100$, $\sigma_\eta=5\times 10^{-3}$)")
    ax.legend(fontsize=8)

    ax = axes[1]
    ax.plot(x, np.abs(res["tsvd"]["m_hat"] - m_true), "--", linewidth=1.6, label="TSVD")
    ax.plot(x, np.abs(res["tikhonov_I_lcurve"]["m_hat"] - m_true), "-.", linewidth=1.6, label=r"Tikhonov $\mathbf{L}=\mathbf{I}$")
    ax.plot(x, np.abs(res["tikhonov_D1_lcurve"]["m_hat"] - m_true), "-", linewidth=1.8, label=r"Tikhonov $\mathbf{L}=\mathbf{D}_1$")
    ax.set_xlabel("x")
    ax.set_ylabel(r"$|\hat{m}(x) - m_{\mathrm{ver}}(x)|$")
    ax.set_title("Error puntual absoluto de reconstrucción")
    ax.legend()

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig4_tsvd_y_tikhonov_m1.png", bbox_inches="tight")
    plt.close(fig)

    # Figura 5: Curva en L y Discrepancia de Morozov
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))

    ax = axes[0]
    lams_D, res_D, sol_D, _ = res["tikhonov_D1_lcurve"]["lcurve_data"]
    lam_star_D = res["tikhonov_D1_lcurve"]["lam"]
    idx_star = int(np.argmin(np.abs(lams_D - lam_star_D)))
    ax.loglog(res_D, sol_D, "b-", linewidth=1.8, label=r"Curva en L ($\mathbf{L}=\mathbf{D}_1$)")
    ax.loglog(
        res_D[idx_star],
        sol_D[idx_star],
        "ro",
        markersize=8,
        label=f"Codo $\\lambda^*={lam_star_D:.2e}$",
    )
    ax.set_xlabel(r"Norma del residuo $\|\mathbf{G}\mathbf{m}_\lambda - \mathbf{d}\|_2$")
    ax.set_ylabel(r"Rugosidad $\|\mathbf{D}_1 \mathbf{m}_\lambda\|_2$")
    ax.set_title("Curva en L (compromiso fidelidad vs. suavidad)")
    ax.legend()

    ax = axes[1]
    lams_I, res_I, _, _ = res["tikhonov_I_lcurve"]["lcurve_data"]
    delta = res["meta"]["delta"]
    ax.loglog(lams_I, res_I, "g-", linewidth=1.8, label=r"$\|\mathbf{G}\mathbf{m}_\lambda - \mathbf{d}\|_2$ ($\mathbf{L}=\mathbf{I}$)")
    ax.loglog(lams_D, res_D, "b--", linewidth=1.8, label=r"$\|\mathbf{G}\mathbf{m}_\lambda - \mathbf{d}\|_2$ ($\mathbf{L}=\mathbf{D}_1$)")
    ax.axhline(1.05 * delta, color="r", linestyle=":", linewidth=1.6, label=f"$\\tau\\delta = {1.05*delta:.3f}$")
    ax.set_xlabel(r"Parámetro de regularización $\lambda$")
    ax.set_ylabel("Norma del residuo")
    ax.set_title("Principio de discrepancia de Morozov")
    ax.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig5_curva_L_y_morozov.png", bbox_inches="tight")
    plt.close(fig)

    # Strip numpy arrays for JSON summary
    summary = {}
    for k, v in res.items():
        if k == "meta":
            summary["delta"] = v["delta"]
            continue
        summary[k] = {kk: vv for kk, vv in v.items() if kk not in ("m_hat", "lcurve_data")}
    return summary


def experiment_m2_and_sensitivity() -> dict:
    """Experimento 6: Caso m2 (pico + escalón) y sensibilidad al ruido."""
    n = 100
    noise = 5e-3
    res_m2 = run_all_methods_on_case(m2_func, d2_exact, n, noise, seed=7)
    x = res_m2["meta"]["x"]
    m_true = res_m2["meta"]["m_true"]

    # Sensibilidad al ruido sobre m1
    noise_grid = np.logspace(-4, -2, 9)
    sens = {
        "noise": noise_grid.tolist(),
        "direct_lu": [],
        "tsvd": [],
        "tikhonov_I": [],
        "tikhonov_D1": [],
    }
    for nl in noise_grid:
        r = run_all_methods_on_case(m1_func, d1_exact, n, float(nl), seed=42)
        sens["direct_lu"].append(r["direct_lu"]["rel_error"])
        sens["tsvd"].append(r["tsvd"]["rel_error"])
        sens["tikhonov_I"].append(r["tikhonov_I_morozov"]["rel_error"])
        sens["tikhonov_D1"].append(r["tikhonov_D1_morozov"]["rel_error"])

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))

    ax = axes[0]
    ax.plot(x, m_true, "k-", linewidth=2.2, label=r"$m_2(x)$ verdadera")
    ax.plot(x, res_m2["tsvd"]["m_hat"], "--", linewidth=1.6, label=f"TSVD ($k^*={res_m2['tsvd']['k_star']}$)")
    ax.plot(x, res_m2["tikhonov_I_morozov"]["m_hat"], "-.", linewidth=1.6, label=r"Tikhonov $\mathbf{L}=\mathbf{I}$")
    ax.plot(x, res_m2["tikhonov_D1_morozov"]["m_hat"], "-", linewidth=1.8, label=r"Tikhonov $\mathbf{L}=\mathbf{D}_1$")
    ax.set_xlabel("x")
    ax.set_ylabel("m(x)")
    ax.set_title(r"Recuperación de $m_2(x)$ (pico gaussiano + escalón)")
    ax.legend(fontsize=8)

    ax = axes[1]
    ax.loglog(noise_grid, sens["direct_lu"], "s-", linewidth=1.5, label="Inversión directa")
    ax.loglog(noise_grid, sens["tsvd"], "o--", linewidth=1.5, label="TSVD (Morozov)")
    ax.loglog(noise_grid, sens["tikhonov_I"], "^-.", linewidth=1.5, label=r"Tikhonov $\mathbf{L}=\mathbf{I}$")
    ax.loglog(noise_grid, sens["tikhonov_D1"], "d-", linewidth=1.7, label=r"Tikhonov $\mathbf{L}=\mathbf{D}_1$")
    ax.set_xlabel(r"Nivel de ruido $\sigma_\eta$")
    ax.set_ylabel(r"Error relativo $L_2$")
    ax.set_title("Sensibilidad de los métodos al nivel de ruido ($N=100$)")
    ax.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig6_comparacion_m2_y_sensibilidad.png", bbox_inches="tight")
    plt.close(fig)

    summary_m2 = {
        k: {kk: vv for kk, vv in v.items() if kk not in ("m_hat", "lcurve_data")}
        for k, v in res_m2.items()
        if k != "meta"
    }
    return {"m2": summary_m2, "sensitivity": sens}


def main() -> None:
    summary = {
        "conditioning": experiment_conditioning(),
        "direct_failure": experiment_direct_failure(),
        "regularization_m1": experiment_regularization_m1(),
        "m2_and_sensitivity": experiment_m2_and_sensitivity(),
    }
    experiment_picard_and_filters()

    out_path = RES_DIR / "summary.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Experimentos completados. Resumen guardado en {out_path}")
    print("\n--- Resumen m1 (N=100, sigma=5e-3) ---")
    for method, vals in summary["regularization_m1"].items():
        if isinstance(vals, dict) and "rel_error" in vals:
            print(
                f"{method:22s} | rel_err={vals['rel_error']:.4f} | rms={vals['rms_error']:.4f} | res={vals['residual']:.4f}"
            )


if __name__ == "__main__":
    main()
