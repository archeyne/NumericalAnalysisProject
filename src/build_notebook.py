"""Genera el cuaderno Jupyter proyecto_problemas_inversos.ipynb con celdas de teoría y código."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def md_cell(text: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in text.splitlines()],
    }


def code_cell(code: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in code.splitlines()],
    }


cells = [
    md_cell(
        "# Problema inverso lineal: recuperación de una función a partir de su integral\n\n"
        "**Curso:** Análisis Numérico — Universidad Nacional de Colombia  \n"
        "**Integrantes:** Alan Ryan Cheyne Gómez, Ana María Escobar Roa, Jose Fernando Ruiz Saiz\n\n"
        "Este cuaderno desarrolla la formulación, análisis de condicionamiento y regularización del problema inverso "
        "lineal $\\mathbf{d} = \\mathbf{G}\\mathbf{m} + \\boldsymbol{\\eta}$ asociado a la ecuación integral de Volterra de primer tipo:\n"
        "$$d(x) = \\int_a^x m(z)\\,dz, \\qquad m(x) = d'(x).$$"
    ),
    code_cell(
        "import sys\n"
        "from pathlib import Path\n"
        "for _p in (Path('src'), Path('..') / 'src'):\n"
        "    if _p.exists():\n"
        "        sys.path.insert(0, str(_p.resolve()))\n"
        "        break\n\n"
        "import numpy as np\n"
        "import matplotlib.pyplot as plt\n"
        "from scipy.special import erf\n\n"
        "from inverse_integral import (\n"
        "    build_integration_matrix, build_exact_inverse, build_diff_matrix,\n"
        "    solve_direct_inverse, solve_lu_pivoting, solve_gaussian_no_pivot,\n"
        "    compute_svd, solve_tsvd, select_k_morozov,\n"
        "    solve_tikhonov, select_lambda_lcurve, select_lambda_morozov,\n"
        "    generate_synthetic_data, compute_errors\n"
        ")\n\n"
        "plt.rcParams['figure.dpi'] = 120"
    ),
    md_cell(
        "## 1. Discretización por sumas de Riemann e invertibilidad algebraica\n\n"
        "Al discretizar $[0, 1]$ con paso $h = 1/N$ y nodos $x_i = i h$, se obtiene $\\mathbf{G} = h\\mathbf{T}$, donde $\\mathbf{T}$ es la matriz triangular inferior de unos. "
        "Su determinante es $\\det(\\mathbf{G}) = h^N \\neq 0$ y su inversa exacta $\\mathbf{G}^{-1}$ es el operador de diferencias finitas hacia atrás."
    ),
    code_cell(
        "G, h = build_integration_matrix(6)\n"
        "G_inv = build_exact_inverse(6)\n"
        "print('det(G) =', np.linalg.det(G), 'vs h^N =', h**6)\n"
        "print('Error ||G @ G_inv - I|| =', np.linalg.norm(G @ G_inv - np.eye(6)))"
    ),
    md_cell(
        "## 2. Condicionamiento $\\kappa_2(\\mathbf{G}) \\sim \\mathcal{O}(1/h)$ y espectro singular\n\n"
        "Al refinar la malla ($N$ crece, $h = 1/N$ decrece), el número de condición $\\kappa_2(\\mathbf{G}) = \\sigma_1 / \\sigma_N$ crece linealmente con $N$."
    ),
    code_cell(
        "Ns = [16, 32, 64, 128, 256]\n"
        "for n in Ns:\n"
        "    Gn, _ = build_integration_matrix(n)\n"
        "    _, s, _ = compute_svd(Gn)\n"
        "    print(f'N={n:3d} | sigma_max={s[0]:.4f} | sigma_min={s[-1]:.6f} | kappa2={s[0]/s[-1]:.2f}')"
    ),
    md_cell(
        "## 3. Fallo de la inversión directa frente a ruido\n\n"
        "Probamos la función suave $m_1(x) = \\sin(2\\pi x) + 0.5\\cos(4\\pi x)$ cuya integral exacta es "
        "$d_1(x) = \\frac{1 - \\cos(2\\pi x)}{2\\pi} + \\frac{\\sin(4\\pi x)}{8\\pi}$ (evitando el crimen inverso)."
    ),
    code_cell(
        "m1 = lambda x: np.sin(2*np.pi*x) + 0.5*np.cos(4*np.pi*x)\n"
        "d1 = lambda x: (1 - np.cos(2*np.pi*x))/(2*np.pi) + np.sin(4*np.pi*x)/(8*np.pi)\n\n"
        "N, sigma_eta = 100, 5e-3\n"
        "x, m_true, d_clean, d_noisy, eta = generate_synthetic_data(m1, d1, N, sigma_eta, seed=42)\n"
        "G, h = build_integration_matrix(N)\n"
        "m_lu = solve_lu_pivoting(G, d_noisy)\n"
        "m_nopiv = solve_gaussian_no_pivot(G, d_noisy)\n"
        "rel_lu, rms_lu = compute_errors(m_lu, m_true)\n"
        "print(f'Error relativo PA=LU: {rel_lu:.4f} | RMS: {rms_lu:.4f} | max|LU - sin pivoteo|: {np.max(np.abs(m_lu - m_nopiv)):.2e}')\n\n"
        "plt.figure(figsize=(8, 4))\n"
        "plt.plot(x, m_lu, 'r-', alpha=0.8, label='Inversión directa (PA=LU)')\n"
        "plt.plot(x, m_true, 'k-', lw=2, label='m_ver(x)')\n"
        "plt.legend(); plt.grid(alpha=0.3); plt.title('Fallo de la inversión directa'); plt.show()"
    ),
    md_cell(
        "## 4. Estabilización mediante TSVD y Tikhonov ($\\mathbf{L}=\\mathbf{I}$ y $\\mathbf{L}=\\mathbf{D}_1$)"
    ),
    code_cell(
        "U, s, Vt = compute_svd(G)\n"
        "delta = np.linalg.norm(eta)\n"
        "k_star = select_k_morozov(U, s, Vt, d_noisy, delta)\n"
        "m_tsvd = solve_tsvd(U, s, Vt, d_noisy, k_star)\n\n"
        "L_d1 = build_diff_matrix(N, order=1, h=h)\n"
        "lam_I = select_lambda_morozov(G, d_noisy, delta, L=None)\n"
        "m_tik_I = solve_tikhonov(G, d_noisy, lam_I, L=None, svd_tuple=(U, s, Vt))\n\n"
        "lam_D, lams_D, res_D, sol_D, _ = select_lambda_lcurve(G, d_noisy, L=L_d1)\n"
        "m_tik_D = solve_tikhonov(G, d_noisy, lam_D, L=L_d1)\n\n"
        "for name, m_rec in [('TSVD (Morozov)', m_tsvd), ('Tikhonov L=I (Morozov)', m_tik_I), ('Tikhonov L=D1 (Curva L)', m_tik_D)]:\n"
        "    rel, rms = compute_errors(m_rec, m_true)\n"
        "    print(f'{name:25s} | rel_err={rel:.4f} | rms={rms:.4f}')\n\n"
        "plt.figure(figsize=(8, 4))\n"
        "plt.plot(x, m_true, 'k-', lw=2, label='m_ver(x)')\n"
        "plt.plot(x, m_tsvd, '--', label=f'TSVD (k*={k_star})')\n"
        "plt.plot(x, m_tik_I, '-.', label=f'Tikhonov L=I (lam={lam_I:.2e})')\n"
        "plt.plot(x, m_tik_D, ':', lw=2.2, label=f'Tikhonov L=D1 (lam={lam_D:.2e})')\n"
        "plt.legend(); plt.grid(alpha=0.3); plt.title('Comparación de métodos regularizados'); plt.show()"
    ),
]

nb = {
    "nbformat": 4,
    "nbformat_minor": 5,
    "metadata": {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {
            "name": "python",
            "version": "3.11.9",
        },
    },
    "cells": cells,
}

out = ROOT / "notebooks" / "proyecto_problemas_inversos.ipynb"
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(nb, indent=2, ensure_ascii=False), encoding="utf-8")
print(f"Notebook creado en {out}")
