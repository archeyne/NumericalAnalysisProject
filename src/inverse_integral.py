"""
Módulo para la resolución numérica del problema inverso lineal de
recuperación de una función a partir de su integral (ecuación integral
de Volterra de primer tipo con núcleo K(x, z) = 1).

Implementa:
- Ensamblaje de la matriz de integración G = h*T y su inversa exacta G^{-1}.
- Operadores de diferenciación discreta D1 (primer orden) y D2 (segundo orden).
- Métodos directos: inversa explícita, factorización PA = LU y eliminación
  gaussiana sin pivoteo.
- Regularización por SVD truncada (TSVD) con selección por principio de
  discrepancia de Morozov.
- Regularización de Tikhonov (L = I, L = D1, L = D2) con selección del
  parámetro lambda mediante la curva en L (máxima curvatura) y el principio
  de discrepancia de Morozov.
- Métricas de error (error relativo L2, RMS, residuo y norma/rugosidad).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional, Tuple

import numpy as np
from scipy import linalg, optimize


@dataclass
class RegularizationResult:
    """Resultado de un método de regularización."""

    m_hat: np.ndarray
    param: float
    residual_norm: float
    solution_norm: float
    rel_error: Optional[float] = None
    rms_error: Optional[float] = None


def make_grid(n: int, a: float = 0.0, b: float = 1.0) -> Tuple[np.ndarray, float]:
    """Genera la malla uniforme de extremos derechos x_i = a + i*h, i=1..n."""
    if n <= 0:
        raise ValueError("El número de subintervalos n debe ser positivo.")
    if b <= a:
        raise ValueError("Se requiere b > a.")
    h = (b - a) / n
    x = a + np.arange(1, n + 1, dtype=float) * h
    return x, h


def build_integration_matrix(n: int, a: float = 0.0, b: float = 1.0) -> Tuple[np.ndarray, float]:
    """Construye la matriz G = h * T de sumas de Riemann (regla del rectángulo)."""
    _, h = make_grid(n, a, b)
    T = np.tril(np.ones((n, n), dtype=float))
    return h * T, h


def build_exact_inverse(n: int, a: float = 0.0, b: float = 1.0) -> np.ndarray:
    """Construye la inversa analítica G^{-1} = (1/h) * T^{-1} (diferencias finitas)."""
    _, h = make_grid(n, a, b)
    G_inv = np.eye(n, dtype=float)
    for i in range(1, n):
        G_inv[i, i - 1] = -1.0
    return G_inv / h


def build_diff_matrix(n: int, order: int = 1, h: float = 1.0) -> np.ndarray:
    """
    Construye la matriz de diferenciación discreta L de orden 1 o 2.

    Para order=1 retorna una matriz (n-1) x n con diferencias hacia adelante / h.
    Para order=2 retorna una matriz (n-2) x n con diferencias centradas / h^2.
    """
    if order == 1:
        if n < 2:
            raise ValueError("Se requiere n >= 2 para D1.")
        D = np.zeros((n - 1, n), dtype=float)
        idx = np.arange(n - 1)
        D[idx, idx] = -1.0
        D[idx, idx + 1] = 1.0
        return D / h
    if order == 2:
        if n < 3:
            raise ValueError("Se requiere n >= 3 para D2.")
        D = np.zeros((n - 2, n), dtype=float)
        idx = np.arange(n - 2)
        D[idx, idx] = 1.0
        D[idx, idx + 1] = -2.0
        D[idx, idx + 2] = 1.0
        return D / (h ** 2)
    raise ValueError("order debe ser 1 o 2.")


def solve_direct_inverse(G_inv: np.ndarray, d: np.ndarray) -> np.ndarray:
    """Resuelve m = G^{-1} d usando el operador explícito de diferencias finitas."""
    return G_inv @ d


def solve_lu_pivoting(G: np.ndarray, d: np.ndarray) -> np.ndarray:
    """Resuelve Gm = d mediante factorización PA = LU con pivoteo parcial."""
    lu, piv = linalg.lu_factor(G)
    return linalg.lu_solve((lu, piv), d)


def solve_gaussian_no_pivot(A: np.ndarray, b: np.ndarray) -> np.ndarray:
    """
    Eliminación gaussiana sin pivoteo (para comparación numérica con PA = LU).
    """
    n = A.shape[0]
    U = A.astype(float).copy()
    rhs = b.astype(float).copy()

    for k in range(n - 1):
        pivot = U[k, k]
        if abs(pivot) < 1e-15:
            raise ZeroDivisionError(f"Pivote nulo o casi nulo en fila {k}: {pivot}")
        factors = U[k + 1 :, k] / pivot
        U[k + 1 :, k:] -= np.outer(factors, U[k, k:])
        rhs[k + 1 :] -= factors * rhs[k]

    x = np.zeros(n, dtype=float)
    for i in range(n - 1, -1, -1):
        s = np.dot(U[i, i + 1 :], x[i + 1 :])
        x[i] = (rhs[i] - s) / U[i, i]
    return x


def compute_svd(G: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Calcula la SVD completa G = U @ diag(s) @ Vt."""
    U, s, Vt = np.linalg.svd(G, full_matrices=False)
    return U, s, Vt


def solve_tsvd(
    U: np.ndarray, s: np.ndarray, Vt: np.ndarray, d: np.ndarray, k: int
) -> np.ndarray:
    """Calcula la solución por SVD truncada (TSVD) conservando los k primeros modos."""
    if k < 1 or k > len(s):
        raise ValueError(f"k debe estar en [1, {len(s)}], recibido {k}.")
    coeffs = (U[:, :k].T @ d) / s[:k]
    return Vt[:k, :].T @ coeffs


def select_k_morozov(
    U: np.ndarray,
    s: np.ndarray,
    Vt: np.ndarray,
    d: np.ndarray,
    delta: float,
    tau: float = 1.05,
) -> int:
    """
    Selecciona el índice de truncamiento k mediante el principio de discrepancia
    de Morozov: menor k tal que ||G m_k - d||_2 <= tau * delta.
    """
    ut_d = U.T @ d
    n = len(s)
    # ||G m_k - d||_2^2 = sum_{i=k}^{n-1} (u_i^T d)^2
    tail_sq = np.cumsum((ut_d[::-1]) ** 2)[::-1]
    target = tau * delta
    for k in range(1, n):
        res_norm = float(np.sqrt(tail_sq[k]))
        if res_norm <= target:
            return k
    return n


def solve_tikhonov(
    G: np.ndarray,
    d: np.ndarray,
    lam: float,
    L: Optional[np.ndarray] = None,
    svd_tuple: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]] = None,
) -> np.ndarray:
    """
    Resuelve min_m ||Gm - d||_2^2 + lam^2 ||Lm||_2^2.

    Si L es None (L = I), usa los factores de filtro SVD f_i = s_i^2 / (s_i^2 + lam^2).
    Si L se especifica, resuelve el sistema apilado por mínimos cuadrados (QR/SVD),
    evitando elevar al cuadrado el número de condición de G.
    """
    if lam < 0:
        raise ValueError("El parámetro de regularización lam debe ser >= 0.")

    if L is None:
        if svd_tuple is None:
            U, s, Vt = compute_svd(G)
        else:
            U, s, Vt = svd_tuple
        if lam == 0.0:
            filters = np.ones_like(s)
        else:
            filters = (s ** 2) / (s ** 2 + lam ** 2)
        coeffs = filters * (U.T @ d) / s
        return Vt.T @ coeffs

    n = G.shape[1]
    A_aug = np.vstack([G, lam * L])
    b_aug = np.concatenate([d, np.zeros(L.shape[0], dtype=float)])
    m_hat, _, _, _ = linalg.lstsq(A_aug, b_aug)
    return m_hat


def select_lambda_morozov(
    G: np.ndarray,
    d: np.ndarray,
    delta: float,
    L: Optional[np.ndarray] = None,
    tau: float = 1.05,
    lam_min: float = 1e-10,
    lam_max: float = 1e3,
) -> float:
    """
    Encuentra lambda* que satisface ||G m_lambda - d||_2 = tau * delta
    mediante el método de Brent.
    """
    svd_tuple = compute_svd(G) if L is None else None
    target = tau * delta

    def discrepancy(log_lam: float) -> float:
        lam = 10.0 ** log_lam
        m_hat = solve_tikhonov(G, d, lam, L=L, svd_tuple=svd_tuple)
        return float(np.linalg.norm(G @ m_hat - d) - target)

    a, b = np.log10(lam_min), np.log10(lam_max)
    fa, fb = discrepancy(a), discrepancy(b)
    if fa >= 0:
        return lam_min
    if fb <= 0:
        return lam_max
    log_star = optimize.brentq(discrepancy, a, b, xtol=1e-8)
    return float(10.0 ** log_star)


def _menger_curvature(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Calcula la curvatura discreta (de Menger con signo) de la curva (x, y)."""
    kappa = np.zeros_like(x)
    for i in range(1, len(x) - 1):
        x1, y1 = x[i - 1], y[i - 1]
        x2, y2 = x[i], y[i]
        x3, y3 = x[i + 1], y[i + 1]
        area2 = (x2 - x1) * (y3 - y1) - (y2 - y1) * (x3 - x1)
        d12 = np.hypot(x2 - x1, y2 - y1)
        d23 = np.hypot(x3 - x2, y3 - y2)
        d13 = np.hypot(x3 - x1, y3 - y1)
        denom = d12 * d23 * d13
        if denom > 1e-15:
            kappa[i] = 2.0 * area2 / denom
    return kappa


def select_lambda_lcurve(
    G: np.ndarray,
    d: np.ndarray,
    L: Optional[np.ndarray] = None,
    lam_min: float = 1e-7,
    lam_max: float = 1e1,
    num_points: int = 80,
) -> Tuple[float, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Encuentra lambda* en el codo de la curva en L maximizando la curvatura
    en coordenadas log-log: (log ||G m_lam - d||_2, log ||L m_lam||_2).

    Retorna (lam_star, lambdas, res_norms, sol_norms, curvatures).
    """
    svd_tuple = compute_svd(G) if L is None else None
    lambdas = np.logspace(np.log10(lam_min), np.log10(lam_max), num_points)
    res_norms = np.zeros(num_points, dtype=float)
    sol_norms = np.zeros(num_points, dtype=float)
    L_eff = np.eye(G.shape[1]) if L is None else L

    for idx, lam in enumerate(lambdas):
        m_hat = solve_tikhonov(G, d, lam, L=L, svd_tuple=svd_tuple)
        res_norms[idx] = np.linalg.norm(G @ m_hat - d)
        sol_norms[idx] = np.linalg.norm(L_eff @ m_hat)

    rho = np.log(np.maximum(res_norms, 1e-16))
    eta = np.log(np.maximum(sol_norms, 1e-16))
    curvatures = _menger_curvature(rho, eta)

    # El codo cóncavo hacia el origen tiene curvatura positiva en (rho creciente, eta decreciente)
    best_idx = int(np.argmax(curvatures))
    return float(lambdas[best_idx]), lambdas, res_norms, sol_norms, curvatures


def compute_errors(m_hat: np.ndarray, m_true: np.ndarray) -> Tuple[float, float]:
    """Retorna (error_relativo_L2, error_RMS)."""
    diff = m_hat - m_true
    rel_err = float(np.linalg.norm(diff) / np.linalg.norm(m_true))
    rms_err = float(np.sqrt(np.mean(diff ** 2)))
    return rel_err, rms_err


def generate_synthetic_data(
    m_func: Callable[[np.ndarray], np.ndarray],
    d_exact_func: Optional[Callable[[np.ndarray], np.ndarray]],
    n: int,
    noise_std: float,
    a: float = 0.0,
    b: float = 1.0,
    seed: int = 42,
    avoid_inverse_crime: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Genera malla, m_ver, d_limpio, ruido eta y d_ruidoso.

    Si avoid_inverse_crime=True y se provee d_exact_func, d_limpio se evalúa
    analíticamente como int_a^x m(z) dz; en caso contrario se usa G @ m_ver.
    """
    rng = np.random.default_rng(seed)
    x, _ = make_grid(n, a, b)
    m_true = m_func(x)
    G, _ = build_integration_matrix(n, a, b)

    if avoid_inverse_crime and d_exact_func is not None:
        d_clean = d_exact_func(x)
    else:
        d_clean = G @ m_true

    eta = rng.normal(0.0, noise_std, size=n)
    d_noisy = d_clean + eta
    return x, m_true, d_clean, d_noisy, eta
