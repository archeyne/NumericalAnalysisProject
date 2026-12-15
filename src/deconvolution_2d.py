"""
Módulo para la resolución numérica del problema inverso lineal 2D de
deconvolución de imágenes con kernels separables (K = u * v^T).

Conecta directamente con el modelo 1D d = G m + eta mediante vectorización
y producto de Kronecker:
    vec(Y) = (T_v kron T_u) vec(X) + theta,
donde T_u y T_v son matrices de convolución 1D truncadas.

Implementa:
- Construcción de matrices de convolución 1D (completa y truncada).
- Kernels separables: desenfoque por movimiento horizontal y desenfoque gaussiano.
- Descomposición SVD de Kronecker (U_v kron U_u, s_v kron s_u, V_v kron V_u).
- Inversión directa en el espacio SVD (sin regularización).
- Regularización de Tikhonov 2D (L = I) con filtros espectrales f_ij = s_ij^2 / (s_ij^2 + lam^2).
- Regularización por SVD truncada 2D (TSVD) mediante truncamiento por pares (p_u, p_v).
- Métricas de error E_rel_L2 y E_RMS consistentes con el módulo 1D.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np


@dataclass
class DeconvolutionResult:
    """Resultado de un método de deconvolución 2D."""

    X_hat: np.ndarray
    param: str
    residual_norm: float
    solution_norm: float
    rel_error: Optional[float] = None
    rms_error: Optional[float] = None


@dataclass
class KroneckerSVD:
    """Almacena las SVD 1D de T_u y T_v y el espectro de Kronecker."""

    U_u: np.ndarray
    s_u: np.ndarray
    Vt_u: np.ndarray
    U_v: np.ndarray
    s_v: np.ndarray
    Vt_v: np.ndarray
    s_kron: np.ndarray
    s_grid: np.ndarray


def build_convolution_matrix(h: np.ndarray, n: int) -> np.ndarray:
    """Construye la matriz de convolución 1D completa de tamaño (m + n - 1) x n."""
    h = np.asarray(h, dtype=float)
    m = len(h)
    if n <= 0 or m <= 0:
        raise ValueError("Tanto la longitud del kernel como n deben ser positivos.")
    H = np.zeros((m + n - 1, n), dtype=float)
    for i in range(m + n - 1):
        for j in range(n):
            idx = i - j
            if 0 <= idx < m:
                H[i, j] = h[idx]
    return H


def build_truncated_convolution_matrix(
    h: np.ndarray, n: int, centered: bool = True
) -> np.ndarray:
    """Construye la matriz de convolución 1D truncada n x n.

    Si centered=True, centra el kernel alrededor de m // 2 para mantener
    alineada la imagen (convolución tipo 'same' con frontera cero).
    Si centered=False, usa indexación causal h[i - j] como en Deconvolucion.jl.
    """
    h = np.asarray(h, dtype=float)
    m = len(h)
    if n <= 0 or m <= 0:
        raise ValueError("Tanto la longitud del kernel como n deben ser positivos.")
    offset = m // 2 if centered else 0
    H = np.zeros((n, n), dtype=float)
    for i in range(n):
        for j in range(n):
            idx = i - j + offset
            if 0 <= idx < m:
                H[i, j] = h[idx]
    return H


def gaussian_kernel_1d(length: int, sigma: float) -> np.ndarray:
    """Genera un kernel gaussiano 1D normalizado de longitud impar."""
    if length <= 0 or sigma <= 0:
        raise ValueError("length y sigma deben ser positivos.")
    half = (length - 1) / 2.0
    grid = np.arange(length, dtype=float) - half
    g = np.exp(-0.5 * (grid / sigma) ** 2)
    return g / np.sum(g)


def motion_kernel_1d(length: int) -> np.ndarray:
    """Genera un kernel 1D uniforme de desenfoque por movimiento."""
    if length <= 0:
        raise ValueError("length debe ser positivo.")
    return np.ones(length, dtype=float) / float(length)


def compute_kronecker_svd(T_u: np.ndarray, T_v: np.ndarray) -> KroneckerSVD:
    """Calcula la SVD de T_u y T_v y construye el espectro s_v kron s_u."""
    U_u, s_u, Vt_u = np.linalg.svd(T_u, full_matrices=True)
    U_v, s_v, Vt_v = np.linalg.svd(T_v, full_matrices=True)
    s_kron = np.kron(s_v, s_u)
    s_grid = np.outer(s_u, s_v)
    return KroneckerSVD(
        U_u=U_u,
        s_u=s_u,
        Vt_u=Vt_u,
        U_v=U_v,
        s_v=s_v,
        Vt_v=Vt_v,
        s_kron=s_kron,
        s_grid=s_grid,
    )


def forward_separable(X: np.ndarray, T_u: np.ndarray, T_v: np.ndarray) -> np.ndarray:
    """Aplica el operador directo separable Y = T_u @ X @ T_v^T."""
    return T_u @ X @ T_v.T


def compute_image_errors(X_hat: np.ndarray, X_true: np.ndarray) -> Tuple[float, float]:
    """Calcula el error relativo L2 (Frobenius) y el error RMS."""
    diff = X_hat - X_true
    rel_l2 = float(np.linalg.norm(diff) / np.linalg.norm(X_true))
    rms = float(np.sqrt(np.mean(diff**2)))
    return rel_l2, rms


def _reconstruct_from_spectral_coeffs(
    Y: np.ndarray,
    ksvd: KroneckerSVD,
    inv_filtered_grid: np.ndarray,
    T_u: np.ndarray,
    T_v: np.ndarray,
    param_label: str,
    X_true: Optional[np.ndarray] = None,
) -> DeconvolutionResult:
    """Reconstruye X = V_u @ (inv_filtered_grid * (U_u^T Y U_v)) @ V_v^T."""
    Y_hat = ksvd.U_u.T @ Y @ ksvd.U_v
    X_hat_spec = inv_filtered_grid * Y_hat
    X_hat = ksvd.Vt_u.T @ X_hat_spec @ ksvd.Vt_v
    residual = float(np.linalg.norm(forward_separable(X_hat, T_u, T_v) - Y))
    sol_norm = float(np.linalg.norm(X_hat))
    rel_err, rms_err = (
        compute_image_errors(X_hat, X_true) if X_true is not None else (None, None)
    )
    return DeconvolutionResult(
        X_hat=X_hat,
        param=param_label,
        residual_norm=residual,
        solution_norm=sol_norm,
        rel_error=rel_err,
        rms_error=rms_err,
    )


def solve_direct_2d(
    Y: np.ndarray,
    ksvd: KroneckerSVD,
    T_u: np.ndarray,
    T_v: np.ndarray,
    rcond: float = 1e-12,
    X_true: Optional[np.ndarray] = None,
) -> DeconvolutionResult:
    """Inversión directa en el espacio SVD (sin regularización)."""
    s_max = float(np.max(ksvd.s_grid))
    tol = rcond * s_max
    inv_grid = np.where(ksvd.s_grid > tol, 1.0 / ksvd.s_grid, 0.0)
    return _reconstruct_from_spectral_coeffs(
        Y, ksvd, inv_grid, T_u, T_v, param_label="—", X_true=X_true
    )


def solve_tikhonov_2d(
    Y: np.ndarray,
    ksvd: KroneckerSVD,
    lam: float,
    T_u: np.ndarray,
    T_v: np.ndarray,
    X_true: Optional[np.ndarray] = None,
) -> DeconvolutionResult:
    """Regularización de Tikhonov 2D (L = I): min ||M_K x - y||_2^2 + lam^2 ||x||_2^2."""
    if lam <= 0:
        raise ValueError("El parámetro de regularización lam debe ser positivo.")
    inv_grid = ksvd.s_grid / (ksvd.s_grid**2 + lam**2)
    return _reconstruct_from_spectral_coeffs(
        Y, ksvd, inv_grid, T_u, T_v, param_label=f"lam={lam:.2e}", X_true=X_true
    )


def solve_tsvd_2d(
    Y: np.ndarray,
    ksvd: KroneckerSVD,
    p_u: int,
    p_v: int,
    T_u: np.ndarray,
    T_v: np.ndarray,
    X_true: Optional[np.ndarray] = None,
) -> DeconvolutionResult:
    """TSVD 2D truncando a los primeros p_u modos de T_u y p_v modos de T_v."""
    n_u, n_v = ksvd.s_grid.shape
    if not (1 <= p_u <= n_u and 1 <= p_v <= n_v):
        raise ValueError("p_u y p_v deben estar entre 1 y las dimensiones de T_u, T_v.")
    mask = np.zeros_like(ksvd.s_grid, dtype=bool)
    mask[:p_u, :p_v] = True
    inv_grid = np.where(mask & (ksvd.s_grid > 0), 1.0 / ksvd.s_grid, 0.0)
    return _reconstruct_from_spectral_coeffs(
        Y,
        ksvd,
        inv_grid,
        T_u,
        T_v,
        param_label=f"p_u={p_u}, p_v={p_v}",
        X_true=X_true,
    )
