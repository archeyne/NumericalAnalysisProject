"""Pruebas unitarias para el módulo de deconvolución 2D (src/deconvolution_2d.py)."""

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from deconvolution_2d import (  # noqa: E402
    build_convolution_matrix,
    build_truncated_convolution_matrix,
    compute_kronecker_svd,
    forward_separable,
    gaussian_kernel_1d,
    motion_kernel_1d,
    solve_direct_2d,
    solve_tikhonov_2d,
    solve_tsvd_2d,
)


class TestDeconvolution2D(unittest.TestCase):
    def test_kronecker_vectorization_identity(self):
        """Verifica vec(T_u X T_v^T) == (T_v kron T_u) vec(X) en orden columna."""
        n_r, n_c = 12, 10
        u = gaussian_kernel_1d(5, sigma=1.1)
        v = motion_kernel_1d(4)
        T_u = build_truncated_convolution_matrix(u, n_r, centered=True)
        T_v = build_truncated_convolution_matrix(v, n_c, centered=False)

        rng = np.random.default_rng(7)
        X = rng.normal(size=(n_r, n_c))

        Y_mat = forward_separable(X, T_u, T_v)
        M_K = np.kron(T_v, T_u)
        y_vec = M_K @ X.reshape(-1, order="F")
        Y_from_kron = y_vec.reshape((n_r, n_c), order="F")

        np.testing.assert_allclose(Y_mat, Y_from_kron, atol=1e-12)

    def test_kronecker_svd_consistency(self):
        """Verifica que la SVD de M_K coincide con (U_v kron U_u)(S_v kron S_u)(V_v kron V_u)^T."""
        n = 10
        u = gaussian_kernel_1d(5, sigma=1.2)
        v = motion_kernel_1d(3)
        T_u = build_truncated_convolution_matrix(u, n, centered=True)
        T_v = build_truncated_convolution_matrix(v, n, centered=True)

        ksvd = compute_kronecker_svd(T_u, T_v)
        M_K = np.kron(T_v, T_u)
        U_kron = np.kron(ksvd.U_v, ksvd.U_u)
        Vt_kron = np.kron(ksvd.Vt_v, ksvd.Vt_u)
        M_reconstructed = U_kron @ np.diag(ksvd.s_kron) @ Vt_kron

        np.testing.assert_allclose(M_K, M_reconstructed, atol=1e-12)

    def test_full_convolution_matrix_shape_and_sum(self):
        """Verifica dimensiones de matriz_convolucion y conservación de masa."""
        h = gaussian_kernel_1d(5, sigma=1.0)
        n = 16
        H = build_convolution_matrix(h, n)
        self.assertEqual(H.shape, (len(h) + n - 1, n))
        np.testing.assert_allclose(H.sum(axis=0), np.ones(n), atol=1e-12)

    def test_regularization_beats_direct_under_noise(self):
        """Verifica que Tikhonov y TSVD superan a la inversión directa bajo ruido."""
        n = 32
        u = gaussian_kernel_1d(7, sigma=1.5)
        v = gaussian_kernel_1d(7, sigma=1.5)
        T_u = build_truncated_convolution_matrix(u, n, centered=True)
        T_v = build_truncated_convolution_matrix(v, n, centered=True)
        ksvd = compute_kronecker_svd(T_u, T_v)

        y, x = np.mgrid[0:n, 0:n] / float(n)
        X_true = np.sin(np.pi * x) * np.sin(np.pi * y)
        Y_clean = forward_separable(X_true, T_u, T_v)

        rng = np.random.default_rng(99)
        Y_noisy = Y_clean + rng.normal(0.0, 0.02, size=Y_clean.shape)

        res_dir = solve_direct_2d(Y_noisy, ksvd, T_u, T_v, rcond=1e-12, X_true=X_true)
        res_tik = solve_tikhonov_2d(Y_noisy, ksvd, lam=0.05, T_u=T_u, T_v=T_v, X_true=X_true)
        res_tsvd = solve_tsvd_2d(Y_noisy, ksvd, p_u=14, p_v=14, T_u=T_u, T_v=T_v, X_true=X_true)

        self.assertLess(res_tik.rel_error, res_dir.rel_error)
        self.assertLess(res_tsvd.rel_error, res_dir.rel_error)
        self.assertLess(res_tik.rel_error, 0.25)
        self.assertLess(res_tsvd.rel_error, 0.25)


if __name__ == "__main__":
    unittest.main()
