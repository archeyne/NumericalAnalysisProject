"""Pruebas unitarias y de verificación numérica para inverse_integral.py."""

from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from inverse_integral import (
    build_diff_matrix,
    build_exact_inverse,
    build_integration_matrix,
    compute_errors,
    compute_svd,
    generate_synthetic_data,
    select_k_morozov,
    select_lambda_lcurve,
    select_lambda_morozov,
    solve_direct_inverse,
    solve_gaussian_no_pivot,
    solve_lu_pivoting,
    solve_tikhonov,
    solve_tsvd,
)


class TestInverseIntegral(unittest.TestCase):
    def test_matrix_properties_and_determinant(self):
        for n in (5, 12, 25):
            G, h = build_integration_matrix(n, a=0.0, b=1.0)
            G_inv = build_exact_inverse(n, a=0.0, b=1.0)
            np.testing.assert_allclose(G @ G_inv, np.eye(n), atol=1e-12)
            np.testing.assert_allclose(G_inv @ G, np.eye(n), atol=1e-12)
            self.assertAlmostEqual(np.linalg.det(G), h ** n, places=12)

    def test_direct_solvers_agree_on_clean_system(self):
        n = 30
        G, _ = build_integration_matrix(n)
        G_inv = build_exact_inverse(n)
        m_true = np.linspace(0.5, 2.0, n)
        d = G @ m_true

        m1 = solve_direct_inverse(G_inv, d)
        m2 = solve_lu_pivoting(G, d)
        m3 = solve_gaussian_no_pivot(G, d)

        np.testing.assert_allclose(m1, m_true, atol=1e-11)
        np.testing.assert_allclose(m2, m_true, atol=1e-11)
        np.testing.assert_allclose(m3, m_true, atol=1e-11)

    def test_conditioning_scales_as_O_N(self):
        kappas = []
        for n in (32, 64, 128):
            G, _ = build_integration_matrix(n)
            _, s, _ = compute_svd(G)
            kappas.append(s[0] / s[-1])
        # Al duplicar N, kappa_2 debe aproximadamente duplicarse
        self.assertAlmostEqual(kappas[1] / kappas[0], 2.0, delta=0.1)
        self.assertAlmostEqual(kappas[2] / kappas[1], 2.0, delta=0.1)

    def test_regularization_beats_direct_under_noise(self):
        n = 80
        m_func = lambda x: np.sin(2.0 * np.pi * x)
        d_func = lambda x: (1.0 - np.cos(2.0 * np.pi * x)) / (2.0 * np.pi)
        _, m_true, _, d_noisy, eta = generate_synthetic_data(
            m_func, d_func, n=n, noise_std=5e-3, seed=123
        )
        G, h = build_integration_matrix(n)
        L_d1 = build_diff_matrix(n, order=1, h=h)
        U, s, Vt = compute_svd(G)
        delta = float(np.linalg.norm(eta))

        m_dir = solve_lu_pivoting(G, d_noisy)
        err_dir, _ = compute_errors(m_dir, m_true)

        k_star = select_k_morozov(U, s, Vt, d_noisy, delta)
        m_tsvd = solve_tsvd(U, s, Vt, d_noisy, k_star)
        err_tsvd, _ = compute_errors(m_tsvd, m_true)

        lam_I = select_lambda_morozov(G, d_noisy, delta, L=None)
        m_tik_I = solve_tikhonov(G, d_noisy, lam_I, L=None)
        err_tik_I, _ = compute_errors(m_tik_I, m_true)

        lam_D, _, _, _, _ = select_lambda_lcurve(G, d_noisy, L=L_d1)
        m_tik_D = solve_tikhonov(G, d_noisy, lam_D, L=L_d1)
        err_tik_D, _ = compute_errors(m_tik_D, m_true)

        self.assertGreater(err_dir, 0.4)
        self.assertLess(err_tsvd, 0.15)
        self.assertLess(err_tik_I, 0.15)
        self.assertLess(err_tik_D, 0.12)


if __name__ == "__main__":
    unittest.main()
