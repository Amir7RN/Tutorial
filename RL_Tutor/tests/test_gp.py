"""Identities the GP primer page relies on (ctrlcore/gp.py)."""
import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import unittest
import numpy as np

from ctrlcore import gp


class GPMathTests(unittest.TestCase):
    def setUp(self):
        self.x, self.y = gp.toy_data(n=20)
        self.xs = np.linspace(-1, 11, 60)

    def test_lml_matches_gaussian_log_density(self):
        g = gp.GP(1.3, 0.9, 0.2).fit(self.x, self.y)
        K = gp.rbf(self.x, self.x, 1.3, 0.9) + 0.04 * np.eye(len(self.y))
        sign, logdet = np.linalg.slogdet(K)
        direct = -0.5 * self.y @ np.linalg.solve(K, self.y) - 0.5 * logdet - 0.5 * len(self.y) * np.log(2 * np.pi)
        self.assertEqual(sign, 1)
        self.assertAlmostEqual(g.lml(), direct, places=8)
        self.assertAlmostEqual(sum(g.lml_terms().values()), g.lml(), places=10)

    def test_gradient_matches_finite_difference(self):
        th = np.log([1.3, 0.9, 0.2])
        g = gp.GP(*np.exp(th)).fit(self.x, self.y).lml_grad()
        for j in range(3):
            e = np.zeros(3); e[j] = 1e-5
            fd = (gp.lml_at(self.x, self.y, *np.exp(th + e)) - gp.lml_at(self.x, self.y, *np.exp(th - e))) / 2e-5
            self.assertAlmostEqual(g[j], fd, places=4)

    def test_training_improves_likelihood_and_finds_the_noise(self):
        x, y = gp.toy_data(n=40, noise=0.15)
        start = gp.lml_at(x, y, 1.0, 1.0, 0.3)
        model, hist = gp.train(x, y, steps=200)
        self.assertGreater(model.lml(), start)
        self.assertLess(abs(model.sn - 0.15), 0.08)
        self.assertEqual(len(hist), 200)

    def test_posterior_shrinks_variance_and_interpolates(self):
        x = np.linspace(0, 10, 12); y = gp.truth(x)                 # well-spaced, noise-free
        g = gp.GP(1.0, 1.0, 1e-4).fit(x, y)
        mean, var = g.predict(x)
        np.testing.assert_allclose(mean, y, atol=1e-3)
        self.assertTrue(np.all(var < 1e-3))
        _, var_far = g.predict(np.array([50.0]))
        self.assertAlmostEqual(var_far[0], 1.0, places=6)          # back to the prior far away
        g = gp.GP(1.0, 1.0, 0.1).fit(self.x, self.y)
        _, cov = g.predict(self.xs, full_cov=True)
        np.testing.assert_allclose(np.diag(cov), g.predict(self.xs)[1], atol=1e-9)

    def test_bayesian_linear_regression_is_a_gp_with_a_linear_kernel(self):
        sw, sn = 1.5, 0.2
        Phi, Phis = gp.poly_features(self.x, 1), gp.poly_features(self.xs, 1)
        m_blr, v_blr = gp.bayes_linear(Phi, self.y, Phis, sw=sw, sn=sn)
        K = gp.linear_kernel(self.x, self.x, sw, sw) + sn ** 2 * np.eye(len(self.x))
        Ks = gp.linear_kernel(self.x, self.xs, sw, sw)
        m_gp = Ks.T @ np.linalg.solve(K, self.y)
        v_gp = np.diag(gp.linear_kernel(self.xs, self.xs, sw, sw)) - np.einsum("ij,ij->j", Ks, np.linalg.solve(K, Ks))
        np.testing.assert_allclose(m_blr, m_gp, atol=1e-8)
        np.testing.assert_allclose(v_blr, v_gp, atol=1e-8)

    def test_fitc_equals_exact_when_inducing_points_are_the_data(self):
        m_e, v_e = gp.GP(1.2, 1.0, 0.15).fit(self.x, self.y).predict(self.xs)
        m_f, v_f = gp.fitc_predict(self.x, self.y, self.x, self.xs, 1.2, 1.0, 0.15)
        np.testing.assert_allclose(m_f, m_e, atol=1e-4)
        np.testing.assert_allclose(v_f, v_e, atol=1e-4)
        m_s, _ = gp.fitc_predict(self.x, self.y, np.linspace(0, 10, 8), self.xs, 1.2, 1.0, 0.15)
        self.assertLess(np.sqrt(np.mean((m_s - m_e) ** 2)), 0.25)

    def test_other_kernels_are_valid_covariances(self):
        for name, k in gp.KERNELS.items():
            K = k(self.xs, self.xs, 1.0, 1.0)
            self.assertGreater(np.linalg.eigvalsh(K).min(), -1e-8, name)

    def test_cost_model(self):
        ex, sp = gp.flops(1000, 50)
        self.assertAlmostEqual(ex["train"], 1000 ** 3 / 3 + 1000 ** 2)
        self.assertEqual(sp["train"], 1000 * 50 ** 2)
        t_train, t_mean, t_var = gp.time_exact(200)
        self.assertGreater(t_train, t_var)
        self.assertGreater(t_var, 0)
        self.assertGreater(t_mean, 0)


class GPPageTests(unittest.TestCase):
    def test_primer_sits_after_109_without_renumbering(self):
        from PySide6.QtWidgets import QApplication
        from app.pages import PAGE_CLASSES, LESSON_CLASSES
        from app.pages.gp_regression import GPRegressionPage
        app = QApplication.instance() or QApplication([])
        i = PAGE_CLASSES.index(GPRegressionPage)
        self.assertEqual(PAGE_CLASSES[i - 1].__name__, "FaultDetectionPage")
        self.assertEqual(PAGE_CLASSES[i - 1].NUM, 109)
        self.assertEqual(PAGE_CLASSES[i + 1].NUM, 110)
        self.assertEqual(GPRegressionPage.NUM, 0)
        self.assertNotIn(GPRegressionPage, LESSON_CLASSES)
        page = GPRegressionPage()
        page._train()
        self.assertLess(abs(page.s_sn.value() / 100 - 0.15), 0.06)
        page.close()
        app.processEvents()


@unittest.skipUnless(os.environ.get("RUN_BROWSER_TESTS"), "set RUN_BROWSER_TESTS=1 (needs Chrome)")
class GPLabBrowserTests(unittest.TestCase):
    def test_every_step_renders_and_training_finds_the_noise(self):
        from tests.test_rigid_arm_lab import ArmLabBrowserTests
        res = ArmLabBrowserTests.run_page(self, "gp_regression.html", "selftest=1")
        self.assertTrue(res.startswith("OK 9"), res)
        sn = int(res.split("sn=")[1])
        self.assertLess(abs(sn - 15), 6)


if __name__ == "__main__":
    unittest.main()
