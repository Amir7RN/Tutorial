"""
Gaussian process regression from scratch, for the GP primer page.

Everything is numpy. The page plots these functions; tests/test_gp.py checks
them against identities that must hold (Bayesian linear regression equals a GP
with a linear kernel, the analytic likelihood gradient equals a finite
difference, sparse FITC with Z = X equals the exact GP, and so on).

Notation (Rasmussen & Williams, "Gaussian Processes for Machine Learning", ch. 2, 5):
    X   (n, d) training inputs        y   (n,) training targets
    K   = k(X, X) + sn^2 I            alpha = K^-1 y
    k*  = k(X, x*)                    mean  = k*^T alpha
    var = k(x*, x*) - k*^T K^-1 k*    (latent f; add sn^2 for a new noisy y)
    log p(y | X, theta) = -1/2 y^T alpha - sum(log diag L) - n/2 log(2 pi)
Hyperparameters theta = (lengthscale ell, signal std sf, noise std sn) are
optimised in log space so they stay positive.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import time

import numpy as np

LOG2PI = np.log(2 * np.pi)


# --------------------------------------------------------------------------
# kernels
# --------------------------------------------------------------------------

def _sqdist(A, B):
    A = np.atleast_2d(np.asarray(A, float).reshape(len(A), -1))
    B = np.atleast_2d(np.asarray(B, float).reshape(len(B), -1))
    d = (A ** 2).sum(1)[:, None] + (B ** 2).sum(1)[None, :] - 2 * A @ B.T
    return np.maximum(d, 0.0)


def rbf(A, B, ell=1.0, sf=1.0):
    """Squared-exponential kernel sf^2 exp(-|a-b|^2 / (2 ell^2)): smooth functions."""
    return sf ** 2 * np.exp(-0.5 * _sqdist(A, B) / ell ** 2)


def matern32(A, B, ell=1.0, sf=1.0):
    """Matern 3/2: once-differentiable, rougher than RBF, common for real sensors."""
    r = np.sqrt(_sqdist(A, B)) * np.sqrt(3.0) / ell
    return sf ** 2 * (1 + r) * np.exp(-r)


def periodic(A, B, ell=1.0, sf=1.0, period=1.0):
    """Exactly periodic functions, e.g. a quantity over one gait cycle."""
    r = np.sqrt(_sqdist(A, B))
    return sf ** 2 * np.exp(-2 * np.sin(np.pi * r / period) ** 2 / ell ** 2)


def linear_kernel(A, B, sb=1.0, sw=1.0):
    """k(a, b) = sb^2 + sw^2 a.b: the GP whose samples are straight lines."""
    A = np.asarray(A, float).reshape(len(A), -1)
    B = np.asarray(B, float).reshape(len(B), -1)
    return sb ** 2 + sw ** 2 * A @ B.T


KERNELS = {"RBF": rbf, "Matern 3/2": matern32, "periodic": periodic}


# --------------------------------------------------------------------------
# linear algebra helpers (scipy.linalg.cho_solve / solve_triangular in production)
# --------------------------------------------------------------------------

def chol(K, jitter=1e-10):
    """Cholesky with growing jitter: K = L L^T. Raises if K is far from SPD."""
    n = len(K)
    for j in (0.0, jitter, jitter * 1e2, jitter * 1e4, jitter * 1e6):
        try:
            return np.linalg.cholesky(K + j * np.eye(n))
        except np.linalg.LinAlgError:
            continue
    raise np.linalg.LinAlgError("matrix is not positive definite")


def cho_solve(L, b):
    return np.linalg.solve(L.T, np.linalg.solve(L, b))


# --------------------------------------------------------------------------
# exact GP
# --------------------------------------------------------------------------

@dataclass
class GP:
    """Exact GP regression with a zero prior mean (subtract a known mean first)."""
    ell: float = 1.0
    sf: float = 1.0
    sn: float = 0.1
    kernel: str = "RBF"
    X: np.ndarray = field(default=None, repr=False)
    y: np.ndarray = field(default=None, repr=False)

    def k(self, A, B):
        return KERNELS[self.kernel](A, B, self.ell, self.sf)

    # ---- training data in: one O(n^3) factorisation -----------------------
    def fit(self, X, y):
        self.X = np.asarray(X, float).reshape(len(X), -1)
        self.y = np.asarray(y, float).ravel()
        K = self.k(self.X, self.X) + self.sn ** 2 * np.eye(len(self.y))
        self.L = chol(K)
        # numpy has no triangular solve, so store L^-1 once (O(n^3), at training time)
        # and make every later prediction an O(n^2) matrix-vector product.
        self.Linv = np.linalg.inv(self.L)
        self.alpha = self.Linv.T @ (self.Linv @ self.y)
        return self

    # ---- prediction: O(n) mean, O(n^2) variance per test point ------------
    def predict(self, Xs, full_cov=False, noisy=False):
        Xs = np.asarray(Xs, float).reshape(len(Xs), -1)
        Ks = self.k(self.X, Xs)                       # (n, m)
        mean = Ks.T @ self.alpha
        V = self.Linv @ Ks                            # L^-1 k*
        if full_cov:
            cov = self.k(Xs, Xs) - V.T @ V
            if noisy:
                cov = cov + self.sn ** 2 * np.eye(len(Xs))
            return mean, cov
        var = np.diag(self.k(Xs[:1], Xs[:1]))[0] * np.ones(len(Xs)) - (V ** 2).sum(0)
        var = np.maximum(var, 1e-12) + (self.sn ** 2 if noisy else 0.0)
        return mean, var

    def lml(self):
        """log marginal likelihood log p(y | X, theta): data fit + complexity penalty."""
        n = len(self.y)
        fit_term = -0.5 * self.y @ self.alpha
        complexity = -np.log(np.diag(self.L)).sum()
        return fit_term + complexity - 0.5 * n * LOG2PI

    def lml_terms(self):
        n = len(self.y)
        return {"data fit": -0.5 * self.y @ self.alpha,
                "complexity": -np.log(np.diag(self.L)).sum(),
                "constant": -0.5 * n * LOG2PI}

    def lml_grad(self):
        """d lml / d (log ell, log sf, log sn): 1/2 tr((a a^T - K^-1) dK/dtheta)."""
        if self.kernel != "RBF":
            raise NotImplementedError("analytic gradient written for RBF only")
        n = len(self.y)
        Kf = self.k(self.X, self.X)
        Kinv = cho_solve(self.L, np.eye(n))
        W = np.outer(self.alpha, self.alpha) - Kinv
        dK_ell = Kf * _sqdist(self.X, self.X) / self.ell ** 2
        dK_sf = 2 * Kf
        dK_sn = 2 * self.sn ** 2 * np.eye(n)
        return np.array([0.5 * np.sum(W * dK) for dK in (dK_ell, dK_sf, dK_sn)])

    def sample_prior(self, Xs, n_samples=3, seed=0):
        Xs = np.asarray(Xs, float).reshape(len(Xs), -1)
        L = chol(self.k(Xs, Xs), 1e-8)
        return (L @ np.random.default_rng(seed).standard_normal((len(Xs), n_samples))).T

    def sample_posterior(self, Xs, n_samples=3, seed=0):
        mean, cov = self.predict(Xs, full_cov=True)
        L = chol(cov, 1e-8)
        return mean + (L @ np.random.default_rng(seed).standard_normal((len(Xs), n_samples))).T


def lml_at(X, y, ell, sf, sn, kernel="RBF"):
    try:
        return GP(ell, sf, sn, kernel).fit(X, y).lml()
    except np.linalg.LinAlgError:
        return -np.inf


def train(X, y, init=(1.0, 1.0, 0.3), steps=300, lr=0.05, restarts=3, seed=0,
          min_sn=1e-3):
    """Maximise the log marginal likelihood by gradient ascent (Adam) in log space.

    Restarts from perturbed initial guesses because the surface can have several
    maxima (e.g. "everything is noise" vs "short wiggly function").
    Returns (gp, history) where history lists (step, lml, ell, sf, sn) of the best run.
    """
    rng = np.random.default_rng(seed)
    best, best_hist = None, None
    for r in range(restarts):
        th = np.log(np.asarray(init, float)) + (rng.normal(0, 0.7, 3) if r else 0)
        m = np.zeros(3); v = np.zeros(3); hist = []
        for t in range(1, steps + 1):
            ell, sf, sn = np.exp(th)
            sn = max(sn, min_sn)
            gp = GP(ell, sf, sn).fit(X, y)
            g = gp.lml_grad()
            hist.append((t, gp.lml(), ell, sf, sn))
            m = 0.9 * m + 0.1 * g
            v = 0.999 * v + 0.001 * g * g
            th = th + lr * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
            th[2] = max(th[2], np.log(min_sn))
        if best is None or gp.lml() > best.lml():
            best, best_hist = gp, hist
    return best, best_hist


# --------------------------------------------------------------------------
# linear regression, for comparison
# --------------------------------------------------------------------------

def poly_features(x, degree=1):
    x = np.asarray(x, float).ravel()
    return np.vstack([x ** p for p in range(degree + 1)]).T


def least_squares(Phi, y, lam=0.0):
    """Ordinary (lam = 0) or ridge least squares: w = (Phi^T Phi + lam I)^-1 Phi^T y."""
    p = Phi.shape[1]
    return np.linalg.solve(Phi.T @ Phi + lam * np.eye(p), Phi.T @ y)


def bayes_linear(Phi, y, Phis, sw=1.0, sn=0.1):
    """Bayesian linear regression, prior w ~ N(0, sw^2 I). Returns mean, var at Phis.

    Cost: O(n p^2 + p^3) to train, O(p^2) per prediction -- grows with the number
    of FEATURES p, not with the number of data points n.
    """
    p = Phi.shape[1]
    A = Phi.T @ Phi / sn ** 2 + np.eye(p) / sw ** 2
    S = np.linalg.inv(A)
    w = S @ Phi.T @ y / sn ** 2
    return Phis @ w, np.einsum("ij,jk,ik->i", Phis, S, Phis)


# --------------------------------------------------------------------------
# sparse GP: FITC with m inducing inputs Z (Snelson & Ghahramani 2006)
# --------------------------------------------------------------------------

def fitc_predict(X, y, Z, Xs, ell=1.0, sf=1.0, sn=0.1, kernel="RBF"):
    """Mean and latent variance of the FITC sparse GP. Cost O(n m^2) train, O(m^2) per test point."""
    k = lambda A, B: KERNELS[kernel](A, B, ell, sf)
    X = np.asarray(X, float).reshape(len(X), -1)
    Z = np.asarray(Z, float).reshape(len(Z), -1)
    Xs = np.asarray(Xs, float).reshape(len(Xs), -1)
    y = np.asarray(y, float).ravel()
    m = len(Z)
    Kmm = k(Z, Z) + 1e-8 * sf ** 2 * np.eye(m)
    Kmn = k(Z, X)
    Lm = chol(Kmm)
    Vn = np.linalg.solve(Lm, Kmn)                         # Qnn = Vn^T Vn
    lam = sf ** 2 - (Vn ** 2).sum(0) + sn ** 2            # FITC: exact diagonal + noise
    lam = np.maximum(lam, 1e-12)
    B = Kmm + (Kmn / lam) @ Kmn.T                         # Kmm + Kmn Lambda^-1 Knm
    LB = chol(B)
    Ksm = k(Xs, Z)
    mean = Ksm @ cho_solve(LB, Kmn @ (y / lam))
    Vs = np.linalg.solve(Lm, Ksm.T)
    Ws = np.linalg.solve(LB, Ksm.T)
    var = sf ** 2 - (Vs ** 2).sum(0) + (Ws ** 2).sum(0)
    return mean, np.maximum(var, 1e-12)


# --------------------------------------------------------------------------
# cost, measured
# --------------------------------------------------------------------------

def _best_of(fn, repeats):
    best = np.inf
    for _ in range(repeats):
        t0 = time.perf_counter(); fn(); best = min(best, time.perf_counter() - t0)
    return best


def time_exact(n, d=1, seed=0, repeats=3):
    """Best-of-repeats seconds: (train, one mean, one variance) for an exact GP of size n.

    Train = build K, Cholesky, invert the factor, alpha. The mean is the O(n) dot
    product k*.alpha; the variance is the O(n^2) product with the stored L^-1.
    """
    rng = np.random.default_rng(seed)
    X = rng.uniform(-3, 3, (n, d)); y = np.sin(X[:, 0]) + 0.1 * rng.standard_normal(n)
    model = GP(1.0, 1.0, 0.1)
    t_train = _best_of(lambda: model.fit(X, y), repeats)
    ks = model.k(model.X, X[:1])[:, 0]
    t_mean = _best_of(lambda: ks @ model.alpha, 200)
    t_var = _best_of(lambda: model.Linv @ ks, 50)
    return t_train, t_mean, t_var


def flops(n, m=None, d=1):
    """Leading-order operation counts, the numbers an engineer budgets with."""
    exact = {"train": n ** 3 / 3 + n ** 2 * d, "mean / point": n * d, "variance / point": n ** 2,
             "memory (floats)": n ** 2}
    if m is None:
        return exact
    sparse = {"train": n * m ** 2, "mean / point": m * d, "variance / point": m ** 2,
              "memory (floats)": n * m}
    return exact, sparse


# --------------------------------------------------------------------------
# the running example: a knee-velocity-like signal over one gait cycle
# --------------------------------------------------------------------------

def toy_data(n=25, noise=0.15, seed=4, x_range=(0.0, 10.0), gap=(5.5, 7.5)):
    """Noisy samples of a smooth nonlinear signal, with a gap where there is no data."""
    rng = np.random.default_rng(seed)
    x = np.sort(rng.uniform(*x_range, 4 * n))
    if gap is not None:
        x = x[(x < gap[0]) | (x > gap[1])]
    x = np.sort(rng.choice(x, size=min(n, len(x)), replace=False))
    return x, truth(x) + noise * rng.standard_normal(len(x))


def truth(x):
    x = np.asarray(x, float)
    return np.sin(x) + 0.4 * np.sin(2.7 * x + 0.5) + 0.05 * x
