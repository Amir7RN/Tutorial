"""
PRIMER -- Gaussian process regression, placed right after the detection page
(109) of the Fault Tolerance block, because the detector's threshold is a GP's
standard deviation and page 112 trains three of them.

The page is unnumbered (NUM = 0, like the section summaries) so that inserting
it does not renumber pages 110-172. It is added to the sidebar in
app/pages/__init__.py after the numbered lessons are stamped.

All numbers come from ctrlcore/gp.py; tests/test_gp.py checks that module.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
from PySide6.QtWidgets import QHBoxLayout, QLabel, QPushButton

from ctrlcore import gp
from .. import theme
from ..widgets import Card, MplCanvas, Stat, body, callout, stat_row
from .base import Page
from .motors import slider, slider_row


@lru_cache(maxsize=8)
def _data(n):
    return gp.toy_data(n=n, noise=0.15)


@lru_cache(maxsize=8)
def _lml_grid(n, sf):
    x, y = _data(n)
    ells = np.logspace(np.log10(0.1), np.log10(5), 32)
    sns = np.logspace(np.log10(0.02), np.log10(1.0), 32)
    Z = np.array([[gp.lml_at(x, y, l, sf, s) for l in ells] for s in sns])
    return ells, sns, Z


def _table(rows, head):
    th = "".join(f"<th style='text-align:left;padding:3px 10px 3px 0;color:{theme.TEXT_DIM}'>{h}</th>" for h in head)
    tr = "".join("<tr>" + "".join(f"<td style='padding:3px 10px 3px 0;vertical-align:top'>{c}</td>" for c in r) + "</tr>"
                 for r in rows)
    return f"<table style='border-collapse:collapse'><tr>{th}</tr>{tr}</table>"


class GPRegressionPage(Page):
    TITLE = "Primer · Gaussian Process Regression"
    SUBTITLE = ("How a GP predicts a function with its own error bar, how it is trained, "
                "how it differs from linear regression, and what it costs to run, "
                "the background for the detector before and the observers on page 112.")
    SECTION = "Fault Tolerance"
    NOTES = "primer"

    def __init__(self, parent=None):
        super().__init__(parent)

        self.add(callout(
            "<b>Why this page sits here.</b> Page 109 set the detection threshold as "
            "T_vel = |μ| + kσ. Both μ and σ come from a Gaussian process trained on "
            "normal walking, and page 112 trains three of them. This page explains "
            "the tool itself, without the knee.", "key"))

        # -------------------------------------------------------------- in one go
        o = Card("the whole idea in five sentences")
        o.add(body(
            "1. A GP is a <b>probability distribution over functions</b>: pick any finite "
            "set of inputs and the function values there are jointly Gaussian.<br>"
            "2. You specify it with a <b>kernel</b> k(x, x′), the covariance between f(x) "
            "and f(x′). It encodes \"nearby inputs give similar outputs\" and how smooth "
            "and how large the function is.<br>"
            "3. Seeing data is <b>conditioning a Gaussian</b>: the prediction at a new x* is "
            "again Gaussian, with a closed-form mean and variance.<br>"
            "4. Training does not fit weights; it fits <b>a few hyperparameters</b> (lengthscale ℓ, "
            "signal size σ_f, noise σ_n) by maximising the probability of the data, the "
            "<i>marginal likelihood</i>.<br>"
            "5. The price is one <b>n × n Cholesky factorisation</b>: O(n³) to train, O(n) per "
            "mean and O(n²) per variance at run time. Sparse GPs cut n to m inducing points."))
        self.add(o)

        # -------------------------------------------------------------- equations
        e = Card("the equations, every symbol named")
        e.add(body(
            "<b>Model.</b> y = f(x) + ε,  ε ~ N(0, σ_n²),  f ~ GP(m(x), k(x, x′)). The prior mean m is "
            "usually 0 after subtracting the data mean.<br>"
            "<b>Kernel (RBF).</b> k(x, x′) = σ_f² exp(−‖x − x′‖² / 2ℓ²). ℓ: how far you must move "
            "before the function forgets its value. σ_f: typical size of f. With one ℓ per input "
            "dimension (ARD), ℓ also ranks which inputs matter.<br>"
            "<b>Training matrices.</b> K = k(X, X) is n × n; K_y = K + σ_n²I; k* = k(X, x*) is n × 1.<br>"
            "<b>Posterior mean.</b> μ(x*) = k*ᵀ K_y⁻¹ y = k*ᵀα with α = K_y⁻¹y, computed once.<br>"
            "<b>Posterior variance.</b> σ²(x*) = k(x*, x*) − k*ᵀ K_y⁻¹ k*. Add σ_n² for the spread "
            "of a new <i>measurement</i> rather than of the underlying function.<br>"
            "<b>Marginal likelihood.</b> log p(y | X, θ) = −½ yᵀK_y⁻¹y − ½ log|K_y| − (n/2) log 2π.<br>"
            "<b>Where they come from.</b> Stack the training outputs and the unknown f* into one "
            "Gaussian vector; the conditional of a Gaussian given part of itself is Gaussian with "
            "mean Σ₂₁Σ₁₁⁻¹y and covariance Σ₂₂ − Σ₂₁Σ₁₁⁻¹Σ₁₂ (the Schur complement). That is the "
            "same algebra as the Kalman filter's update on page 172: a GP posterior is one "
            "Kalman measurement update with every data point at once."))
        e.add(callout(
            "Never form K_y⁻¹. Factor K_y = LLᵀ (Cholesky), then α = Lᵀ \\ (L \\ y), "
            "v = L \\ k*, σ² = k(x*, x*) − vᵀv, and log|K_y| = 2 Σ log Lᵢᵢ. If the factorisation "
            "fails, add a small jitter (10⁻⁸σ_f²) to the diagonal: duplicate or near-duplicate "
            "inputs make K singular.", "warn", label="NUMERICS"))
        self.add(e)

        # -------------------------------------------------------------- vs linear
        c = Card("linear regression versus GP regression")
        c.add(body(_table([
            ["what you choose", "a feature list φ(x), e.g. (1, x, x²)", "a kernel k(x, x′) and its family"],
            ["what is learned", "p weights w", "nothing per point beyond α; 2-3+ hyperparameters θ"],
            ["model size", "fixed: p, whatever n is", "grows with the data: n kernel bumps (non-parametric)"],
            ["training", "w = (ΦᵀΦ + λI)⁻¹Φᵀy, one solve", "maximise log p(y|θ): an iterative search, each step O(n³)"],
            ["train cost", "O(n p² + p³)", "O(n³) time, O(n²) memory per likelihood evaluation"],
            ["predict cost", "O(p)", "mean O(n), variance O(n²)  (sparse: O(m), O(m²))"],
            ["uncertainty", "OLS: one residual σ everywhere; Bayesian LR: grows only as φ allows",
             "σ(x*) grows away from data, back to σ_f far away"],
            ["far from data", "follows the features (a cubic shoots off)", "returns to the prior mean (0) with the prior spread"],
            ["best when", "the right features are known, n is huge, p small", "the shape is unknown, n is moderate, error bars matter"],
        ], ["", "linear regression", "Gaussian process"])))
        c.add(body(
            "<b>The bridge.</b> Bayesian linear regression with a Gaussian prior w ~ N(0, Σ_p) "
            "<i>is</i> a GP with kernel k(x, x′) = φ(x)ᵀΣ_pφ(x′). Linear regression works in "
            "<b>weight space</b> (p × p matrices); the GP works in <b>function space</b> (n × n "
            "matrices). Same answer, different cost: use the weight view when p < n, the kernel "
            "view when the features are many or infinite. An RBF kernel corresponds to infinitely "
            "many features, which is why no finite feature list reproduces it. tests/test_gp.py "
            "checks this equivalence numerically.", dim=True))
        self.add(c)

        # -------------------------------------------------------------- lab: fit
        lab = Card("fit it yourself: GP versus linear regression, and the likelihood surface")
        lab.add(body(
            "Left: noisy samples of a hidden curve with a gap at 5.5–7.5. Blue is the GP mean "
            "with ±2σ; orange is least squares with a degree-p polynomial. Right: log p(y|θ) "
            "over lengthscale and noise (σ_f fixed). <b>Train</b> runs gradient ascent from "
            "three starts and moves the white star to the optimum.", dim=True))
        self.s_ell = slider(10, 500, 100)
        self.s_sn = slider(2, 100, 30)
        self.s_n = slider(5, 80, 25)
        self.s_p = slider(0, 9, 3)
        self.l_ell, self.l_sn, self.l_n, self.l_p = QLabel(), QLabel(), QLabel(), QLabel()
        lab.add_layout(slider_row("lengthscale ℓ", self.s_ell, self.l_ell))
        lab.add_layout(slider_row("noise σ_n", self.s_sn, self.l_sn))
        lab.add_layout(slider_row("data points n", self.s_n, self.l_n))
        lab.add_layout(slider_row("polynomial degree p", self.s_p, self.l_p))
        row = QHBoxLayout()
        self.b_train = QPushButton("Train (maximise log p)")
        self.b_train.clicked.connect(self._train)
        row.addWidget(self.b_train)
        row.addStretch(1)
        lab.add_layout(row)
        self.st_lml = Stat("log p(y | θ)", "--", theme.ACCENT)
        self.st_gp = Stat("GP error vs truth (RMS)", "--", theme.CYAN)
        self.st_lr = Stat("poly error vs truth (RMS)", "--", theme.WARN)
        self.st_gap = Stat("GP σ in the gap / on data", "--", theme.GOOD)
        lab.add_layout(stat_row(self.st_lml, self.st_gp, self.st_lr, self.st_gap))
        self.cv = MplCanvas(width=8.4, height=3.6, ncols=2)
        lab.add(self.cv)
        self.train_note = body("", dim=True)
        lab.add(self.train_note)
        self.add(lab)
        for s_ in (self.s_ell, self.s_sn, self.s_n, self.s_p):
            s_.valueChanged.connect(self._redraw)
        self._best = None

        # -------------------------------------------------------------- training
        t = Card("how a GP is trained: the methodology, in order")
        t.add(body(
            "<b>1. Prepare the data.</b> Remove the mean (or model it with a linear mean "
            "function); scale every input to a comparable range, because one ℓ (or one per input) "
            "is shared across its range. Remove obvious outliers: Gaussian noise is not robust.<br>"
            "<b>2. Choose the kernel family.</b> RBF for very smooth signals; Matérn 3/2 or 5/2 "
            "for physical sensor data (finite differentiability); periodic for cyclic signals like "
            "gait phase; sums for several effects (slow trend + fast wiggle), products for "
            "interactions. The kernel is the real modelling decision.<br>"
            "<b>3. Optimise hyperparameters θ = (ℓ, σ_f, σ_n)</b> by maximising log p(y|X, θ), in "
            "log space so they stay positive. The gradient is analytic: ∂ log p/∂θⱼ = "
            "½ tr((ααᵀ − K_y⁻¹) ∂K_y/∂θⱼ). Use L-BFGS or Adam; every evaluation costs one O(n³) "
            "Cholesky.<br>"
            "<b>4. Restart several times.</b> The surface has local maxima, typically "
            "\"everything is noise\" (long ℓ, large σ_n) versus \"a wiggly function through every "
            "point\" (short ℓ, tiny σ_n). Put a floor on σ_n, or priors on θ, to stop it "
            "collapsing.<br>"
            "<b>5. Validate on held-out data</b>, not on the training fit: check the RMS error and "
            "that about 95 % of held-out points fall inside ±2σ (calibration). Too few means "
            "over-confident, too many means the noise is over-estimated.<br>"
            "<b>6. Freeze and deploy.</b> Store X, θ, α and the factor L. At run time only "
            "prediction runs.<br><br>"
            "<b>Why the marginal likelihood works.</b> Its two terms pull opposite ways: "
            "−½yᵀK_y⁻¹y rewards fitting the data, −½log|K_y| penalises a flexible model that could "
            "have explained many other data sets. The best θ balances them automatically: no "
            "separate regulariser and no validation split are needed to choose θ (but still "
            "validate). This is why a GP trains three numbers on twenty points without "
            "overfitting, while a degree-9 polynomial on the same points does."))
        self.add(t)

        # -------------------------------------------------------------- cost
        k = Card("computational cost: what to budget")
        k.add(body(_table([
            ["build K", "O(n² d)", "O(n²)", "1 M entries, 8 MB", "100 M entries, 800 MB"],
            ["Cholesky (train)", "≈ n³/3 flop", "in place", "≈ 3·10⁸ flop: ms–tens of ms", "≈ 3·10¹¹: seconds to a minute"],
            ["hyperparameter fit", "(iterations) × n³", "", "100 × the above", "hours unless sparse"],
            ["predict mean", "O(n d)", "α: n floats", "1 000 multiply-adds: µs", "10 000: tens of µs"],
            ["predict variance", "O(n²)", "L: n² floats", "10⁶ flop: 0.1–1 ms", "10⁸ flop: too slow for a 1 kHz loop"],
            ["add one point online", "O(n²)", "", "rank-1 Cholesky update", "instead of refactorising"],
        ], ["", "time", "memory", "n = 1 000", "n = 10 000"])))
        k.add(body(
            "<b>Sparse GPs.</b> Choose m ≪ n inducing inputs Z that summarise the data. FITC "
            "(used on page 112) keeps the exact prior variance on the diagonal; VFE/SGPR is a "
            "variational version that is less prone to under-estimating noise; SVGP trains on "
            "mini-batches and scales to millions of points. Costs become O(nm²) to train, O(m) per "
            "mean and O(m²) per variance. With m = 50, a variance is 2 500 multiply-adds, easily "
            "inside a 1 ms real-time task. Other routes: structured kernels on grids (Kronecker, "
            "Toeplitz), random Fourier features (turns the GP back into Bayesian linear regression "
            "with p random features), or local GPs on neighbourhoods.", dim=True))
        self.st_t = [Stat(f"n = {n}", "--", theme.ACCENT) for n in (500, 1000, 2000, 4000)]
        row2 = QHBoxLayout()
        self.b_time = QPushButton("Measure training time on this machine")
        self.b_time.clicked.connect(self._time)
        row2.addWidget(self.b_time)
        row2.addStretch(1)
        k.add_layout(row2)
        k.add_layout(stat_row(*self.st_t))
        self.time_note = body("Each doubling of n should cost about 8× (the n³ of the Cholesky) once n "
                              "is large enough for the factorisation to dominate. The n = 4000 run "
                              "takes a few seconds.", dim=True)
        k.add(self.time_note)
        self.add(k)

        # -------------------------------------------------------------- checklist
        ck = Card("what an engineer should know before using one")
        ck.add(body(
            "<b>The variance does not look at y.</b> σ²(x*) depends only on where the data is, "
            "not on what was measured. A GP is honest about missing data but cannot tell that its "
            "kernel or θ is wrong: a confidently wrong model stays confident. Validate.<br>"
            "<b>Extrapolation goes back to the prior.</b> Beyond a few ℓ from the data the mean "
            "returns to m(x) (often 0) and σ to σ_f. For a detector this means an out-of-"
            "distribution input widens the threshold instead of raising an alarm; monitor σ itself.<br>"
            "<b>Noise is assumed constant and Gaussian.</b> If the spread changes with x "
            "(heteroscedastic, e.g. more variability at heel strike), use an input-dependent noise "
            "model or a periodic/phase-dependent σ_n; heavy-tailed outliers need a Student-t "
            "likelihood (approximate inference).<br>"
            "<b>Dimension.</b> GPs are at their best with up to roughly ten inputs. Use ARD (one ℓ "
            "per input); a very long learned ℓ means that input is irrelevant. In high dimension "
            "distances concentrate and the kernel stops discriminating.<br>"
            "<b>Mean function.</b> A known physical trend (a nominal model) as m(x) lets the GP "
            "learn only the residual. That is how physics and data combine.<br>"
            "<b>Hyperparameters can overfit</b> with few points or many θ: use priors on θ, a "
            "floor on σ_n, and held-out checks.<br>"
            "<b>Classification and non-Gaussian outputs</b> lose the closed form (Laplace, EP or "
            "variational approximations).<br>"
            "<b>Real-time deployment.</b> Precompute α and L (or the sparse equivalents) offline; "
            "fix n or m so the run-time cost is constant and bounded; pre-allocate; watch float32 "
            "round-off in the variance subtraction k** − vᵀv (clip at a small positive floor). "
            "Never train inside the fast loop.<br>"
            "<b>Libraries.</b> scikit-learn GaussianProcessRegressor (small n, quick), GPy / GPflow / "
            "GPyTorch (sparse and variational models, GPU). Write the predict step yourself for "
            "embedded C++: it is a dot product and a triangular solve."))
        self.add(ck)

        self.add(callout(
            "<b>Back to the knee.</b> Five minutes of normal walking per participant. "
            "Inputs: axial load and its derivative (robust to control faults). Output: nominal "
            "knee velocity (sensitive to them). The GP mean is the nominal value; the GP σ, scaled "
            "by k, is the threshold; FITC sparse GPs keep the online prediction inside the 1 ms "
            "task. Pages 109–112 are this page with a knee attached.", "good"))

        self._redraw()
        self.finish()

    # ------------------------------------------------------------------
    def _params(self):
        return self.s_ell.value() / 100, 1.0, self.s_sn.value() / 100, self.s_n.value(), self.s_p.value()

    def _train(self):
        ell, sf, sn, n, _ = self._params()
        x, y = _data(n)
        model, hist = gp.train(x, y, init=(ell, sf, sn), steps=150, restarts=3)
        self._best = (model.ell, model.sn, n)
        for s_, v in ((self.s_ell, model.ell * 100), (self.s_sn, model.sn * 100)):
            s_.blockSignals(True)
            s_.setValue(int(round(np.clip(v, s_.minimum(), s_.maximum()))))
            s_.blockSignals(False)
        self.train_note.setText(
            f"Trained from ℓ = {ell:.2f}, σ_n = {sn:.2f}: log p rose from {hist[0][1]:.1f} to "
            f"{hist[-1][1]:.1f} in {len(hist)} Adam steps (best of 3 starts). Learned ℓ = "
            f"{model.ell:.2f}, σ_f = {model.sf:.2f}, σ_n = {model.sn:.3f} (the data was made with "
            f"noise 0.15). σ_f was also trained; the plot keeps σ_f = 1 for the surface.")
        self._redraw()

    def _time(self):
        res = []
        for st_, n in zip(self.st_t, (500, 1000, 2000, 4000)):
            r = gp.time_exact(n, repeats=3 if n < 4000 else 1)
            res.append(r)
            st_.set(f"{r[0] * 1e3:.0f} ms")
        slope = np.log(res[-1][0] / res[-2][0]) / np.log(2)
        self.time_note.setText(
            f"Measured with numpy on this machine (best of a few runs). From n = 2000 to 4000 the "
            f"training time grew {res[-1][0] / res[-2][0]:.1f}×, an exponent of {slope:.1f} (theory: 3; "
            f"multithreaded BLAS and the O(n²) kernel build pull it lower at small n). At n = 4000 one "
            f"mean took {res[-1][1] * 1e6:.1f} µs and one variance {res[-1][2] * 1e3:.2f} ms: the "
            f"mean fits a 1 kHz loop, the full variance at this n does not, which is why the knee "
            f"used a sparse GP.")

    def _redraw(self):
        ell, sf, sn, n, p = self._params()
        self.l_ell.setText(f"{ell:.2f}")
        self.l_sn.setText(f"{sn:.2f}")
        self.l_n.setText(str(n))
        self.l_p.setText(str(p))
        x, y = _data(n)
        xs = np.linspace(-0.5, 10.5, 300)
        model = gp.GP(ell, sf, sn).fit(x, y)
        mu, var = model.predict(xs)
        sd = np.sqrt(var)
        w = gp.least_squares(gp.poly_features(x / 10, p), y, lam=1e-9)
        lr = gp.poly_features(xs / 10, p) @ w
        inside = (xs > 0) & (xs < 10)
        tr = gp.truth(xs)
        self.st_lml.set(f"{model.lml():.1f}")
        self.st_gp.set(f"{np.sqrt(np.mean((mu - tr)[inside] ** 2)):.3f}")
        self.st_lr.set(f"{np.sqrt(np.mean((lr - tr)[inside] ** 2)):.3f}")
        gap = (xs > 5.5) & (xs < 7.5)
        self.st_gap.set(f"{sd[gap].max():.2f} / {model.predict(x)[1].mean() ** .5:.2f}")

        c = self.cv
        c.clear()
        a1, a2 = c.axes
        a1.axvspan(5.5, 7.5, color=theme.TEXT_FAINT, alpha=0.12)
        a1.fill_between(xs, mu - 2 * sd, mu + 2 * sd, color=theme.CYAN, alpha=0.18, label="GP ±2σ")
        a1.plot(xs, tr, color=theme.TEXT_FAINT, lw=1.2, ls="--", label="hidden truth")
        a1.plot(xs, mu, color=theme.CYAN, lw=2, label="GP mean")
        a1.plot(xs, lr, color=theme.WARN, lw=1.6, label=f"poly degree {p}")
        a1.plot(x, y, "o", color=theme.TEXT, ms=4, label="data")
        a1.set_ylim(-3, 3)
        a1.set_xlabel("x")
        a1.set_title("same data, two regressions")
        c.legend(a1, loc="lower left")

        ells, sns, Z = _lml_grid(n, sf)
        Zc = np.clip(Z, Z.max() - 60, None)
        cs = a2.contourf(np.log10(ells), np.log10(sns), Zc, levels=18, cmap="viridis")
        a2.plot(np.log10(ell), np.log10(sn), "o", color=theme.WARN, ms=8, label="your θ")
        j = np.unravel_index(np.argmax(Z), Z.shape)
        a2.plot(np.log10(ells[j[1]]), np.log10(sns[j[0]]), "*", color="white", ms=13, label="grid optimum")
        a2.set_xlabel("log₁₀ ℓ")
        a2.set_ylabel("log₁₀ σ_n")
        a2.set_title("log p(y | ℓ, σ_n), σ_f = 1")
        c.legend(a2, loc="upper right")
        _ = cs
        c.refresh()
