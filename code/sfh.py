"""
Spatial Fay-Herriot model with an unknown design effect (SFH-delta)
for small area proportions published without standard errors.

Model (arcsine-square-root scale), areas i = 1..m:
    y_i      = asin(sqrt(p_hat_i))
    y        = theta + e,          e ~ N(0, delta * D),  D = diag(1 / (4 n_i))
    theta    = X beta + u,         u ~ N(0, sigma2 * Omega(rho))
    Omega(rho) = [(I - rho W)'(I - rho W)]^{-1}      (SAR random effects)

Unknown variance parameters phi = (sigma2, rho, delta), estimated by REML.
Special cases:
    spatial=False  -> rho fixed at 0 (non-spatial FH with unknown delta)
    delta fixed    -> classical (spatial) FH with assumed sampling variances
"""
import numpy as np
from scipy.optimize import minimize

PNAMES = ("sigma2", "rho", "delta")


def arcsine(p):
    return np.arcsin(np.sqrt(np.clip(p, 0.0, 1.0)))


def backtransform(theta, s2):
    """E[sin^2(Z)] for Z ~ N(theta, s2): 0.5 * (1 - exp(-2 s2) cos(2 theta))."""
    return 0.5 * (1.0 - np.exp(-2.0 * s2) * np.cos(2.0 * theta))


def rho_bounds(W):
    ev = np.linalg.eigvals(W).real
    lo = 1.0 / ev.min() if ev.min() < 0 else -0.999
    return max(lo + 1e-3, -0.999), 0.999


class SFH:
    def __init__(self, y, X, n, W=None, spatial=True, delta_fixed=None):
        self.y = np.asarray(y, float)
        self.X = np.asarray(X, float)
        self.n = np.asarray(n, float)
        self.m, self.p = self.X.shape
        self.D = np.diag(1.0 / (4.0 * self.n))
        self.spatial = spatial and W is not None
        self.W = np.asarray(W, float) if W is not None else np.zeros((self.m, self.m))
        self.delta_fixed = delta_fixed
        self.I = np.eye(self.m)
        self.rlo, self.rhi = rho_bounds(self.W) if self.spatial else (0.0, 0.0)
        # which parameters are free
        self.free = [True, self.spatial, delta_fixed is None]

    # ---------- covariance pieces ----------
    def Omega(self, rho):
        B = self.I - rho * self.W
        return np.linalg.inv(B.T @ B)

    def dOmega(self, rho, Om):
        B = self.I - rho * self.W
        C = self.W.T @ B + B.T @ self.W
        return Om @ C @ Om

    def full_phi(self, phi_free):
        it = iter(phi_free)
        s2 = next(it)
        rho = next(it) if self.free[1] else 0.0
        dl = next(it) if self.free[2] else float(self.delta_fixed)
        return np.array([s2, rho, dl])

    def V_parts(self, phi):
        s2, rho, dl = phi
        Om = self.Omega(rho)
        V = s2 * Om + dl * self.D
        dV = [Om, s2 * self.dOmega(rho, Om) if self.spatial else np.zeros_like(Om), self.D]
        return V, Om, dV

    def _P(self, V):
        Vi = np.linalg.inv(V)
        XtVi = self.X.T @ Vi
        A = np.linalg.inv(XtVi @ self.X)
        P = Vi - XtVi.T @ A @ XtVi
        return Vi, A, P

    # ---------- REML ----------
    def neg_reml(self, phi_free):
        phi = self.full_phi(phi_free)
        V, _, _ = self.V_parts(phi)
        sign, ld = np.linalg.slogdet(V)
        if sign <= 0:
            return 1e10
        Vi, A, P = self._P(V)
        sA, ldA = np.linalg.slogdet(np.linalg.inv(A))
        return 0.5 * (ld + ldA + self.y @ P @ self.y)

    def neg_ml(self, phi_free):
        phi = self.full_phi(phi_free)
        V, _, _ = self.V_parts(phi)
        sign, ld = np.linalg.slogdet(V)
        if sign <= 0:
            return 1e10
        Vi, A, P = self._P(V)
        b = A @ (self.X.T @ Vi @ self.y)
        r = self.y - self.X @ b
        return 0.5 * (ld + r @ Vi @ r + self.m * np.log(2 * np.pi))

    def fit(self, method="REML", starts=None):
        obj = self.neg_reml if method == "REML" else self.neg_ml
        # residual variance from OLS as scale
        bols = np.linalg.lstsq(self.X, self.y, rcond=None)[0]
        s2r = np.var(self.y - self.X @ bols, ddof=self.p)
        dbar = np.mean(np.diag(self.D))
        bounds = [(0.0, 10 * s2r + 1e-6)]
        if self.free[1]:
            bounds.append((self.rlo, self.rhi))
        if self.free[2]:
            bounds.append((0.05, 50.0))
        if starts is None:
            starts = []
            for fs in (0.3, 0.7):
                for r0 in ((0.0, 0.5) if self.free[1] else (None,)):
                    for d0 in ((1.0, 2.5) if self.free[2] else (None,)):
                        st = [max(fs * s2r, 1e-6)]
                        if self.free[1]:
                            st.append(r0)
                        if self.free[2]:
                            st.append(d0)
                        starts.append(st)
        best = None
        for st in starts:
            try:
                res = minimize(obj, np.array(st, float), method="L-BFGS-B", bounds=bounds)
            except Exception:
                continue
            if best is None or res.fun < best.fun:
                best = res
        self.opt = best
        self.method = method
        self.phi = self.full_phi(best.x)
        self._finish()
        return self

    def _finish(self):
        phi = self.phi
        V, Om, dV = self.V_parts(phi)
        Vi, A, P = self._P(V)
        self.V, self.Om, self.dV, self.Vi, self.A, self.P = V, Om, dV, Vi, A, P
        self.beta = A @ (self.X.T @ Vi @ self.y)
        G = phi[0] * Om
        self.G = G
        resid = self.y - self.X @ self.beta
        self.u = G @ Vi @ resid
        self.theta = self.X @ self.beta + self.u
        # REML Fisher information over free params
        idx = [k for k in range(3) if self.free[k]]
        self.idx = idx
        Iinf = np.zeros((len(idx), len(idx)))
        PV = [P @ dV[k] for k in idx]
        for a in range(len(idx)):
            for b in range(len(idx)):
                Iinf[a, b] = 0.5 * np.trace(PV[a] @ PV[b])
        self.info = Iinf
        try:
            self.cov_phi = np.linalg.inv(Iinf)
        except np.linalg.LinAlgError:
            self.cov_phi = np.full_like(Iinf, np.nan)
        self.cov_beta = A
        self.loglik_reml = -self.neg_reml(self.opt.x)

    # ---------- MSE: Prasad-Rao type, g1 + g2 + 2 g3 ----------
    def mse_analytic(self):
        phi = self.phi
        G, Vi, A, X = self.G, self.Vi, self.A, self.X
        GVi = G @ Vi
        g1 = np.diag(G - GVi @ G)
        Dm = X - GVi @ X
        g2 = np.einsum("ij,jk,ik->i", Dm, A, Dm)
        # derivatives of b' = e_i' G V^{-1}
        dG = [self.Om, phi[0] * self.dOmega(phi[1], self.Om) if self.spatial else 0 * self.Om, 0 * self.Om]
        dB = []
        for k in self.idx:
            dB.append(dG[k] @ Vi - G @ Vi @ self.dV[k] @ Vi)  # m x m, row i = d b_i'/d phi_k
        g3 = np.zeros(self.m)
        C = self.cov_phi
        for i in range(self.m):
            L = np.vstack([d[i] for d in dB])  # q x m
            g3[i] = np.trace(L @ self.V @ L.T @ C)
        self.g1, self.g2, self.g3 = g1, g2, g3
        return g1 + g2 + 2.0 * g3

    def predict_prop(self, s2=None):
        if s2 is None:
            if not hasattr(self, "g1"):
                self.mse_analytic()
            s2 = self.g1 + self.g2
        return backtransform(self.theta, s2)

    # ---------- diagnostics ----------
    def std_resid(self):
        """Standardised marginal residuals using the Cholesky factor of V."""
        r = self.y - self.X @ self.beta
        L = np.linalg.cholesky(self.V)
        return np.linalg.solve(L, r)

    def info_criteria(self):
        # ML-based AIC/BIC for model comparison (refit by ML)
        k = self.p + sum(self.free)
        llml = -self.neg_ml(self.opt.x)
        return dict(loglik_ml=llml, AIC=-2 * llml + 2 * k, BIC=-2 * llml + k * np.log(self.m))


def simulate_y(rng, X, beta, n, W, sigma2, rho, delta):
    m = len(n)
    I = np.eye(m)
    B = I - rho * W
    Om = np.linalg.inv(B.T @ B)
    u = rng.multivariate_normal(np.zeros(m), sigma2 * Om)
    theta = X @ beta + u
    e = rng.normal(0.0, np.sqrt(delta / (4.0 * n)))
    return theta, theta + e


def bootstrap_mse(model, B=200, seed=1, refit_kw=None):
    """Parametric bootstrap MSE on both scales (arcsine and proportion)."""
    rng = np.random.default_rng(seed)
    refit_kw = refit_kw or {}
    s2, rho, dl = model.phi
    m = model.m
    se_t = np.zeros(m)
    se_p = np.zeros(m)
    ok = 0
    for b in range(B):
        th, ys = simulate_y(rng, model.X, model.beta, model.n, model.W, s2, rho, dl)
        mb = SFH(ys, model.X, model.n, model.W if model.spatial else None,
                 spatial=model.spatial, delta_fixed=model.delta_fixed).fit(**refit_kw)
        mb.mse_analytic()
        se_t += (mb.theta - th) ** 2
        se_p += (mb.predict_prop() - np.sin(th) ** 2) ** 2
        ok += 1
    return se_t / ok, se_p / ok
