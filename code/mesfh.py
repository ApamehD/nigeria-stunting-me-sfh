"""
Structural measurement-error spatial Fay-Herriot model (ME-SFH).

Areas i = 1..m, arcsine-square-root scale:
  current survey : y   = theta + e,     e   ~ N(0, Psi),  Psi = diag(psi_i) known/GVF
  earlier survey : x   = xi + eta,      eta ~ N(0, C),    C   = diag(c_i)   known/GVF
  earlier truth  : xi  = Z alpha + v,   v   ~ N(0, tau2  Omega(rho_v))
  current truth  : theta = Z gamma + lam xi + u,  u ~ N(0, sigma2 Omega(rho_u))
  Omega(r) = [(I - r W)'(I - r W)]^{-1}  (SAR); a level is non-spatial if its flag is off.
Stack w = (y', x')' :  w ~ N(B mu, Sigma(phi)),  B = blockdiag(Z, Z),
  mu = (kappa, alpha),  kappa = gamma + lam alpha,
  Sigma = [[lam^2 tau2 Ov + sigma2 Ou + Psi, lam tau2 Ov],
           [lam tau2 Ov,                    tau2 Ov + C ]].
Target theta = Z kappa + lam v + u, with Var(theta) = lam^2 tau2 Ov + sigma2 Ou.
phi = (lam, tau2, sigma2, rho_v, rho_u); REML for phi, GLS for mu.
"""
import numpy as np
from scipy.optimize import minimize

PN = ("lam", "tau2", "sigma2", "rho_v", "rho_u")


def arcsine(p):
    return np.arcsin(np.sqrt(np.clip(p, 0.0, 1.0)))


def backtransform(theta, s2):
    """E[sin^2 T] for T ~ N(theta, s2) = (1 - exp(-2 s2) cos 2 theta) / 2."""
    return 0.5 * (1.0 - np.exp(-2.0 * s2) * np.cos(2.0 * theta))


def sar_bounds(W):
    ev = np.linalg.eigvals(W).real
    return max(1.0 / ev.min() + 1e-3, -0.999), 0.999


class MESFH:
    def __init__(self, y, x, Z, psi, c, W=None, sp_v=True, sp_u=False):
        self.y, self.x = np.asarray(y, float), np.asarray(x, float)
        self.Z = np.asarray(Z, float)
        self.m, self.q = self.Z.shape
        self.psi, self.c = np.asarray(psi, float), np.asarray(c, float)
        self.W = np.asarray(W, float) if W is not None else np.zeros((self.m, self.m))
        self.sp_v = bool(sp_v and W is not None)
        self.sp_u = bool(sp_u and W is not None)
        self.I = np.eye(self.m)
        self.w = np.concatenate([self.y, self.x])
        O = np.zeros_like(self.Z)
        self.B = np.block([[self.Z, O], [O, self.Z]])
        self.rlo, self.rhi = sar_bounds(self.W) if (self.sp_v or self.sp_u) else (0, 0)
        self.rhi = min(self.rhi, 0.99)
        self.free = [0, 1, 2] + ([3] if self.sp_v else []) + ([4] if self.sp_u else [])

    # ---------- building blocks ----------
    def Omega(self, r):
        """SAR correlation structure scaled to unit mean marginal variance."""
        if r == 0:
            return self.I.copy()
        A = self.I - r * self.W
        O = np.linalg.inv(A.T @ A)
        return O / (np.trace(O) / self.m)

    def dOmega(self, r, Om):
        """Derivative of the scaled SAR matrix with respect to r."""
        A = self.I - r * self.W
        O = np.linalg.inv(A.T @ A)
        s = np.trace(O) / self.m
        dO = O @ (self.W.T @ A + A.T @ self.W) @ O
        return dO / s - O * np.trace(dO) / (self.m * s**2)

    def full(self, f):
        p = np.zeros(5)
        p[self.free] = f
        return p

    def Sigma(self, phi, deriv=False):
        lam, t2, s2, rv, ru = phi
        Ov, Ou = self.Omega(rv), self.Omega(ru)
        S = np.block([[lam**2 * t2 * Ov + s2 * Ou + np.diag(self.psi), lam * t2 * Ov],
                      [lam * t2 * Ov, t2 * Ov + np.diag(self.c)]])
        if not deriv:
            return S, Ov, Ou
        Z0 = np.zeros((self.m, self.m))
        d = {0: np.block([[2 * lam * t2 * Ov, t2 * Ov], [t2 * Ov, Z0]]),
             1: np.block([[lam**2 * Ov, lam * Ov], [lam * Ov, Ov]]),
             2: np.block([[Ou, Z0], [Z0, Z0]])}
        if self.sp_v:
            dO = t2 * self.dOmega(rv, Ov)
            d[3] = np.block([[lam**2 * dO, lam * dO], [lam * dO, dO]])
        if self.sp_u:
            d[4] = np.block([[s2 * self.dOmega(ru, Ou), Z0], [Z0, Z0]])
        return S, Ov, Ou, [d[k] for k in self.free]

    def _gls(self, S):
        Si = np.linalg.inv(S)
        BtSi = self.B.T @ Si
        A = np.linalg.inv(BtSi @ self.B)
        P = Si - BtSi.T @ A @ BtSi
        return Si, A, P

    # ---------- likelihoods ----------
    def negreml(self, f):
        S = self.Sigma(self.full(f))[0]
        sg, ld = np.linalg.slogdet(S)
        if sg <= 0:
            return 1e10
        try:
            Si, A, P = self._gls(S)
        except np.linalg.LinAlgError:
            return 1e10
        ldA = np.linalg.slogdet(self.B.T @ Si @ self.B)[1]
        return 0.5 * (ld + ldA + self.w @ P @ self.w)

    def negml(self, f):
        S = self.Sigma(self.full(f))[0]
        sg, ld = np.linalg.slogdet(S)
        if sg <= 0:
            return 1e10
        Si, A, P = self._gls(S)
        mu = A @ (self.B.T @ Si @ self.w)
        r = self.w - self.B @ mu
        return 0.5 * (ld + r @ Si @ r + 2 * self.m * np.log(2 * np.pi))

    def fit(self, method="REML", start=None, fast=False):
        obj = self.negreml if method == "REML" else self.negml
        bx = np.linalg.lstsq(self.Z, self.x, rcond=None)[0]
        t20 = max(np.var(self.x - self.Z @ bx, ddof=self.q) - self.c.mean(), 1e-4)
        X = np.column_stack([self.Z, self.x])
        by = np.linalg.lstsq(X, self.y, rcond=None)[0]
        lam0 = by[-1] * (t20 + self.c.mean()) / t20
        s20 = max(np.var(self.y - X @ by, ddof=X.shape[1]) - self.psi.mean(), 1e-4)
        bnd = [(-5, 5), (1e-8, 20 * t20 + 1), (0.0, 20 * s20 + 1)]
        bnd += [(self.rlo, self.rhi)] * (self.sp_v + self.sp_u)
        grid_v = (0.0, 0.5, 0.85) if self.sp_v else (None,)
        grid_u = (-0.4, 0.0, 0.4) if self.sp_u else (None,)
        starts = [] if start is None else [list(start)]
        for rv in grid_v:
            for ru in grid_u:
                for fs in (0.5, 1.0):
                    s = [lam0, fs * t20, fs * s20]
                    if self.sp_v:
                        s.append(rv)
                    if self.sp_u:
                        s.append(ru)
                    starts.append(s)
        if fast and start is not None:
            starts = starts[:2]
        best = None
        for s in starts:
            res = minimize(obj, np.array(s, float), method="L-BFGS-B", bounds=bnd)
            if best is None or res.fun < best.fun:
                best = res
        self.opt, self.method = best, method
        self.phi = self.full(best.x)
        self._post()
        return self

    def _post(self):
        S, Ov, Ou, d = self.Sigma(self.phi, deriv=True)
        Si, A, P = self._gls(S)
        self.S, self.Ov, self.Ou, self.dS, self.Si, self.A, self.P = S, Ov, Ou, d, Si, A, P
        self.mu = A @ (self.B.T @ Si @ self.w)
        q = self.q
        self.kappa, self.alpha = self.mu[:q], self.mu[q:]
        self.gamma = self.kappa - self.phi[0] * self.alpha
        PD = [P @ dk for dk in d]
        k = len(d)
        self.info = np.array([[0.5 * np.trace(PD[a] @ PD[b]) for b in range(k)] for a in range(k)])
        self.cov_phi = np.linalg.pinv(self.info)
        self.cov_mu = A
        self.theta = self.predict()

    def _cross(self, phi):
        lam, t2, s2, rv, ru = phi
        Ov, Ou = self.Omega(rv), self.Omega(ru)
        G = lam**2 * t2 * Ov + s2 * Ou
        return G, np.hstack([G, lam * t2 * Ov])

    def predict(self):
        G, Cw = self._cross(self.phi)
        return self.Z @ self.kappa + Cw @ self.Si @ (self.w - self.B @ self.mu)

    def mse_analytic(self, h=1e-6):
        """Second-order MSE approximation g1 + g2 + 2 g3 (REML)."""
        phi = self.phi
        G, Cw = self._cross(phi)
        CSi = Cw @ self.Si
        g1 = np.diag(G - CSi @ Cw.T)
        L = np.hstack([self.Z, np.zeros_like(self.Z)])
        Dm = L - CSi @ self.B
        g2 = np.einsum("ij,jk,ik->i", Dm, self.A, Dm)
        dB = []
        keep = []
        for a, j in enumerate(self.free):
            if j in (3, 4) and (phi[j] >= self.rhi - 1e-3 or phi[j] <= self.rlo + 1e-3):
                continue                      # boundary estimate: treated as fixed
            if j == 2 and phi[j] <= 1e-8:
                continue
            keep.append(a)
        for a in keep:
            j = self.free[a]
            hj = h * max(1.0, abs(phi[j]))
            e = np.zeros(5); e[j] = hj
            Cp = self._cross(phi + e)[1] @ np.linalg.inv(self.Sigma(phi + e)[0])
            Cm = self._cross(phi - e)[1] @ np.linalg.inv(self.Sigma(phi - e)[0])
            dB.append((Cp - Cm) / (2 * hj))
        Cphi = np.linalg.pinv(self.info[np.ix_(keep, keep)]) if keep else np.zeros((0, 0))
        g3 = np.zeros(self.m)
        for i in range(self.m):
            if keep:
                Lm = np.vstack([d[i] for d in dB])
                g3[i] = np.trace(Lm @ self.S @ Lm.T @ Cphi)
        self.g1, self.g2, self.g3 = g1, g2, g3
        return g1 + g2 + 2 * g3

    def predict_prop(self):
        if not hasattr(self, "g1"):
            self.mse_analytic()
        return backtransform(self.theta, self.g1 + self.g2)

    def resid(self):
        r = self.w - self.B @ self.mu
        z = np.linalg.solve(np.linalg.cholesky(self.S), r)
        return z[:self.m], z[self.m:]

    def effects(self):
        """BLUPs of v (spatial long-run effect) and u (state-specific change)."""
        lam, t2, s2, rv, ru = self.phi
        Ov, Ou = self.Ov, self.Ou
        r = self.Si @ (self.w - self.B @ self.mu)
        v = np.hstack([lam * t2 * Ov, t2 * Ov]) @ r
        u = np.hstack([s2 * Ou, np.zeros((self.m, self.m))]) @ r
        return v, u

    def npar(self):
        return 2 * self.q + len(self.free)


def _sar_draw(rng, W, r, var, m):
    """Draw from N(0, var * scaled SAR(r)) (unit mean marginal variance)."""
    if r == 0:
        return rng.normal(0, np.sqrt(var), m)
    I = np.eye(m)
    A = I - r * W
    O = np.linalg.inv(A.T @ A)
    s = np.trace(O) / m
    return np.linalg.solve(A, rng.normal(0, np.sqrt(var / s), m))


def simulate(rng, Z, alpha, gamma, phi, W, psi, c):
    lam, t2, s2, rv, ru = phi
    m = Z.shape[0]
    v = _sar_draw(rng, W, rv, t2, m)
    u = _sar_draw(rng, W, ru, s2, m)
    xi = Z @ alpha + v
    theta = Z @ gamma + lam * xi + u
    return theta, theta + rng.normal(0, np.sqrt(psi)), xi + rng.normal(0, np.sqrt(c))


def boot_mse(model, B=200, seed=11):
    """Parametric bootstrap MSE on arcsine and proportion scales."""
    rng = np.random.default_rng(seed)
    st = np.zeros(model.m); sp = np.zeros(model.m)
    for b in range(B):
        th, yb, xb = simulate(rng, model.Z, model.alpha, model.gamma, model.phi, model.W,
                              model.psi, model.c)
        mb = MESFH(yb, xb, model.Z, model.psi, model.c, model.W, model.sp_v, model.sp_u)
        mb.fit(start=list(model.opt.x))
        mb.mse_analytic()
        st += (mb.theta - th) ** 2
        sp += (mb.predict_prop() - np.sin(th) ** 2) ** 2
    return st / B, sp / B
