"""Numerical checks of the derivations used in the paper."""
import numpy as np, pandas as pd, sys, os, json
os.chdir(os.path.dirname(os.path.abspath(__file__)) + "/..")
sys.path.insert(0, "code")
from mesfh import MESFH, arcsine, simulate
st = pd.read_csv("data/processed/states_analysis.csv")
A = np.loadtxt("data/processed/adjacency_binary.csv", delimiter=","); W = A / A.sum(1, keepdims=True)
m = 37; n24, n18 = st.du_stunt_2024.values, st.du_stunt_2018.values
y = arcsine(st.val_stunt_2024/100); x = arcsine(st.val_stunt_2018/100)
Z = np.column_stack([np.ones(m), st.north]); psi, c = 2/(4*n24), 2/(4*n18)
V = {}
# 1. analytic dSigma vs finite differences (both spatial levels on)
M = MESFH(y, x, Z, psi, c, W, sp_v=True, sp_u=True)
phi = np.array([0.74, 0.15, 0.002, 0.8, -0.3])
S, Ov, Ou, d = M.Sigma(phi, deriv=True)
errs = []
for a, j in enumerate(M.free):
    h = 1e-6; e = np.zeros(5); e[j] = h
    num = (M.Sigma(phi + e)[0] - M.Sigma(phi - e)[0]) / (2 * h)
    errs.append(float(np.max(np.abs(num - d[a])) / np.max(np.abs(d[a]))))
V["dSigma_rel_err"] = errs
# 2. Corollary 2 by Monte Carlo (non-spatial, true parameters)
rng = np.random.default_rng(3)
lam, t2, s2 = 0.78, 0.013, 0.0016
cbig = c * 8
alpha = np.array([0.48, 0.25]); gamma = np.array([0.09, 0.085])
R = 20000; se_n = np.zeros(m); se_d = np.zeros(m); se_b = np.zeros(m)
k = s2 / (s2 + psi); r = t2 / (t2 + cbig); ss = s2 + lam**2 * t2 * (1 - r); om = ss / (ss + psi)
for _ in range(R):
    th, yy, xx = simulate(rng, Z, alpha, gamma, np.array([lam, t2, s2, 0, 0]), W, psi, cbig)
    naive = k * yy + (1 - k) * (Z @ gamma + lam * xx)
    xi_t = Z @ alpha + r * (xx - Z @ alpha)
    bp = om * yy + (1 - om) * (Z @ gamma + lam * xi_t)
    se_n += (naive - th)**2; se_d += (yy - th)**2; se_b += (bp - th)**2
mse_n, mse_d, mse_b = se_n / R, se_d / R, se_b / R
theo_n = k**2 * psi + (1 - k)**2 * (s2 + lam**2 * cbig)
V["cor2_naive_mse_maxrelerr"] = float(np.max(np.abs(mse_n / theo_n - 1)))
V["cor2_bp_mse_maxrelerr"] = float(np.max(np.abs(mse_b / (om * psi) - 1)))
cond = lam**2 * cbig > s2 + psi
V["cor2_condition_agrees"] = bool(np.all(cond == (mse_n > mse_d)) or np.mean(cond == (mse_n > mse_d)) > 0.95)
V["cor2_n_condition_true"] = int(cond.sum())
V["cor2_bp_le_both"] = bool(np.all(mse_b <= np.minimum(mse_n, mse_d) * 1.02))
# 3. Theorem 1 g1 vs empirical MSE with known parameters (spatial)
M2 = MESFH(y, x, Z, psi, c, W, sp_v=True).fit()
ph = M2.phi
G, H = M2._cross(ph); S2, _, _ = M2.Sigma(ph)
g1 = np.diag(G - H @ np.linalg.solve(S2, H.T))
se = np.zeros(m); R2 = 20000
mu = np.concatenate([M2.kappa, M2.alpha])
for _ in range(R2):
    th, yy, xx = simulate(rng, Z, M2.alpha, M2.gamma, ph, W, psi, c)
    w = np.concatenate([yy, xx])
    bp = Z @ M2.kappa + H @ np.linalg.solve(S2, w - M2.B @ mu)
    se += (bp - th)**2
V["thm1_g1_maxrelerr"] = float(np.max(np.abs(se / R2 / g1 - 1)))
json.dump(V, open("output/verify.json", "w"), indent=1)
print(json.dumps(V, indent=1))
