"""Derived quantities and numerical checks of the closed-form results."""
import numpy as np, pandas as pd, sys, os, json
os.chdir(os.path.dirname(os.path.abspath(__file__)) + "/..")
sys.path.insert(0, "code")
from mesfh import MESFH, arcsine, backtransform
st = pd.read_csv("data/processed/states_analysis.csv")
A = np.loadtxt("data/processed/adjacency_binary.csv", delimiter=","); W = A / A.sum(1, keepdims=True)
m = 37; n24, n18 = st.du_stunt_2024.values, st.du_stunt_2018.values
y = arcsine(st.val_stunt_2024/100); x = arcsine(st.val_stunt_2018/100)
Z = np.column_stack([np.ones(m), st.north]); psi, c = 2/(4*n24), 2/(4*n18)
E = {}
# keep a previously saved screening result if the optional ACLED file is absent
_prev_screen = (json.load(open("output/extras.json")).get("screen_AIC")
                if os.path.exists("output/extras.json") else None)
M = MESFH(y, x, Z, psi, c, W, sp_v=True).fit()
lam, t2, s2, rv, ru = M.phi
Mz = np.eye(m) - Z @ np.linalg.solve(Z.T @ Z, Z.T)
E["tau2_c"] = float(t2 * np.trace(Mz @ M.Ov @ Mz) / (m - 2))
E["share_persistent"] = float(lam**2 * E["tau2_c"] / (lam**2 * E["tau2_c"] + s2))
K = M._cross(M.phi)[1] @ M.Si
E["weight_own_direct_mean"] = float(np.mean(np.diag(K[:, :m])))
E["weight_own_direct_range"] = [float(np.diag(K[:, :m]).min()), float(np.diag(K[:, :m]).max())]
E["weight_own_2018_mean"] = float(np.mean(np.diag(K[:, m:])))
E["psi_range"] = [float(psi.min()), float(psi.max())]; E["c_range"] = [float(c.min()), float(c.max())]
E["n24_range"] = [int(n24.min()), int(n24.max())]; E["n18_range"] = [int(n18.min()), int(n18.max())]
E["n24_sum"] = int(n24.sum()); E["n18_sum"] = int(n18.sum())
Mn = MESFH(y, x, Z, psi, c, W, sp_v=False).fit()
lam0, t20, s20 = Mn.phi[:3]
r = t20 / (t20 + c)
E["reliability_nonspatial_mean"] = float(r.mean()); E["reliability_range"] = [float(r.min()), float(r.max())]
# check Corollary 1 closed form against the general matrix BP (non-spatial fit)
sstar = s20 + lam0**2 * t20 * (1 - r)
om = sstar / (sstar + psi)
xi_t = Z @ Mn.alpha + r * (x - Z @ Mn.alpha)
th_closed = om * y + (1 - om) * (Z @ Mn.gamma + lam0 * xi_t)
Mn.mse_analytic()
E["check_cor1_maxdiff_theta"] = float(np.max(np.abs(th_closed - Mn.theta)))
E["check_cor1_maxdiff_g1"] = float(np.max(np.abs(om * psi - Mn.g1)))
E["omega_nonspatial_range"] = [float(om.min()), float(om.max())]
# Corollary 2 condition lam^2 c_i > sigma2 + psi_i in the data
E["n_states_naive_worse_condition"] = int(np.sum(lam0**2 * c > s20 + psi))
# Proposition 3 check by Monte Carlo
rng = np.random.default_rng(1); t, s2_ = 0.6, 0.004
z = rng.normal(t, np.sqrt(s2_), 2_000_000)
E["check_prop3_mc"] = [float(np.mean(np.sin(z)**2)), float(backtransform(t, s2_))]
# number of SAR eigen bounds
ev = np.linalg.eigvals(W).real; E["rho_lower_bound"] = float(1/ev.min())
E["edges"] = int(A.sum()/2); E["deg_mean"] = float(A.sum(1).mean()); E["deg_range"] = [int(A.sum(1).min()), int(A.sum(1).max())]
E["rank_I_M_N"] = int(np.linalg.matrix_rank(np.column_stack([np.eye(m).ravel(), (W+W.T).ravel(), (W.T@W).ravel()])))
json.dump(E, open("output/extras.json", "w"), indent=1)
print(json.dumps(E, indent=1))

# --- covariate screening (ML AIC) and CV gains by zone ---
fat = np.log1p(st.fat_rate_1923.values)
if np.all(np.isfinite(fat)):          # only when the optional ACLED file is present
    scr = {}
    for lab, ZZ in [("north", Z), ("north+fat", np.column_stack([Z, fat]))]:
        for spv in (False, True):
            mm = MESFH(y, x, ZZ, psi, c, W, sp_v=spv).fit("ML")
            scr[f"{lab}|sp_v={spv}"] = float(2 * mm.opt.fun + 2 * mm.npar())
    E["screen_AIC"] = scr
else:
    E["screen_AIC"] = _prev_screen
est = pd.read_csv("output/app_estimates.csv")
est["cvred"] = 100 * (1 - est.cv_me_sfh / est.cv_direct)
E["cvred_by_zone"] = est.groupby("zone").cvred.mean().round(1).to_dict()
E["cvred_south_vs_north"] = [float(est[est.zone.str.startswith("South")].cvred.mean()),
                             float(est[est.zone.str.startswith("North")].cvred.mean())]
E["n24_south_mean"] = float(est[est.zone.str.startswith("South")].n2024.mean())
E["n24_north_mean"] = float(est[est.zone.str.startswith("North")].n2024.mean())
E["corr_cvred_n"] = float(np.corrcoef(est.cvred, est.n2024)[0, 1])
json.dump(E, open("output/extras.json", "w"), indent=1)
print({k: E.get(k) for k in ["screen_AIC", "cvred_by_zone", "cvred_south_vs_north", "n24_south_mean", "n24_north_mean", "corr_cvred_n"]})
