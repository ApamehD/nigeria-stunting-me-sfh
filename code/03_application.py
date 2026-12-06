"""Application: state-level stunting prevalence (children under 5), NDHS 2023-24."""
import numpy as np, pandas as pd, sys, os, json
os.chdir(os.path.dirname(os.path.abspath(__file__)) + "/..")
os.makedirs("output", exist_ok=True)
sys.path.insert(0, "code")
from scipy import stats
from mesfh import MESFH, arcsine, backtransform, boot_mse
from sfh import SFH

st = pd.read_csv("data/processed/states_analysis.csv")
A = np.loadtxt("data/processed/adjacency_binary.csv", delimiter=",")
W = A / A.sum(1, keepdims=True)
m = len(st)
n24, n18 = st.du_stunt_2024.values, st.du_stunt_2018.values
y = arcsine(st.val_stunt_2024 / 100); x = arcsine(st.val_stunt_2018 / 100)
Z = np.column_stack([np.ones(m), st.north.values])
DEFF = 2.0
psi, c = DEFF / (4 * n24), DEFF / (4 * n18)
R = {}

def moran(z):
    z = z - z.mean()
    I_ = (m / A.sum()) * (z @ A @ z) / (z @ z)
    # randomisation-free normal approximation under H0 (Cliff & Ord)
    S0 = A.sum(); S1 = 0.5 * ((A + A.T) ** 2).sum(); S2 = ((A.sum(0) + A.sum(1)) ** 2).sum()
    EI = -1 / (m - 1)
    VI = (m**2 * S1 - m * S2 + 3 * S0**2) / ((m**2 - 1) * S0**2) - EI**2
    return I_, (I_ - EI) / np.sqrt(VI), 2 * stats.norm.sf(abs((I_ - EI) / np.sqrt(VI)))

# ---------------- model fits ----------------
fits = {}
rows = []
for lab, kw in [("ME-FH", dict(sp_v=False, sp_u=False)), ("ME-SFH", dict(sp_v=True, sp_u=False)),
                ("ME-SFH2", dict(sp_v=True, sp_u=True))]:
    mr = MESFH(y, x, Z, psi, c, W, **kw).fit()
    mml = MESFH(y, x, Z, psi, c, W, **kw).fit("ML")
    fits[lab] = mr
    se = np.sqrt(np.diag(mr.cov_phi))
    sed = dict(zip([["lam", "tau2", "sigma2", "rho_v", "rho_u"][j] for j in mr.free], se))
    semu = np.sqrt(np.diag(mr.cov_mu))
    rows.append(dict(model=lab, lam=mr.phi[0], lam_se=sed["lam"], tau2=mr.phi[1], tau2_se=sed["tau2"],
                     sigma2=mr.phi[2], sigma2_se=sed["sigma2"],
                     rho_v=mr.phi[3], rho_v_se=sed.get("rho_v", np.nan),
                     rho_u=mr.phi[4], rho_u_se=sed.get("rho_u", np.nan),
                     alpha0=mr.alpha[0], alpha0_se=semu[2], alpha1=mr.alpha[1], alpha1_se=semu[3],
                     kappa0=mr.kappa[0], kappa1=mr.kappa[1], gamma0=mr.gamma[0], gamma1=mr.gamma[1],
                     loglik_ml=-mml.opt.fun, npar=mr.npar(), AIC=2 * mml.opt.fun + 2 * mr.npar(),
                     BIC=2 * mml.opt.fun + mr.npar() * np.log(2 * m)))
# naive competitors (2018 estimate treated as error-free covariate)
X = np.column_stack([Z, x])
for lab, sp in (("FH-N", False), ("SFH-N", True)):
    mn = SFH(y, X, 1 / (4 * psi), W, spatial=sp, delta_fixed=1.0).fit()
    mml = SFH(y, X, 1 / (4 * psi), W, spatial=sp, delta_fixed=1.0).fit("ML")
    fits[lab] = mn
    se = np.sqrt(np.diag(mn.cov_phi)); seb = np.sqrt(np.diag(mn.cov_beta))
    k = X.shape[1] + 1 + sp
    rows.append(dict(model=lab, lam=mn.beta[-1], lam_se=seb[-1], sigma2=mn.phi[0], sigma2_se=se[0],
                     rho_u=mn.phi[1], rho_u_se=se[1] if sp else np.nan, gamma0=mn.beta[0], gamma1=mn.beta[1],
                     loglik_y_only=-mml.opt.fun, npar=k))
par = pd.DataFrame(rows)
par.to_csv("output/app_params.csv", index=False)
print(par.T.to_string())

# LR tests (ML)
ll = par.set_index("model")["loglik_ml"]
R["LR_rho_v"] = float(2 * (ll["ME-SFH"] - ll["ME-FH"]))
R["LR_rho_v_p"] = float(stats.chi2.sf(R["LR_rho_v"], 1))
R["LR_rho_u"] = float(2 * (ll["ME-SFH2"] - ll["ME-SFH"]))
R["LR_rho_u_p"] = float(stats.chi2.sf(max(R["LR_rho_u"], 0), 1))

# ---------------- selected model: ME-SFH ----------------
M = fits["ME-SFH"]
mse_an = M.mse_analytic()
p_hat = M.predict_prop()
R["g_means"] = dict(g1=float(M.g1.mean()), g2=float(M.g2.mean()), g3=float(M.g3.mean()))
bt_t, bt_p = boot_mse(M, B=500, seed=2024)
np.savetxt("output/app_boot_mse.csv", np.column_stack([bt_t, bt_p]), delimiter=",", header="mse_arcsine,mse_proportion", comments="", fmt="%.17g")
# naive spatial FH estimates for comparison
pN = fits["SFH-N"].predict_prop(); pF = fits["ME-FH"].predict_prop()

p_dir = st.val_stunt_2024.values / 100
se_dir = np.sqrt(psi) * np.sin(2 * y)                  # delta method, proportion scale
cv_dir = 100 * se_dir / p_dir
cv_mod = 100 * np.sqrt(bt_p) / p_hat
lo = np.sin(np.clip(M.theta - 1.96 * np.sqrt(bt_t), 0, np.pi / 2)) ** 2
hi = np.sin(np.clip(M.theta + 1.96 * np.sqrt(bt_t), 0, np.pi / 2)) ** 2
out = pd.DataFrame(dict(state=st.state, zone=st.zone, n2024=n24, n2018=n18,
                        direct2018=st.val_stunt_2018, direct=100 * p_dir, cv_direct=cv_dir,
                        me_sfh=100 * p_hat, cv_me_sfh=cv_mod, lo95=100 * lo, hi95=100 * hi,
                        sfh_naive=100 * pN, me_fh=100 * pF,
                        rmse_analytic_pp=100 * np.abs(np.sin(2 * M.theta)) * np.sqrt(mse_an),
                        rmse_boot_pp=100 * np.sqrt(bt_p)))
v_eff, u_eff = M.effects()
out["v_effect"], out["u_effect"] = v_eff, u_eff
out.to_csv("output/app_estimates.csv", index=False)
R["cv_direct_mean"], R["cv_model_mean"] = float(cv_dir.mean()), float(cv_mod.mean())
R["cv_direct_max"], R["cv_model_max"] = float(cv_dir.max()), float(cv_mod.max())
R["cv_reduction_median_pct"] = float(np.median(100 * (1 - cv_mod / cv_dir)))
R["n_states_cv_gt20_direct"] = int((cv_dir > 20).sum()); R["n_states_cv_gt20_model"] = int((cv_mod > 20).sum())
R["mean_abs_change_pp"] = float(np.mean(np.abs(100 * (p_hat - p_dir))))
R["max_abs_change_pp"] = float(np.max(np.abs(100 * (p_hat - p_dir))))
R["max_change_state"] = st.state[np.argmax(np.abs(p_hat - p_dir))]

# national aggregation with under-5 population weights (COD-PS 2022)
wpop = st.pop_u5_2022.values / st.pop_u5_2022.sum()
R["national_direct_popweighted"] = float(100 * wpop @ p_dir)
R["national_model_popweighted"] = float(100 * wpop @ p_hat)

# ---------------- diagnostics ----------------
ry, rx = M.resid()
R["shapiro_y"] = [float(v) for v in stats.shapiro(ry)]
R["shapiro_x"] = [float(v) for v in stats.shapiro(rx)]
R["moran_y_resid"] = [float(v) for v in moran(ry)]
R["moran_x_resid"] = [float(v) for v in moran(rx)]
R["moran_u_blup"] = [float(v) for v in moran(u_eff)]
by = np.linalg.lstsq(Z, y, rcond=None)[0]; bx = np.linalg.lstsq(Z, x, rcond=None)[0]
R["moran_ols_y"] = [float(v) for v in moran(y - Z @ by)]
R["moran_ols_x"] = [float(v) for v in moran(x - Z @ bx)]
# leave-one-state-out influence on lambda
lam_loo = []
for i in range(m):
    keep = np.arange(m) != i
    Ak = A[np.ix_(keep, keep)]; deg = Ak.sum(1); deg[deg == 0] = 1
    Wk = Ak / deg[:, None]
    mk = MESFH(y[keep], x[keep], Z[keep], psi[keep], c[keep], Wk, sp_v=True).fit(start=list(M.opt.x), fast=True)
    lam_loo.append(mk.phi[0])
lam_loo = np.array(lam_loo)
R["lam_loo_range"] = [float(lam_loo.min()), float(lam_loo.max())]
R["lam_loo_argmin"] = st.state[np.argmin(lam_loo)]; R["lam_loo_argmax"] = st.state[np.argmax(lam_loo)]
np.savetxt("output/resid.csv", np.column_stack([ry, rx]), delimiter=",", header="resid_2024,resid_2018", comments="", fmt="%.17g")

# ---------------- sensitivity to the assumed design effect ----------------
sens = []
for d in (1.0, 1.5, 2.0, 2.5, 3.0):
    ms = MESFH(y, x, Z, d / (4 * n24), d / (4 * n18), W, sp_v=True).fit()
    ms.mse_analytic()
    pp = ms.predict_prop()
    msed = (np.sin(2 * ms.theta)) ** 2 * (ms.g1 + ms.g2 + 2 * ms.g3)
    sens.append(dict(deff=d, lam=ms.phi[0], tau2=ms.phi[1], sigma2=ms.phi[2], rho_v=ms.phi[3],
                     mean_abs_diff_vs_deff2_pp=float(np.mean(np.abs(100 * (pp - p_hat)))),
                     max_abs_diff_vs_deff2_pp=float(np.max(np.abs(100 * (pp - p_hat)))),
                     cv_model_mean=float(np.mean(100 * np.sqrt(msed) / pp)),
                     cv_direct_mean=float(np.mean(100 * np.sqrt(d / (4 * n24)) * np.sin(2 * y) / p_dir))))
pd.DataFrame(sens).to_csv("output/app_sensitivity.csv", index=False)
print(pd.DataFrame(sens).round(4).to_string())

# design-effect identifiability check in the naive FH (profile over fixed delta)
prof = []
for d in (0.25, 0.5, 1, 1.5, 2, 3, 4, 6):
    mp = SFH(y, X, n24, None, spatial=False, delta_fixed=d).fit("ML")
    prof.append(dict(delta=d, loglik=-mp.opt.fun, sigma2=mp.phi[0]))
pd.DataFrame(prof).to_csv("output/delta_profile.csv", index=False)
R["delta_profile_loglik_range"] = float(max(p["loglik"] for p in prof) - min(p["loglik"] for p in prof))
json.dump(R, open("output/app_results.json", "w"), indent=1, default=float)
print(json.dumps(R, indent=1, default=float))
print(out.round(1).to_string())
