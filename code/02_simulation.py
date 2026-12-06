"""Monte Carlo study: model-based simulation using Nigeria's real
geography (W), real sample sizes (2018, 2024) and real covariates.
Usage: python 02_simulation.py main   |   python 02_simulation.py boot
"""
import numpy as np, pandas as pd, sys, os, time, json
os.chdir(os.path.dirname(os.path.abspath(__file__)) + "/..")
os.makedirs("output", exist_ok=True)
sys.path.insert(0, "code")
from mesfh import MESFH, simulate, boot_mse, arcsine
from sfh import SFH

st = pd.read_csv("data/processed/states_analysis.csv")
A = np.loadtxt("data/processed/adjacency_binary.csv", delimiter=",")
W = A / A.sum(1, keepdims=True)
m = 37
n24, n18 = st.du_stunt_2024.values, st.du_stunt_2018.values
DEFF = 2.0
psi0, c0 = DEFF / (4 * n24), DEFF / (4 * n18)
Z = np.column_stack([np.ones(m), st.north.values])
# true values close to the REML fit of the application model
ALPHA = np.array([0.48, 0.25])
GAMMA = np.array([0.09, 0.085])
LAM, T2, S2 = 0.78, 0.013, 0.0016

SCEN_ALL = {
    "S1": dict(rho=0.0, cmult=1.0, pmult=1.0, desc="no spatial, ME as observed"),
    "S2": dict(rho=0.9, cmult=1.0, pmult=1.0, desc="spatial, ME as observed"),
    "S3": dict(rho=0.0, cmult=4.0, pmult=1.0, desc="no spatial, large ME"),
    "S4": dict(rho=0.9, cmult=4.0, pmult=1.0, desc="spatial, large ME"),
    "S5": dict(rho=0.9, cmult=1.0, pmult=1.5, desc="spatial, true sampling var 1.5x assumed"),
}
SCEN = SCEN_ALL
METHODS = ["DIR", "FH-N", "SFH-N", "ME-FH", "ME-SFH"]


def one_rep(rng, sc):
    phi = np.array([LAM, T2, S2, sc["rho"], 0.0])
    c_true, psi_true = c0 * sc["cmult"], psi0 * sc["pmult"]
    theta, y, x = simulate(rng, Z, ALPHA, GAMMA, phi, W, psi_true, c_true)
    c_ass, psi_ass = c0 * sc["cmult"], psi0          # analyst's assumed variances
    p_true = np.sin(theta) ** 2
    out, mse_th, cover = {}, {}, {}
    out["DIR"] = np.clip(np.sin(y) ** 2, 0, 1)
    X = np.column_stack([Z, x])
    n_eff = 1.0 / (4 * psi_ass)                       # so that SFH's D = 1/(4 n_eff) = psi_ass
    for lab, sp in (("FH-N", False), ("SFH-N", True)):
        mn = SFH(y, X, n_eff, W, spatial=sp, delta_fixed=1.0).fit()
        mse = mn.mse_analytic()
        out[lab] = mn.predict_prop()
        mse_th[lab] = mse
        cover[lab] = theta
        out[lab + "_lam"] = mn.beta[-1]
        out[lab + "_th"] = mn.theta
    for lab, spv in (("ME-FH", False), ("ME-SFH", True)):
        start = [LAM, T2, S2] + ([0.5] if spv else [])
        mm = MESFH(y, x, Z, psi_ass, c_ass, W, sp_v=spv).fit(start=start, fast=True)
        mse = mm.mse_analytic()
        out[lab] = mm.predict_prop()
        mse_th[lab] = mse
        out[lab + "_lam"] = mm.phi[0]
        out[lab + "_rho"] = mm.phi[3]
        out[lab + "_th"] = mm.theta
    return theta, p_true, out, mse_th


def run_main(R=500, seed=2026):
    rows, par = [], []
    for sname, sc in SCEN.items():
        rng = np.random.default_rng(seed + int(sname[1]))
        err = {k: np.zeros((R, m)) for k in METHODS}
        th_err = {k: np.zeros((R, m)) for k in METHODS[1:]}
        msest = {k: np.zeros((R, m)) for k in METHODS[1:]}
        cov = {k: np.zeros((R, m)) for k in METHODS[1:]}
        ptrue = np.zeros((R, m))
        lam_hat = {k: [] for k in ["FH-N", "SFH-N", "ME-FH", "ME-SFH"]}
        rho_hat = []
        t0 = time.time()
        for r in range(R):
            theta, p, out, mse_th = one_rep(rng, sc)
            ptrue[r] = p
            for k in METHODS:
                err[k][r] = out[k] - p
            for k in METHODS[1:]:
                d = out[k + "_th"] - theta
                th_err[k][r] = d
                msest[k][r] = mse_th[k]
                cov[k][r] = np.abs(d) <= 1.96 * np.sqrt(np.maximum(mse_th[k], 0))
                lam_hat[k].append(out[k + "_lam"])
            rho_hat.append(out["ME-SFH_rho"])
        pbar = ptrue.mean(0)
        for k in METHODS:
            bias = err[k].mean(0); rmse = np.sqrt((err[k] ** 2).mean(0))
            row = dict(scen=sname, method=k, AARB=100 * np.mean(np.abs(bias) / pbar),
                       ARRMSE=100 * np.mean(rmse / pbar), MAXRRMSE=100 * np.max(rmse / pbar))
            if k != "DIR":
                emp = (th_err[k] ** 2).mean(0)
                row["RB_MSE"] = 100 * np.mean((msest[k].mean(0) - emp) / emp)
                row["COVER"] = 100 * cov[k].mean()
            rows.append(row)
        for k, v in lam_hat.items():
            v = np.array(v)
            par.append(dict(scen=sname, method=k, param="lam", true=LAM, mean=v.mean(),
                            bias=v.mean() - LAM, rmse=np.sqrt(((v - LAM) ** 2).mean())))
        rh = np.array(rho_hat)
        par.append(dict(scen=sname, method="ME-SFH", param="rho_v", true=sc["rho"], mean=rh.mean(),
                        bias=rh.mean() - sc["rho"], rmse=np.sqrt(((rh - sc["rho"]) ** 2).mean())))
        print(sname, f"{time.time()-t0:.0f}s", flush=True)
        pd.DataFrame(rows).to_csv("output/sim_main.csv", index=False)
        pd.DataFrame(par).to_csv("output/sim_params.csv", index=False)


def run_boot(R=100, B=100, seed=77):
    """Accuracy of bootstrap vs analytic MSE estimators (scenario S2)."""
    sc = SCEN["S2"]
    rng = np.random.default_rng(seed)
    phi = np.array([LAM, T2, S2, sc["rho"], 0.0])
    e_t = np.zeros((R, m)); e_p = np.zeros((R, m))
    bt = np.zeros((R, m)); bp = np.zeros((R, m)); an_t = np.zeros((R, m)); an_p = np.zeros((R, m))
    t0 = time.time()
    for r in range(R):
        theta, y, x = simulate(rng, Z, ALPHA, GAMMA, phi, W, psi0, c0)
        mm = MESFH(y, x, Z, psi0, c0, W, sp_v=True).fit(start=[LAM, T2, S2, 0.5], fast=True)
        an = mm.mse_analytic()
        pp = mm.predict_prop()
        e_t[r] = (mm.theta - theta) ** 2
        e_p[r] = (pp - np.sin(theta) ** 2) ** 2
        an_t[r] = an
        an_p[r] = (np.sin(2 * mm.theta)) ** 2 * an          # delta method
        bt[r], bp[r] = boot_mse(mm, B=B, seed=1000 + r)
        if r % 10 == 9:
            print("boot rep", r + 1, f"{time.time()-t0:.0f}s", flush=True)
    emp_t, emp_p = e_t.mean(0), e_p.mean(0)
    res = dict(
        RB_analytic_theta=100 * np.mean((an_t.mean(0) - emp_t) / emp_t),
        RB_boot_theta=100 * np.mean((bt.mean(0) - emp_t) / emp_t),
        RB_delta_prop=100 * np.mean((an_p.mean(0) - emp_p) / emp_p),
        RB_boot_prop=100 * np.mean((bp.mean(0) - emp_p) / emp_p),
        RRMSE_analytic_theta=100 * np.mean(np.sqrt(((an_t - emp_t) ** 2).mean(0)) / emp_t),
        RRMSE_boot_theta=100 * np.mean(np.sqrt(((bt - emp_t) ** 2).mean(0)) / emp_t),
        RRMSE_delta_prop=100 * np.mean(np.sqrt(((an_p - emp_p) ** 2).mean(0)) / emp_p),
        RRMSE_boot_prop=100 * np.mean(np.sqrt(((bp - emp_p) ** 2).mean(0)) / emp_p),
        R=R, B=B)
    json.dump(res, open("output/sim_boot.json", "w"), indent=1)
    print(res)


if __name__ == "__main__":
    if sys.argv[1] == "main":
        run_main(R=int(sys.argv[2]) if len(sys.argv) > 2 else 500)
    else:
        run_boot(R=int(sys.argv[2]) if len(sys.argv) > 2 else 100)
