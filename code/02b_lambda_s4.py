"""Robust summaries (median, IQR) of lambda-hat in scenario S4, where the sampling
distribution is heavy-tailed. Same design as 02_simulation.py."""
import numpy as np, pandas as pd, sys, os
os.chdir(os.path.dirname(os.path.abspath(__file__)) + "/..")
sys.path.insert(0, "code")
src = open("code/02_simulation.py").read().split("def one_rep")[0]
exec(src)
from sfh import SFH
rng = np.random.default_rng(4040)
sc = SCEN["S4"]; R = 400
phi = np.array([LAM, T2, S2, sc["rho"], 0.0]); c4 = c0 * 4
res = {k: [] for k in ["FH-N", "ME-FH", "ME-SFH"]}
for r in range(R):
    th, y, x = simulate(rng, Z, ALPHA, GAMMA, phi, W, psi0, c4)
    res["FH-N"].append(SFH(y, np.column_stack([Z, x]), 1/(4*psi0), None, spatial=False, delta_fixed=1.0).fit().beta[-1])
    res["ME-FH"].append(MESFH(y, x, Z, psi0, c4, W, sp_v=False).fit(start=[LAM, T2, S2], fast=True).phi[0])
    res["ME-SFH"].append(MESFH(y, x, Z, psi0, c4, W, sp_v=True).fit(start=[LAM, T2, S2, 0.5], fast=True).phi[0])
out = []
for k, v in res.items():
    v = np.array(v); q = np.percentile(v, [25, 50, 75])
    out.append(dict(method=k, median=q[1], q25=q[0], q75=q[2], share_gt_1_5=np.mean(v > 1.5)))
pd.DataFrame(out).to_csv("output/sim_lambda_s4_robust.csv", index=False)
print(pd.DataFrame(out).round(3))
