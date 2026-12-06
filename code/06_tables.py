"""Write LaTeX tables and number macros from the saved results (no hand-typed numbers)."""
import numpy as np, pandas as pd, json, os
os.chdir(os.path.dirname(os.path.abspath(__file__)) + "/..")
os.makedirs("manuscript/tables", exist_ok=True)
R = json.load(open("output/app_results.json")); E = json.load(open("output/extras.json"))
par = pd.read_csv("output/app_params.csv").set_index("model")
sens = pd.read_csv("output/app_sensitivity.csv")
est = pd.read_csv("output/app_estimates.csv")
mac = []
import re
def signfix(txt):
    """Typeset signs of numbers as math minus/plus (leave ranges like 1.0--2.0 alone)."""
    return re.sub(r"(?<![\w$\-])([+-])(?=\d)", lambda mm: "\\ensuremath{-}" if mm.group(1) == "-" else "\\ensuremath{+}", txt)
def nm(k, v, fmt="{:.2f}"):
    val = fmt.format(v) if not isinstance(v, str) else v
    mac.append(f"\\newcommand{{\\{k}}}{{{signfix(val)}}}")

# ---------- application macros ----------
P = par.loc["ME-SFH"]
nm("lamhat", P.lam, "{:.3f}"); nm("lamse", P.lam_se, "{:.3f}")
nm("rhovhat", P.rho_v, "{:.3f}"); nm("rhovse", P.rho_v_se, "{:.3f}")
nm("sigtwohat", 1e3 * P.sigma2, "{:.2f}"); nm("sigtwose", 1e3 * P.sigma2_se, "{:.2f}")
nm("tauc", 1e3 * E["tau2_c"], "{:.2f}")
nm("lamFH", par.loc["ME-FH"].lam, "{:.3f}"); nm("lamFHse", par.loc["ME-FH"].lam_se, "{:.3f}")
nm("lamnaive", par.loc["FH-N"].lam, "{:.3f}"); nm("lamnaivese", par.loc["FH-N"].lam_se, "{:.3f}")
nm("lamnaivesp", par.loc["SFH-N"].lam, "{:.3f}")
nm("LRrhov", R["LR_rho_v"], "{:.1f}"); nm("LRrhou", R["LR_rho_u"], "{:.2f}"); nm("LRrhoup", R["LR_rho_u_p"], "{:.2f}")
nm("AICmefh", par.loc["ME-FH"].AIC, "{:.1f}"); nm("AICmesfh", par.loc["ME-SFH"].AIC, "{:.1f}"); nm("AICmesfhb", par.loc["ME-SFH2"].AIC, "{:.1f}")
nm("cvdirmean", R["cv_direct_mean"], "{:.1f}"); nm("cvmodmean", R["cv_model_mean"], "{:.1f}")
nm("cvdirmax", R["cv_direct_max"], "{:.1f}"); nm("cvmodmax", R["cv_model_max"], "{:.1f}")
nm("cvredmed", R["cv_reduction_median_pct"], "{:.0f}")
nm("ncvdir", R["n_states_cv_gt20_direct"], "{:d}"); nm("ncvmod", R["n_states_cv_gt20_model"], "{:d}")
nm("meanchange", R["mean_abs_change_pp"], "{:.1f}"); nm("maxchange", R["max_abs_change_pp"], "{:.1f}")
nm("natdir", R["national_direct_popweighted"], "{:.1f}"); nm("natmod", R["national_model_popweighted"], "{:.1f}")
nm("swy", R["shapiro_y"][1], "{:.2f}"); nm("swx", R["shapiro_x"][1], "{:.2f}")
nm("moranyres", R["moran_y_resid"][0], "{:.2f}"); nm("moranyresp", R["moran_y_resid"][2], "{:.2f}")
nm("moranxres", R["moran_x_resid"][0], "{:.2f}"); nm("moranxresp", R["moran_x_resid"][2], "{:.2f}")
nm("moranols", R["moran_ols_y"][0], "{:.2f}"); nm("moranolsx", R["moran_ols_x"][0], "{:.2f}")
nm("moranolsp", R["moran_ols_y"][2], "{:.3f}")
nm("lamloomin", R["lam_loo_range"][0], "{:.3f}"); nm("lamloomax", R["lam_loo_range"][1], "{:.3f}")
nm("deltaprof", R["delta_profile_loglik_range"], "{:.1f}")
nm("gonemean", 1e4 * R["g_means"]["g1"], "{:.1f}"); nm("gtwomean", 1e4 * R["g_means"]["g2"], "{:.2f}")
nm("gthreemean", 1e4 * R["g_means"]["g3"], "{:.1f}")
nm("sharepers", 100 * E["share_persistent"], "{:.0f}")
nm("wdirmean", E["weight_own_direct_mean"], "{:.2f}"); nm("wdirmin", E["weight_own_direct_range"][0], "{:.2f}")
nm("wdirmax", E["weight_own_direct_range"][1], "{:.2f}"); nm("wxmean", E["weight_own_2018_mean"], "{:.2f}")
nm("relmean", E["reliability_nonspatial_mean"], "{:.2f}")
nm("relmin", E["reliability_range"][0], "{:.2f}"); nm("relmax", E["reliability_range"][1], "{:.2f}")
nm("ntfmin", E["n24_range"][0], "{:d}"); nm("ntfmax", E["n24_range"][1], "{:d}")
nm("neimin", E["n18_range"][0], "{:d}"); nm("neimax", E["n18_range"][1], "{:d}")
nm("ntfsum", f"{E['n24_sum']:,}".replace(",", "{,}"), "{}"); nm("neisum", f"{E['n18_sum']:,}".replace(",", "{,}"), "{}")
nm("nedges", E["edges"], "{:d}"); nm("degmean", E["deg_mean"], "{:.1f}")
nm("rholow", E["rho_lower_bound"], "{:.2f}")
nm("sensmaxdiff", sens.max_abs_diff_vs_deff2_pp.max(), "{:.1f}")
nm("senslammin", sens.lam.min(), "{:.3f}"); nm("senslammax", sens.lam.max(), "{:.3f}")
ii = est.state.eq("Federal Capital Territory").idxmax()
nm("fctdir", est.direct[ii], "{:.1f}"); nm("fctmod", est.me_sfh[ii], "{:.1f}"); nm("fctn", est.n2024[ii], "{:.0f}")
nm("fcteighteen", est.direct2018[ii], "{:.1f}")

sa = E.get("screen_AIC")
if sa:
    d1 = sa["north+fat|sp_v=False"] - sa["north|sp_v=False"]; d2 = sa["north+fat|sp_v=True"] - sa["north|sp_v=True"]
    nm("screenmin", min(d1, d2), "{:.1f}"); nm("screenmax", max(d1, d2), "{:.1f}")

# ---------- Table: parameter estimates ----------
def f(v, d=3):
    return "--" if pd.isna(v) else f"{v:.{d}f}"
rows = []
lab = {"FH-N": "FH-N", "SFH-N": "SFH-N", "ME-FH": "ME-FH", "ME-SFH": "ME-SFH", "ME-SFH2": "ME-SFH$_2$"}
for k in ["FH-N", "SFH-N", "ME-FH", "ME-SFH", "ME-SFH2"]:
    p = par.loc[k]
    s2 = f"{1e3*p.sigma2:.2f} ({1e3*p.sigma2_se:.2f})"
    rv = f"{p.rho_v:.3f} ({p.rho_v_se:.3f})" if k.startswith("ME-SFH") else "--"
    ru = f"{p.rho_u:.3f} ({p.rho_u_se:.3f})" if k in ("SFH-N", "ME-SFH2") else "--"
    t2 = "--"
    if k == "ME-FH":
        t2 = f"{1e3*p.tau2:.2f} ({1e3*p.tau2_se:.2f})"
    elif k == "ME-SFH":
        t2 = f"{1e3*E['tau2_c']:.2f}$^\\dagger$"
    aic = f"{p.AIC:.1f}" if not pd.isna(p.AIC) else "--"
    rows.append(f"{lab[k]} & {p.lam:.3f} ({p.lam_se:.3f}) & {t2} & {s2} & {rv} & {ru} & {aic} \\\\")
open("manuscript/tables/tab_params.tex", "w").write(signfix("\n".join(rows)) + "\n")

# ---------- Table: sensitivity ----------
rows = [f"{r.deff:.1f} & {r.lam:.3f} & {r.rho_v:.3f} & {1e3*r.sigma2:.2f} & {r.mean_abs_diff_vs_deff2_pp:.2f} & "
        f"{r.max_abs_diff_vs_deff2_pp:.2f} & {r.cv_direct_mean:.1f} & {r.cv_model_mean:.1f} \\\\" for r in sens.itertuples()]
open("manuscript/tables/tab_sens.tex", "w").write("\n".join(rows) + "\n")

# ---------- Table: state estimates ----------
e = est.copy()
e["state"] = e.state.replace({"Federal Capital Territory": "FCT Abuja"})
e = e.sort_values(["zone", "state"])
rows = []
for r in e.itertuples():
    rows.append(f"{r.state} & {r.zone.replace('North ', 'N').replace('South ', 'S').replace('Central','C').replace('East','E').replace('West','W').replace('South','S')} & {int(r.n2024)} & "
                f"{r.direct:.1f} & {r.cv_direct:.1f} & {r.me_sfh:.1f} & {r.cv_me_sfh:.1f} & {r.lo95:.1f}--{r.hi95:.1f} \\\\")
half = (len(rows) + 1) // 2
open("manuscript/tables/tab_states.tex", "w").write("\n".join(rows) + "\n")

# ---------- simulation tables (if available) ----------
if os.path.exists("output/sim_main.csv"):
    s = pd.read_csv("output/sim_main.csv")
    ps = pd.read_csv("output/sim_params.csv")
    scen = sorted(s.scen.unique())
    out = []
    for meth in ["DIR", "FH-N", "SFH-N", "ME-FH", "ME-SFH"]:
        cells = []
        for sc in scen:
            r = s[(s.scen == sc) & (s.method == meth)].iloc[0]
            cells.append(f"{r.ARRMSE:.2f}")
        for sc in scen:
            r = s[(s.scen == sc) & (s.method == meth)].iloc[0]
            cells.append(f"{r.AARB:.2f}")
        out.append(f"{meth} & " + " & ".join(cells) + " \\\\")
    open("manuscript/tables/tab_sim_pred.tex", "w").write(signfix("\n".join(out)) + "\n")
    out = []
    for meth in ["FH-N", "SFH-N", "ME-FH", "ME-SFH"]:
        cells = []
        for sc in scen:
            r = s[(s.scen == sc) & (s.method == meth)].iloc[0]
            cells.append(f"{r.COVER:.1f}")
        for sc in scen:
            r = s[(s.scen == sc) & (s.method == meth)].iloc[0]
            cells.append("n/a$^a$" if pd.isna(r.RB_MSE) else f"{r.RB_MSE:.1f}")
        out.append(f"{meth} & " + " & ".join(cells) + " \\\\")
    open("manuscript/tables/tab_sim_cov.tex", "w").write(signfix("\n".join(out)) + "\n")
    out = []
    for meth in ["FH-N", "SFH-N", "ME-FH", "ME-SFH"]:
        cells = []
        for sc in scen:
            r = ps[(ps.scen == sc) & (ps.method == meth) & (ps.param == "lam")].iloc[0]
            cells.append(("0.000" if abs(r.bias) < 5e-4 else f"{r.bias:+.3f}") + f" ({r.rmse:.3f})")
        out.append(f"{meth} & " + " & ".join(cells) + " \\\\")
    cells = []
    for sc in scen:
        r = ps[(ps.scen == sc) & (ps.param == "rho_v")].iloc[0]
        cells.append(f"{r['mean']:.3f}")
    out.append("\\midrule\n$\\hat\\rho_v$ (ME-SFH), mean & " + " & ".join(cells) + " \\\\")
    open("manuscript/tables/tab_sim_par.tex", "w").write(signfix("\n".join(out)) + "\n")
    g = s.set_index(["scen", "method"])
    L = {"S1": "A", "S2": "B", "S3": "C", "S4": "D", "S5": "E"}
    for sc0 in scen:
        sc = sc0
        d, mm, nv = g.loc[(sc, "DIR"), "ARRMSE"], g.loc[(sc, "ME-SFH"), "ARRMSE"], g.loc[(sc, "SFH-N"), "ARRMSE"]
        nm(f"gain{L[sc]}", 100 * (1 - mm / d), "{:.0f}")
        nm(f"gainnaive{L[sc]}", 100 * (1 - mm / nv), "{:.1f}")
        nm(f"rrmse{L[sc]}", mm, "{:.2f}"); nm(f"rrmsedir{L[sc]}", d, "{:.2f}")
        nm(f"rrmsenaive{L[sc]}", nv, "{:.2f}"); nm(f"rrmsefh{L[sc]}", g.loc[(sc, "FH-N"), "ARRMSE"], "{:.2f}")
        nm(f"rrmsemefh{L[sc]}", g.loc[(sc, "ME-FH"), "ARRMSE"], "{:.2f}")
        nm(f"cov{L[sc]}", g.loc[(sc, "ME-SFH"), "COVER"], "{:.1f}")
        nm(f"covnaive{L[sc]}", g.loc[(sc, "SFH-N"), "COVER"], "{:.1f}")
        nm(f"covfhn{L[sc]}", g.loc[(sc, "FH-N"), "COVER"], "{:.1f}")
        nm(f"covmefh{L[sc]}", g.loc[(sc, "ME-FH"), "COVER"], "{:.1f}")
        nm(f"rbmse{L[sc]}", g.loc[(sc, "ME-SFH"), "RB_MSE"], "{:.1f}")
        nm(f"lambiasnaive{L[sc]}", ps[(ps.scen == sc) & (ps.method == "FH-N") & (ps.param == "lam")].bias.iloc[0], "{:+.3f}")
        nm(f"lambias{L[sc]}", ps[(ps.scen == sc) & (ps.method == "ME-SFH") & (ps.param == "lam")].bias.iloc[0], "{:+.3f}")
if os.path.exists("output/sim_lambda_s4_robust.csv"):
    lr = pd.read_csv("output/sim_lambda_s4_robust.csv").set_index("method")
    nm("lammedD", lr.loc["ME-SFH", "median"], "{:.3f}"); nm("lamqlD", lr.loc["ME-SFH", "q25"], "{:.2f}")
    nm("lamquD", lr.loc["ME-SFH", "q75"], "{:.2f}"); nm("lamtailD", 100 * lr.loc["ME-SFH", "share_gt_1_5"], "{:.0f}")
    nm("lammednaiveD", lr.loc["FH-N", "median"], "{:.3f}")
if os.path.exists("output/sim_boot.json"):
    B = json.load(open("output/sim_boot.json"))
    for k, v in B.items():
        if k.startswith("R"):
            nm("boot" + k.replace("_", "").replace("RB", "rb").replace("RRMSE", "rrmse"), v, "{:.1f}" if isinstance(v, float) else "{:d}")
open("manuscript/numbers.tex", "w").write("\n".join(mac) + "\n")
print(len(mac), "macros")
