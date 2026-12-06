import numpy as np, pandas as pd, os, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
from matplotlib.collections import PatchCollection
from matplotlib.colors import LinearSegmentedColormap, Normalize
from scipy import stats
os.chdir(os.path.dirname(os.path.abspath(__file__)) + "/..")
os.makedirs("figures", exist_ok=True)
plt.rcParams.update({"font.family": "serif", "font.serif": ["STIXGeneral", "DejaVu Serif"],
                     "mathtext.fontset": "stix", "font.size": 9, "axes.linewidth": 0.6,
                     "axes.edgecolor": "#666666", "xtick.color": "#444444", "ytick.color": "#444444",
                     "axes.labelcolor": "#191919"})
BLUE, ORANGE, TXT2 = "#257de0", "#f47230", "#666666"
seq = LinearSegmentedColormap.from_list("seqblue", ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced",
                                                     "#2370cd", "#1757ac", "#0e3d7e"])
est = pd.read_csv("output/app_estimates.csv")
geo = {}
for line in open("data/raw/nga_adm1_simplified.txt"):
    name, lon, lat, parts = line.rstrip("\n").split(";")
    geo[name] = [np.array([[float(a) for a in p.split()] for p in part.split(",")]) for part in parts.split("|")]

def choropleth(ax, values, norm, cmap):
    patches, cols = [], []
    for s, v in zip(est.state, values):
        for ring in geo[s]:
            patches.append(Polygon(ring, closed=True)); cols.append(v)
    under = PatchCollection([Polygon(p.get_xy(), closed=True) for p in patches], cmap=cmap, norm=norm,
                            linewidth=2.2)
    under.set_array(np.array(cols)); under.set_edgecolor(cmap(norm(np.array(cols)))); ax.add_collection(under)
    pc = PatchCollection(patches, cmap=cmap, norm=norm, edgecolor="white", linewidth=0.45)
    pc.set_array(np.array(cols)); ax.add_collection(pc)
    ax.set_xlim(2.5, 14.8); ax.set_ylim(4.1, 14.0); ax.set_aspect("equal"); ax.axis("off")
    return pc

# Figure 1: direct vs ME-SFH maps
fig, axs = plt.subplots(1, 2, figsize=(6.3, 2.75))
norm = Normalize(10, 65)
for ax, col, ttl in zip(axs, ["direct", "me_sfh"], ["(a) Direct estimate, NDHS 2023-24", "(b) ME-SFH estimate"]):
    pc = choropleth(ax, est[col].values, norm, seq)
    ax.set_title(ttl, fontsize=9, color="#191919")
cb = fig.colorbar(pc, ax=axs, fraction=0.03, pad=0.02)
cb.set_label("Stunting prevalence (%)", fontsize=8); cb.ax.tick_params(labelsize=7); cb.outline.set_linewidth(0.4)
fig.savefig("figures/fig1_maps.pdf", bbox_inches="tight"); fig.savefig("figures/fig1_maps.png", dpi=200, bbox_inches="tight")

# Figure 2: CV by state, ordered by 2024 sample size
o = est.sort_values("n2024").reset_index(drop=True)
fig, ax = plt.subplots(figsize=(6.3, 3.0))
xi = np.arange(len(o))
ax.axhline(20, color="#999999", lw=0.6, ls=(0, (3, 3)))
ax.text(len(o) - 0.5, 20.6, "CV = 20%", ha="right", va="bottom", fontsize=7, color=TXT2)
for i in xi:
    ax.plot([i, i], [o.cv_me_sfh[i], o.cv_direct[i]], color="#cccccc", lw=0.8, zorder=1)
ax.scatter(xi, o.cv_direct, s=16, color=ORANGE, label="Direct", zorder=3, edgecolor="white", linewidth=0.5)
ax.scatter(xi, o.cv_me_sfh, s=16, color=BLUE, label="ME-SFH (bootstrap)", zorder=3, edgecolor="white", linewidth=0.5)
ax.set_xticks(xi); ax.set_xticklabels([f"{s} ({int(n)})" for s, n in zip(o.state.replace({"Federal Capital Territory": "FCT"}), o.n2024)],
                                      rotation=90, fontsize=6.3)
ax.set_ylabel("Coefficient of variation (%)")
ax.set_ylim(0, 30); ax.spines[["top", "right"]].set_visible(False); ax.grid(axis="y", color="#eeeeee", lw=0.5)
ax.legend(frameon=False, fontsize=7.5, loc="upper right", bbox_to_anchor=(1, 1.02))
ax.set_xlim(-0.7, len(o) - 0.3)
fig.savefig("figures/fig2_cv.pdf", bbox_inches="tight"); fig.savefig("figures/fig2_cv.png", dpi=200, bbox_inches="tight")

# Figure 3: Q-Q plots of whitened residuals
r = np.loadtxt("output/resid.csv", delimiter=",", skiprows=1).T
fig, axs = plt.subplots(1, 2, figsize=(5.2, 2.4))
for ax, z, ttl in zip(axs, r, ["(a) 2023-24 component", "(b) 2018 component"]):
    (osm, osr), (sl, ic, _) = stats.probplot(z, dist="norm")
    ax.plot(osm, sl * osm + ic, color="#999999", lw=0.8)
    ax.scatter(osm, osr, s=12, color=BLUE, edgecolor="white", linewidth=0.4)
    ax.set_title(ttl, fontsize=8.5); ax.set_xlabel("Normal quantiles"); ax.set_ylabel("Standardised residuals")
    ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig("figures/fig3_qq.pdf", bbox_inches="tight"); fig.savefig("figures/fig3_qq.png", dpi=200, bbox_inches="tight")
print("ok")
