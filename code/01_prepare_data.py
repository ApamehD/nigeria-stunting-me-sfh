"""Build the state-level analysis file (37 states) and the spatial weight matrix."""
import numpy as np, pandas as pd, os, re
os.chdir(os.path.dirname(os.path.abspath(__file__)) + "/..")
os.makedirs("data/processed", exist_ok=True)
fix = {"FCT Abuja": "Federal Capital Territory", "Nassarawa": "Nasarawa"}

d = pd.read_csv("data/raw/dhs_nutrition_states_2013_2018_2024.csv")
d["area"] = d["area"].replace(fix)
# geopolitical zone of each state (order of rows in DHS tables: zone row then its states)
zone, zones = None, {}
for _, r in d[(d.yr == 2024) & (d.ind == "stunt")].iterrows():
    if r.lvl == 1:
        zone = r.area
    else:
        zones[r.area] = zone
st = d[d.lvl == 2].pivot_table(index="area", columns=["ind", "yr"], values=["val", "du"])
st.columns = [f"{a}_{b}_{c}" for a, b, c in st.columns]
st = st.reset_index().rename(columns={"area": "state"})
st["zone"] = st.state.map(zones)
cov = pd.read_csv("data/raw/population_codps_2022.csv")
cov["state"] = cov.state.replace(fix)
st = st.merge(cov, on="state", how="left", validate="1:1")
assert st.shape[0] == 37 and st.isna().sum().sum() == 0, st.isna().sum()
# ACLED conflict counts are optional (ACLED terms restrict redistribution).
# Create data/raw/acled_state_2019_2023.csv with code/00_acled_aggregate.py to include them.
acled_file = "data/raw/acled_state_2019_2023.csv"
if os.path.exists(acled_file):
    ac = pd.read_csv(acled_file)
    ac["state"] = ac.state.replace(fix)
    st = st.merge(ac, on="state", how="left", validate="1:1")
    st["fat_rate_1923"] = st.acled_fat_2019_23 / st.pop2022 * 1e5   # per 100,000 per 5 years
else:
    st["fat_rate_1923"] = np.nan
st["north"] = st.zone.isin(["North Central", "North East", "North West"]).astype(int)
st = st.sort_values("pcode").reset_index(drop=True)
st.to_csv("data/processed/states_analysis.csv", index=False)

# adjacency (>=3 shared vertices) -> row-standardised W
line = open("data/raw/nga_adm1_adjacency_codab.txt").read().splitlines()[-1]
idx = {s: i for i, s in enumerate(st.state)}
A = np.zeros((37, 37))
for a, b, k in re.findall(r"\s*([A-Za-z][A-Za-z ]*?)-([A-Za-z][A-Za-z ]*?):(\d+)", line):
    assert a in idx and b in idx, (a, b)
    if int(k) >= 3:
        A[idx[a], idx[b]] = A[idx[b], idx[a]] = 1
assert (A.sum(1) > 0).all()
np.savetxt("data/processed/adjacency_binary.csv", A, fmt="%d", delimiter=",")
print(st[["state", "zone", "val_stunt_2024", "du_stunt_2024", "val_stunt_2018"]].to_string())
print("edges:", int(A.sum() / 2), "neighbours min/mean/max:", A.sum(1).min(), A.sum(1).mean().round(2), A.sum(1).max())
