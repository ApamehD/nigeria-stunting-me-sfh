"""Optional: rebuild the ACLED state covariate used in the covariate screening.

ACLED's terms of use restrict redistributing its data, so the file is not in this
repository. Download from the Humanitarian Data Exchange (dataset
'nigeria-acled-conflict-data') the file
  nigeria_hrp_political_violence_events_and_fatalities_by_month-year_as-of-<date>.xlsx
and run:  python code/00_acled_aggregate.py path/to/that.xlsx
It writes data/raw/acled_state_2019_2023.csv (events and fatalities by state,
2023 and 2019-2023). Cite ACLED as required by its attribution policy.
"""
import sys, os, pandas as pd
os.chdir(os.path.dirname(os.path.abspath(__file__)) + "/..")
d = pd.read_excel(sys.argv[1], sheet_name="Data")
d = d[(d.Year >= 2019) & (d.Year <= 2023)]
g = d.groupby("Admin1")
out = pd.DataFrame({
    "acled_events_2023": d[d.Year == 2023].groupby("Admin1").Events.sum(),
    "acled_fat_2023": d[d.Year == 2023].groupby("Admin1").Fatalities.sum(),
    "acled_events_2019_23": g.Events.sum(),
    "acled_fat_2019_23": g.Fatalities.sum(),
}).fillna(0).astype(int).reset_index().rename(columns={"Admin1": "state"})
out.to_csv("data/raw/acled_state_2019_2023.csv", index=False)
print(out.shape[0], "states written")
