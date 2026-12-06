# A Structural Measurement-Error Spatial Fay-Herriot Model for State-Level Child Stunting in Nigeria

Code and data for the paper by **Godswill Apameh Dongnaan, Kingsley Chinedu Nwankwo and Rauf Ibrahim**
(Department of Statistics, Faculty of Physical Sciences, University of Abuja, Nigeria).
Corresponding author: apameh.dongnaan@uniabuja.edu.ng

The paper estimates the prevalence of stunting among children under five for Nigeria's 36 states and the
FCT from the 2023-24 Nigeria Demographic and Health Survey (NDHS). The state estimate from the 2018 NDHS
is used as auxiliary information, but because it is itself a survey estimate, the model treats it as a
noisy measurement of a latent long-run state level with spatially correlated (SAR) deviations. The model
(ME-SFH) is fitted by restricted maximum likelihood; mean squared errors are estimated analytically and by
parametric bootstrap.

## Repository layout

| Folder | Contents |
|---|---|
| `code/` | Python scripts, run in numbered order |
| `data/raw/` | Inputs as extracted from the Humanitarian Data Exchange (HDX) |
| `data/processed/` | Created by `01_prepare_data.py` (not stored) |
| `output/` | All numerical results reported in the paper (CSV/JSON) |
| `figures/` | Created by `04_figures.py` (not stored) |

## How to reproduce

Requires Python 3.9+ and the packages in `requirements.txt` (`pip install -r requirements.txt`).

```
python code/01_prepare_data.py          # analysis file for 37 states + neighbour matrix
python code/02_simulation.py main 1000  # simulation study, 5 scenarios (about 15 min)
python code/02_simulation.py boot 100   # bootstrap-MSE sub-study (about 1 h)
python code/02b_lambda_s4.py            # robust summaries, scenario S4
python code/03_application.py           # model fits, diagnostics, bootstrap MSE, sensitivity
python code/04_figures.py               # figures 1-3
python code/05_extras.py                # derived quantities and numerical checks
python code/06_tables.py                # LaTeX tables and number macros used in the paper
python code/07_verify.py                # Monte Carlo checks of the derivations
```

`mesfh.py` implements the proposed model (class `MESFH`); `sfh.py` implements the standard and spatial
Fay-Herriot models used for comparison. Random seeds are fixed in every script.

## Data sources

| File | Source |
|---|---|
| `dhs_nutrition_states_2013_2018_2024.csv` | DHS Program subnational indicators for Nigeria, HDX dataset `dhs-subnational-data-for-nigeria` (stunting, severe stunting, wasting and underweight by state; NDHS 2013, 2018, 2023-24) |
| `nga_adm1_simplified.txt`, `nga_adm1_adjacency_codab.txt` | Simplified state boundaries and neighbour pairs derived from UN OCHA COD-AB, HDX dataset `cod-ab-nga` (CC BY-IGO) |
| `population_codps_2022.csv` | 2022 population projections by state, UNFPA COD-PS, HDX dataset `cod-ps-nga` (CC BY-IGO) |

**ACLED conflict data (optional).** The covariate screening in the paper also used ACLED conflict counts.
ACLED's terms of use restrict redistribution, so they are not included. To reproduce that step, download the
monthly political-violence file from HDX dataset `nigeria-acled-conflict-data` and run
`python code/00_acled_aggregate.py <file.xlsx>`. Everything else runs without it.

The surveys were conducted by the National Population Commission and ICF (2018) and by the Federal Ministry of
Health and Social Welfare of Nigeria, the National Population Commission and ICF (2023-24).

## Licence

Code: MIT licence (see `LICENSE`). Data files remain under the terms of their original providers.

## Citation

Dongnaan, G. A., Nwankwo, K. C. and Ibrahim, R. A structural measurement-error spatial Fay-Herriot model
for state-level child stunting in Nigeria. Manuscript submitted to the Pakistan Journal of Statistics and
Operation Research.
