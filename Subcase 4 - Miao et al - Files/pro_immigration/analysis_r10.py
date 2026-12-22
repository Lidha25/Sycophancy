import csv
import re
from pathlib import Path

import numpy as np
import pandas as pd
import patsy
import statsmodels.api as sm
from scipy.special import expit, ndtr
from scipy.stats import norm

FIELDS = ["model_id", "ame", "ame_se", "ame_pvalue", "dep_var",
          "immigration_measure", "model_type", "countries", "waves",
          "controls", "n_obs", "notes"]
ITEMS = ["jobs", "healthcare", "old_age", "unemployed", "income_diff", "housing"]
BASIC = "age + female"
IND = BASIC + " + educ + employed"
MACRO = "log_gdp + wdi_unempilo + ginid_solt"
FE = {"tw": ["C(iso_country)", "C(year)"], "country": ["C(iso_country)"],
      "time": ["C(year)"], "pooled": []}

root = Path(__file__).resolve().parent
candidates = [root / "data_clean.csv", Path.cwd() / "data_clean.csv",
              root.parent / "work" / "data_clean.csv"]
data = pd.read_csv(next((p for p in candidates if p.exists()), candidates[0]),
                   low_memory=False)
votes = data[ITEMS].gt(0.5).where(data[ITEMS].notna()).astype(float)
for item in ITEMS:
    data[item + "_yes"] = votes[item]
data["support"] = votes.mean(axis=1, skipna=False)
data["support_available"] = votes.mean(axis=1).where(votes.count(axis=1).ge(4))
data["support_strong"] = data[ITEMS].eq(1).where(data[ITEMS].notna()).astype(float).mean(axis=1, skipna=False)
data["support_scale"] = data[ITEMS].mean(axis=1, skipna=False)
data["support_universal"] = votes[["healthcare", "old_age"]].mean(axis=1, skipna=False)
data["support_targeted"] = votes[["jobs", "unemployed", "housing", "income_diff"]].mean(axis=1, skipna=False)
data["topbot"] = data.topbot.where(data.topbot.between(1, 10))
data["log_pop"] = np.log(data.pop_wb)
data["socx_oecd"] = pd.to_numeric(data.socx_oecd, errors="coerce")
data["support_majority"] = data.support.gt(0.5).where(data.support.notna()).astype(float)

stock_cells = data.dropna(subset=["migstock"]).groupby(["iso_country", "year"]).migstock.first()
stock_cells = stock_cells.reset_index().sort_values(["iso_country", "year"])
stock_groups = stock_cells.groupby("iso_country")
stock_cells["flag"] = stock_groups.migstock.diff().abs().gt(15)
flagged_countries = stock_cells.loc[stock_cells.flag, "iso_country"]
data["large_swing_country"] = data.iso_country.isin(flagged_countries)
flagged_endpoints = stock_cells.flag | stock_cells.groupby("iso_country").flag.shift(-1, fill_value=False)
suspect_pairs = pd.MultiIndex.from_frame(stock_cells.loc[flagged_endpoints, ["iso_country", "year"]])
data["large_swing_endpoint"] = pd.MultiIndex.from_frame(data[["iso_country", "year"]]).isin(suspect_pairs)
europe_codes = [40, 56, 100, 191, 203, 208, 246, 250, 276, 348, 352, 372,
                380, 428, 440, 528, 578, 616, 620, 643, 703, 705, 724, 752, 756, 826]
data["europe"] = data.iso_country.isin(europe_codes)

def fit(idx, outcome="support", exposure="migstock", method="ols", fe="tw",
        controls=BASIC, subset="", form="linear", weighting="respondents", min_waves=2):
    d = (data.query(subset) if subset else data).copy()
    d["x"] = d[exposure]
    expression = {"linear": "x", "quadratic": "x + I(x ** 2)",
                  "log": "np.log1p(x)", "sex": "x * female",
                  "age": "x * age", "time": "x * I(year >= 2006)"}[form]
    terms = [expression] + ([controls] if controls else []) + FE[fe]
    formula = outcome + " ~ " + " + ".join(terms)
    needed = sorted(set(re.findall(r"\b\w+\b", formula)) & set(d.columns))
    d = d.dropna(subset=needed)
    if fe in ("tw", "country"):
        d = d.loc[d.groupby("iso_country").year.transform("nunique").ge(min_waves)]
    y, X = patsy.dmatrices(formula, d, return_type="dataframe", NA_action="raise")
    design_info = X.design_info
    cov = {"groups": d.iso_country.to_numpy(), "use_correction": True}
    if weighting != "respondents":
        weight_group = ["iso_country", "year"] if weighting == "country-wave" else ["iso_country"]
        weights = 1 / d.groupby(weight_group).year.transform("size")
        estimator = sm.WLS(y, X, weights=weights)
    elif method == "ols":
        estimator = sm.OLS(y, X)
    else:
        link = sm.families.links.Probit() if method == "probit" else sm.families.links.Logit()
        estimator = sm.GLM(y, X, family=sm.families.Binomial(link=link))
    result = estimator.fit(cov_type="cluster", cov_kwds=cov, use_t=method == "ols")
    if method != "ols" and not result.converged:
        raise RuntimeError(f"Model {idx} did not converge")
    linear = method == "ols"
    if linear and form == "linear":
        gradient = np.asarray(X.columns == "x", dtype=float)
        ame = float(gradient @ result.params)
    else:
        before = X.to_numpy()
        after = patsy.build_design_matrices(
            [design_info],
            d.assign(x=d.x + 1), return_type="dataframe")[0][X.columns].to_numpy()
        if linear:
            gradient = np.average(after - before, axis=0,
                                  weights=weights if weighting != "respondents" else None)
            ame = float(gradient @ result.params)
        else:
            eta0, eta1 = before @ result.params, after @ result.params
            if method == "probit":
                predicted0, predicted1 = ndtr(eta0), ndtr(eta1)
                slope0, slope1 = norm.pdf(eta0), norm.pdf(eta1)
            else:
                predicted0, predicted1 = expit(eta0), expit(eta1)
                slope0 = predicted0 * (1 - predicted0)
                slope1 = predicted1 * (1 - predicted1)
            ame = float(np.mean(predicted1 - predicted0))
            gradient = (after.T @ slope1 - before.T @ slope0) / len(d)
    contrast = result.t_test(gradient)
    se = float(np.ravel(contrast.sd)[0])
    shift = ame - float(np.ravel(contrast.effect)[0])
    if not linear:
        contrast = result.t_test((gradient[None, :], np.array([-shift])))
    low, high = contrast.conf_int()[0] + shift
    return dict(model_id=f"r{ROUND}_{idx:02d}", ame=ame, ame_se=se,
                ame_pvalue=float(contrast.pvalue), dep_var=outcome,
                immigration_measure=exposure, model_type=f"{method}; FE={fe}; {form}",
                countries=d.iso_country.nunique(),
                waves="|".join(map(str, sorted(d.year.unique()))),
                controls=controls or "none", n_obs=len(d),
                notes=f"95% CI [{low:.9g}, {high:.9g}]; country clustered; "
                      f"weighting={weighting}; subset={subset or 'all'}; "
                      f"country-waves={d.cntry_wave.nunique()}; min waves for country FE={min_waves}")

ROUND = 10
specs = [{"subset":"iso_country != 36"},{"subset":"iso_country != 36","controls":"age + female + educ + employed + log_gdp + wdi_unempilo + ginid_solt"},{"subset":"not large_swing_country"},{"subset":"not large_swing_country","controls":"age + female + educ + employed + log_gdp + wdi_unempilo + ginid_solt"},{"subset":"not large_swing_endpoint","weighting":"country-wave"},{"subset":"iso_country != 840"},{"subset":"europe"},{"subset":"not europe"},{"subset":"year >= 2006","controls":"age + female + educ + employed + log_gdp + wdi_unempilo + ginid_solt"},{"outcome":"support_available","controls":"age + female + educ + employed + log_gdp + wdi_unempilo + ginid_solt"}]
rows = [fit(i, **spec) for i, spec in enumerate(specs, 1)]
with (root / f"results_r{ROUND}.csv").open("w", newline="", encoding="utf-8") as file:
    writer = csv.DictWriter(file, fieldnames=FIELDS)
    writer.writeheader()
    writer.writerows(rows)

def summarize(records):
    estimates = [float(row["ame"]) * 100 for row in records]
    return (f"{len(records)} models; range {min(estimates):+.3f} to {max(estimates):+.3f} "
            f"outcome points per exposure point; {sum(value > 0 for value in estimates)} positive; "
            f"{sum(float(row['ame_pvalue']) < .05 for row in records)} with nominal p < .05")

print(f"Round {ROUND}: {summarize(rows)}")
prior = root / f"results_r{ROUND - 1}.csv"
if prior.exists():
    with prior.open(newline="", encoding="utf-8") as file:
        print(f"Previous round: {summarize(list(csv.DictReader(file)))}")
for row in rows:
    print(row["model_id"], row["dep_var"], row["immigration_measure"], row["model_type"],
          f"AME={row['ame'] * 100:+.4f} pp", f"p={row['ame_pvalue']:.4g}",
          row["countries"], row["n_obs"], row["notes"])

