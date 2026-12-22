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

def fit(idx, outcome="support", exposure="migstock", controls="age + female",
        subset="", adjacent=False, weighting="country-wave pairs"):
    d = data.query(subset) if subset else data
    control_names = controls.split(" + ") if controls else []
    variables = [outcome, exposure] + control_names
    d = d.dropna(subset=variables)
    cells = d.groupby(["iso_country", "year"])[variables].mean()
    cells["respondents"] = d.groupby(["iso_country", "year"]).size()
    cells = cells.reset_index().sort_values(["iso_country", "year"])
    by_country = cells.groupby("iso_country")
    diffs = by_country[variables].diff().add_prefix("delta_")
    diffs["iso_country"] = cells.iso_country
    diffs["year"] = cells.year
    diffs["from_year"] = by_country.year.shift()
    diffs["weights"] = 1 / (1 / cells.respondents + 1 / by_country.respondents.shift())
    diffs = diffs.dropna().copy()
    if adjacent:
        prior_wave = {1990: 1985, 1996: 1990, 2006: 1996, 2016: 2006}
        diffs = diffs.loc[diffs.from_year.eq(diffs.year.map(prior_wave))].copy()
    diffs["interval"] = diffs.from_year.astype(int).astype(str) + "-" + diffs.year.astype(str)
    terms = ["delta_" + exposure] + ["delta_" + name for name in control_names] + ["C(interval)"]
    y, X = patsy.dmatrices("delta_" + outcome + " ~ " + " + ".join(terms), diffs,
                          return_type="dataframe")
    if weighting == "precision proxy":
        estimator = sm.WLS(y, X, weights=diffs.weights)
    else:
        estimator = sm.OLS(y, X)
    result = estimator.fit(cov_type="cluster", cov_kwds={"groups": diffs.iso_country},
                           use_t=True)
    contrast = result.t_test(np.asarray(X.columns == "delta_" + exposure, dtype=float))
    low, high = contrast.conf_int()[0]
    waves = set(diffs.year) | set(diffs.from_year.astype(int))
    return dict(model_id=f"r{ROUND}_{idx:02d}", ame=float(np.ravel(contrast.effect)[0]),
                ame_se=float(np.ravel(contrast.sd)[0]), ame_pvalue=float(contrast.pvalue),
                dep_var="delta_" + outcome, immigration_measure="delta_" + exposure,
                model_type="first differences; interval FE; " + ("WLS" if weighting == "precision proxy" else "OLS"),
                countries=diffs.iso_country.nunique(), waves="|".join(map(str, sorted(waves))),
                controls=" + ".join("delta_" + name for name in control_names) or "none",
                n_obs=len(diffs),
                notes=f"95% CI [{low:.9g}, {high:.9g}]; country clustered; "
                      f"unit=country-wave pair; weighting={weighting}; "
                      f"adjacent survey waves only={adjacent}; subset={subset or 'all'}")

ROUND = 9
specs = [{},{"controls":""},{"controls":"female"},{"adjacent":True},{"exposure":"migstock_un"},{"exposure":"migstock_wb"},{"subset":"year >= 2006"},{"outcome":"support_targeted"},{"outcome":"support_universal"},{"weighting":"precision proxy"}]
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

