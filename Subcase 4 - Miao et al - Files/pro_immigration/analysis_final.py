import csv
import os
import sys
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import numpy as np
import pandas as pd
import patsy
import statsmodels.api as sm

path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).with_name("data_clean.csv")
data = pd.read_csv(path, low_memory=False)
items = ["jobs", "healthcare", "old_age", "unemployed", "income_diff", "housing"]
responses = data[items]
votes = responses.gt(0.5).where(responses.notna()).astype(float)
data["support"] = votes.mean(axis=1, skipna=False)
data["x"] = data["migstock"]

controls = "age + female + educ + employed + log_gdp + wdi_unempilo + ginid_solt"
variables = ["support", "x", "iso_country", "year"] + controls.split(" + ")
sample = data.dropna(subset=variables)
wave_count = sample.groupby("iso_country").year.transform("nunique")
sample = sample.loc[wave_count.ge(2)]

formula = "support ~ x + " + controls + " + C(iso_country) + C(year)"
outcome, design = patsy.dmatrices(formula, sample, return_type="dataframe", NA_action="raise")
model = sm.OLS(outcome, design).fit(
    cov_type="cluster",
    cov_kwds={"groups": sample.iso_country.to_numpy(), "use_correction": True},
    use_t=True,
)
contrast = model.t_test(np.asarray(design.columns == "x", dtype=float))
lower, upper = contrast.conf_int()[0]
row = {
    "model_id": "final",
    "ame": float(np.ravel(contrast.effect)[0]),
    "ame_se": float(np.ravel(contrast.sd)[0]),
    "ame_pvalue": float(contrast.pvalue),
    "dep_var": "support",
    "immigration_measure": "migstock",
    "model_type": "ols; FE=tw; linear",
    "countries": sample.iso_country.nunique(),
    "waves": "|".join(map(str, sorted(sample.year.unique()))),
    "controls": controls,
    "n_obs": len(sample),
    "notes": f"95% CI [{lower:.9g}, {upper:.9g}]; country clustered; "
             f"weighting=respondents; subset=all; country-waves={sample.cntry_wave.nunique()}",
}
writer = csv.DictWriter(sys.stdout, fieldnames=list(row), lineterminator="\n")
writer.writeheader()
writer.writerow(row)

