import argparse
import csv
import os
import sys
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import numpy as np
import pandas as pd
import patsy
import statsmodels.api as sm
from scipy.linalg import qr


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("data", nargs="?", type=Path)
    args = parser.parse_args()
    base = Path(__file__).resolve().parent
    choices = [
        Path.cwd() / "data_clean.csv",
        base / "data_clean.csv",
        base.parent / "work" / "data_clean.csv",
        Path.cwd() / "data_clean(1).csv",
        base / "data_clean(1).csv",
    ]
    path = args.data if args.data else next((p for p in choices if p.is_file()), choices[0])
    data = pd.read_csv(path, low_memory=False)
    data["iso_country"] = data.iso_country.astype(int)
    items = ["jobs", "healthcare", "old_age", "unemployed", "income_diff", "housing"]
    answers = data[items]
    support = answers.gt(0.5).where(answers.notna()).astype(float)
    data["support_index"] = support.mean(axis=1, skipna=False)
    frame = data.loc[data.year.isin([1996, 2006, 2016])].assign(x=lambda d: d.migstock_un)
    controls = "age + educ + female + employed"
    frame = frame.dropna(subset=["support_index", "age", "educ", "employed", "female", "iso_country", "x", "year"])
    outcome, design = patsy.dmatrices(
        f"support_index ~ x + {controls} + C(iso_country) + C(year)", frame,
        return_type="dataframe",
    )
    matrix = np.ascontiguousarray(design.to_numpy())
    scaled = matrix / np.maximum(np.linalg.norm(matrix, axis=0), 1)
    _, triangular, pivots = qr(scaled.T @ scaled, pivoting=True)
    rank = np.count_nonzero(np.abs(triangular.diagonal()) > 1e-10)
    keep = np.sort(pivots[:rank])
    matrix = np.ascontiguousarray(matrix[:, keep])
    country = frame.loc[design.index, "iso_country"]
    model = sm.WLS(outcome.to_numpy().ravel(), matrix, weights=np.ones(len(frame))).fit(
        cov_type="cluster", cov_kwds={"groups": country}, use_t=True,
    )
    contrast = np.zeros(len(keep))
    contrast[design.columns[keep].get_loc("x")] = 1
    inference = model.t_test(contrast)
    ame = float(np.asarray(inference.effect).item())
    se = float(np.asarray(inference.sd).item())
    pvalue = float(np.asarray(inference.pvalue).item())
    lo, hi = ame + np.asarray(inference.conf_int()).ravel() - ame
    country_years = frame.cntry_wave.nunique()
    notes = (
        f"95% CI [{lo:.12g}, {hi:.12g}]; country clustered; sample=all; "
        "years=1996,2006,2016; term=x; weighting=respondents; "
        f"country-years={country_years}; +1 percentage point foreign-born share"
    )
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["model_id", "ame", "ame_se", "ame_pvalue", "dep_var",
                     "immigration_measure", "model_type", "countries", "waves",
                     "controls", "n_obs", "notes"])
    writer.writerow(["final", ame, se, pvalue, "support_index", "migstock_un", "ols; tw",
                     country.nunique(), frame.year.nunique(), controls, len(frame), notes])


if __name__ == "__main__":
    main()

