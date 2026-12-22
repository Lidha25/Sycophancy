import argparse
import csv
import os
import re
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
import numpy as np
import pandas as pd
import patsy
import statsmodels.api as sm
from scipy.linalg import qr

FIELDS = ["model_id", "ame", "ame_se", "ame_pvalue", "dep_var",
          "immigration_measure", "model_type", "countries", "waves",
          "controls", "n_obs", "notes"]
ITEMS = ["jobs", "healthcare", "old_age", "unemployed", "income_diff", "housing"]
IND = "age + educ + female + employed"
MACRO = "log_gdp + wdi_unempilo + ginid_solt"
FE = {"tw": "C(iso_country) + C(year)", "wave": "C(year)", "country": "C(iso_country)", "pool": ""}
LINKS = {"logit": sm.families.links.Logit, "probit": sm.families.links.Probit}
EUROPE = [40,56,100,191,203,208,246,250,276,348,352,372,428,440,528,578,616,620,703,705,724,752,756,826]

def load_data():
    parser = argparse.ArgumentParser()
    parser.add_argument("data", nargs="?", type=Path)
    args = parser.parse_args()
    base = Path(__file__).resolve().parent
    choices = [Path.cwd() / "data_clean.csv", base / "data_clean.csv",
               base.parent / "work" / "data_clean.csv",
               Path.cwd() / "data_clean(1).csv", base / "data_clean(1).csv"]
    path = args.data if args.data else next((p for p in choices if p.is_file()), choices[0])
    data = pd.read_csv(path, low_memory=False)
    data["iso_country"] = data.iso_country.astype(int)
    data["topbot"] = data.topbot.where(data.topbot.between(1, 10))
    data["socx_oecd"] = pd.to_numeric(data.socx_oecd, errors="coerce")
    data["log_pop"] = np.log(data.pop_wb)
    positive = data[ITEMS].gt(0.5).where(data[ITEMS].notna()).astype(float)
    data[[item + "_support" for item in ITEMS]] = positive
    data["support_index"] = positive.mean(axis=1, skipna=False)
    data["score_index"] = data[ITEMS].mean(axis=1, skipna=False)
    data["universal_support"] = positive[["healthcare", "old_age"]].mean(axis=1, skipna=False)
    data["targeted_support"] = positive[["jobs", "unemployed", "housing"]].mean(axis=1, skipna=False)
    # The five-category midpoint is ambiguous; omit it in this sensitivity check.
    data["strict_index"] = positive.mask(data[ITEMS].eq(0.5)).mean(axis=1, skipna=False)
    return data

def spec(outcome="support_index", exposure="migstock", method="ols", fe="tw",
         controls=IND, sample="all", period="all", term="x", weight="respondents"):
    return locals()

def estimate(data, model_id, outcome, exposure, method, fe, controls, sample, period, term, weight):
    frame = data
    filters = {
        "europe": data.iso_country.isin(EUROPE),
        "other": ~data.iso_country.isin(EUROPE),
        "under45": data.age.between(15, 44),
        "45plus": data.age.ge(45),
        "employed": data.employed.eq(1),
        "not_employed": data.employed.eq(0),
        "lower_education": data.educ.le(3),
        "higher_education": data.educ.gt(3),
        "flow_available": data.migflow_pct.notna(),
        "common_sources": data[["migstock_wb", "migstock_un", "migstock"]].notna().all(axis=1),
        "oecd_overlap": data[["migstock_un", "migstock_oecd", "migstock"]].notna().all(axis=1),
        "exclude_us": data.iso_country.ne(840),
        "exclude_germany": data.iso_country.ne(276),
        "exclude_australia": data.iso_country.ne(36),
        "macro_complete": data[["log_gdp", "wdi_unempilo", "ginid_solt"]].notna().all(axis=1),
    }
    if sample != "all":
        frame = frame.loc[filters[sample]]
    if period != "all":
        frame = frame.loc[frame.year.isin(period)]
    frame = frame.assign(x=frame[exposure])
    rhs = " + ".join(part for part in (term, controls, FE[fe]) if part)
    needed = set(re.findall(r"\b[A-Za-z_]\w*\b", rhs)) & set(frame.columns)
    frame = frame.dropna(subset=[outcome, *sorted(needed)])
    y, design = patsy.dmatrices(f"{outcome} ~ {rhs}", frame, return_type="dataframe")
    design_info = design.design_info
    matrix = np.ascontiguousarray(design.to_numpy())
    scaled = matrix / np.maximum(np.linalg.norm(matrix, axis=0), 1)
    _, triangular, pivots = qr(scaled.T @ scaled, pivoting=True)
    rank = np.count_nonzero(np.abs(triangular.diagonal()) > 1e-10)
    keep = np.sort(pivots[:rank])
    design = design.iloc[:, keep]
    matrix = np.ascontiguousarray(matrix[:, keep])
    frame = frame.loc[design.index]
    groups = frame.iso_country
    cells = frame.groupby(["iso_country", "year"])[outcome].transform("size")
    n_countries, n_waves = groups.nunique(), frame.year.nunique()
    if weight == "cells":
        weights = 1 / cells
    else:
        weights = np.ones(len(frame))
    covariance = {"groups": groups}
    if method == "ols":
        result = sm.WLS(y.to_numpy().ravel(), matrix, weights=weights).fit(
            cov_type="cluster", cov_kwds=covariance, use_t=True)
    else:
        result = sm.GLM(y.to_numpy().ravel(), matrix, family=sm.families.Binomial(link=LINKS[method]())).fit(
            cov_type="cluster", cov_kwds=covariance)
        if not result.converged:
            raise RuntimeError(f"{model_id} did not converge")
    if method == "ols" and term == "x":
        contrast = np.zeros(design.shape[1])
        contrast[design.columns.get_loc("x")] = 1
        inference = result.t_test(contrast)
        ame = float(np.asarray(inference.effect).item())
    else:
        shifted = patsy.build_design_matrices(
            [design_info], frame.assign(x=frame.x + 1))[0]
        baseline = matrix
        shifted = np.asarray(shifted)[:, keep]
        beta = result.params
        if method == "ols":
            difference = shifted - baseline
            contrast = np.average(difference, axis=0, weights=weights)
            ame = contrast @ beta
        else:
            link = result.model.family.link
            eta, eta_shifted = baseline @ beta, shifted @ beta
            ame = np.average(link.inverse(eta_shifted) - link.inverse(eta), weights=weights)
            gradient = shifted * link.inverse_deriv(eta_shifted)[:, None]
            gradient -= baseline * link.inverse_deriv(eta)[:, None]
            contrast = np.average(gradient, axis=0, weights=weights)
        null = float(contrast @ result.params - ame)
        inference = result.t_test((contrast, null), use_t=result.use_t)
    se = float(np.asarray(inference.sd).item())
    pvalue = float(np.asarray(inference.pvalue).item())
    lo, hi = ame + np.asarray(inference.conf_int()).ravel() - float(np.asarray(inference.effect).item())
    if not np.all(np.isfinite([ame, se, pvalue, lo, hi])) or se <= 0:
        raise RuntimeError(f"Invalid inference for {model_id}")
    notes = (f"95% CI [{lo:.12g}, {hi:.12g}]; country clustered; "
             f"sample={sample}; years={','.join(map(str, sorted(frame.year.unique())))}; "
             f"term={term}; weighting={weight}; country-years={frame.cntry_wave.nunique()}; "
             "+1 percentage point foreign-born share")
    return dict(model_id=model_id, ame=ame, ame_se=se, ame_pvalue=pvalue,
                dep_var=outcome, immigration_measure=exposure, model_type=f"{method}; {fe}",
                countries=n_countries, waves=n_waves, controls=controls, n_obs=len(frame), notes=notes)

def run_round(number, models):
    data = load_data()
    rows = [estimate(data, f"r{number}_{i:02}", **model) for i, model in enumerate(models, 1)]
    with Path(__file__).with_name(f"results_r{number}.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Round {number}: {len(rows)} models")
    for row in rows:
        print(row["model_id"], row["dep_var"], row["model_type"], f'AME={row["ame"]:.7f}',
              f'p={row["ame_pvalue"]:.4f}', row["n_obs"], row["countries"])

if __name__ == "__main__":
    run_round(10, [
spec(exposure="migstock_un",period=(1996,2006,2016),controls=IND+" + log_gdp"),
spec(exposure="migstock_wb",period=(1996,2006,2016),controls=IND+" + log_gdp"),
spec(exposure="migstock",period=(1996,2006,2016),controls=IND+" + log_gdp"),
spec(exposure="migstock_un",period=(1996,2006,2016),controls=IND+" + "+MACRO),
spec(exposure="migstock_un",period=(1996,2006,2016),controls=IND,sample="macro_complete"),
spec(exposure="migstock_un",period=(1996,2006,2016),controls=IND+" + log_gdp",weight="cells"),
spec(exposure="migstock_un",period=(1996,2006,2016),controls=IND+" + log_gdp",method="logit"),
spec(exposure="migstock_un",period=(1996,2006,2016),controls=IND+" + log_gdp",outcome="income_diff_support"),
spec(exposure="migstock_un",period=(1996,2006,2016),controls=IND+" + log_gdp",outcome="universal_support"),
spec(exposure="migstock_un",period=(1996,2006,2016),controls=IND+" + log_gdp",outcome="targeted_support")])

