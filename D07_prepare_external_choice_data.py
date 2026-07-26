"""Prepare public non-transport choice datasets for real-data experiments.

The source data are distributed with the CRAN packages ``mlogit`` and
``bayesm``. This script downloads the package tarballs, extracts the relevant
R data files, and writes experiment-ready CSV files under ``real_data``.

The conversion dependency ``rdata`` is intentionally used only here; the main
experiment runner consumes plain CSV files and has no R dependency.
"""

from __future__ import annotations

import argparse
import os
import tarfile
import urllib.request

import numpy as np
import pandas as pd

try:
    import rdata
except ImportError as exc:  # pragma: no cover - user-facing setup guard
    raise SystemExit(
        "This preparation script requires the Python package 'rdata'. "
        "Install it with: python -m pip install rdata"
    ) from exc


MLOGIT_URL = "https://cran.r-project.org/src/contrib/mlogit_2.0-0.tar.gz"
BAYESM_URL = "https://cran.r-project.org/src/contrib/bayesm_3.1-7.tar.gz"


def safe_columns(df):
    out = df.copy()
    out.columns = [str(c).replace(".", "_") for c in out.columns]
    return out


def download(url, dest):
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    if not os.path.exists(dest):
        urllib.request.urlretrieve(url, dest)
    return dest


def extract_member(tar_path, member, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    with tarfile.open(tar_path, "r:gz") as tar:
        tar.extract(member, out_dir)
    return os.path.join(out_dir, member)


def extract_first(tar_path, candidates, out_dir):
    with tarfile.open(tar_path, "r:gz") as tar:
        names = set(tar.getnames())
    for member in candidates:
        if member in names:
            return extract_member(tar_path, member, out_dir)
    raise FileNotFoundError(f"None of {candidates} found in {tar_path}")


def load_rdata(path, object_name):
    return rdata.read_rda(path)[object_name]


def add_choice_from_labels(df, source_col, alternatives):
    out = safe_columns(df)
    source_col = source_col.replace(".", "_")
    mapping = {alt: i + 1 for i, alt in enumerate(alternatives)}
    out["CHOICE"] = out[source_col].map(mapping).astype(int)
    return out


def write_brand_choice(df, alternatives, out_path):
    """Convert wide brand-choice data with columns like price.brand."""
    out = add_choice_from_labels(df, "choice", alternatives)
    out = out.drop(columns=["choice"])
    out.to_csv(out_path, index=False)
    return out


def write_electricity(df, out_path):
    out = safe_columns(df)
    out["CHOICE"] = out["choice"].astype(int)
    out = out.drop(columns=["choice"])
    out.to_csv(out_path, index=False)
    return out


def write_margarine(obj, out_path):
    choice_price = safe_columns(obj["choicePrice"])
    demos = safe_columns(obj["demos"])
    demos["hhid"] = demos["hhid"].astype(int)
    out = choice_price.merge(demos, on="hhid", how="left")
    out["CHOICE"] = out["choice"].astype(int)
    out = out.drop(columns=["choice"])

    price_cols = [
        "PPk_Stk", "PBB_Stk", "PFl_Stk", "PHse_Stk", "PGen_Stk",
        "PImp_Stk", "PSS_Tub", "PPk_Tub", "PFl_Tub", "PHse_Tub",
    ]
    out = out.rename(columns={col: f"price_{col}" for col in price_cols})
    out.to_csv(out_path, index=False)
    return out


def write_heating(df, out_path):
    alternatives = ["gc", "gr", "ec", "er", "hp"]
    out = add_choice_from_labels(df, "depvar", alternatives)
    if "region" in out.columns:
        dummies = pd.get_dummies(out["region"], prefix="region", drop_first=True, dtype=int)
        out = pd.concat([out.drop(columns=["region"]), dummies], axis=1)
    out = out.drop(columns=["depvar"])
    out.to_csv(out_path, index=False)
    return out


def write_fishing(df, out_path):
    alternatives = ["beach", "pier", "boat", "charter"]
    out = add_choice_from_labels(df, "mode", alternatives)
    out = out.drop(columns=["mode"])
    out.to_csv(out_path, index=False)
    return out


def write_hc(df, out_path):
    alternatives = ["gcc", "ecc", "erc", "hpc", "gc", "ec", "er"]
    out = add_choice_from_labels(df, "depvar", alternatives)
    out = out.drop(columns=["depvar"])
    out.to_csv(out_path, index=False)
    return out


def write_japanese_fdi_country(df, out_path):
    """Aggregate region-level JapaneseFDI data to a country-choice table."""
    out = safe_columns(df)
    countries = sorted(out["country"].dropna().unique())
    attrs = [
        "wage", "unemp", "elig", "area", "scrate", "ctaxrate",
        "gdp", "harris", "krugman", "domind", "japind", "network",
    ]
    choice = out[["firm", "choice_c"]].drop_duplicates("firm")
    choice["CHOICE"] = choice["choice_c"].map({c: i + 1 for i, c in enumerate(countries)}).astype(int)

    wide = choice[["firm", "CHOICE"]].copy()
    grouped = out.groupby(["firm", "country"], as_index=False)[attrs].mean()
    for country in countries:
        sub = grouped[grouped["country"] == country].set_index("firm")[attrs]
        sub = sub.rename(columns={col: f"{col}_{country}" for col in attrs})
        wide = wide.merge(sub, left_on="firm", right_index=True, how="left")
    wide.to_csv(out_path, index=False)
    return wide


def write_camera(obj, out_path):
    rows = []
    feature_names = [str(x) for x in obj[0]["X"].coords["dim_1"].to_numpy()]
    for respondent_id, respondent in enumerate(obj, start=1):
        y = np.asarray(respondent["y"], dtype=int)
        X = np.asarray(respondent["X"], dtype=float)
        n_tasks = len(y)
        n_alternatives = X.shape[0] // n_tasks
        for task in range(n_tasks):
            row = {"respondent_id": respondent_id, "task": task + 1, "CHOICE": int(y[task])}
            block = X[task * n_alternatives:(task + 1) * n_alternatives, :]
            for alt in range(n_alternatives):
                for j, name in enumerate(feature_names):
                    row[f"{name}_alt{alt + 1}"] = block[alt, j]
            rows.append(row)
    out = pd.DataFrame(rows)
    out.to_csv(out_path, index=False)
    return out


def write_bank(obj, out_path):
    choice_att = safe_columns(obj["choiceAtt"])
    demos = safe_columns(obj["demo"])
    out = choice_att.merge(demos, on="id", how="left")
    out["CHOICE"] = out["choice"].astype(int) + 1
    out["zero_no"] = 0.0
    out = out.drop(columns=["choice"])
    out.to_csv(out_path, index=False)
    return out


def write_orange_juice(obj, out_path):
    yx = safe_columns(obj["yx"])
    brands = sorted(int(x) for x in yx["brand"].unique())
    rows = []
    for (store, week), group in yx.groupby(["store", "week"], sort=True):
        group = group.sort_values("brand")
        row = {"store": int(store), "week": int(week)}
        chosen_brand = int(group.loc[group["logmove"].idxmax(), "brand"])
        row["CHOICE"] = brands.index(chosen_brand) + 1
        for _, rec in group.iterrows():
            brand = int(rec["brand"])
            row[f"deal_b{brand}"] = rec["deal"]
            row[f"feat_b{brand}"] = rec["feat"]
            row[f"profit_b{brand}"] = rec["profit"]
        for brand in brands:
            row[f"price_b{brand}"] = group[f"price{brand}"].iloc[0]
        rows.append(row)
    out = pd.DataFrame(rows)
    out.to_csv(out_path, index=False)
    return out


def write_tuna(df, out_path):
    out = safe_columns(df)
    alternatives = list(range(1, 8))
    out["CHOICE"] = out[[f"MOVE{i}" for i in alternatives]].astype(float).idxmax(axis=1)
    out["CHOICE"] = out["CHOICE"].str.replace("MOVE", "", regex=False).astype(int)
    out.to_csv(out_path, index=False)
    return out


def summarize(name, df, choice_col="CHOICE"):
    return {
        "dataset": name,
        "observations": len(df),
        "alternatives": int(df[choice_col].nunique()),
        "choice_min": int(df[choice_col].min()),
        "choice_max": int(df[choice_col].max()),
    }


def run(args):
    raw_dir = os.path.join(args.out_dir, "raw")
    prepared_dir = os.path.join(args.out_dir, "prepared")
    os.makedirs(prepared_dir, exist_ok=True)

    mlogit_tar = download(MLOGIT_URL, os.path.join(raw_dir, "mlogit_2.0-0.tar.gz"))
    bayesm_tar = download(BAYESM_URL, os.path.join(raw_dir, "bayesm_3.1-7.tar.gz"))

    catsup_path = extract_member(mlogit_tar, "mlogit/data/Catsup.rda", raw_dir)
    cracker_path = extract_member(mlogit_tar, "mlogit/data/Cracker.rda", raw_dir)
    electricity_path = extract_member(mlogit_tar, "mlogit/data/Electricity.rda", raw_dir)
    heating_path = extract_member(mlogit_tar, "mlogit/data/Heating.rda", raw_dir)
    fishing_path = extract_member(mlogit_tar, "mlogit/data/Fishing.rda", raw_dir)
    hc_path = extract_member(mlogit_tar, "mlogit/data/HC.rda", raw_dir)
    japanese_fdi_path = extract_member(mlogit_tar, "mlogit/data/JapaneseFDI.rda", raw_dir)
    margarine_path = extract_member(bayesm_tar, "bayesm/data/margarine.rda", raw_dir)
    camera_path = extract_first(
        bayesm_tar, ["bayesm/data/camera.RData", "bayesm/data/camera.rda"], raw_dir
    )
    bank_path = extract_member(bayesm_tar, "bayesm/data/bank.rda", raw_dir)
    orange_juice_path = extract_member(bayesm_tar, "bayesm/data/orangeJuice.rda", raw_dir)
    tuna_path = extract_member(bayesm_tar, "bayesm/data/tuna.rda", raw_dir)

    outputs = []
    catsup = write_brand_choice(
        load_rdata(catsup_path, "Catsup"),
        ["heinz41", "heinz32", "heinz28", "hunts32"],
        os.path.join(prepared_dir, "catsup.csv"),
    )
    outputs.append(summarize("catsup", catsup))

    cracker = write_brand_choice(
        load_rdata(cracker_path, "Cracker"),
        ["sunshine", "kleebler", "nabisco", "private"],
        os.path.join(prepared_dir, "cracker.csv"),
    )
    outputs.append(summarize("cracker", cracker))

    electricity = write_electricity(
        load_rdata(electricity_path, "Electricity"),
        os.path.join(prepared_dir, "electricity.csv"),
    )
    outputs.append(summarize("electricity", electricity))

    margarine = write_margarine(
        load_rdata(margarine_path, "margarine"),
        os.path.join(prepared_dir, "margarine.csv"),
    )
    outputs.append(summarize("margarine", margarine))

    heating = write_heating(
        load_rdata(heating_path, "Heating"),
        os.path.join(prepared_dir, "heating.csv"),
    )
    outputs.append(summarize("heating", heating))

    fishing = write_fishing(
        load_rdata(fishing_path, "Fishing"),
        os.path.join(prepared_dir, "fishing.csv"),
    )
    outputs.append(summarize("fishing", fishing))

    hc = write_hc(
        load_rdata(hc_path, "HC"),
        os.path.join(prepared_dir, "hc.csv"),
    )
    outputs.append(summarize("hc", hc))

    japanese_fdi_country = write_japanese_fdi_country(
        load_rdata(japanese_fdi_path, "JapaneseFDI"),
        os.path.join(prepared_dir, "japanese_fdi_country.csv"),
    )
    outputs.append(summarize("japanese_fdi_country", japanese_fdi_country))

    camera = write_camera(
        load_rdata(camera_path, "camera"),
        os.path.join(prepared_dir, "camera.csv"),
    )
    outputs.append(summarize("camera", camera))

    bank = write_bank(
        load_rdata(bank_path, "bank"),
        os.path.join(prepared_dir, "bank.csv"),
    )
    outputs.append(summarize("bank", bank))

    orange_juice = write_orange_juice(
        load_rdata(orange_juice_path, "orangeJuice"),
        os.path.join(prepared_dir, "orange_juice.csv"),
    )
    outputs.append(summarize("orange_juice", orange_juice))

    tuna = write_tuna(
        load_rdata(tuna_path, "tuna"),
        os.path.join(prepared_dir, "tuna.csv"),
    )
    outputs.append(summarize("tuna", tuna))

    summary = pd.DataFrame(outputs)
    summary_path = os.path.join(args.out_dir, "external_choice_data_summary.csv")
    summary.to_csv(summary_path, index=False)
    print(summary.to_string(index=False))
    print(f"summary -> {summary_path}")
    print(f"prepared csvs -> {prepared_dir}")


def parse_args():
    parser = argparse.ArgumentParser(description="Prepare public non-transport choice datasets.")
    parser.add_argument("--out-dir", default="real_data/external_choice")
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
