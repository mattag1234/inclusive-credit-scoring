"""
02_lendingclub_prep.py
----------------------------------------------------------------------
LendingClub prep -- the US CONTRAST dataset (see CLAUDE.md).

Loads accepted loans, builds a binary default label from resolved loans,
splits columns by DATA SOURCE (bureau vs application), runs the
underwriting-screen checks, and saves a parquet + a JSON feature config
that 03_pipeline.py reads.

Design notes are inline because the *choices* here matter more than the code.
"""

from pathlib import Path
import json

import numpy as np
import pandas as pd

# ----------------------------------------------------------------------
# 0. CONFIG
# Paths are anchored to this file, not the working directory, so the
# script runs the same from anywhere on the JupyterHub box.
# ----------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data/lendingclub/accepted_2007_to_2018Q4.csv.gz"  # confirm with `find` on the server
OUT_DIR = ROOT / "data/processed"

# Sensitivity switch for the one debatable label call (Section 2).
LATE_AS_DEFAULT = True


# ----------------------------------------------------------------------
# 1. LOAD
# The file is wide (~150 cols) and large. Read only what we need to keep
# memory sane and to avoid accidentally pulling LEAKAGE columns (fields
# that are only known AFTER the loan performs, e.g. total_pymnt, recoveries,
# last_pymnt_d). Leakage is the #1 way LendingClub models get fake-good AUC.
# ----------------------------------------------------------------------
# --- META: loan identifiers, dates, and status ----------------------
META = ["id", "loan_status", "issue_d"]

# --- APPLICATION: the borrower-supplied application fields ----------
APPLICATION = ["loan_amnt", "term", "annual_inc", "emp_length", "emp_title",
                "home_ownership", "verification_status", "purpose", "addr_state", "application_type"]

# --- BUREAU: the credit bureau snapshot at origination ----------------------
BUREAU = ["fico_range_low", "fico_range_high", "dti", "revol_util", "revol_bal",
               "open_acc", "pub_rec", "total_acc", "mort_acc", "delinq_2yrs", "earliest_cr_line", "inq_last_6mths"]

# --- SENSITIVITY: Incumbent models, known at the origination of the loan, excluded from the clean arms ----------------------
SENSITIVITY = ["int_rate", "installment"]

# --- COMBINE ALL RELEVANT COLUMNS ----------------------
USECOLS = META + APPLICATION + BUREAU + SENSITIVITY


def load():
    return pd.read_csv(RAW, usecols=USECOLS, low_memory=False)


# ----------------------------------------------------------------------
# 2. LABEL
# Keep only loans whose outcome is actually RESOLVED. 'Current' loans have
# no final outcome -> dropping them avoids label noise.
#   default = 1 : Charged Off / Default) / Does not meet... Charged Off / Late (31-120 days) -> default only if LATE_AS_DEFAULT
#   default = 0 : Fully Paid
# ----------------------------------------------------------------------
def make_label(df, late_as_default):

    bad = {
        "Charged Off", "Default",
        "Does not meet the credit policy. Status:Charged Off",
    }
    good = {
        "Fully Paid",
        "Does not meet the credit policy. Status:Fully Paid",
    }
    if late_as_default:
        bad.add("Late (31-120 days)")

    print(df["loan_status"].value_counts(dropna=False))
    df = df[df["loan_status"].isin(bad | good)].copy()

    df["legacy_policy"] = df["loan_status"].str.startswith("Does not meet").astype(int) # keep a flag for the legacy policy loans, which are a different risk profile

    df["default"] = df["loan_status"].isin(bad).astype(int)
    df = df.drop(columns=["loan_status"])
    return df


# ----------------------------------------------------------------------
# 3. LIGHT CLEANING
# No imputation / clipping / scaling here -- anything that learns from
# other rows belongs inside the CV Pipeline in 03.
# ----------------------------------------------------------------------
def _emp(x):
    # emp_length -> numeric years ('< 1 year' -> 0, '10+ years' -> 10)
    if pd.isna(x): return np.nan
    if "<" in x: return 0.0
    return float("".join(ch for ch in x if ch.isdigit()) or np.nan)


def clean(df):
    # Drop non-individual applications. Joint apps report per-person income/DTI that misstate household finances.
    # Keep only the individual applications for a clean comparison.
    print(f"Dropping {df.shape[0] - df[df['application_type'] == 'Individual'].shape[0]} rows where application_type is not 'Individual'")
    df = df[df["application_type"] == "Individual"].copy()
    df = df.drop(columns=["application_type"])


    # FICO: collapse the low/high range into a single midpoint score.
    df["fico"] = (df["fico_range_low"] + df["fico_range_high"]) / 2
    df = df.drop(columns=["fico_range_low", "fico_range_high"])

    # term -> integer months
    df["term"] = df["term"].str.extract(r"(\d+)").astype(float)

    df["emp_length"] = df["emp_length"].map(_emp)

    # credit history length (years) from earliest_cr_line -- a thin-file proxy.

    # earliest_cr_line is a string like "Jan-1985" -- convert to datetime first.

    for col in ["issue_d", "earliest_cr_line"]:
        df[col] = pd.to_datetime(df[col], format="%b-%Y")
    df["credit_hist_years"] = (df["issue_d"] - df["earliest_cr_line"]).dt.days / 365.25
    df = df.drop(columns=["earliest_cr_line"])

    # Check for negative credit history years, which would indicate data issues.

    print(f"Credit History Years < 0: {(df['credit_hist_years'] < 0).sum()} rows.")

    # revol_util comes as a string with '%'
    if df["revol_util"].dtype == object:
        df["revol_util"] = (df["revol_util"].str.rstrip("%").astype(float))

    # income-to-loan ratio: a cheap, interpretable affordability signal.
    df["inc_to_loan"] = df["annual_inc"] / df["loan_amnt"].clip(lower=1)

    # clean emp_title -- lower, strip, collapse whitespace using regex.
    df["emp_title"] = (df["emp_title"].str.lower().str.strip().str.replace(r"\s+", " " , regex=True))

    print(f"emp_title unique values: {df['emp_title'].nunique():,}")
    print(df["emp_title"].value_counts().head(30))

    # Rename the SENSITIVITY cols
    df = df.rename(columns={c: f"sens_{c}" for c in SENSITIVITY})


    return df


# ----------------------------------------------------------------------
# 4. FEATURE BLOCKS  (this is the experimental contrast)
# ----------------------------------------------------------------------
# TODO (Section 4): replace with CORE + ARMS dict split by data source.
CORE = ["loan_amnt", "term", "annual_inc", "emp_length", "inc_to_loan"]

BUREAU_FEATURES = ["fico", "dti", "revol_util", "revol_bal",
                   "open_acc", "pub_rec", "total_acc", "delinq_2yrs""mort_acc", "credit_hist_years",]
# NOTE on int_rate/installment: these are LendingClub's OWN pricing of risk,
# i.e. partly an output of a prior credit model. Including them leaks the
# incumbent model's opinion. Keep them OUT of both blocks for the clean
# comparison; you can run a sensitivity test with them later.

# FAIRNESS-AUDIT COLUMNS (NOT model features)
# addr_state is kept available for disparate-impact measurement. Geography
# is a redlining-proxy risk; we MEASURE across it, we don't naively let the
# model lean on it. Run with and without it and report.
AUDIT_COLS = ["addr_state"]
/

# ----------------------------------------------------------------------
# 5. SCREEN CHECKS + ASSERTS
# ----------------------------------------------------------------------
def screen_checks(df):
    # TODO (Section 5): id uniqueness, leakage assert, FICO / history
    # minimums by legacy_policy, thin-file bucket table.
    print(f"Resolved loans: {len(df):,}")
    print(f"Default rate:   {df['default'].mean():.3%}")
    print(f"Baseline features:        {len(BASELINE)}")
    print(f"Non-traditional features: {len(NON_TRADITIONAL)}")


# ----------------------------------------------------------------------
# 6. SAVE
# ----------------------------------------------------------------------
def save(df, late_as_default):
    # TODO (Section 6): mkdir OUT_DIR, put the late flag in the filename,
    # and write ARMS + meta + target to features_lendingclub.json.
    out = ROOT / "data/lendingclub_clean.parquet"
    df.to_parquet(out, index=False)
    print(f"Saved -> {out}")


def main():
    df = load()
    df = make_label(df, LATE_AS_DEFAULT)
    df = clean(df)
    screen_checks(df)
    save(df, LATE_AS_DEFAULT)


if __name__ == "__main__":
    main()
