"""
02_lendingclub_prep.py
----------------------------------------------------------------------
Load LendingClub accepted loans, build a clean binary default label, and
split features into the BASELINE (traditional) and NON-TRADITIONAL blocks
for the Demo-vs-Full comparison.

Design notes are inline because the *choices* here matter more than the code.
"""

import numpy as np
import pandas as pd

ACCEPTED = "./data/lendingclub/accepted_2007_to_2018Q4.csv"  # adjust if filename differs

# ----------------------------------------------------------------------
# 1. LOAD
# The file is wide (~150 cols) and large. Read only what we need to keep
# memory sane and to avoid accidentally pulling LEAKAGE columns (fields
# that are only known AFTER the loan performs, e.g. total_pymnt, recoveries,
# last_pymnt_d). Leakage is the #1 way LendingClub models get fake-good AUC.
# ----------------------------------------------------------------------
USECOLS = [
    # --- label source ---
    "loan_status",
    # --- BASELINE / traditional (known at origination) ---
    "fico_range_low", "fico_range_high",
    "dti", "annual_inc", "loan_amnt", "term", "int_rate", "installment",
    "emp_length", "home_ownership", "verification_status",
    # --- NON-TRADITIONAL block (also known at origination) --- experimental parameters, these can be interchanged to find the best model parameters
    "purpose", "addr_state", "open_acc", "revol_util", "revol_bal",
    "mort_acc", "pub_rec", "earliest_cr_line", "total_acc",
    "application_type",
]

df = pd.read_csv(ACCEPTED, usecols=lambda c: c in USECOLS, low_memory=False)

# ----------------------------------------------------------------------
# 2. LABEL
# Keep only loans whose outcome is actually RESOLVED. 'Current' loans have
# no final outcome -> dropping them avoids label noise.
#   default = 1 : Charged Off / Default / Late (31-120) / Does not meet... Charged Off
#   default = 0 : Fully Paid
# ----------------------------------------------------------------------
bad = {
    "Charged Off", "Default",
    "Late (31-120 days)",
    "Does not meet the credit policy. Status:Charged Off",
}
good = {
    "Fully Paid",
    "Does not meet the credit policy. Status:Fully Paid",
}
df = df[df["loan_status"].isin(bad | good)].copy()
df["default"] = df["loan_status"].isin(bad).astype(int)
df = df.drop(columns=["loan_status"])

# ----------------------------------------------------------------------
# 3. LIGHT CLEANING
# ----------------------------------------------------------------------
# FICO: collapse the low/high range into a single midpoint score.
df["fico"] = (df["fico_range_low"] + df["fico_range_high"]) / 2
df = df.drop(columns=["fico_range_low", "fico_range_high"])

# term -> integer months
df["term"] = df["term"].str.extract(r"(\d+)").astype(float)

# emp_length -> numeric years ('< 1 year' -> 0, '10+ years' -> 10)
def _emp(x):
    if pd.isna(x): return np.nan
    if "<" in x: return 0.0
    return float("".join(ch for ch in x if ch.isdigit()) or np.nan)
df["emp_length"] = df["emp_length"].map(_emp)

# credit history length (years) from earliest_cr_line -- a thin-file proxy.
# This is a NON-TRADITIONAL-block feature: history *length* rather than score.
df["earliest_cr_line"] = pd.to_datetime(df["earliest_cr_line"],
                                         format="%b-%Y", errors="coerce")
df["credit_hist_years"] = (pd.Timestamp("2019-01-01")
                           - df["earliest_cr_line"]).dt.days / 365.25
df = df.drop(columns=["earliest_cr_line"])

# revol_util comes as a string with '%'
if df["revol_util"].dtype == object:
    df["revol_util"] = (df["revol_util"].str.rstrip("%").astype(float))

# income-to-loan ratio: a cheap, interpretable affordability signal.
df["inc_to_loan"] = df["annual_inc"] / df["loan_amnt"].clip(lower=1)

# ----------------------------------------------------------------------
# 4. FEATURE BLOCKS  (this is the experimental contrast)
# ----------------------------------------------------------------------
BASELINE = [
    "fico", "dti", "annual_inc", "loan_amnt", "term",
    "emp_length", "home_ownership", "verification_status",
]
NON_TRADITIONAL = [
    "purpose", "addr_state", "open_acc", "revol_util", "revol_bal",
    "mort_acc", "pub_rec", "total_acc", "application_type",
    "credit_hist_years", "inc_to_loan",
]
# NOTE on int_rate/installment: these are LendingClub's OWN pricing of risk,
# i.e. partly an output of a prior credit model. Including them leaks the
# incumbent model's opinion. Keep them OUT of both blocks for the clean
# comparison; you can run a sensitivity test with them later.

# ----------------------------------------------------------------------
# 5. FAIRNESS-AUDIT COLUMNS (NOT model features)
# addr_state is kept available for disparate-impact measurement. Geography
# is a redlining-proxy risk; we MEASURE across it, we don't naively let the
# model lean on it. Decide consciously whether addr_state stays in
# NON_TRADITIONAL or moves to audit-only -- run it both ways and report.
# ---------------------------------------------------------------------
AUDIT_COLS = ["addr_state"]

print(f"Resolved loans: {len(df):,}")
print(f"Default rate:   {df['default'].mean():.3%}")
print(f"Baseline features:        {len(BASELINE)}")
print(f"Non-traditional features: {len(NON_TRADITIONAL)}")

df.to_parquet("./data/lendingclub_clean.parquet", index=False)
print("Saved -> ./data/lendingclub_clean.parquet")