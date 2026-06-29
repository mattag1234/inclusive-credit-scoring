#!/usr/bin/env bash
# ----------------------------------------------------------------------
# Data acquisition for the inclusive-credit-scoring project.
# Run on the JupyterHub box where the Kaggle CLI is already authenticated.
#
# Prereqs (you've confirmed Kaggle CLI works):
#   pip install kaggle
#   ~/.kaggle/kaggle.json present with 0600 perms
# ----------------------------------------------------------------------
set -euo pipefail

DATA_DIR="${1:-./data}"
mkdir -p "$DATA_DIR/lendingclub" "$DATA_DIR/homecredit"

echo ">>> Primary dataset: LendingClub (accepted + rejected, 2007-2018)"
# wordsforthewise mirror carries BOTH accepted and rejected files,
# and the accepted file includes the FICO ranges we need for the
# 'traditional baseline' model.
kaggle datasets download -d wordsforthewise/lending-club \
  -p "$DATA_DIR/lendingclub" --unzip

echo ">>> Validation dataset: Home Credit Default Risk"
# Competition data: real default labels (TARGET), application + bureau +
# alternative-ish signals. Requires having joined/accepted the comp rules once.
kaggle competitions download -c home-credit-default-risk \
  -p "$DATA_DIR/homecredit"
# competition downloads come zipped; unzip explicitly
( cd "$DATA_DIR/homecredit" && unzip -o "*.zip" >/dev/null 2>&1 || true )

echo ">>> Done. Contents:"
find "$DATA_DIR" -maxdepth 2 -name '*.csv' -printf '  %p (%k KB)\n'

# Notes:
# - If the Home Credit line 403s, open the competition page once in a
#   browser and click 'Join Competition' / accept rules, then re-run.
#   That is the usual cause, NOT a token problem.
# - LendingClub file is large (~600MB unzipped accepted). On the RTX 6000
#   box that's fine; just don't load the full thing into a laptop.