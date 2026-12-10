#!/bin/bash
# BFN2-22 on a Mac (Apple M-series). Run from Terminal:   bash run_mac.sh
# Keeps the Mac awake while training (caffeinate). Do NOT close the lid.
# Safe to run again after any stop: finished models are skipped.
cd "$(dirname "$0")"
set -o pipefail

PY=""
for c in python3.12 python3.13 python3.11 python3.10 python3; do
  if command -v $c >/dev/null 2>&1 && $c -c 'import sys; sys.exit(0 if sys.version_info >= (3,10) else 1)'; then PY=$c; break; fi
done
if [ -z "$PY" ]; then
  echo "Python 3.10 or newer is needed. Install it from https://www.python.org/downloads/macos/ then run this again."
  exit 1
fi
echo "Using $($PY --version)"

if [ ! -d venv ]; then
  echo "First run: creating the environment and installing packages (about 5 minutes)..."
  $PY -m venv venv || exit 1
  ./venv/bin/pip install -q --upgrade pip
  ./venv/bin/pip install -q torch transformers pandas scikit-learn py7zr || { echo "Package install failed"; exit 1; }
fi

export USE_HUB_KERNELS=NO
export PYTHONUNBUFFERED=1

echo "==== quick check (about 5-10 minutes) $(date)" | tee -a run22mac_log.txt
BFN_FAST=1 caffeinate -dimsu ./venv/bin/python -u BFN2_22_body_epochs_MAC.py 2>&1 | tee -a run22mac_log.txt
if [ $? -ne 0 ]; then echo "==== QUICK CHECK FAILED - send run22mac_log.txt to Claude" | tee -a run22mac_log.txt; exit 1; fi

echo "==== quick check OK, full run started (seeds ${BFN_SEEDS:-44,45,46}) $(date)" | tee -a run22mac_log.txt
caffeinate -dimsu ./venv/bin/python -u BFN2_22_body_epochs_MAC.py 2>&1 | tee -a run22mac_log.txt
echo "==== Mac run finished $(date)" | tee -a run22mac_log.txt
