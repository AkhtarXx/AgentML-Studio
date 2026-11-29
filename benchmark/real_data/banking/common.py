"""Shared bootstrap for real-banking-agent scripts.

Adds the repo root to sys.path so `benchmark.real_data.runner` and
`services.*` imports resolve no matter where the script is invoked from.
Run scripts from the repo root:  python benchmark\real_data\banking\01_probe.py
"""
import os
import sys

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
BANKING_DIR = os.path.join(REPO_ROOT, "benchmark", "real_data", "banking")
DATA_DIR = os.path.join(BANKING_DIR, "data")
RESULTS_DIR = os.path.join(BANKING_DIR, "results")

if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)


def ensure_imports():
    """Import the shared runner and return the module."""
    from benchmark.real_data import runner

    return runner


GERMAN_SCHEMA = (
    "checking_status,duration_months,credit_history,purpose,credit_amount,"
    "savings_status,employment_since,installment_rate,personal_status_sex,"
    "other_debtors,present_residence_since,property_magnitude,age_years,"
    "other_payment_plans,housing,existing_credits,job,num_dependents,"
    "own_telephone,foreign_worker,class"
)
