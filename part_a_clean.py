"""Part A, Tasks 3 to 5: audit, validate and clean the raw exports, then price the imputation choice.

Run after part_a_ingest.py: python part_a_clean.py
Writes data/clean/*.csv and the audit, validation, rejection, clean-log and imputation reports in outputs/."""
import hashlib
import json
import os
import random
from collections import Counter

import pandas as pd

from mock_api import MockTicketAPI
from part_a_ingest import fetch_all
from schema_check import MISSING, SCHEMA, validate_record

RAW = "data/raw_subscribers.csv"
CLEAN = "data/clean/subscribers.csv"
IMPUTED = ["tenure_months", "monthly_charges_inr", "support_calls_30d"]
SUBSCRIBER_COLUMNS = [
    "subscriber_id", "name", "phone", "city", "plan_id", "contract", "tenure_months", "monthly_charges_inr",
    "support_calls_30d", "autopay", "signup_date", "cancellation_reason", "retention_offer_declined", "churned",
    "tenure_months_imputed", "monthly_charges_inr_imputed", "support_calls_30d_imputed", "billing_mismatch",
    "signup_date_invalid"]


def read_raw():
    return pd.read_csv(RAW, dtype=str, keep_default_na=False)


def known_plans():
    return set(pd.read_csv("data/plans.csv")["plan_id"])


# ---------------------------------------------------------------- audit and validation

def audit(raw, plans):
    """The 14 checks, measured on the untouched export."""
    missing = {c: raw[c].str.strip().isin(MISSING) for c in raw.columns}
    tenure = pd.to_numeric(raw["tenure_months"], errors="coerce")
    charges = pd.to_numeric(raw["monthly_charges_inr"], errors="coerce")
    billed = pd.to_numeric(raw["total_billed_inr"], errors="coerce")
    usable = tenure.between(1, 72) & (charges > 0)
    plan = raw["plan_id"].str.strip()
    checks = [
        ("rows", len(raw)),
        ("exact_duplicate_rows", raw.duplicated().sum()),
        ("key_duplicate_rows_after_exact", raw.drop_duplicates()["subscriber_id"].duplicated().sum()),
        ("missing_tenure_months", missing["tenure_months"].sum()),
        ("missing_monthly_charges_inr", missing["monthly_charges_inr"].sum()),
        ("missing_support_calls_30d", missing["support_calls_30d"].sum()),
        ("missing_plan_id", missing["plan_id"].sum()),
        ("contract_distinct_raw", raw["contract"].nunique()),
        ("city_distinct_raw", raw["city"].nunique()),
        ("tenure_out_of_range", (tenure.notna() & ~tenure.between(1, 72)).sum()),
        ("monthly_charges_not_positive", (charges <= 0).sum()),
        ("billing_total_mismatch", (usable & (billed != tenure * charges)).sum()),
        ("unparseable_signup_date", pd.to_datetime(raw["signup_date"], errors="coerce").isna().sum()),
        ("unknown_plan_id", (~missing["plan_id"] & ~plan.isin(plans)).sum()),
    ]
    return pd.DataFrame([(name, int(value)) for name, value in checks], columns=["check", "value"])


def validation_rows(stage, frame):
    counts, bad_rows = Counter(), 0
    for record in frame.to_dict("records"):
        problems = validate_record(record, SCHEMA)
        counts.update(problems)
        bad_rows += bool(problems)
    rows = [(stage, field, rule, n) for (field, rule), n in sorted(counts.items())]
    return rows + [(stage, "ALL", "rows_with_any_violation", bad_rows)]


# ---------------------------------------------------------------- the ten cleaning rules

def trim(df):
    """Rule i."""
    return df.apply(lambda col: col.str.strip().str.replace(r"\s+", " ", regex=True))


def mark_missing(df):
    """Rule ii: placeholders become missing, except where an empty string is a legitimate answer."""
    df = df.copy()
    for col in df.columns.drop("cancellation_reason"):
        df[col] = df[col].mask(df[col].isin(MISSING))
    return df


def standardise_text(df):
    """Rule iii."""
    df = df.copy()
    df["name"] = df["name"].str.title()
    df["phone"] = df["phone"].str.replace(r"\D", "", regex=True).str[-10:]
    df["contract"] = (df["contract"].str.lower().str.replace(" ", "-")
                      .replace({"mnth-to-month": "month-to-month"}))
    df["city"] = df["city"].str.title()
    return df


def drop_duplicates(df, log):
    """Rule iv: exact copies first, then the stale version of a repeated key."""
    exact = df.drop_duplicates(keep="first")
    # a stable sort keeps file order inside a tie, so keep="last" is "the one later in the file"
    latest = exact.sort_values("last_updated", kind="stable").drop_duplicates("subscriber_id", keep="last")
    log["exact_duplicates_dropped"] = len(df) - len(exact)
    log["stale_key_duplicates_dropped"] = len(exact) - len(latest)
    return latest.sort_index()


def reject_bad_plans(df, plans, log):
    """Rule v: without a valid plan a subscriber cannot be linked to a price or a product line."""
    missing = df["plan_id"].isna()
    unknown = ~missing & ~df["plan_id"].isin(plans)
    rejected = [("subscriber", sid, "missing_plan_id") for sid in df.loc[missing, "subscriber_id"]]
    rejected += [("subscriber", sid, "unknown_plan_id") for sid in df.loc[unknown, "subscriber_id"]]
    log["rejected_subscribers"] = len(rejected)
    return df[~missing & ~unknown].copy(), rejected


def to_numbers(df):
    """Rule vi: convert, and treat impossible values as missing."""
    df = df.copy()
    for col in IMPUTED + ["total_billed_inr", "retention_offer_declined", "churned"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["tenure_months"] = df["tenure_months"].where(df["tenure_months"].between(1, 72))
    df["monthly_charges_inr"] = df["monthly_charges_inr"].where(df["monthly_charges_inr"] > 0)
    return df


def impute(df, log):
    """Rule vii: overall median, but the plan's own median for charges. Every filled cell is flagged."""
    df = df.copy()
    for col in IMPUTED:
        df[col + "_imputed"] = df[col].isna()
        log["imputed_" + col] = int(df[col + "_imputed"].sum())
    for col in ["tenure_months", "support_calls_30d"]:
        df[col] = df[col].fillna(df[col].median())
    df["monthly_charges_inr"] = df["monthly_charges_inr"].fillna(
        df.groupby("plan_id")["monthly_charges_inr"].transform("median"))
    return df


def clean_dates(df, log):
    """Rule viii."""
    df = df.copy()
    parsed = pd.to_datetime(df["signup_date"], errors="coerce")
    df["signup_date_invalid"] = parsed.isna()
    df["signup_date"] = parsed.dt.strftime("%Y-%m-%d").fillna("")
    log["signup_date_invalid_flagged"] = int(parsed.isna().sum())
    return df


def flag_billing(df, log):
    """Rule ix: flag a total that does not add up; never change it."""
    df = df.copy()
    observed = ~df["tenure_months_imputed"] & ~df["monthly_charges_inr_imputed"]
    df["billing_mismatch"] = observed & (df["total_billed_inr"] != df["tenure_months"] * df["monthly_charges_inr"])
    log["billing_mismatch_flagged"] = int(df["billing_mismatch"].sum())
    return df


def finalise(df):
    """Rule x."""
    df = df.sort_values("subscriber_id").reset_index(drop=True)
    for col in ["tenure_months", "support_calls_30d", "retention_offer_declined", "churned"]:
        df[col] = df[col].astype(int)
    if (df["monthly_charges_inr"] % 1 == 0).all():
        df["monthly_charges_inr"] = df["monthly_charges_inr"].astype(int)
    return df[SUBSCRIBER_COLUMNS]


def clean_subscribers(raw, plans):
    log = {}
    df = standardise_text(mark_missing(trim(raw)))
    df = drop_duplicates(df, log)
    df, rejected = reject_bad_plans(df, plans, log)
    df = impute(to_numbers(df), log)
    df = flag_billing(clean_dates(df, log), log)
    return finalise(df), rejected, log


def run_cleaning(plans):
    """One full run from the raw file to the clean file. Returns the results and the file's SHA-256."""
    df, rejected, log = clean_subscribers(read_raw(), plans)
    df.to_csv(CLEAN, index=False, lineterminator="\n")
    with open(CLEAN, "rb") as f:
        return df, rejected, log, hashlib.sha256(f.read()).hexdigest()


# ---------------------------------------------------------------- the other two sources

def clean_tickets(valid_ids):
    rows, _ = fetch_all(MockTicketAPI(), sleep=lambda s: None)
    df = pd.DataFrame(rows).sort_values("ticket_id")
    df["created_at"] = pd.to_datetime(df["created_at"]).dt.strftime("%Y-%m-%dT%H:%M:%S")
    keep = df["subscriber_id"].isin(valid_ids)
    rejected = [("ticket", tid, "orphan_subscriber") for tid in df.loc[~keep, "ticket_id"]]
    return df[keep], rejected


def clean_usage(valid_ids):
    df = pd.read_csv("data/monthly_usage.csv")
    keep = df["subscriber_id"].isin(valid_ids)
    ids = df.loc[~keep, "subscriber_id"] + "|" + df.loc[~keep, "month"]
    return df[keep], [("monthly_usage", rid, "orphan_subscriber") for rid in ids]


# ---------------------------------------------------------------- the price of the imputation choice

def imputation_experiment(subs):
    """Hide 200 known charges and measure how far each strategy lands from the truth."""
    known = subs[~subs["monthly_charges_inr_imputed"]].sort_values("subscriber_id").reset_index(drop=True)
    hidden = random.Random(7).sample(range(len(known)), 200)
    truth, rest = known.loc[hidden], known.drop(index=hidden)
    charges = rest["monthly_charges_inr"]
    guesses = {
        "global_mean": charges.mean(),
        "global_median": charges.median(),
        "plan_median": truth["plan_id"].map(rest.groupby("plan_id")["monthly_charges_inr"].median()),
    }
    rows = [(name, round(float((truth["monthly_charges_inr"] - guess).abs().mean()), 2))
            for name, guess in guesses.items()]
    return pd.DataFrame(rows, columns=["strategy", "mae_inr"])


def main():
    os.makedirs("data/clean", exist_ok=True)
    os.makedirs("outputs", exist_ok=True)
    plans, raw = known_plans(), read_raw()
    audit(raw, plans).to_csv("outputs/audit_report.csv", index=False)

    _, _, _, sha1 = run_cleaning(plans)
    subs, rejected, log, sha2 = run_cleaning(plans)
    assert sha1 == sha2, "cleaning is not repeatable"

    tickets, bad_tickets = clean_tickets(set(subs["subscriber_id"]))
    usage, bad_usage = clean_usage(set(subs["subscriber_id"]))
    tickets.to_csv("data/clean/tickets.csv", index=False)
    usage.to_csv("data/clean/monthly_usage.csv", index=False)
    pd.DataFrame(rejected + bad_tickets + bad_usage, columns=["entity", "record_id", "reason"]).to_csv(
        "outputs/rejected_rows.csv", index=False)

    cleaned_as_text = pd.read_csv(CLEAN, dtype=str, keep_default_na=False)
    report = validation_rows("raw", raw) + validation_rows("clean", cleaned_as_text)
    pd.DataFrame(report, columns=["stage", "field", "rule", "violations"]).to_csv(
        "outputs/validation_report.csv", index=False)

    log.update(subscribers_out=len(subs), tickets_out=len(tickets), usage_rows_out=len(usage),
               rejected_tickets=len(bad_tickets), rejected_usage_rows=len(bad_usage),
               sha256_run1=sha1, sha256_run2=sha2)
    with open("outputs/clean_log.json", "w", encoding="utf-8") as f:
        json.dump(log, f, indent=2)
    imputation_experiment(subs).to_csv("outputs/imputation_experiment.csv", index=False)
    print("clean:", {k: v for k, v in log.items() if not k.startswith("sha256")})


if __name__ == "__main__":
    main()
