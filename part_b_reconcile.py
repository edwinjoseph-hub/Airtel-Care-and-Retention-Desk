"""Part B, Task 6: recompute SQL answers in pandas and DuckDB and check that the engines agree.

Why the comparison allows 0.01: SQL ROUND sends an exact half away from zero while pandas rounds it to the
even digit, so the two engines can differ by 0.01 on an exact half (S1861 in q08: -15.63 against -15.62).
The extra 1e-9 absorbs floating-point error, because abs(-15.63 - -15.62) is 0.010000000000001563.

Run after run_queries.py: python part_b_reconcile.py"""
import re
import shutil
import sqlite3
import time

import duckdb
import numpy as np
import pandas as pd

TOLERANCE = 0.01 + 1e-9


def named_query(name):
    """Read one query from queries.sql so that no SQL is copied by hand."""
    with open("queries.sql", encoding="utf-8") as f:
        parts = re.split(r"^-- name: (\w+)\s*$", f.read(), flags=re.M)
    return dict(zip(parts[1::2], parts[2::2]))[name].strip().rstrip(";")


# ---------------------------------------------------------------- pandas versions

def pd_q02(plans, subs, tickets, usage):
    g = plans.merge(subs, on="plan_id").groupby("plan_id")
    return pd.DataFrame({"subscribers": g.size(), "avg_charges_inr": g["monthly_charges_inr"].mean().round(2),
                         "churn_rate_pct": (100 * g["churned"].mean()).round(2)}).reset_index()


def pd_q03(plans, subs, tickets, usage):
    joined = plans.merge(subs[["plan_id", "subscriber_id"]], on="plan_id", how="left")
    return joined.groupby(["plan_id", "plan_name"])["subscriber_id"].count().rename("subscribers").reset_index()


def pd_q05(plans, subs, tickets, usage):
    billing = set(tickets.loc[tickets["category"] == "billing", "subscriber_id"])
    router = set(tickets.loc[tickets["category"] == "router", "subscriber_id"])
    return pd.DataFrame([{"n_union_all": len(billing) + len(router), "n_union": len(billing | router),
                          "n_intersect": len(billing & router), "n_billing_only": len(billing - router)}])


def pd_q07(plans, subs, tickets, usage):
    df = subs[["city", "subscriber_id", "monthly_charges_inr"]].sort_values(
        ["city", "monthly_charges_inr", "subscriber_id"], ascending=[True, False, True])
    charges = df.groupby("city")["monthly_charges_inr"]
    df = df.assign(row_num=df.groupby("city").cumcount() + 1,
                   rnk=charges.rank(method="min", ascending=False).astype(int),
                   dense_rnk=charges.rank(method="dense", ascending=False).astype(int),
                   city_avg_charges_inr=charges.transform("mean").round(2))
    return df[df["row_num"] <= 3].reset_index(drop=True)


def pd_q08(plans, subs, tickets, usage):
    df = usage.sort_values(["subscriber_id", "month"])
    by_subscriber = df.groupby("subscriber_id")["data_gb"]
    previous = by_subscriber.shift(1)
    average = by_subscriber.rolling(3, min_periods=1).mean().reset_index(level=0, drop=True)
    df = df.assign(usage_oct_gb=df["data_gb"], usage_sep_gb=previous,
                   usage_change_pct=(100 * (df["data_gb"] - previous) / previous).round(2),
                   usage_3m_avg_gb=average.round(2))
    columns = ["subscriber_id", "usage_oct_gb", "usage_sep_gb", "usage_change_pct", "usage_3m_avg_gb"]
    return df.loc[df["month"] == "2026-10", columns].reset_index(drop=True)


PANDAS = {"q02_plan_summary": pd_q02, "q03_plan_leftjoin": pd_q03, "q05_set_operations": pd_q05,
          "q07_top_per_city": pd_q07, "q08_usage_trend": pd_q08}


# ---------------------------------------------------------------- comparison

def same(a, b):
    """Equal shape, equal text, and numbers within the tolerance, row by row."""
    if list(a.columns) != list(b.columns) or len(a) != len(b):
        return False
    for col in a.columns:
        if pd.api.types.is_numeric_dtype(a[col]):
            if not np.isclose(a[col].astype(float), b[col].astype(float), atol=TOLERANCE, rtol=0).all():
                return False
        elif list(a[col]) != list(b[col]):
            return False
    return True


def timed(function, repeats=5):
    """Best of a few runs, so that one slow start does not decide the comparison."""
    best = float("inf")
    for _ in range(repeats):
        start = time.perf_counter()
        result = function()
        best = min(best, time.perf_counter() - start)
    return result, best


def main():
    con = sqlite3.connect("data/care.db")
    con.execute("PRAGMA foreign_keys = ON")
    plans = pd.read_csv("data/plans.csv")
    subscribers = pd.read_csv("data/clean/subscribers.csv")
    tickets = pd.read_csv("data/clean/tickets.csv")
    monthly_usage = pd.read_csv("data/clean/monthly_usage.csv")
    frames = (plans, subscribers, tickets, monthly_usage)

    duckdb.register("subscribers", subscribers)  # the same table names, now backed by the DataFrames
    duckdb.register("monthly_usage", monthly_usage)

    rows, seconds = [], []
    for name, function in PANDAS.items():
        expected = pd.read_csv("outputs/sql_%s.csv" % name)
        result, pandas_seconds = timed(lambda: function(*frames))
        rows.append((name[:3], "pandas", len(expected), len(result), same(expected, result)))
        if name[:3] in ("q07", "q08"):
            sql = named_query(name)
            _, sqlite_seconds = timed(lambda: pd.read_sql_query(sql, con))
            duck, duck_seconds = timed(lambda: duckdb.sql(sql).df())
            seconds += [("sqlite", name[:3], sqlite_seconds), ("pandas", name[:3], pandas_seconds),
                        ("duckdb", name[:3], duck_seconds)]
            if name[:3] == "q07":
                duck_row = ("q07", "duckdb", len(expected), len(duck), same(expected, duck))
    rows.append(duck_row)

    report = pd.DataFrame(rows, columns=["query", "engine", "rows_sql", "rows_other", "match"])
    report["match"] = report["match"].map({True: "true", False: "false"})
    report.to_csv("outputs/sql_pandas_reconciliation.csv", index=False)
    pd.DataFrame(seconds, columns=["engine", "query", "seconds"]).round(6).to_csv(
        "outputs/engine_comparison.csv", index=False)

    unpaged = re.sub(r"LIMIT\s+\d+\s+OFFSET\s+\d+\s*$", "", named_query("q01_filter"))
    with open("outputs/q01_unpaged_rows.txt", "w", encoding="utf-8") as f:
        f.write("%d\n" % len(pd.read_sql_query(unpaged, con)))
    shutil.copyfile("outputs/sql_q09_features.csv", "outputs/subscriber_features.csv")
    con.close()
    print(report.to_string(index=False))


if __name__ == "__main__":
    main()
