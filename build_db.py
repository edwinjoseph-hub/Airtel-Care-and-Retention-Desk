"""Part B, Tasks 1 and 2: build data/care.db from the clean files and prove that its constraints work.

Run: python build_db.py"""
import os
import sqlite3

import pandas as pd

DB = "data/care.db"
TABLES = ["plans", "subscribers", "agents", "tickets", "monthly_usage"]  # parents before children


def connect():
    """SQLite ignores foreign keys unless every connection asks for them."""
    con = sqlite3.connect(DB)
    con.execute("PRAGMA foreign_keys = ON")
    return con


def table_columns(con, table):
    return [row[1] for row in con.execute("PRAGMA table_info(%s)" % table)]


def load(con):
    frames = {
        "plans": pd.read_csv("data/plans.csv"),
        "agents": pd.read_csv("data/agents.csv"),
        "subscribers": pd.read_csv("data/clean/subscribers.csv", dtype={"phone": str}),
        "tickets": pd.read_csv("data/clean/tickets.csv"),
        "monthly_usage": pd.read_csv("data/clean/monthly_usage.csv"),
    }
    frames["subscribers"]["autopay"] = frames["subscribers"]["autopay"].map({"Yes": 1, "No": 0})
    for table in TABLES:
        frame = frames[table]
        # columns that are not in the schema (the *_imputed flags and other bookkeeping) stay out
        frame = frame[[c for c in table_columns(con, table) if c in frame.columns]]
        frame.to_sql(table, con, if_exists="append", index=False)
    con.commit()


def insert(con, table, values):
    con.execute("INSERT INTO %s (%s) VALUES (%s)" % (table, ", ".join(values), ", ".join("?" * len(values))),
                list(values.values()))


def constraint_tests(con):
    """Try five bad inserts and one that relies on the defaults. Everything is rolled back."""
    used_phone = con.execute("SELECT phone FROM subscribers ORDER BY subscriber_id LIMIT 1").fetchone()[0]
    good = {"subscriber_id": "S9001", "name": "Test Person", "phone": "0000000001", "city": "Delhi",
            "plan_id": "P01", "contract": "one-year", "tenure_months": 12, "monthly_charges_inr": 299,
            "support_calls_30d": 1, "autopay": 1, "retention_offer_declined": 0, "churned": 0}
    ticket = {"ticket_id": "T9999", "subscriber_id": "S9999", "created_at": "2026-10-01T10:00:00",
              "category": "billing", "channel": "app", "priority": "Low", "city": "Delhi", "agent_id": "A01",
              "text": "test"}
    attempts = [
        ("fk_unknown_plan", "subscribers", {**good, "plan_id": "P99"}),
        ("pk_duplicate", "subscribers", {**good, "subscriber_id": "S0001"}),
        ("unique_phone", "subscribers", {**good, "phone": used_phone}),
        ("not_null_name", "subscribers", {**good, "name": None}),
        ("fk_unknown_subscriber", "tickets", ticket),
    ]
    rows = []
    for test, table, values in attempts:
        try:
            insert(con, table, values)
            rows.append((test, "false", ""))
        except sqlite3.IntegrityError as error:
            rows.append((test, "true", str(error)))
        finally:
            con.rollback()
    insert(con, "subscribers", {k: v for k, v in good.items() if k != "support_calls_30d"})
    country, calls = con.execute(
        "SELECT country, support_calls_30d FROM subscribers WHERE subscriber_id = 'S9001'").fetchone()
    con.rollback()
    rows.append(("defaults", "false", "country=%s;support_calls_30d=%s" % (country, calls)))
    return pd.DataFrame(rows, columns=["test", "raised", "message"])


def table_counts(con):
    rows = [(t, con.execute("SELECT COUNT(*) FROM %s" % t).fetchone()[0]) for t in TABLES]
    return pd.DataFrame(rows, columns=["table", "rows"])


def main():
    os.makedirs("outputs", exist_ok=True)
    if os.path.exists(DB):
        os.remove(DB)  # always start from an empty database
    con = connect()
    with open("schema.sql", encoding="utf-8") as f:
        con.executescript(f.read())
    load(con)
    counts = table_counts(con)
    constraint_tests(con).to_csv("outputs/constraint_tests.csv", index=False)
    assert counts.equals(table_counts(con)), "a test insert was not rolled back"
    counts.to_csv("outputs/db_counts.csv", index=False)
    con.close()
    print(counts.to_string(index=False))


if __name__ == "__main__":
    main()
