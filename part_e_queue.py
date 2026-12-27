"""Part E5: whom should the team call first? Compare an urgency-only queue with a risk-aware one.

Run after part_d_model.py and part_e_extract.py: python part_e_queue.py"""
import json

import pandas as pd

QUEUE_SIZE = 25
URGENCY = {"urgent": 0, "normal": 1, "low": 2}
BAND = {"High": 0, "Medium": 1, "Low": 2}


def load():
    results = pd.read_csv("outputs/extraction_results.csv", keep_default_na=False)
    tickets = pd.read_csv("data/clean/tickets.csv")[["ticket_id", "subscriber_id", "created_at"]]
    df = (results[results["status"] == "accepted"]
          .merge(tickets, on="ticket_id", validate="one_to_one")
          .merge(pd.read_csv("outputs/churn_scores.csv"), on="subscriber_id", validate="many_to_one"))
    return df.assign(urgency_rank=df["urgency"].map(URGENCY), band_rank=df["risk_band"].map(BAND))


def summarise(queue, churned):
    """Distinct subscribers in the queue, and the share of them who really churned."""
    ids = queue["subscriber_id"].unique()
    return len(ids), float(churned.loc[ids].mean())


def main():
    df = load()
    features = pd.read_csv("outputs/subscriber_features.csv")
    churned = features.set_index("subscriber_id")["churned"]
    urgency_only = df.sort_values(["urgency_rank", "created_at", "ticket_id"]).head(QUEUE_SIZE)
    risk_aware = df.sort_values(["urgency_rank", "band_rank", "created_at", "ticket_id"]).head(QUEUE_SIZE)
    risk_aware[["ticket_id", "subscriber_id", "urgency", "issue_type", "risk_band", "churn_probability"]].to_csv(
        "outputs/priority_queue.csv", index=False)

    base = float(churned.mean())
    n_urgency, rate_urgency = summarise(urgency_only, churned)
    n_risk, rate_risk = summarise(risk_aware, churned)
    result = {"base_churn_rate": round(base, 4),
              "urgency_only_distinct_subscribers": n_urgency, "urgency_only_churn_rate": round(rate_urgency, 4),
              "risk_aware_distinct_subscribers": n_risk, "risk_aware_churn_rate": round(rate_risk, 4),
              "risk_aware_lift": round(rate_risk / base, 2),
              "urgency_only_low_band_tickets": int((urgency_only["risk_band"] == "Low").sum())}
    with open("outputs/queue_evaluation.json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    print("queue:", result)


if __name__ == "__main__":
    main()
