"""Part C: descriptive statistics, sampling, hypothesis tests, intervals and error rates.

Run after part_b_reconcile.py (the heatmap reads its feature table): python part_c_stats.py
"Closed" tickets are the ones with a resolution_hours value; every statistic here uses them."""
import json
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from charts import chart_city_bar, chart_corr_heatmap, chart_resolution_hist

ALPHA = 0.05
METROS = ["Bengaluru", "Delhi", "Hyderabad", "Mumbai"]
PROMISE_HOURS = 24


def write(rows, columns, name):
    pd.DataFrame(rows, columns=columns).to_csv("outputs/%s.csv" % name, index=False)


# ---------------------------------------------------------------- Task 1: describe, flag outliers

def descriptives(hours):
    q1, q3 = hours.quantile([0.25, 0.75])
    write([("n", str(len(hours))), ("mean", round(hours.mean(), 4)), ("median", round(hours.median(), 4)),
           ("std_sample", round(hours.std(ddof=1), 4)), ("std_population", round(hours.std(ddof=0), 4)),
           ("skew", round(hours.skew(), 4)), ("q1", round(q1, 4)), ("q3", round(q3, 4))],
          ["metric", "value"], "descriptives")
    rows = [("iqr", k, int((hours > q3 + k * (q3 - q1)).sum())) for k in (1.0, 1.5, 3.0)]
    z = (hours - hours.mean()) / hours.std(ddof=0)
    rows.append(("zscore", 3, int((z.abs() > 3).sum())))
    write(rows, ["method", "parameter", "count"], "outliers")


# ---------------------------------------------------------------- Task 2: sampling, central limit theorem

def sampling(closed):
    samples = {
        "srs": closed.sample(400, random_state=7),
        "stratified": closed.groupby("city", group_keys=False).sample(frac=400 / len(closed), random_state=7),
        "convenience": closed.sort_values(["city", "ticket_id"]).head(400),
    }
    shares = closed["city"].value_counts(normalize=True)
    rows = []
    for method, sample in samples.items():
        error = abs(sample["resolution_hours"].mean() - closed["resolution_hours"].mean())
        gap = sample["city"].value_counts(normalize=True).reindex(shares.index, fill_value=0) - shares
        rows.append((method, len(sample), round(error, 4), round(gap.abs().sum() / 2, 4)))
    write(rows, ["method", "n", "mean_error", "city_tvd"], "sampling")


def central_limit(values):
    rng = np.random.default_rng(42)
    means = np.array([rng.choice(values, size=50, replace=True).mean() for _ in range(500)])
    empirical, theory = means.std(ddof=1), values.std(ddof=0) / np.sqrt(50)
    result = {"empirical_sd_of_means": round(float(empirical), 4), "theoretical_se": round(float(theory), 4),
              "ratio": round(float(empirical / theory), 4),
              "skew_of_means": round(float(pd.Series(means).skew()), 4),
              "skew_of_population": round(float(pd.Series(values).skew()), 4)}
    with open("outputs/clt.json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)


# ---------------------------------------------------------------- Task 3: five hypothesis tests

def one_sample_t(values, mu):
    """Return (t, degrees of freedom, two-sided p-value)."""
    n = len(values)
    t = (np.mean(values) - mu) / (np.std(values, ddof=1) / np.sqrt(n))
    return t, n - 1, 2 * stats.t.sf(abs(t), n - 1)


def hypothesis_tests(closed, agents):
    hours = closed["resolution_hours"].to_numpy()
    weekend = (pd.to_datetime(closed["created_at"]).dt.day_of_week >= 5).to_numpy()
    a, b = hours[~weekend], hours[weekend]
    t2 = (a.mean() - b.mean()) / np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
    df2 = len(a) + len(b) - 2  # the brief's deliberate simplification, not Welch-Satterthwaite

    metro = closed[closed["city"].isin(METROS)]
    anova = stats.f_oneway(*[metro.loc[metro["city"] == c, "resolution_hours"] for c in METROS])
    chi2, p5, df5, _ = stats.chi2_contingency(pd.crosstab(metro["city"], metro["channel"]))

    tests = [
        ("T1", "one-sample t: mean resolution time is 24 hours", *one_sample_t(hours, PROMISE_HOURS)),
        ("T2", "two-sample t: weekday minus weekend mean resolution time", t2, df2, 2 * stats.t.sf(abs(t2), df2)),
        ("T3", "paired t: agent hours before minus after the training",
         *one_sample_t((agents["hours_before"] - agents["hours_after"]).to_numpy(), 0)),
        ("T4", "one-way ANOVA: mean resolution time in four metro cities", anova.statistic, len(METROS) - 1,
         anova.pvalue),
        ("T5", "chi-square independence: metro city against channel", chi2, df5, p5),
    ]
    rows = [(i, text, round(float(s), 4), int(df), "%.4g" % p, "reject_H0" if p < ALPHA else "fail_to_reject_H0")
            for i, text, s, df, p in tests]
    write(rows, ["test_id", "description", "statistic", "df", "p_value", "decision"], "hypothesis_tests")


# ---------------------------------------------------------------- Task 4: intervals and error rates

def confidence_intervals(closed):
    rows = []
    for city in METROS:
        x = closed.loc[closed["city"] == city, "resolution_hours"]
        half = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
        rows.append((city, len(x), round(x.mean(), 4), round(x.mean() - half, 4), round(x.mean() + half, 4)))
    write(rows, ["city", "n", "mean", "ci_low", "ci_high"], "confidence_intervals")


def error_rates(values, studies=2000):
    rows = []
    for true_mean, n in [(24, 40), (28, 40), (24, 160), (28, 160)]:
        rng = np.random.default_rng(11)
        population = values - values.mean() + true_mean
        critical = stats.t.ppf(0.975, n - 1)
        rejected = sum(abs(one_sample_t(rng.choice(population, size=n, replace=True), PROMISE_HOURS)[0]) > critical
                       for _ in range(studies))
        rows.append((true_mean, n, rejected / studies))
    write(rows, ["true_mean", "sample_size", "rejection_rate"], "error_rates")


# ---------------------------------------------------------------- README answer C-3: chart messages as text

def chart_findings(tickets, features):
    """Save each chart's title, which states its finding. The pictures themselves are never saved."""
    rows = []
    for draw, data in [(chart_city_bar, tickets), (chart_resolution_hist, tickets), (chart_corr_heatmap, features)]:
        fig = draw(data)
        rows.append((draw.__name__, fig.axes[0].get_title()))
        plt.close(fig)
    write(rows, ["chart", "title"], "chart_findings")


def main():
    os.makedirs("outputs", exist_ok=True)
    tickets = pd.read_csv("data/clean/tickets.csv")
    closed = tickets[tickets["resolution_hours"].notna()].reset_index(drop=True)
    values = closed["resolution_hours"].to_numpy()
    descriptives(closed["resolution_hours"])
    sampling(closed)
    central_limit(values)
    hypothesis_tests(closed, pd.read_csv("data/agents.csv"))
    confidence_intervals(closed)
    error_rates(values)
    chart_findings(tickets, pd.read_csv("outputs/subscriber_features.csv"))
    print("part C: %d closed tickets" % len(closed))


if __name__ == "__main__":
    main()
