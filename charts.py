"""Part C, Task 5: three charts. Each function returns a Figure and never saves a file.

Every title states the finding with its number, computed from the data that is passed in."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

METROS = ["Bengaluru", "Delhi", "Hyderabad", "Mumbai"]
MUTED, ACCENT = "#9aa5b1", "#c0392b"


def chart_city_bar(tickets):
    """Mean resolution hours of the four metro cities, slowest first."""
    means = (tickets[tickets["city"].isin(METROS)].groupby("city")["resolution_hours"].mean()
             .sort_values(ascending=False))
    fig, ax = plt.subplots(figsize=(7, 4))
    bars = ax.bar(means.index, means.values, color=[ACCENT] + [MUTED] * (len(means) - 1))
    ax.bar_label(bars, fmt="%.1f")
    ax.set_ylim(bottom=0)
    ax.set_ylabel("Mean resolution time (hours)")
    ax.set_title("%s is slowest: %.1f hours per ticket against %.1f in %s"
                 % (means.index[0], means.iloc[0], means.iloc[-1], means.index[-1]))
    fig.tight_layout()
    return fig


def chart_resolution_hist(tickets):
    """Distribution of resolution_hours for closed tickets."""
    hours = tickets["resolution_hours"].dropna()
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(hours, bins=30, color=MUTED, edgecolor="white")
    ax.axvline(24, color=ACCENT, linestyle="--")
    ax.annotate("24 hours", (24, ax.get_ylim()[1] * 0.95), xytext=(5, 0), textcoords="offset points", color=ACCENT)
    ax.set_xlabel("Resolution time (hours)")
    ax.set_ylabel("Closed tickets")
    ax.set_title("%.0f%% of tickets take longer than 24 hours (median %.1f)"
                 % (100 * (hours > 24).mean(), hours.median()))
    fig.tight_layout()
    return fig


def chart_corr_heatmap(features):
    """Correlation matrix of the numeric columns of the feature table."""
    corr = features.corr(numeric_only=True)
    with_churn = corr["churned"].drop("churned")
    top = with_churn.abs().idxmax()
    fig, ax = plt.subplots(figsize=(9, 7))
    sns.heatmap(corr, vmin=-1, vmax=1, center=0, cmap="RdBu_r", annot=True, fmt=".2f", annot_kws={"size": 7}, ax=ax)
    ax.set_title("%s has the strongest link with churn: r = %.2f" % (top, with_churn[top]))
    fig.tight_layout()
    return fig
