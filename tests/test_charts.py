import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import pytest

from charts import chart_city_bar, chart_corr_heatmap, chart_resolution_hist

TICKETS = "data/clean/tickets.csv"
FEATURES = "outputs/subscriber_features.csv"


def has_digit(text):
    return any(ch.isdigit() for ch in text)


def test_city_bar():
    fig = chart_city_bar(pd.read_csv(TICKETS))
    ax = fig.axes[0]
    assert has_digit(ax.get_title())
    assert ax.get_ylim()[0] == 0
    assert ax.get_legend() is None
    assert len(ax.patches) == 4
    plt.close(fig)


def test_resolution_hist():
    fig = chart_resolution_hist(pd.read_csv(TICKETS))
    ax = fig.axes[0]
    assert has_digit(ax.get_title())
    assert len(ax.patches) > 5
    plt.close(fig)


@pytest.mark.filterwarnings("ignore::PendingDeprecationWarning")  # raised inside seaborn
def test_corr_heatmap():
    fig = chart_corr_heatmap(pd.read_csv(FEATURES))
    assert has_digit(fig.axes[0].get_title())
    plt.close(fig)
