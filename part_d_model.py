"""Part D: churn model, leakage check, model comparison and an outreach threshold chosen in rupees.

Run after part_b_reconcile.py: python part_d_model.py"""
import json

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

SEED = 42
NUMERIC = ["tenure_months", "monthly_charges_inr", "support_calls_30d", "autopay", "tickets_90d",
           "avg_resolution_hours", "high_priority_tickets", "usage_change_pct", "usage_3m_avg_gb"]
CATEGORICAL = ["line", "contract"]
LEAKS = ["retention_offer_declined", "cancellation_reason"]
LEAK_AUC = 0.90

CONTACT_COST_INR = 500
RETAINED_SHARE = 0.35
RETAINED_VALUE_INR = 4800
THRESHOLDS = [0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70]


def write_json(data, name):
    with open("outputs/%s.json" % name, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def lr(**kwargs):
    return LogisticRegression(max_iter=1000, random_state=SEED, **kwargs)


def pipeline(model):
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), model)


def folds():
    return StratifiedKFold(5, shuffle=True, random_state=SEED)


def load():
    """Features in file order, with 'no ticket' counts as 0 and the text leak as a 0/1 indicator."""
    df = pd.read_csv("outputs/subscriber_features.csv")
    df[["tickets_90d", "high_priority_tickets"]] = df[["tickets_90d", "high_priority_tickets"]].fillna(0)
    df["cancellation_reason"] = df["cancellation_reason"].notna().astype(int)
    X = pd.get_dummies(df[NUMERIC + CATEGORICAL], columns=CATEGORICAL, drop_first=True).astype(float)
    return df, X, df["churned"]


def split(X, y):
    return train_test_split(X, y, test_size=0.2, random_state=SEED, stratify=y)


# ---------------------------------------------------------------- Task 2: leakage

def leakage_scan(df):
    rows = []
    for feature in NUMERIC + LEAKS:
        values = df[feature].fillna(df[feature].median())
        auc = roc_auc_score(df["churned"], values)
        auc = max(auc, 1 - auc)
        rows.append((feature, round(auc, 4), "true" if auc >= LEAK_AUC else "false"))
    pd.DataFrame(rows, columns=["feature", "single_feature_auc", "flagged"]).sort_values(
        "single_feature_auc", ascending=False).to_csv("outputs/leakage_scan.csv", index=False)


def leakage_models(df, X, y):
    rows = []
    for variant, data in [("clean", X), ("with_leaks", X.join(df[LEAKS].astype(float)))]:
        X_train, X_test, y_train, y_test = split(data, y)
        model = pipeline(lr()).fit(X_train, y_train)
        size = np.sort(np.abs(model[-1].coef_[0]))
        rows.append((variant, round(roc_auc_score(y_test, model.predict_proba(X_test)[:, 1]), 4),
                     round(size[-1], 4), round(float(np.median(size[:-1])), 4)))
    pd.DataFrame(rows, columns=["variant", "test_auc", "largest_abs_coefficient", "median_abs_other_coefficients"]
                 ).to_csv("outputs/leakage_model_comparison.csv", index=False)


# ---------------------------------------------------------------- Task 3: model families

def model_zoo():
    zoo = {"lr": lr()}
    zoo.update({"knn_k%d" % k: KNeighborsClassifier(n_neighbors=k) for k in (3, 5, 7, 9, 11)})
    zoo["knn_k7_manhattan"] = KNeighborsClassifier(n_neighbors=7, p=1)
    zoo["dt_entropy"] = DecisionTreeClassifier(criterion="entropy", random_state=SEED)
    zoo["dt_gini"] = DecisionTreeClassifier(criterion="gini", random_state=SEED)
    zoo["dt_entropy_d4"] = DecisionTreeClassifier(criterion="entropy", max_depth=4, random_state=SEED)
    zoo.update({"rf_%d" % n: RandomForestClassifier(n_estimators=n, random_state=SEED) for n in (10, 20, 50, 100)})
    zoo.update({"gb_lr%s" % rate: GradientBoostingClassifier(learning_rate=rate, max_depth=3, n_estimators=100,
                                                              random_state=SEED) for rate in (0.1, 0.5)})
    return zoo


def compare_models(X_train, y_train):
    rows = []
    for name, model in model_zoo().items():
        cv = cross_validate(pipeline(model), X_train, y_train, cv=folds(), return_train_score=True,
                            scoring=["f1", "roc_auc", "accuracy"])
        f1, auc = cv["test_f1"], cv["test_roc_auc"]
        mean, std = auc.mean(), auc.std(ddof=1)
        rows.append({"model": name, "cv_f1_mean": f1.mean(), "cv_f1_std": f1.std(ddof=1), "cv_auc_mean": mean,
                     "cv_auc_std": std, "cv_auc_low": mean - 2 * std, "cv_auc_high": mean + 2 * std,
                     "cv_accuracy_mean": cv["test_accuracy"].mean(),
                     "train_accuracy_mean": cv["train_accuracy"].mean(), "fit_seconds_mean": cv["fit_time"].mean()})
    pd.DataFrame(rows).round(4).to_csv("outputs/model_comparison.csv", index=False)


# ---------------------------------------------------------------- Task 4: imbalance

def compare_imbalance(X_train, X_test, y_train, y_test):
    prepare = make_pipeline(SimpleImputer(strategy="median"), StandardScaler()).fit(X_train)
    train, test = prepare.transform(X_train), prepare.transform(X_test)
    X_smote, y_smote = SMOTE(random_state=SEED).fit_resample(train, y_train)  # training rows only
    fitted = {"none": lr().fit(train, y_train),
              "class_weight_balanced": lr(class_weight="balanced").fit(train, y_train),
              "smote": lr().fit(X_smote, y_smote)}
    rows, money = [], []
    for strategy, model in fitted.items():
        predicted = model.predict(test)
        tp = int(((predicted == 1) & (y_test == 1)).sum())
        fp = int(((predicted == 1) & (y_test == 0)).sum())
        money.append((strategy, tp, fp, net_value(tp, fp)))
        rows.append((strategy, accuracy_score(y_test, predicted), precision_score(y_test, predicted),
                     recall_score(y_test, predicted), f1_score(y_test, predicted),
                     roc_auc_score(y_test, model.predict_proba(test)[:, 1])))
    pd.DataFrame(rows, columns=["strategy", "accuracy", "precision", "recall", "f1", "roc_auc"]).round(4).to_csv(
        "outputs/imbalance_comparison.csv", index=False)
    # README answer D-3: what each strategy earns at the default 0.5 cut-off
    pd.DataFrame(money, columns=["strategy", "tp", "fp", "net_value_inr"]).to_csv(
        "outputs/imbalance_net_value.csv", index=False)
    return len(y_smote), int(y_smote.sum())


# ---------------------------------------------------------------- Task 5: threshold in rupees

def net_value(tp, fp, contact_cost=CONTACT_COST_INR):
    return round(tp * RETAINED_SHARE * RETAINED_VALUE_INR - (tp + fp) * contact_cost, 2)


def choose_threshold(probability, y_test):
    y_test = y_test.to_numpy()
    rows = []
    for t in THRESHOLDS:
        contacted = probability >= t
        tp, fp = int((contacted & (y_test == 1)).sum()), int((contacted & (y_test == 0)).sum())
        fn = int((~contacted & (y_test == 1)).sum())
        rows.append({"threshold": t, "tp": tp, "fp": fp, "fn": fn,
                     "precision": round(tp / (tp + fp), 4) if tp + fp else 0.0, "recall": round(tp / (tp + fn), 4),
                     "f1": round(2 * tp / (2 * tp + fp + fn), 4), "net_value_inr": net_value(tp, fp)})
    table = pd.DataFrame(rows)
    table.to_csv("outputs/threshold_table.csv", index=False)

    best = table.loc[table["net_value_inr"].idxmax()]
    best_f1 = table.loc[table["f1"].idxmax()]  # idxmax returns the first, so the lower threshold wins a tie
    write_json({"threshold": float(best["threshold"]), "net_value_inr": float(best["net_value_inr"]),
                "f1_optimal_threshold": float(best_f1["threshold"]),
                "net_value_at_f1_optimal_inr": float(best_f1["net_value_inr"])}, "chosen_threshold")

    # README answer D-4: the same grid with the contact cost doubled
    doubled = table[["threshold", "tp", "fp"]].copy()
    doubled["net_value_doubled_cost_inr"] = [net_value(tp, fp, 2 * CONTACT_COST_INR)
                                             for tp, fp in zip(table["tp"], table["fp"])]
    doubled.to_csv("outputs/threshold_doubled_cost.csv", index=False)
    return float(best["threshold"])


# ---------------------------------------------------------------- Task 6: score everyone

def score_everyone(df, X, y, threshold):
    """Out-of-fold probabilities: nobody is scored by a model that saw them."""
    probability = cross_val_predict(pipeline(lr()), X, y, cv=folds(), method="predict_proba")[:, 1].round(4)
    band = np.select([probability >= threshold, probability >= threshold / 2], ["High", "Medium"], "Low")
    pd.DataFrame({"subscriber_id": df["subscriber_id"], "churn_probability": probability, "risk_band": band}).to_csv(
        "outputs/churn_scores.csv", index=False)
    bands = ["High", "Medium", "Low"]
    write_json({"oof_roc_auc": round(float(roc_auc_score(y, probability)), 4), "threshold": threshold,
                "rows_per_band": {b: int((band == b).sum()) for b in bands},
                "churn_rate_per_band": {b: round(float(y[band == b].mean()), 4) for b in bands}},
               "churn_scores_summary")


def main():
    df, X, y = load()
    X_train, X_test, y_train, y_test = split(X, y)
    leakage_scan(df)
    leakage_models(df, X, y)
    compare_models(X_train, y_train)
    smote_rows, smote_churners = compare_imbalance(X_train, X_test, y_train, y_test)
    lazy = np.zeros(len(y_test), dtype=int)
    write_json({"train_rows": len(X_train), "test_rows": len(X_test), "train_churners": int(y_train.sum()),
                "test_churners": int(y_test.sum()), "lazy_accuracy": round(accuracy_score(y_test, lazy), 4),
                "lazy_recall": float(recall_score(y_test, lazy)), "smote_train_rows": smote_rows,
                "smote_train_churners": smote_churners}, "split_and_baseline")

    model = pipeline(lr()).fit(X_train, y_train)
    pd.DataFrame({"feature": X.columns, "coefficient": model[-1].coef_[0].round(4)}).to_csv(
        "outputs/lr_coefficients.csv", index=False)
    threshold = choose_threshold(model.predict_proba(X_test)[:, 1], y_test)
    score_everyone(df, X, y, threshold)
    print("part D: threshold %.2f" % threshold)


if __name__ == "__main__":
    main()
