from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from src.features import CATEGORICAL, NUMERIC

TABLE = Path("data/processed/table.parquet")
OUT = Path("reports")
SEED = 0
CAP = 5
COUNTS = [c for c in NUMERIC if c != "days_since_last"]

GRID = {"model__max_depth": [1, 2, 3], "model__learning_rate": [0.02, 0.05, 0.1]}


def lookup_rates(train, test):
    # observed rate for each prior-year count, counts above CAP share one bucket
    rates = train.groupby(train["cases_365d"].clip(upper=CAP))["y"].mean()
    p = test["cases_365d"].clip(upper=CAP).map(rates)
    return p.fillna(train["y"].mean()).to_numpy()


def preprocess():
    # counts are skewed (median 1, max 60), so log1p before scaling
    log_scale = Pipeline(
        [
            ("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
            ("scale", StandardScaler()),
        ]
    )
    return ColumnTransformer(
        [
            ("counts", log_scale, COUNTS),
            ("days", StandardScaler(), ["days_since_last"]),
            # dropping Dorchester (the largest) keeps the unpenalized fit identified, so the
            # neighborhood coefficients read as the difference from Dorchester
            ("hood", OneHotEncoder(drop=["Dorchester"], handle_unknown="ignore", sparse_output=False), CATEGORICAL),
        ]
    )


def pipeline(model):
    return Pipeline([("prep", preprocess()), ("model", model)])


def tune_boosting(train):
    # a building shows up in several train folds, so keep each building in one cv fold
    cv = StratifiedGroupKFold(5, shuffle=True, random_state=SEED)
    search = GridSearchCV(
        pipeline(HistGradientBoostingClassifier(random_state=SEED)), GRID, cv=cv, scoring="neg_brier_score"
    )
    return search.fit(train[NUMERIC + CATEGORICAL], train["y"], groups=train["building_id"])


def score(y, p, ref, boots=500):
    # intervals come from resampling test rows. gain is vs the lookup baseline, same resamples
    y = np.asarray(y)
    rng = np.random.default_rng(SEED)
    aucs, gains = [], []
    for _ in range(boots):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() != y[i].max():
            auc = roc_auc_score(y[i], p[i])
            aucs.append(auc)
            gains.append(auc - roc_auc_score(y[i], ref[i]))
    auc_low, auc_high = np.percentile(aucs, [2.5, 97.5])
    gain_low, gain_high = np.percentile(gains, [2.5, 97.5])
    return {
        "auc": roc_auc_score(y, p),
        "auc_low": auc_low,
        "auc_high": auc_high,
        "gain_vs_lookup": roc_auc_score(y, p) - roc_auc_score(y, ref),
        "gain_low": gain_low,
        "gain_high": gain_high,
        "avg_precision": average_precision_score(y, p),
        "brier": brier_score_loss(y, p),
    }


def by_neighborhood(test, p, min_rows=150):
    rows = []
    for name, g in test.assign(p=p).groupby("neighborhood"):
        if len(g) >= min_rows and g["y"].nunique() == 2:
            rows.append(
                {"neighborhood": name, "rows": len(g), "rate": g["y"].mean(), "auc": roc_auc_score(g["y"], g["p"])}
            )
    return pd.DataFrame(rows).sort_values("rows", ascending=False)


def plot_calibration(y, preds):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(4.5, 4.5))
    ax.plot([0, 0.8], [0, 0.8], color="grey", linestyle="--")
    for name, p in preds.items():
        observed, predicted = calibration_curve(y, p, n_bins=8, strategy="quantile")
        ax.plot(predicted, observed, marker="o", label=name)
    ax.set_xlabel("predicted probability")
    ax.set_ylabel("observed rate")
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / "calibration.png", dpi=150)


def main():
    table = pd.read_parquet(TABLE)
    train, test = table[table["split"] == "train"], table[table["split"] == "test"]

    preds = {
        "constant": np.full(len(test), train["y"].mean()),
        "lookup by past count": lookup_rates(train, test),
    }
    X = NUMERIC + CATEGORICAL
    # no penalty: 34 inputs and 15k rows, and a ridge or lasso penalty changed nothing
    logistic = pipeline(LogisticRegression(alpha=0, max_iter=1000)).fit(train[X], train["y"])
    boosting = tune_boosting(train)
    print("boosting", boosting.best_params_, "cv brier", round(-boosting.best_score_, 4))
    preds["logistic"] = logistic.predict_proba(test[X])[:, 1]
    preds["boosting"] = boosting.predict_proba(test[X])[:, 1]

    ref = preds["lookup by past count"]
    metrics = pd.DataFrame({name: score(test["y"], p, ref) for name, p in preds.items()}).T
    metrics["brier_skill"] = 1 - metrics["brier"] / metrics.loc["constant", "brier"]
    OUT.mkdir(exist_ok=True)
    metrics.round(4).to_csv(OUT / "metrics.csv", index_label="model")
    print(metrics.round(3).to_string())

    # the two models tie, so the simpler one is final
    by_neighborhood(test, preds["logistic"]).round(3).to_csv(OUT / "neighborhood_auc.csv", index=False)

    names = logistic["prep"].get_feature_names_out()
    coef = pd.Series(logistic["model"].coef_[0], index=names).sort_values(key=abs, ascending=False)
    coef.round(3).to_csv(OUT / "logistic_coefficients.csv", header=["coefficient"], index_label="feature")
    print(coef.head(8).round(3).to_string())

    plot_calibration(test["y"], {k: preds[k] for k in ("logistic", "boosting")})


if __name__ == "__main__":
    main()
