from pathlib import Path

import pandas as pd

from src.data import GROUPS, load

OUT = Path("data/processed/table.parquet")
TRAIN_CUTOFFS = ["2021-01-01", "2022-01-01", "2023-01-01", "2024-01-01"]
TEST_CUTOFF = "2025-01-01"
WINDOWS = (90, 180, 365)

GROUP_NAMES = sorted(set(GROUPS.values()))
NUMERIC = (
    [f"cases_{d}d" for d in WINDOWS]
    + [f"{g}_365d" for g in GROUP_NAMES]
    + ["days_since_last"]
)
CATEGORICAL = ["neighborhood"]


def horizon_days(last_open, last_cutoff):
    # label window stops before the last day in the data, which may be partial
    return (pd.Timestamp(last_open).normalize() - pd.Timestamp(last_cutoff)).days


def mode(s):
    s = s.dropna()
    return s.mode().iat[0] if len(s) else None


def make_fold(cases, cutoff, horizon, split):
    cutoff = pd.Timestamp(cutoff)
    year = pd.Timedelta(days=365)
    past = cases[(cases["open_dt"] >= cutoff - year) & (cases["open_dt"] < cutoff)]
    by_building = past.groupby("building_id")

    out = pd.DataFrame(index=pd.Index(sorted(by_building.groups), name="building_id"))
    for d in WINDOWS:
        recent = past[past["open_dt"] >= cutoff - pd.Timedelta(days=d)]
        out[f"cases_{d}d"] = recent.groupby("building_id").size()

    by_group = pd.crosstab(past["building_id"], past["group"])
    by_group = by_group.reindex(columns=GROUP_NAMES, fill_value=0).add_suffix("_365d")
    out = out.join(by_group)

    out["days_since_last"] = (cutoff - by_building["open_dt"].max()).dt.days
    out["neighborhood"] = by_building["neighborhood"].agg(mode)

    counts = [c for c in NUMERIC if c != "days_since_last"]
    out[counts] = out[counts].fillna(0).astype(int)

    future = cases[(cases["open_dt"] >= cutoff) & (cases["open_dt"] < cutoff + pd.Timedelta(days=horizon))]
    out["y"] = out.index.isin(future["building_id"]).astype(int)
    out["split"] = split
    out["cutoff"] = cutoff
    return out.reset_index()


def build():
    cases, last_open = load()
    # every fold uses the same window length, which also keeps the season the same
    horizon = horizon_days(last_open, TEST_CUTOFF)
    folds = [(c, "train") for c in TRAIN_CUTOFFS] + [(TEST_CUTOFF, "test")]
    table = pd.concat([make_fold(cases, c, horizon, s) for c, s in folds], ignore_index=True)
    # a building whose cases all lack a neighborhood
    table = table.dropna(subset=["neighborhood"])
    OUT.parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(OUT, index=False)
    print(f"{len(cases)} cases, {cases['building_id'].nunique()} buildings, horizon {horizon} days")
    print(table.groupby(["split", "cutoff"])["y"].agg(rows="size", rate="mean").round(3))
    return table


if __name__ == "__main__":
    build()
