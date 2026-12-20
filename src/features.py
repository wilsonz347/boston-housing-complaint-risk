from pathlib import Path

import pandas as pd

from src.data import GROUPS, load

OUT = Path("data/processed/table.parquet")
CUTOFFS = {"train": "2024-01-01", "test": "2025-01-01"}
WINDOWS = (90, 180, 365)

GROUP_NAMES = sorted(set(GROUPS.values()))
NUMERIC = (
    [f"cases_{d}d" for d in WINDOWS]
    + [f"{g}_365d" for g in GROUP_NAMES]
    + ["open_at_cutoff", "days_since_last"]
)
CATEGORICAL = ["neighborhood"]


def horizon_days(last_open, last_cutoff):
    # label window stops before the last day in the data, which may be partial
    return (pd.Timestamp(last_open).normalize() - pd.Timestamp(last_cutoff)).days


def mode(s):
    s = s.dropna()
    return s.mode().iat[0] if len(s) else "unknown"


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

    # the data is a later snapshot, so a case closed on or after the cutoff was still open then
    still_open = past["closed_dt"].isna() | (past["closed_dt"] >= cutoff)
    out["open_at_cutoff"] = past[still_open].groupby("building_id").size()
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
    horizon = horizon_days(last_open, max(CUTOFFS.values()))
    table = pd.concat([make_fold(cases, c, horizon, s) for s, c in CUTOFFS.items()], ignore_index=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(OUT, index=False)
    print(f"{len(cases)} cases, {cases['building_id'].nunique()} buildings, horizon {horizon} days")
    print(table.groupby("split")["y"].agg(rows="size", rate="mean").round(3))
    return table


if __name__ == "__main__":
    build()
