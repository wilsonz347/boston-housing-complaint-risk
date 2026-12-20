import pandas as pd
import pytest

from src.data import building_id
from src.features import NUMERIC, horizon_days, make_fold

CUTOFF = pd.Timestamp("2024-01-01")
HORIZON = 100
A = "1 A ST|02124"
B = "2 B ST|02124"


def cases(rows):
    df = pd.DataFrame(rows)
    for col, default in [("closed_dt", pd.NaT), ("group", "heat"), ("neighborhood", "Dorchester")]:
        if col not in df:
            df[col] = default
    df["open_dt"] = pd.to_datetime(df["open_dt"])
    df["closed_dt"] = pd.to_datetime(df["closed_dt"])
    return df


def fold(rows):
    return make_fold(cases(rows), CUTOFF, HORIZON, "train").set_index("building_id")


def days_before(n):
    return CUTOFF - pd.Timedelta(days=n)


@pytest.mark.parametrize(
    "street, expected",
    [
        ("23 Washburn St", "23 WASHBURN ST|02124"),
        ("7-13 Readville St", "7 READVILLE ST|02124"),
        ("53A Summer St", "53 SUMMER ST|02124"),
        ("  12  elm   st ", "12 ELM ST|02124"),
    ],
)
def test_building_id(street, expected):
    assert building_id(pd.Series([street]), pd.Series(["02124"])).iloc[0] == expected


def test_range_letter_and_plain_number_are_one_building():
    streets = pd.Series(["7 Readville St", "7-13 Readville St", "7A Readville St"])
    assert building_id(streets, pd.Series(["02136"] * 3)).nunique() == 1


def test_same_number_in_two_zips_is_two_buildings():
    ids = building_id(pd.Series(["407 Washington St"] * 2), pd.Series(["02135", "02124"]))
    assert ids.nunique() == 2


@pytest.mark.parametrize("street", ["INTERSECTION Warren St & Dudley St", "Washington St", "nan"])
def test_no_house_number_gives_no_id(street):
    assert pd.isna(building_id(pd.Series([street]), pd.Series(["02119"])).iloc[0])


def test_cases_after_the_cutoff_do_not_change_features():
    before = [{"building_id": A, "open_dt": "2023-10-01", "group": "heat"}]
    after = before + [
        {"building_id": A, "open_dt": "2024-01-02", "group": "pests"},
        {"building_id": B, "open_dt": "2024-02-01", "group": "heat"},
    ]
    t1, t2 = fold(before), fold(after)
    assert list(t2.index) == [A]
    pd.testing.assert_frame_equal(t1[NUMERIC], t2[NUMERIC])


def test_case_closed_after_the_cutoff_counts_as_open_then():
    rows = [
        {"building_id": A, "open_dt": "2023-06-01", "closed_dt": "2024-03-01"},
        {"building_id": A, "open_dt": "2023-07-01", "closed_dt": "2023-07-05"},
        {"building_id": A, "open_dt": "2023-08-01"},
    ]
    assert fold(rows).loc[A, "open_at_cutoff"] == 2


def test_windows_are_nested():
    rows = [{"building_id": A, "open_dt": days_before(n)} for n in (30, 100, 200)]
    row = fold(rows).loc[A]
    assert (row["cases_90d"], row["cases_180d"], row["cases_365d"]) == (1, 2, 3)
    assert row["days_since_last"] == 30


def test_building_needs_a_case_in_the_prior_year():
    rows = [
        {"building_id": A, "open_dt": days_before(400)},
        {"building_id": B, "open_dt": days_before(10)},
    ]
    assert list(fold(rows).index) == [B]


def test_group_counts_add_up_to_the_year_count():
    rows = [{"building_id": A, "open_dt": days_before(n), "group": g} for n, g in [(5, "heat"), (6, "pests"), (7, "safety")]]
    row = fold(rows).loc[A]
    assert row[[c for c in NUMERIC if c.endswith("_365d") and not c.startswith("cases")]].sum() == 3


def test_label_window_includes_the_cutoff_and_excludes_the_end():
    history = {"building_id": A, "open_dt": days_before(5)}
    end = CUTOFF + pd.Timedelta(days=HORIZON)
    assert fold([history, {"building_id": A, "open_dt": CUTOFF}]).loc[A, "y"] == 1
    assert fold([history, {"building_id": A, "open_dt": end - pd.Timedelta(hours=1)}]).loc[A, "y"] == 1
    assert fold([history, {"building_id": A, "open_dt": end}]).loc[A, "y"] == 0


def test_label_window_stops_before_the_last_partial_day():
    assert horizon_days("2025-08-20 18:40:00", "2025-01-01") == 231
