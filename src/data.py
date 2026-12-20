import re
from pathlib import Path

import pandas as pd

RAW = Path("data/raw")
REPO = "fmazzoni/boston311-data"
YEARS = range(2020, 2026)
COLUMNS = [
    "open_dt",
    "subject",
    "reason",
    "type",
    "neighborhood",
    "location_street_name",
    "location_zipcode",
]

# request type -> group. two upstream names have a double space where a slash was dropped
GROUPS = {
    "Heat - Excessive Insufficient": "heat",
    "Pest Infestation - Residential": "pests",
    "Mice Infestation - Residential": "pests",
    "Bed Bugs": "pests",
    "Chronic Dampness/Mold": "moisture_air",
    "Poor Ventilation": "moisture_air",
    "Unsatisfactory Living Conditions": "conditions",
    "Squalid Living Conditions": "conditions",
    "Maintenance Complaint - Residential": "conditions",
    "No Utilities Residential - Water": "utilities",
    "No Utilities Residential - Electricity": "utilities",
    "No Utilities Residential - Gas": "utilities",
    "Unsatisfactory Utilities - Electrical Plumbing": "utilities",
    "Sewage/Septic Back-Up": "utilities",
    "Cross Metering - Sub-Metering": "utilities",
    "Lead": "safety",
    "Carbon Monoxide": "safety",
    "Short Term Rental": "occupancy_rental",
    "Overcrowding": "occupancy_rental",
    "Student Overcrowding": "occupancy_rental",
    "Rental Unit Delivery Conditions": "occupancy_rental",
}

# house number, optional letter, optional range end, then the street
ADDRESS = re.compile(r"^(\d+)[A-Z]?(?:\s*-\s*\d+[A-Z]?)?\s+(.+)$")


def filename(year):
    # upstream capitalization changes after 2022
    name = "SERVICE REQUESTS" if year <= 2022 else "Service Requests"
    return f"Download resource 311 {name} - {year}.parquet"


def download():
    from huggingface_hub import hf_hub_download

    for year in YEARS:
        hf_hub_download(REPO, filename(year), repo_type="dataset", local_dir=RAW)


def building_id(street, zip5):
    # number + street + zip. ranges and letters fold into the base number
    s = street.fillna("").str.upper().str.replace(r"[.,]", "", regex=True)
    s = s.str.replace(r"\s+", " ", regex=True).str.strip()
    parts = s.str.extract(ADDRESS)
    return parts[0].str.lstrip("0") + " " + parts[1] + "|" + zip5


def load():
    raw = pd.concat(
        [pd.read_parquet(RAW / filename(y), columns=COLUMNS) for y in YEARS],
        ignore_index=True,
    )
    last_open = raw["open_dt"].max()

    housing = (raw["subject"] == "Inspectional Services") & (raw["reason"] == "Housing")
    df = raw[housing].copy()
    df["type"] = df["type"].str.split().str.join(" ")
    unknown = set(df["type"]) - set(GROUPS)
    if unknown:
        raise ValueError(f"types missing from GROUPS: {sorted(unknown)}")
    df["group"] = df["type"].map(GROUPS)

    # intersections and street-only rows get no id and are dropped
    df["building_id"] = building_id(df["location_street_name"], df["location_zipcode"])
    df = df.dropna(subset=["building_id"])
    return df[["building_id", "open_dt", "group", "neighborhood"]], last_open


if __name__ == "__main__":
    download()
