# Boston housing complaint risk

Which Boston buildings are likely to get a new housing complaint in the next few months?

The model uses Boston 311 data (2023 to August 2025). A building's own complaint history predicts the next complaint, so the question is how much a model adds beyond a simple lookup on past complaint counts.

![pipeline](docs/architecture.svg)

## Result

Test fold: 4,327 buildings with a complaint in 2024, scored on whether they got another one between 2025-01-01 and 2025-08-19 (20% did).

| Model | AUC (95% interval) | Gain over lookup | Avg. precision | Brier |
|---|---|---|---|---|
| constant rate | 0.500 | | 0.201 | 0.161 |
| lookup by past count | 0.666 (0.649 to 0.687) | | 0.353 | 0.145 |
| logistic regression | 0.697 (0.677 to 0.720) | +0.031 (0.015 to 0.046) | 0.446 | 0.141 |
| gradient boosting | 0.699 (0.679 to 0.720) | +0.033 (0.018 to 0.048) | 0.447 | 0.141 |

- Past complaints are the signal. Buildings with 5 or more complaints in the prior year had a new one 66% of the time, against 13% for buildings with one.
- The models beat the lookup by about 0.03 AUC. The paired interval excludes zero, but the gain is small.
- Logistic and boosting tie, so logistic is the final model: it is simpler and its coefficients can be read.
- Predicted probabilities are roughly calibrated: in `reports/calibration.png` the curves stay close to the diagonal.
- Largest logistic coefficients (all inputs standardized): complaints about living conditions, total complaints in the last year, fewer days since the last complaint, complaints in the last 90 days.
- AUC by neighborhood (`reports/neighborhood_auc.csv`) ranges from 0.62 (South End) to 0.75 (Jamaica Plain), so the model does not work much better in one part of the city.

## Run it

```
pip install -r requirements.txt
python -m src.data       # download to data/raw
python -m src.features   # build data/processed/table.parquet
python -m src.model      # write reports/
python -m pytest
```

Everything is seeded. Apart from the download, the run takes under a minute.

## How it works

**Cases.** Housing cases are the 311 requests with subject "Inspectional Services" and reason "Housing". That is 19,478 cases of 21 request types, grouped into 7 (heat, pests, moisture and air, conditions, utilities, safety, occupancy and rental). 347 cases have no house number (intersections, street-only) and are dropped, leaving 19,131 cases at 9,138 buildings.

**Building id.** House number + street + zip code. Ranges and letter suffixes fold into the base number, so `7-13 Readville St` and `7A Readville St` are building `7 READVILLE ST`. The zip is part of the key because 34 addresses appear in more than one zip.

**Table.** One row per building and cutoff date. Features use only cases opened in the 365 days before the cutoff. The label is 1 if the building has a new case in the days after it.

![time windows](docs/time_windows.svg)

| Fold | Cutoff | Rows | New case rate |
|---|---|---|---|
| train | 2024-01-01 | 4,288 | 0.209 |
| test | 2025-01-01 | 4,327 | 0.201 |

Features: complaint counts over 90, 180 and 365 days, counts by group over 365 days, cases still open at the cutoff, days since the last case, and neighborhood.

**Models.** Both sit in a pipeline that log-transforms and scales the counts and one-hot encodes the neighborhood. Penalty strength (logistic) and tree depth and learning rate (boosting) are tuned by 5-fold cross-validation on the train fold, scored by Brier score. The test fold is used once.

## Decisions

- **Split by time, not at random.** Training on 2024 and testing on 2025 is what the model would face in use. A random split would put the same building in both sets.
- **Label window of 231 days.** It is the length of 2025-01-01 to 2025-08-19, so both folds see the same horizon. The data ends partway through Aug 20, so that day is left out.
- **Open at the cutoff.** The data is a later snapshot, so a case closed after the cutoff would look closed. It is counted as open at the cutoff instead.
- **Only buildings with a past complaint.** The table has no row for a building with no complaint in the prior year, so the model ranks known buildings and cannot find new ones.
- **log1p on counts.** The median count is 1 and the maximum is 46.
- **Brier score for tuning.** It rewards probabilities that are accurate, not only well ordered.
- **Baselines first.** A constant and a lookup on past count show how much the models add.

## Limits

- A complaint is not a violation. Some tenants report more than others, and the result partly measures who calls 311.
- Only two folds, one year of training. The gain over the baseline could move with more years.
- The share of cases still open at the cutoff is 24% in the train fold and 33% in the test fold, so closure data drifts between folds.
- Address matching is approximate. Different spellings of one street stay separate buildings.
- No unit counts, so large buildings with many units are not adjusted for.

## Data

[`fmazzoni/boston311-data`](https://huggingface.co/datasets/fmazzoni/boston311-data) on Hugging Face, from the City of Boston's open 311 data. The raw files are not committed. MIT license for the code.
