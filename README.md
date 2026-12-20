# Boston housing complaint risk

Which Boston buildings are likely to get a new housing complaint in the next few months?

The model uses Boston 311 data (2020 to August 2025). A building's own complaint history predicts the next complaint, so the question is how much a model adds beyond a simple lookup on past complaint counts.

![pipeline](docs/architecture.svg)

## Result

Test fold: 4,327 buildings with a complaint in 2024, scored on whether they got another one between 2025-01-01 and 2025-08-19 (20% did). Training uses the four earlier years, 15,466 rows.

| Model | AUC (95% interval) | Gain over lookup | Avg. precision | Brier |
|---|---|---|---|---|
| constant rate | 0.500 | | 0.201 | 0.161 |
| lookup by past count | 0.666 (0.649 to 0.687) | | 0.353 | 0.145 |
| logistic regression | 0.695 (0.675 to 0.718) | +0.029 (0.014 to 0.044) | 0.438 | 0.142 |
| gradient boosting | 0.702 (0.682 to 0.722) | +0.036 (0.022 to 0.050) | 0.447 | 0.141 |

- Past complaints are the signal. Buildings with 5 or more complaints in the prior year had a new one 66% of the time, against 13% for buildings with one.
- The models beat the lookup by about 0.03 AUC. The paired interval excludes zero, but the gain is small.
- More data did not change this. With only 2023 to 2025 (4,288 training rows) the scores were 0.697 and 0.699. With four training years they are 0.695 and 0.702, so the model is limited by the features, not the sample size.
- Logistic and boosting tie. Boosting is 0.006 AUC ahead, and the paired interval (-0.001 to 0.014) includes zero. Logistic is the final model because its coefficients can be read.
- Predicted probabilities are roughly calibrated: in `reports/calibration.png` the curves stay close to the diagonal.
- In the logistic model (`reports/logistic_coefficients.csv`), complaints about living conditions, heat complaints and total complaints push risk up, and more days since the last complaint push it down. Neighborhood coefficients are relative to Dorchester: West Roxbury, Beacon Hill, East Boston and Downtown are lower, Mattapan and Mission Hill higher. Small neighborhoods such as Mattapan have noisy coefficients.
- AUC by neighborhood (`reports/neighborhood_auc.csv`) ranges from 0.65 (South End, Greater Mattapan) to 0.78 (Jamaica Plain).

## Run it

```
pip install -r requirements.txt
python -m src.data       # download to data/raw
python -m src.features   # build data/processed/table.parquet
python -m src.model      # write reports/
python -m pytest
```

Everything is seeded. Apart from the download (about 250 MB), the run takes under a minute.

## How it works

**Cases.** Housing cases are the 311 requests with subject "Inspectional Services" and reason "Housing". That is 38,560 cases of 21 request types, grouped into 7 (heat, pests, moisture and air, conditions, utilities, safety, occupancy and rental). 734 cases have no house number (intersections, street-only) and are dropped, leaving 37,826 cases at 14,995 buildings.

**Building id.** House number + street + zip code. Ranges and letter suffixes fold into the base number, so `7-13 Readville St` and `7A Readville St` are building `7 READVILLE ST`. The zip is part of the key because 99 addresses appear in more than one zip.

**Table.** One row per building and cutoff date. Features use only cases opened in the 365 days before the cutoff. The label is 1 if the building has a new case in the 231 days after it.

![time windows](docs/time_windows.svg)

| Fold | Cutoff | Rows | New case rate |
|---|---|---|---|
| train | 2021-01-01 | 3,386 | 0.192 |
| train | 2022-01-01 | 3,704 | 0.222 |
| train | 2023-01-01 | 4,088 | 0.214 |
| train | 2024-01-01 | 4,288 | 0.209 |
| test | 2025-01-01 | 4,327 | 0.201 |

Features: complaint counts over 90, 180 and 365 days, counts by group over 365 days, days since the last case, and neighborhood.

**Models.** Both sit in a pipeline that log-transforms and scales the counts and one-hot encodes the neighborhood. Logistic regression is fit with no penalty. Gradient boosting has its tree depth and learning rate tuned by 5-fold cross-validation on the training rows, scored by Brier score. A building can appear in several training folds, so the cross-validation keeps each building in one fold. The test fold is used once.

## Decisions

- **Split by time, not at random.** Training on 2021 to 2024 and testing on 2025 is what the model would face in use. A random split would put the same building in both sets.
- **Label window of 231 days.** It is the length of 2025-01-01 to 2025-08-19. Every fold uses the same length, so each label covers the same part of the year (January to mid August) and heating-season effects match the test fold. The data ends partway through Aug 20, so that day is left out.
- **Only buildings with a past complaint.** The table has no row for a building with no complaint in the prior year, so the model ranks known buildings and cannot find new ones.
- **No "still open" feature.** Closure dates are unreliable in the older years (70% of 2020 housing cases have none, against 11% in 2023), and dropping the feature changed test AUC by 0.001.
- **No penalty on the logistic model.** There are 34 inputs and 15,000 rows. Ridge, elastic net and lasso all scored within 0.007 AUC of plain logistic, with the same cross-validated Brier score (lasso dropped 6 to 12 of the 34 inputs).
- **log1p on counts.** The median count is 1 and the maximum is 60.
- **Brier score for tuning.** It rewards probabilities that are accurate, not only well ordered.
- **Buildings with no neighborhood are dropped.** It removes one row.
- **Baselines first.** A constant and a lookup on past count show how much the models add.

## Limits

- A complaint is not a violation. Some tenants report more than others, and the result partly measures who calls 311.
- The 2021 fold takes its features from 2020, a year of lockdowns and unusual 311 traffic.
- One test year. The gain over the baseline could move in another year.
- Address matching is approximate. Different spellings of one street stay separate buildings.
- No unit counts, so large buildings with many units are not adjusted for.

## Data

[`fmazzoni/boston311-data`](https://huggingface.co/datasets/fmazzoni/boston311-data) on Hugging Face, from the City of Boston's open 311 data. The raw files are not committed. MIT license for the code.
