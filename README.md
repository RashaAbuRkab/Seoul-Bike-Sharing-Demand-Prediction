# Seoul Bike Sharing Demand Prediction

**Machine learning project · regression · Python and scikit-learn**

Explore how time, weather and seasonal attributes relate to bike-rental demand and evaluate regression models. The original notebook includes feature engineering, exploratory plots, linear regression, regularization, scaling and dimensionality-reduction experiments.

## Reproducible baseline (added December 2026)

The new baseline script is a separate implementation. It preserves the original notebook while providing a straightforward evaluation workflow:

- Parse and sort observations by date; keep later dates for the held-out test set.
- Fit missing-value handling, scaling and categorical encoding on training data.
- Compare Ridge regression with a mean-demand baseline.
- Export MAE, RMSE, R² and the train/test date boundaries to JSON.

### Run

Provide your own permitted copy of the Seoul bike-sharing CSV (the original notebook reads it from Google Drive; the dataset is not included in this repository). It must include `Date` and `Rented Bike Count` columns.

```bash
pip install -r requirements.txt
python train_baseline.py --csv SeoulBikeData.csv --out metrics.json
python -m unittest -v test_train_baseline.py
```

Use `--encoding utf-8` if that matches your CSV.

## Files

- [train_baseline.py](./train_baseline.py) — chronological regression workflow.
- [test_train_baseline.py](./test_train_baseline.py) — synthetic-data tests for date split and missing target handling.
- [requirements.txt](./requirements.txt) — baseline dependencies.
- [SeoulBikeSharingDemandPrediction.ipynb](./SeoulBikeSharingDemandPrediction.ipynb) — original exploratory notebook.

## Validation and limitations

The new pipeline passed synthetic-data tests locally. It has not been evaluated against the real dataset during this update, and no new real-world model-performance numbers are claimed. The original notebook contains exploratory random splits and experimental transformations; their metrics should not be presented as a validated forecasting benchmark. A chronological test is more appropriate for future-demand evaluation, but any use of weather inputs at inference must also reflect what information is available at prediction time.

---
Part of [Rasha Abu Rkab's portfolio](https://rasha-abu-rkab-portfolio.boundlesspage16.chatgpt.site).
