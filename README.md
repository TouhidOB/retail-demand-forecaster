# Retail Demand Forecaster

Forecasts the next **6 weeks of daily sales** for each of **1,115 Rossmann drugstores**, and checks the model against a simple baseline on a time-based test set with no data leakage.

## Results (hidden 6-week test set: 2015-06-20 to 2015-07-31)

| Model | RMSPE ↓ | MAE (€ per store per day) ↓ |
|---|---|---|
| Baseline: per-store weekday average of the last 6 weeks | 0.2481 | 1,260 |
| **LightGBM** | **0.1392** | **648** |

**LightGBM cuts the baseline RMSPE by 43.9%** and roughly halves the average error in euros.

Validation RMSPE was 0.126 and test RMSPE 0.139. The test score is slightly worse, which is expected, since the model never saw those weeks.

## Approach

1. **Data**: [Rossmann Store Sales](https://www.kaggle.com/c/rossmann-store-sales) on Kaggle, with 1,017,209 store-days from 2013-01-01 to 2015-07-31, plus store metadata.
2. **Cleaning**: closed days are always 0 sales, so they are removed from training. At prediction time a closed store is forecast as 0, with no model needed.
3. **Leakage control**
   - Time-based split, never shuffled: the last 6 weeks are the test set and stay hidden until the final evaluation.
   - Validation for early stopping is cut from the end of the training period, never from the test set.
   - The Customers column is excluded, because it is only known after the day ends.
   - An assert checks that train and test dates never overlap.
4. **Features**: calendar parts (year, month, day, week of year, weekday), promotions (Promo, Promo2, how long Promo2 has run, whether this is a Promo2 restart month), holidays, store type and assortment, competitor distance, and how long the competitor has been open.
5. **Model**: LightGBM on log1p(sales), with Store as a categorical feature and early stopping at 346 trees. It is then refit on all training weeks.
6. **Metrics**: RMSPE (the official Rossmann metric, a percentage error that is fair to small stores) and MAE (euros, easy to explain to a business).

## How to run

1. Open P1_Retail_Demand_Forecaster.ipynb in Google Colab.
2. Get a Kaggle API token (Kaggle → Settings → API) and accept the [competition rules](https://www.kaggle.com/competitions/rossmann-store-sales/rules).
3. In Colab, add a Secret named KAGGLE_API_TOKEN and turn on notebook access.
4. Runtime → Run all.

The dataset is not included in this repo, as the Kaggle competition rules do not allow redistributing it.

## Roadmap

- [x] Week 1: exploration, closed-day handling, time-based split
- [x] Week 2: seasonal baseline and LightGBM
- [ ] Week 3: PyTorch model (MLP with store embeddings) and a comparison table
- [ ] Week 4: error analysis by store type and season
- [ ] Serve the model as an API, then test it on real StockWhisk inventory data

## Tech

Python · pandas · NumPy · LightGBM · Matplotlib · Google Colab
