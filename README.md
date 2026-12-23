# Retail Demand Forecaster

Forecasts the next **6 weeks of daily sales** for each of **1,115 Rossmann drugstores**. Three approaches (a simple baseline, gradient-boosted trees and a neural network) are compared on a time-based test set with no data leakage. An error analysis then shows where the forecasts fail and why.

## Results (hidden 6-week test set: 2015-06-20 to 2015-07-31)

| Model | RMSPE ↓ | MAE (€ per store per day) ↓ | vs baseline |
|---|---|---|---|
| Baseline: per-store weekday average of the last 6 weeks | 0.2481 | 1,260 | — |
| LightGBM | 0.1392 | **648** | 43.9% better |
| PyTorch MLP with store embeddings | 0.1365 | 673 | 45.0% better |
| **Ensemble (average of LightGBM + MLP)** | **0.1320** | — | **46.8% better** |

```mermaid
xychart-beta
    title "Test RMSPE by model (lower is better)"
    x-axis ["Baseline", "LightGBM", "PyTorch MLP", "Ensemble"]
    y-axis "RMSPE" 0 --> 0.26
    bar [0.248, 0.139, 0.137, 0.132]
```

**Takeaways**
- Both models roughly halve the baseline's error.
- The two metrics disagree. The MLP is slightly better on RMSPE, a percentage error that weighs small stores more. LightGBM is better on MAE, an error in euros that weighs big stores more. Which one is "best" depends on which mistakes cost the business more.
- Averaging the two models beats both of them, because trees and neural networks make different kinds of mistakes.
- **Honest caveats:** these are single runs with a fixed seed, and the gap between the two models is small. LightGBM was refit on all training weeks; the MLP was trained without the final 6 validation weeks. The fair conclusion is that the two models are about equal and best combined.

## Error analysis (Week 4)

All numbers below are for the ensemble on the test weeks.

**By weekday: Saturdays are the hardest.** Monday to Wednesday sit around 0.115 RMSPE with almost no bias. Saturday reaches 0.176, with forecasts on average about 7% too high. Sunday looks worse still, but only 193 store-days are open on Sundays, too few to trust.

```mermaid
xychart-beta
    title "Ensemble test RMSPE by weekday"
    x-axis ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun*"]
    y-axis "RMSPE" 0 --> 0.2
    bar [0.115, 0.113, 0.116, 0.125, 0.133, 0.176, 0.180]
```
<sub>*Sunday: only 193 open store-days in the test weeks.</sub>

**Other splits**
- Promo days are easier to forecast than non-promo days (0.121 vs 0.140 RMSPE).
- Store types differ only a little (0.109 to 0.139 RMSPE).

**A fix that failed, and why that matters.** I tried scaling each weekday's forecast by a correction factor. To avoid leakage, the factors were learned on the validation weeks, not the test weeks. On validation, Saturday showed no bias at all (factor 1.004), so the test-period Saturday over-forecast was not a stable pattern. Applying the factors made the test score worse (0.1320 → 0.1458), so the correction was dropped. Had the factors been taken from the test set, the score would have looked better on paper but would not hold up on new weeks.

**The worst stores are hit by events the data does not record.** The median store's RMSPE is 0.114, but a handful of stores are far worse:

| Store | Test RMSPE | What the data shows |
|---|---|---|
| 292 | 1.145 | Normal sales until late June, then a one-off spike to about 29,000 (about 5× normal), then sales fall to about 2,000 and the store stops opening before the test period ends. This looks like a closing-down sale. |
| 909 | 0.739 | Closed for 186 days (reopened 2015-01-02) and again for 17 days (reopened 2015-07-18). After reopening it sold far more than forecast (15,828 vs 9,846 on average). |
| 782 | 0.590 | Over-forecast on average (5,301 actual vs 5,935 forecast). |
| 876 | 0.474 | Only 22 open test days; under-forecast on average (11,256 actual vs 9,112 forecast). |

These 4 stores (0.4% of all stores) raise the overall RMSPE from 0.1271 to 0.1320. That is a diagnostic only. The headline result above includes every store, because dropping hard cases after seeing the test set would be cherry-picking.

**What would help next**
- Features that describe store events, such as days since the store reopened, or a flag after a long closure.
- Treating stores that are about to close or have just reopened separately, or flagging them for a human to check.
- Walk-forward backtesting across several 6-week windows (winter, spring, summer, autumn), to tell stable error patterns apart from one-off ones before correcting them.

## Approach

1. **Data**: [Rossmann Store Sales](https://www.kaggle.com/c/rossmann-store-sales) on Kaggle, with 1,017,209 store-days from 2013-01-01 to 2015-07-31, plus store metadata.
2. **Cleaning**: closed days are always 0 sales, so they are removed from training. At prediction time a closed store is forecast as 0, with no model needed.
3. **Leakage control**
   - Time-based split, never shuffled: the last 6 weeks are the test set and stay hidden until the final evaluation.
   - Validation for early stopping, and for any correction factors, is cut from the end of the training period, never from the test set.
   - The Customers column is excluded, because it is only known after the day ends.
   - Neural-network scaling (fill values, mean, standard deviation) is learned from training rows only.
   - An assert checks that train and test dates never overlap.
4. **Features**: calendar parts (year, month, day, week of year, weekday), promotions (Promo, Promo2, how long Promo2 has run, whether this is a Promo2 restart month), holidays, store type and assortment, competitor distance, and how long the competitor has been open.
5. **LightGBM**: trained on log1p(sales), with Store as a categorical feature and early stopping at 346 trees. It is then refit on all training weeks.
6. **PyTorch MLP**
   - Learned embeddings for 10 category columns, with width = min(50, labels / 2). Store gets a 50-number vector.
   - Inputs: the embeddings plus 6 standardised number features.
   - Layers: 256 → 128 → 1, with ReLU and 10% dropout. About 109k weights.
   - Training: Adam (lr 1e-3), batches of 2,048 rows, early stopping (best epoch 7 of 9).
7. **Metrics**: RMSPE (the official Rossmann metric) and MAE (euros, easy to explain to a business).

## How to run

1. Open P1_Retail_Demand_Forecaster.ipynb in Google Colab.
2. Get a Kaggle API token (Kaggle → Settings → API) and accept the [competition rules](https://www.kaggle.com/competitions/rossmann-store-sales/rules).
3. In Colab, add a Secret named KAGGLE_API_TOKEN and turn on notebook access.
4. Runtime → Run all (about 8 minutes on a free CPU).

The dataset is not included in this repo, as the Kaggle competition rules do not allow redistributing it.

## Roadmap

- [x] Week 1: exploration, closed-day handling, time-based split
- [x] Week 2: seasonal baseline and LightGBM
- [x] Week 3: PyTorch MLP with store embeddings, model comparison and ensemble
- [x] Week 4: error analysis by weekday, store type and promo; bias-correction test; worst-store investigation
- [ ] Walk-forward backtesting across seasons
- [ ] Store-event features (days since reopening, closure flags)
- [ ] Serve the model as an API, then test it on real StockWhisk inventory data

## Tech

Python · pandas · NumPy · LightGBM · PyTorch · Matplotlib · Google Colab
