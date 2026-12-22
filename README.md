# Retail Demand Forecaster

Forecasts the next **6 weeks of daily sales** for each of **1,115 Rossmann drugstores**. Three approaches (a simple baseline, gradient-boosted trees and a neural network) are compared on a time-based test set with no data leakage.

## Results (hidden 6-week test set: 2015-06-20 to 2015-07-31)

| Model | RMSPE ↓ | MAE (€ per store per day) ↓ | vs baseline |
|---|---|---|---|
| Baseline: per-store weekday average of the last 6 weeks | 0.2481 | 1,260 | — |
| LightGBM | 0.1392 | **648** | 43.9% better |
| PyTorch MLP with store embeddings | 0.1365 | 673 | 45.0% better |
| **Ensemble (average of LightGBM + MLP)** | **0.1320** | — | **46.8% better** |

**Takeaways**
- Both models roughly halve the baseline's error.
- The two metrics disagree. The MLP is slightly better on RMSPE, a percentage error that weighs small stores more. LightGBM is better on MAE, an error in euros that weighs big stores more. Which one is "best" depends on which mistakes cost the business more.
- Averaging the two models beats both of them, because trees and neural networks make different kinds of mistakes.
- **Honest caveats:** these are single runs with a fixed seed, and the gap between the two models is small. LightGBM was refit on all training weeks; the MLP was trained without the final 6 validation weeks. The fair conclusion is that the two models are about equal and best combined.

## Approach

1. **Data**: [Rossmann Store Sales](https://www.kaggle.com/c/rossmann-store-sales) on Kaggle, with 1,017,209 store-days from 2013-01-01 to 2015-07-31, plus store metadata.
2. **Cleaning**: closed days are always 0 sales, so they are removed from training. At prediction time a closed store is forecast as 0, with no model needed.
3. **Leakage control**
   - Time-based split, never shuffled: the last 6 weeks are the test set and stay hidden until the final evaluation.
   - Validation for early stopping is cut from the end of the training period, never from the test set.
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
- [ ] Week 4: error analysis by store type and season
- [ ] Serve the model as an API, then test it on real StockWhisk inventory data

## Tech

Python · pandas · NumPy · LightGBM · PyTorch · Matplotlib · Google Colab
