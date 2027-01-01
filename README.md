---
title: Paris 2024 Olympics
emoji: 🏅
colorFrom: blue
colorTo: yellow
sdk: gradio
sdk_version: 6.34.0
python_version: "3.13"
app_file: app.py
pinned: false
---

# Paris 2024 Olympics: analytics and medal predictor

A Gradio application on the [Paris 2024 Olympic Summer Games dataset](https://www.kaggle.com/datasets/piterfm/paris-2024-olympic-summer-games).
It combines a filterable dashboard with a model that estimates an athlete's chance of a medal. Training and live
predictions are tracked in Weights & Biases.

| Link | Address |
|---|---|
| Live app | [Gradio public link](https://80e92bda81bde510ce.gradio.live) (temporary: runs from a team PC and expires after about a week) |
| W&B project | [hameya-esi-sba/paris-2024-olympics](https://forge.coreweave.com/wandb/hameya-esi-sba/paris-2024-olympics) |
| Video demo | _to add_ |
| Team | Benaissa Mohamed Abdelhak, Rezig Mohamed Nadjib (ESI-SBA, 2SC AISD, Group 4) |

## Run it

Tested with Python 3.13 and 3.15.

```bash
pip install -r requirements.txt
python download_data.py     # Kaggle files into data/
python train.py             # trains, compares, writes artifacts/model.joblib
python app.py               # http://127.0.0.1:7860
python -m pytest            # tests, on synthetic data
```

## The application

| Tab | Content |
|---|---|
| Overview | KPIs, medal donut, top 10 standings, full medal table |
| World and continents | Choropleth, continent > country > sport > medal treemap, grouped comparison bars |
| Athletes | Searchable profile card, age violin/box plots, gender split by sport |
| Schedule and venues | Gantt timeline (all days or one day), venue map and list |
| Medal predictor (AI) | Custom inputs, probability, confidence, explanation, feedback buttons |
| Monitoring | Live prediction distribution, latency, drift, votes |

The country, sport and medal filters update the first four tabs. Schedules have no country column, so a country filter
keeps the sports in which that country competed.

## The model

**Question:** given what is known from the entry list, will this athlete win a medal in this discipline?

**Inputs:** age, gender, height, number of events, delegation size, squad size, number of athletes and nations in the
discipline, and the smoothed medal rate of the country and of the discipline.

**Method:** logistic regression and random forest baselines, then a random search over histogram gradient boosting.
Selection uses 5-fold cross-validated log-loss. The final model is the average of five fold models.

**Against leakage:** team-mates share a result, so all splits are grouped by country and discipline. Medal rates
are computed on training rows only, and out of fold for the training rows themselves.

**Confidence:** how closely the five models agree. **Explanation:** Shapley values estimated by permutation sampling.

**Results** (8,730 training rows, 2,415 test rows, 18.5% medallists):

| Cross-validation | Log-loss | ROC AUC | PR AUC |
|---|---|---|---|
| Logistic regression | 0.454 | 0.681 | 0.325 |
| Random forest | 0.464 | 0.653 | 0.268 |
| Gradient boosting (best of 20) | 0.453 | 0.664 | 0.285 |

On the test set, the final model reaches a ROC AUC of 0.710, a PR AUC of 0.341 and a log-loss of
0.458 (0.496 without a model). Among the 10% of athletes with the highest scores,
43% won a medal. The signal is real but moderate: an entry list says little about form or past results.
Boosting was selected on log-loss by a hair: logistic regression ranks athletes slightly better in cross-validation.

**Limits:** one edition of the Games only, and the country medal rate comes from those same Games. The model describes
what went with success in Paris. It does not forecast another edition.

## Weights & Biases

| Requirement | Where |
|---|---|
| Runs, sweep, loss curves | `train.py`: one run per trial; `--wandb-sweep` uses a native W&B sweep |
| Dataset and model versions | Artifacts `paris-2024-dataset` and `medal-predictor`, linked to the Model Registry when online |
| Live monitoring | `olympics/tracking.py`: inputs, probability, latency, PSI drift and votes for every prediction |

Set `WANDB_API_KEY` to send runs online (`WANDB_ENTITY` and `WANDB_PROJECT` are optional). Without a key, runs are saved
in `wandb/` and can be sent later with `wandb sync --sync-all`. On Hugging Face Spaces, add the key as a **secret**.

## Data notes

- The Kaggle files are not in the repository. `app.py` downloads them on first start if they are missing.
- Profile photos are not in the dataset, so the card shows initials. An `image_url` column in `athletes.csv` would be used.
- The source writes 0 for an unknown height or weight; these are treated as missing.
- Venue coordinates and the country-to-continent table were added by hand in `olympics/geo.py`. Coordinates are approximate.
