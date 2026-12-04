# Analysis guide

> [!NOTE]
> **The Goal**
> We turn raw simulator drives into driving features and match them to the clinician's assessment
>
> - **Regression** checks how well the features predict the ratings & scores
> - **ANOVA** compares the ratings & scores across T1, T2 and T3

Run from the project folder in CMD/PowerShell. README contains setup and input paths

## 1. Prepare

- **Inputs** - raw drives + REDCap assessment + `redcap_mapping.csv`
- **Config** - you can change the paths, split seed (`11`) and test fraction (`.2`) in `settings.csv`. All visits from 1 person stay together
- **Run** - `.venv\Scripts\python.exe run_project.py prepare`
- **Outputs** - cleaned drives in `outputs/data/`. Open `outputs/data/model_inputs/model_data.csv`
  - 1 row per drive/visit with features, ratings, scores and split/fold
  - Already have this table? `prepare` keeps the feature values and updates the ratings and split. Move it out first if you want to rebuild features

## 2. Regression

- **Inputs** - `model_data.csv` from *prepare*
- **Config** - 1 row in `experiments.csv` = 1 experiment
  - `enabled`: `true` runs the row. Mixed Ridge and General Ridge are on by default
  - `feature_set`: what goes into the model. Pick a set from `feature_sets.csv`
  - `target_set`: which ratings to test and add into a custom score. Pick a set from `target_sets.csv`. The 2 demo rows use the assessment scores from `scores.csv`
  - `model`: `linear`, `ridge` or `neural_net`. Ridge and NN use `alpha`. NN also uses `hidden_layers` (1 size per line), `max_iter` and `seed`
  - `test_all_ratings`: test every rating. `test_feature_subsets`: also try smaller combos of features. Both are off by default
- **Run** - `.venv\Scripts\python.exe run_project.py regression`
- **Outputs** - newest regression folder in `outputs/runs/`
  - `validation/` and `test/` each have metrics and predictions
  - In `metrics.csv`, you can compare `mae` with `baseline_mae`

## 3. ANOVA

- **Inputs** - REDCap assessment + tables from *prepare*
- **Config** - `settings.csv` has the assessment path and ANOVA settings. Keep the defaults for a normal run
- **Run** - `.venv\Scripts\python.exe run_project.py anova`
- **Outputs** - newest `all_clinician_visit_changes__…` folder in `outputs/runs/`
  - `metrics.csv`: means for T1/2/3 and p-values
  - `clinician_scores.csv`: the assessment values you used
