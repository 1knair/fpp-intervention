"""Read config/*.csv and do the selected analysis"""
import argparse
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
from shutil import copy2
import pandas as pd

from src.prepare_data import prepare_data
from src.modeling.anova import run_anova
from src.modeling.regression import run_regression

ROOT = Path(__file__).resolve().parent


# LOAD EXPERIMENTS: CSV -> dict of experiment settings
# _row = 1 CSV row, _cols = column names

def load_experiments(csv_path):
    experiments_df = pd.read_csv(csv_path, dtype=str, keep_default_na=False)
    feature_sets_df = pd.read_csv(csv_path.parent / "feature_sets.csv", dtype=str, keep_default_na=False)
    target_sets_df = pd.read_csv(csv_path.parent / "target_sets.csv", dtype=str, keep_default_na=False)

    # JOIN: each experiment -> its actual feature and rating lists
    experiments_df = experiments_df.merge(feature_sets_df[["feature_set", "features"]], on="feature_set", how="left", validate="many_to_one")
    experiments_df = experiments_df.merge(target_sets_df, on="target_set", how="left", validate="many_to_one")
    if experiments_df["features"].isna().any(): raise ValueError("CHECK CSV: feature set name not found")
    if experiments_df["ratings"].isna().any(): raise ValueError("CHECK CSV: target set name not found")

    bool_dict = {"true": True, "false": False}

    experiments_dict = {}

    # PARSE: 1 joined row -> 1 experiment dict
    for exp_row in experiments_df.itertuples(index=False):
        # PARSE: feature-set cell -> list of feature col names
        feature_cols = []
        for col in exp_row.features.splitlines(): feature_cols.append(col)

        # PARSE: target-set cell -> list of rating col names
        rating_cols = []
        for col in exp_row.ratings.splitlines(): rating_cols.append(col)

        exp_dict = {
            "enabled": bool_dict[exp_row.enabled.lower()],
            "feature_set": exp_row.feature_set,
            "target_set": exp_row.target_set,
            "features": feature_cols,
            "ratings": rating_cols,
            "score_name": exp_row.score_name,
            "model": exp_row.model,
            "test_all_ratings": bool_dict[exp_row.test_all_ratings.lower()],
            "test_feature_subsets": bool_dict[exp_row.test_feature_subsets.lower()],
            "notes": exp_row.notes,
        }
        if exp_row.alpha: exp_dict["alpha"] = float(exp_row.alpha)
        if exp_row.hidden_layers:
            layer_sizes = []
            for size in exp_row.hidden_layers.splitlines(): layer_sizes.append(int(size))
            exp_dict["hidden_layers"] = layer_sizes
        if exp_row.max_iter: exp_dict["max_iter"] = int(exp_row.max_iter)
        if exp_row.seed: exp_dict["seed"] = int(exp_row.seed)

        experiments_dict[exp_row.experiment] = exp_dict

    # OUTPUT: experiment name -> settings dict
    return experiments_dict


# RUN: prepare data/features, run reg or compare visits

if __name__ == "__main__":
    # COMMAND: require prepare, regression or anova
    parser = argparse.ArgumentParser(description="Prepare raw drives and features, run regression, or run ANOVA")
    parser.add_argument("command", choices=["prepare", "regression", "anova"])
    args = parser.parse_args()

    # LOAD: CSV settings -> settings_dict
    config_dir = ROOT / "config"
    settings_df = pd.read_csv(config_dir / "settings.csv", dtype=str, keep_default_na=False)
    settings_srs = settings_df.set_index("setting")["value"]
    settings_dict = settings_srs.to_dict()
    data_dir = ROOT / settings_dict["data_dir"]
    settings_dict["model_data"] = str(data_dir / "model_inputs/model_data.csv")
    settings_dict["model_data_info"] = str(data_dir / "model_inputs/model_data_sources.json")
    results_dir = ROOT / settings_dict["results_dir"]

    command = args.command

    if command == "prepare":
        prepare_data(ROOT, config_dir, settings_dict)
    elif command == "anova":
        run_dir = run_anova(
            assessment_file=ROOT / settings_dict["assessment_file"],
            permutations=int(settings_dict["anova_permutations"]),
            seed=int(settings_dict["anova_seed"]),
            results_dir=results_dir,
            model_data_file=ROOT / settings_dict["model_data"],
            input_dir=data_dir / "model_inputs",
        )

    elif command == "regression":
        experiments_dict = load_experiments(config_dir / "experiments.csv")
        scores_df = pd.read_csv(config_dir / "scores.csv")
        score_limits_dict = {}
        for score_row in scores_df.itertuples(index=False): score_limits_dict[score_row.score] = [score_row.min, score_row.max]


        stamp = datetime.now(ZoneInfo("America/New_York")).strftime("%Y-%m-%d_%H-%M-%S_%f")
        run_dir = results_dir / f"{settings_dict['run_name']}__{stamp}"

        run_regression(
            experiments_dict=experiments_dict,
            score_limits_dict=score_limits_dict,
            run_dir=run_dir,
            data_path=ROOT / settings_dict["model_data"],
            data_info_path=ROOT / settings_dict["model_data_info"],
        )
    else:
        raise ValueError('pick prepare, regression or anova')

    if command != "prepare":
        # SAVE: keep the settings used for this run
        saved_config_dir = run_dir / "config"
        saved_config_dir.mkdir(exist_ok=True)
        for csv_path in config_dir.glob("*.csv"): copy2(csv_path, saved_config_dir / csv_path.name)
