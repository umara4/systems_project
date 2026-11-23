"""Train and tune all four models on the training hospital (same logic as the Colab notebook).

For each model: fit on the training split for every setting in a small grid, score by window PR-AUC on the
validation split, then choose the F2-optimal alert threshold on the validation split.
The test split is not used here.

Outputs in challenge/outputs/<direction>/: models.joblib, val_results.csv, grid_<model>.csv
Run:  python src/train_models.py --direction A_to_B      (or B_to_A)
"""
import argparse

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import ParameterGrid
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from preprocessing_split_data import BIOMARKERS, DIRECTIONS, build_datasets, run_dir
from window_eval import evaluate, tune_threshold, window_pr_auc, window_target

RANDOM_STATE = 42


def main(direction):
    out_dir = run_dir(direction)
    _, _, final, feature_cols, _ = build_datasets(direction)
    train, val = final["train"], final["val"]
    y_train = train["SepsisLabel"]
    keep_val, y_val = window_target(val)

    raw_cols = BIOMARKERS + [f"{c}_measured" for c in BIOMARKERS]    # filled values + measured flags
    trend_cols = feature_cols                                        # raw + trend features

    # XGBoost's counterpart of class_weight="balanced"
    spw = round(float((y_train == 0).sum() / (y_train == 1).sum()), 1)

    print(f"direction {direction}: train {DIRECTIONS[direction]['train']} | validation {DIRECTIONS[direction]['val']}")
    print(f"train rows {len(train):,} | validation rows {len(val):,} (kept for scoring: {keep_val.sum():,})")
    print(f"validation window positives: {y_val[keep_val].mean():.2%} (this is the no-skill PR-AUC)")
    print(f"scale_pos_weight: {spw}")

    lr_grid = {"C": [0.001, 0.01, 0.05, 0.1, 1.0, 10.0], "class_weight": [None, "balanced"]}

    def build_lr(params):
        return make_pipeline(
            StandardScaler(),
            LogisticRegression(solver="liblinear", max_iter=1000, random_state=RANDOM_STATE, **params),
        )

    def build_rf(params):
        return RandomForestClassifier(
            n_estimators=200, max_samples=0.3, n_jobs=-1, random_state=RANDOM_STATE, **params
        )

    def build_xgb(params):
        return XGBClassifier(
            learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
            tree_method="hist", n_jobs=-1, random_state=RANDOM_STATE, **params,
        )

    # name: (feature columns, parameter grid, model builder)
    specs = {
        "lr_raw": (raw_cols, lr_grid, build_lr),
        "lr_trend": (trend_cols, lr_grid, build_lr),
        "random_forest": (trend_cols, {
            "max_depth": [16, 24],
            "min_samples_leaf": [100, 200, 400],
            "class_weight": [None, "balanced_subsample"],
        }, build_rf),
        "xgboost": (trend_cols, {
            "max_depth": [3, 4], "n_estimators": [300, 500], "scale_pos_weight": [1.0, spw],
        }, build_xgb),
    }

    models, val_results = {}, {}      # frozen models (with thresholds) and their validation metrics
    for name, (cols, grid, build) in specs.items():
        print(f"\n=== {name}: {len(cols)} features, {len(ParameterGrid(grid))} configurations ===")
        grid_rows, best_score = [], -1.0
        for params in ParameterGrid(grid):
            model = build(params)
            model.fit(train[cols], y_train)
            proba = model.predict_proba(val[cols])[:, 1]
            score = window_pr_auc(keep_val, y_val, proba)
            print(f"  {params} -> val window PR-AUC {score:.4f}")
            grid_rows.append({**params, "val_window_pr_auc": score})
            if score > best_score:
                best_score, best_params, best_model, best_proba = score, params, model, proba

        threshold, _ = tune_threshold(keep_val, y_val, best_proba)
        models[name] = {"model": best_model, "cols": cols, "params": best_params, "threshold": threshold}
        val_results[name] = evaluate(keep_val, y_val, best_proba, threshold)
        print(f"  best: {best_params} -> val window PR-AUC {best_score:.4f}, threshold {threshold:.2f}")

        pd.DataFrame(grid_rows).sort_values("val_window_pr_auc", ascending=False).to_csv(
            out_dir / f"grid_{name}.csv", index=False
        )

    joblib.dump(models, out_dir / "models.joblib")
    val_table = pd.DataFrame(val_results).T
    val_table.to_csv(out_dir / "val_results.csv")
    print(f"\nValidation summary ({direction}); no-skill window PR-AUC {y_val[keep_val].mean():.4f}")
    print(val_table.round(4).to_string())
    print(f"\nSaved to {out_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--direction", choices=list(DIRECTIONS), default="A_to_B")
    main(parser.parse_args().direction)
