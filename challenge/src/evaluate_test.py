"""Evaluate the frozen models on the held-out test hospital. Run ONCE per direction, after train_models.py.

Nothing is tuned here: each model keeps the settings and threshold chosen on the validation split.
Intervals are 95% patient-level bootstrap (200 resamples per model).
alert_hours_per_patient_day = share of hourly rows with an alert x 24 (not a count of separate alert episodes).

Outputs in challenge/outputs/<direction>/: test_results.csv, test_proba.joblib
Run:  python src/evaluate_test.py --direction A_to_B      (or B_to_A)
"""
import argparse

import joblib
import pandas as pd

from preprocessing_split_data import DIRECTIONS, build_datasets, run_dir
from window_eval import evaluate, evaluate_episode_sensitivity, paired_bootstrap, window_target


def main(direction):
    out_dir = run_dir(direction)
    models = joblib.load(out_dir / "models.joblib")
    val_results = pd.read_csv(out_dir / "val_results.csv", index_col=0)

    _, _, final, _, _ = build_datasets(direction)
    test = final["test"]
    keep_test, y_test = window_target(test)
    test_ids = test["patient_id"].to_numpy()

    print(f"direction {direction}: test {DIRECTIONS[direction]['test']}")
    print(f"test rows {len(test):,} (kept for scoring: {keep_test.sum():,})")
    print(f"no-skill window PR-AUC on the test set: {y_test[keep_test].mean():.4f}")

    test_results, test_proba = {}, {}
    for name, m in models.items():
        proba = m["model"].predict_proba(test[m["cols"]])[:, 1]
        res = evaluate(keep_test, y_test, proba, m["threshold"])
        boot = paired_bootstrap(keep_test, y_test, test_ids, {name: proba}, reference=name)
        res["ci_low"], res["ci_high"] = boot.loc[name, "ci_low"], boot.loc[name, "ci_high"]
        res["val_pr_auc"] = float(val_results.loc[name, "pr_auc"])
        res["alert_hours_per_patient_day"] = float((proba >= m["threshold"]).mean() * 24)
        res.update(evaluate_episode_sensitivity(test, proba, m["threshold"]))
        test_proba[name], test_results[name] = proba, res
        print(f"  {name}: test PR-AUC {res['pr_auc']:.4f} ({res['ci_low']:.4f}-{res['ci_high']:.4f})")

    summary = pd.DataFrame(test_results).T.rename(columns={"pr_auc": "test_pr_auc"})
    summary["change_vs_val"] = summary["test_pr_auc"] - summary["val_pr_auc"]
    summary.to_csv(out_dir / "test_results.csv")
    joblib.dump(test_proba, out_dir / "test_proba.joblib")

    cols = ["test_pr_auc", "ci_low", "ci_high", "val_pr_auc", "change_vs_val", "f2", "precision", "recall",
            "threshold", "alert_hours_per_patient_day", "episode_sensitivity", "septic_patients_caught",
            "total_septic_patients"]
    print("\nAll models side by side")
    print(summary[cols].round(4).to_string())
    print(f"\nSaved to {out_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--direction", choices=list(DIRECTIONS), default="A_to_B")
    main(parser.parse_args().direction)
