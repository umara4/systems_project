"""Report figures for one direction:

Needs the outputs of train_models.py and evaluate_test.py. Requires seaborn and shap
(uv add seaborn shap). Writes PNGs to challenge/outputs/<direction>/figures/.
Run:  python src/make_figures.py --direction A_to_B      (or B_to_A)
"""
import argparse

import joblib
import matplotlib
matplotlib.use("Agg")                      # write files only, no window needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.calibration import calibration_curve
from sklearn.metrics import confusion_matrix, log_loss, precision_recall_curve

from preprocessing_split_data import DIRECTIONS, build_datasets, run_dir
from window_eval import EARLY, LABEL_SHIFT, LATE, window_target

RANDOM_STATE = 42

LONG_LABELS = {
    "lr_raw": "Logistic Regression (Raw)",
    "lr_trend": "Logistic Regression (Trend)",
    "random_forest": "Random Forest",
    "xgboost": "XGBoost",
}
SHORT_LABELS = {"lr_raw": "LR (Raw)", "lr_trend": "LR (Trend)", "random_forest": "Random Forest", "xgboost": "XGBoost"}
THREE = {                                   # models shown in the confusion-matrix and lift figures
    "lr_trend": "Logistic Regression (Trend Features)",
    "random_forest": "Random Forest",
    "xgboost": "XGBoost",
}


def save(fig_dir, name):
    plt.tight_layout()
    plt.savefig(fig_dir / name, dpi=150, bbox_inches="tight")
    plt.close("all")


# 1. Clinical trade-off: F2 vs alert-hours per patient-day ---------------------
def fig_tradeoff(summary, hospital, fig_dir):
    fig, ax1 = plt.subplots(figsize=(8.5, 5.5), dpi=120)
    order = list(SHORT_LABELS)
    labels = list(SHORT_LABELS.values())
    x = np.arange(len(order))
    width = 0.36

    f2_vals = [summary.loc[m, "f2"] for m in order]
    alert_vals = [summary.loc[m, "alert_hours_per_patient_day"] for m in order]

    rects1 = ax1.bar(x - width / 2, f2_vals, width, label="Window F2 Score (Higher is Better)", color="mediumorchid")
    ax1.set_ylabel("F2 Score", color="mediumorchid", fontsize=11, fontweight="bold")
    ax1.tick_params(axis="y", labelcolor="mediumorchid")
    ax1.set_ylim([0, max(f2_vals) * 1.25])

    ax2 = ax1.twinx()
    rects2 = ax2.bar(x + width / 2, alert_vals, width, label="Alert Hours / Patient-Day (Lower is Better)", color="teal")
    ax2.set_ylabel("Alert Hours per Patient-Day", color="teal", fontsize=11, fontweight="bold")
    ax2.tick_params(axis="y", labelcolor="teal")
    ax2.set_ylim([0, max(alert_vals) * 1.25])

    for r in rects1:
        ax1.text(r.get_x() + r.get_width() / 2, r.get_height() + 0.004, f"{r.get_height():.3f}", ha="center", fontsize=9)
    for r in rects2:
        ax2.text(r.get_x() + r.get_width() / 2, r.get_height() + 0.1, f"{r.get_height():.2f}h", ha="center", fontsize=9)

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=11)
    plt.title(f"Clinical Trade-Off on {hospital}: Detection Performance vs. Alarm Burden", fontsize=12, fontweight="bold")
    save(fig_dir, "fig1_clinical_tradeoff.png")


# 2. Precision-recall curves with bootstrap intervals --------------------------
def fig_pr_curves(summary, test_proba, keep_test, y_test, hospital, fig_dir):
    colors = {"lr_raw": "royalblue", "lr_trend": "darkorange", "random_forest": "seagreen", "xgboost": "mediumvioletred"}
    plt.figure(figsize=(8, 6), dpi=120)
    for name, label in LONG_LABELS.items():
        # precision and recall only on the scored rows (keep_test)
        precision, recall, _ = precision_recall_curve(y_test[keep_test], test_proba[name][keep_test])
        auc_val, ci_low, ci_high = summary.loc[name, ["test_pr_auc", "ci_low", "ci_high"]]
        plt.plot(recall, precision, color=colors[name],
                 label=f"{label} (AUC = {auc_val:.4f}, 95% CI: [{ci_low:.4f}, {ci_high:.4f}])")

    baseline = y_test[keep_test].mean()
    plt.axhline(y=baseline, color="r", linestyle="--", label=f"No-Skill Baseline ({baseline:.4f})")
    plt.xlabel("Recall", fontsize=11)
    plt.ylabel("Precision", fontsize=11)
    plt.title(f"Precision-Recall Curves on {hospital} (with 95% Bootstrap CIs)", fontsize=12, fontweight="bold")
    plt.legend(loc="upper right", fontsize=9, frameon=True)
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.0])
    save(fig_dir, "fig2_precision_recall_curves.png")


# 3. Confusion matrices on the scored window rows ------------------------------
def fig_confusion_window(models, test_proba, keep_test, y_test, hospital, fig_dir):
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    for ax, (name, label) in zip(axes, THREE.items()):
        proba = test_proba[name][keep_test]
        y_true = y_test[keep_test]
        threshold = models[name]["threshold"]
        y_pred = (proba >= threshold).astype(int)

        cm = confusion_matrix(y_true, y_pred)
        cm_percentages = cm / cm.sum() * 100          # percent of all evaluated test rows
        labels = np.array([
            [f"{cm[0, 0]:d}\n({cm_percentages[0, 0]:.2f}%)", f"{cm[0, 1]:d}\n({cm_percentages[0, 1]:.2f}%)"],
            [f"{cm[1, 0]:d}\n({cm_percentages[1, 0]:.2f}%)", f"{cm[1, 1]:d}\n({cm_percentages[1, 1]:.2f}%)"],
        ])
        sns.heatmap(cm, annot=labels, fmt="", cmap="Greens", cbar=False,
                    xticklabels=["no alert", "alert"], yticklabels=["not in window", "in window"], ax=ax)
        ax.set_title(f"{label}\n(Threshold = {threshold:.2f})")
        ax.set_xlabel("Model Output")
        ax.set_ylabel("True Label")
    plt.suptitle(f"Confusion Matrices on {hospital} (Test Window Rows Only)", fontsize=16, y=1.05)
    save(fig_dir, "fig3_confusion_matrices_window_rows.png")


# 4. Calibration curves ---------------------------------------------------------
def fig_calibration(test_proba, keep_test, y_test, hospital, fig_dir):
    colors = {"lr_raw": "#7f7f7f", "lr_trend": "#1f77b4", "random_forest": "#ff7f0e", "xgboost": "#2ca02c"}
    plt.figure(figsize=(8, 6), dpi=120)
    for name, label in LONG_LABELS.items():
        proba = test_proba[name][keep_test]
        y_true = y_test[keep_test]
        nll = log_loss(y_true, proba)
        # quantile bins so high-probability bins aren't starved of samples
        prob_true, prob_pred = calibration_curve(y_true, proba, n_bins=10, strategy="quantile")
        plt.plot(prob_pred, prob_true, marker="o", linewidth=2, color=colors[name], label=f"{label} (NLL = {nll:.4f})")
    plt.plot([0, 1], [0, 1], linestyle="--", color="black", alpha=0.6, label="Perfectly Calibrated")
    plt.xlabel("Mean Predicted Probability", fontsize=11)
    plt.ylabel("Observed Sepsis Window Fraction", fontsize=11)
    plt.title(f"Calibration Curves on {hospital} (Quantile Bins)", fontsize=12, fontweight="bold")
    plt.legend(loc="upper left", frameon=True)
    plt.grid(True, linestyle=":", alpha=0.6)
    save(fig_dir, "fig4_calibration_curves.png")


# 5. Detection lead time and episode sensitivity -------------------------------
def fig_lead_time(test, test_proba, models, hospital, fig_dir):
    test_df = test[["patient_id", "SepsisLabel"]].copy()
    test_df["pred_idx"] = test_df.groupby("patient_id").cumcount()
    first_one = test_df["pred_idx"].where(test_df["SepsisLabel"] == 1).groupby(test_df["patient_id"]).transform("min")
    test_df["sepsis_onset_idx"] = first_one + LABEL_SHIFT
    test_df["t_rel"] = test_df["pred_idx"] - test_df["sepsis_onset_idx"]

    septic = test_df[test_df["sepsis_onset_idx"].notna()]
    total_septic = septic["patient_id"].nunique()
    window = septic[(septic["t_rel"] >= -EARLY) & (septic["t_rel"] <= LATE)].copy()

    lead_time_data, episode_stats = [], {}
    for name, label in SHORT_LABELS.items():
        window["proba"] = test_proba[name][window.index]
        alarms = window[window["proba"] >= models[name]["threshold"]]
        first_alarms = alarms.groupby("patient_id")["t_rel"].min().reset_index()
        first_alarms["Model"] = label
        lead_time_data.append(first_alarms)
        caught = first_alarms["patient_id"].nunique()
        episode_stats[label] = (caught, caught / total_septic * 100)
    plot_df = pd.concat(lead_time_data, ignore_index=True)

    order = list(SHORT_LABELS.values())
    palette = dict(zip(order, ["royalblue", "darkorange", "seagreen", "mediumvioletred"]))
    plt.figure(figsize=(9, 6), dpi=120)
    ax = sns.boxplot(
        x="Model", y="t_rel", hue="Model", data=plot_df, order=order, hue_order=order, palette=palette, legend=False,
        showmeans=True,
        meanprops={"marker": "o", "markerfacecolor": "white", "markeredgecolor": "black", "markersize": 7},
    )
    for i, label in enumerate(order):               # episode sensitivity above each box
        caught, pct = episode_stats[label]
        ax.text(i, 3.4, f"Caught: {pct:.1f}%\n({caught}/{total_septic})", ha="center", va="bottom",
                fontsize=9.5, fontweight="bold")
    plt.axhline(y=0, color="red", linestyle="--", linewidth=1.5, label="Clinical Onset (t = 0)")
    plt.ylabel("First Alarm Time Relative to Onset (Hours)", fontsize=11)
    plt.xlabel("")
    plt.title(f"Detection Lead Time & Episode Sensitivity on {hospital}", fontsize=12, fontweight="bold", pad=15)
    plt.ylim([-13, 5.2])
    plt.grid(True, axis="y", linestyle=":", alpha=0.6)
    plt.legend(loc="lower right")
    save(fig_dir, "fig5_lead_time_episode_sensitivity.png")


# 6. Lift curves ----------------------------------------------------------------
def fig_lift(test_proba, keep_test, y_test, hospital, fig_dir):
    plt.figure(figsize=(8, 6))
    y_true_test = y_test[keep_test]
    baseline_rate = y_true_test.mean()
    for name, label in THREE.items():
        proba = test_proba[name][keep_test]
        df_temp = pd.DataFrame({"y_true": y_true_test, "proba": proba})
        df_temp = df_temp.sort_values(by="proba", ascending=False).reset_index(drop=True)   # most likely first

        df_temp["cumulative_positives"] = df_temp["y_true"].cumsum()
        df_temp["sample_index"] = df_temp.index + 1
        df_temp["percentage_sample"] = df_temp["sample_index"] / len(df_temp)
        # Lift = (cumulative positives / samples selected) / baseline positive rate
        df_temp["lift"] = (df_temp["cumulative_positives"] / df_temp["sample_index"]) / baseline_rate

        plt.plot(df_temp["percentage_sample"] * 100, df_temp["lift"], label=label)
    plt.axhline(y=1, color="red", linestyle="--", label="No-Skill Baseline (Lift = 1)")
    plt.xlabel("Percentage of Patients Contacted / Alerted (%)")
    plt.ylabel("Lift")
    plt.title(f"Lift Curves on {hospital} (Test Window Rows Only)")
    plt.legend(loc="upper right")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.xlim([0.0, 100.0])
    save(fig_dir, "fig6_lift_curves.png")


# 7. SHAP summary for XGBoost ---------------------------------------------------
def fig_shap(models, test, hospital, fig_dir):
    import shap

    xgb_model = models["xgboost"]["model"]
    xgb_cols = models["xgboost"]["cols"]

    # sample 300 unique patients from the test split (reproducible) and take all their hourly rows
    rng = np.random.default_rng(RANDOM_STATE)
    unique_pids = test["patient_id"].unique()
    sampled_pids = rng.choice(unique_pids, size=min(300, len(unique_pids)), replace=False)
    X_test_sample = test[test["patient_id"].isin(sampled_pids)][xgb_cols]
    print(f"SHAP sample: {len(sampled_pids)} patients ({len(X_test_sample):,} hourly rows)")

    shap_values = shap.TreeExplainer(xgb_model).shap_values(X_test_sample)

    plt.figure(figsize=(10, 7), dpi=120)
    shap.summary_plot(shap_values, X_test_sample, max_display=10, show=False)
    plt.title(f"Top 10 Predictors of Sepsis Risk — XGBoost ({hospital} Test Set)", fontsize=12, fontweight="bold", pad=15)
    plt.xlabel("SHAP Value (Impact on Log-Odds of Sepsis)", fontsize=11)
    save(fig_dir, "fig7_shap_xgboost.png")


# 8. Patient-level confusion matrices ------------------------------------------
def fig_patient_confusion(test, test_proba, models, hospital, fig_dir):
    # patient-level ground truth and relative time offsets for the test split
    test_df = test[["patient_id", "ICULOS", "SepsisLabel"]].copy()
    test_df["pos"] = test_df.groupby("patient_id").cumcount()
    first_one = test_df["pos"].where(test_df["SepsisLabel"] == 1).groupby(test_df["patient_id"]).transform("min")
    test_df["rel"] = test_df["pos"] - (first_one + LABEL_SHIFT)

    patient_summary = test_df.groupby("patient_id").agg(is_septic=("SepsisLabel", "max")).reset_index()

    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5), dpi=120)
    for ax, (name, label) in zip(axes, THREE.items()):
        threshold = models[name]["threshold"]
        test_df["alarm"] = (test_proba[name] >= threshold).astype(int)

        # septic patients: valid detection = alarm inside [-12, +3]
        in_window = (test_df["rel"] >= -EARLY) & (test_df["rel"] <= LATE)
        septic_caught = test_df[in_window].groupby("patient_id")["alarm"].max().rename("caught_in_window")
        # non-septic patients: false alarm = any alarm during the stay
        any_alarm = test_df.groupby("patient_id")["alarm"].max().rename("any_alarm")

        df_p = patient_summary.merge(septic_caught, on="patient_id", how="left")
        df_p = df_p.merge(any_alarm, on="patient_id", how="left")

        y_true_p = df_p["is_septic"].to_numpy()
        y_pred_p = np.where(
            df_p["is_septic"] == 1,
            df_p["caught_in_window"].fillna(0).astype(int),
            df_p["any_alarm"].astype(int),
        )
        cm = confusion_matrix(y_true_p, y_pred_p)
        tn, fp, fn, tp = cm.ravel()
        ep_sens = tp / (tp + fn) * 100
        spec = tn / (tn + fp) * 100

        row_pcts = cm / cm.sum(axis=1, keepdims=True) * 100      # percent of each true class
        labels = np.array([
            [f"{tn:,}\n({row_pcts[0, 0]:.1f}% of healthy)", f"{fp:,}\n({row_pcts[0, 1]:.1f}% of healthy)"],
            [f"{fn:,}\n({row_pcts[1, 0]:.1f}% of septic)", f"{tp:,}\n({row_pcts[1, 1]:.1f}% of septic)"],
        ])
        sns.heatmap(cm, annot=labels, fmt="", cmap="Greens", cbar=False,
                    xticklabels=["No Timely Alert", "Alerted"], yticklabels=["Non-Septic Patient", "Septic Patient"],
                    ax=ax, annot_kws={"size": 10.5})
        ax.set_title(f"{label} (Thresh = {threshold:.2f})\nEpisode Sensitivity: {ep_sens:.1f}% | Specificity: {spec:.1f}%",
                     fontsize=11, fontweight="bold")
        ax.set_xlabel("Patient-Level Outcome", fontsize=10.5)
        ax.set_ylabel("True Patient Status", fontsize=10.5)
    plt.suptitle(f"Patient-Level Confusion Matrices on {hospital} (N = {len(patient_summary):,} Patients)",
                 fontsize=14, fontweight="bold", y=1.02)
    save(fig_dir, "fig8_patient_level_confusion_matrices.png")


def main(direction):
    out_dir = run_dir(direction)
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(exist_ok=True)
    hospital = DIRECTIONS[direction]["test_hospital"]

    models = joblib.load(out_dir / "models.joblib")
    test_proba = joblib.load(out_dir / "test_proba.joblib")
    summary = pd.read_csv(out_dir / "test_results.csv", index_col=0)

    _, _, final, _, _ = build_datasets(direction)
    test = final["test"]
    del final
    keep_test, y_test = window_target(test)
    for name, p in test_proba.items():
        assert len(p) == len(test), f"{name}: probabilities do not match the test rows (rerun evaluate_test.py)"

    fig_tradeoff(summary, hospital, fig_dir)
    fig_pr_curves(summary, test_proba, keep_test, y_test, hospital, fig_dir)
    fig_confusion_window(models, test_proba, keep_test, y_test, hospital, fig_dir)
    fig_calibration(test_proba, keep_test, y_test, hospital, fig_dir)
    fig_lead_time(test, test_proba, models, hospital, fig_dir)
    fig_lift(test_proba, keep_test, y_test, hospital, fig_dir)
    fig_shap(models, test, hospital, fig_dir)
    fig_patient_confusion(test, test_proba, models, hospital, fig_dir)
    print(f"Figures saved to {fig_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--direction", choices=list(DIRECTIONS), default="A_to_B")
    main(parser.parse_args().direction)
