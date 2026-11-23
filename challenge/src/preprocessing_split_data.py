import pandas as pd
from pathlib import Path
import joblib

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = PROJECT_ROOT / "challenge" / "data"

OUTPUT_DIR = PROJECT_ROOT / "challenge" / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

VITALS = ["HR", "O2Sat", "Temp", "SBP", "MAP", "DBP", "Resp"]
LABS = ["BUN", "Creatinine", "Phosphate", "Hct", "Hgb", "WBC"]
BIOMARKERS = VITALS + LABS
KEEP = ["patient_id", "ICULOS", "SepsisLabel"]
LAG = 6
WINDOW = 6

# One entry per direction: which folder and which files are train / validation / test
DIRECTIONS = {
    "A_to_B": {"folder": "parquet_split", "train": "train_A", "val": "validation_A", "test": "test_B",
               "test_hospital": "Hospital B"},
    "B_to_A": {"folder": "parquet_split_reverse", "train": "train_B", "val": "validation_B", "test": "test_A",
               "test_hospital": "Hospital A"},
}
SPLIT_ROLES = ["train", "val", "test"]

def run_dir(direction):
    """Output folder for one direction (created if needed)."""
    d = OUTPUT_DIR / direction
    d.mkdir(parents=True, exist_ok=True)
    return d


def load_split(direction, role):
    cfg = DIRECTIONS[direction]
    path = DATA_ROOT / cfg["folder"] / f"{cfg[role]}.parquet"
    assert path.exists(), f"File not found: {path} (check DIRECTIONS)"
    df = pd.read_parquet(path)
    df = df[KEEP + BIOMARKERS].sort_values(["patient_id", "ICULOS"]).reset_index(drop=True)
    df["SepsisLabel"] = df["SepsisLabel"].astype(int)
    assert not df.duplicated(["patient_id", "ICULOS"]).any(), f"{path.name}: duplicate hours"
    return df


def make_features(df, vitals=VITALS, labs=LABS):
    biomarkers = vitals + labs
    pid = df["patient_id"]
    new = {}                                   # new columns are collected here and added once at the end

    # 1) Flags and lab trend use RAW values, so they come before the forward fill
    for c in biomarkers:
        new[f"{c}_measured"] = df[c].notna().astype(int)
    for c in labs:
        seen = df[c].notna()
        change = df.loc[seen].groupby("patient_id")[c].diff()       # change between consecutive measurements
        new[f"{c}_change_prev"] = change.reindex(df.index).groupby(pid).ffill()

    # 2) Forward fill within each patient
    filled = df.groupby("patient_id")[biomarkers].ffill()

    # 3) Vital sign trends on the filled series (backward-looking only)
    g = filled.groupby(pid)
    for c in vitals:
        new[f"{c}_diff{LAG}"] = filled[c] - g[c].shift(LAG)
        new[f"{c}_rollmean{WINDOW}"] = g[c].rolling(WINDOW, min_periods=1).mean().reset_index(level=0, drop=True)
        new[f"{c}_rollstd{WINDOW}"] = g[c].rolling(WINDOW, min_periods=2).std().reset_index(level=0, drop=True)

    out = df.copy()
    out[biomarkers] = filled                   # overwriting existing columns doesn't fragment the frame
    return pd.concat([out, pd.DataFrame(new, index=df.index)], axis=1)


def build_datasets(direction="A_to_B"):
    raw = {role: load_split(direction, role) for role in SPLIT_ROLES}

    # No patient may appear in two splits
    ids = {role: set(df["patient_id"]) for role, df in raw.items()}
    for a, b in [("train", "val"), ("train", "test"), ("val", "test")]:
        assert not (ids[a] & ids[b]), f"patients shared between {a} and {b}"

    # Build features (NaN remains where a patient has no history yet)
    feat = {role: make_features(df) for role, df in raw.items()}
    feature_cols = [c for c in feat["train"].columns if c not in KEEP]

    # values + flags + lab changes + 3 trends per vital
    expected = 2 * len(BIOMARKERS) + len(LABS) + 3 * len(VITALS)
    assert len(feature_cols) == expected, f"{len(feature_cols)} feature columns, expected {expected}"
    empty = [c for c in feature_cols if feat["train"][c].isna().all()]
    assert not empty, f"All-NaN in the training split: {empty}"

    # Only the TRAINING medians are used, and they are applied to all three splits
    train_medians = feat["train"][feature_cols].median()
    final = {}
    for role, df in feat.items():
        out = df.copy()
        out[feature_cols] = out[feature_cols].fillna(train_medians)
        assert out[feature_cols].isna().sum().sum() == 0, f"{role}: NaN left after median fill"
        final[role] = out
    return raw, feat, final, feature_cols, train_medians

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--direction", choices=list(DIRECTIONS), default="A_to_B")
    args = parser.parse_args()

    raw, feat, final, FEATURE_COLS, train_medians = build_datasets(args.direction)

    joblib.dump({"feature_cols": FEATURE_COLS, "train_medians": train_medians},
                run_dir(args.direction) / "preprocessing.joblib")

    # save the cleaned data (features + median-filled, exactly what the models train on)
    cfg = DIRECTIONS[args.direction]
    clean_dir = DATA_ROOT / "clean" / args.direction
    clean_dir.mkdir(parents=True, exist_ok=True)
    for role, df in final.items():
        df.to_parquet(clean_dir / f"{cfg[role]}.parquet", index=False)
    print(f"clean data saved to {clean_dir}")
    
    # Causality check: a patient's first 20 hours must not change if later rows are removed
    counts = raw["train"]["patient_id"].value_counts()
    check_id = counts[counts > 30].index[0]
    one = raw["train"][raw["train"]["patient_id"] == check_id].reset_index(drop=True)
    pd.testing.assert_frame_equal(
        make_features(one).iloc[:20].reset_index(drop=True),
        make_features(one.iloc[:20]).reset_index(drop=True),
    )
    print("causality check passed")

    # check if patient data contains gaps greater than one hour
    for name, df in raw.items():
        gaps = df.groupby("patient_id")["ICULOS"].diff().dropna()
        print(f"{name}: max gap between consecutive rows (hours) = {gaps.max()}")
        assert gaps.max() == 1, f"{name}: rows are not consecutive hours"
    
    # statistics per split
    measured_cols = [f"{c}_measured" for c in BIOMARKERS]
    rows = {}
    for name in raw:
        f, d = feat[name], final[name]
        n_values = len(f) * len(BIOMARKERS)
        raw_missing = int((f[measured_cols] == 0).sum().sum())
        left = int(f[BIOMARKERS].isna().sum().sum())          # NaN left after forward fill
        per_patient = d.groupby("patient_id")["SepsisLabel"].max()
        rows[name] = {
            "rows": len(d),
            "patients": d["patient_id"].nunique(),
            "sepsis patients (%)": round(per_patient.mean() * 100, 2),
            "sepsis rows (%)": round(d["SepsisLabel"].mean() * 100, 2),
            "biomarker values missing in raw data (%)": round(raw_missing / n_values * 100, 1),
            "filled by forward fill": raw_missing - left,
            "left for median fill (biomarkers)": left,
            "NaN in features after median fill": int(d[FEATURE_COLS].isna().sum().sum()),
        }
    print(pd.DataFrame(rows))
