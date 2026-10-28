"""
train_growth_model.py
Initial training for the Smart Agriculture multimodal growth model.

DATA USED
  1. dataset/green_gram_growth_dataset.csv   -> sensor features + labels
                                               (image columns are SYNTHETIC)
  2. dataset/real_image_features.csv         -> REAL camera images, no labels

The CSV rows and the real photos are NOT paired, so a photo is never glued
to a CSV row. Instead the real photos are used to CALIBRATE the image
columns: the synthetic image values are rank-mapped onto the real camera's
value range, so the model learns on the same scale your live camera
produces. Real labelled data (sensor + photo + measured height) is added
later by retrain_growth_model.py.

Every run writes:
  reports/training_report_<time>.txt, reports/latest_training_report.txt
  reports/growth_model_history.txt   (one block appended per run)

Usage:
  python train_growth_model.py
  python train_growth_model.py --no-calibrate
"""

import argparse
from datetime import datetime
from pathlib import Path
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import Pipeline

BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "dataset"
MODEL_DIR = BASE_DIR / "ml_models"
REPORT_DIR = BASE_DIR / "reports"

CSV_PATH = DATASET_DIR / "green_gram_growth_dataset.csv"
REAL_IMAGE_CSV = DATASET_DIR / "real_image_features.csv"
MODEL_PATH = MODEL_DIR / "growth_model.pkl"
HISTORY_PATH = REPORT_DIR / "growth_model_history.txt"

SENSOR_FEATURES = [
    "ph", "npk_nitrogen", "npk_phosphorus", "npk_potassium",
    "temperature", "humidity", "soil_moisture", "day_number",
]
IMAGE_FEATURES = [
    "greenness_score", "leaf_coverage_percent", "leaf_area_norm",
]
FEATURES = SENSOR_FEATURES + IMAGE_FEATURES
TARGETS = ["height_cm", "yield_per_acre_kg"]

# "Accuracy" for a regression model = share of predictions inside a tolerance.
TOLERANCE_TEXT = {
    "height_cm": "within +/-2 cm",
    "yield_per_acre_kg": "within +/-10 %",
}


def make_pipeline():
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", RandomForestRegressor(
            n_estimators=300,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1,
        )),
    ])


def within_tolerance(target, y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    if target == "height_cm":
        ok = np.abs(y_true - y_pred) <= 2.0
    else:
        ok = np.abs(y_true - y_pred) <= 0.10 * np.abs(y_true)
    return round(float(ok.mean()) * 100, 2)


def metrics(y_true, y_pred, target="height_cm"):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    out = {
        "mae": round(float(mean_absolute_error(y_true, y_pred)), 3),
        "rmse": round(float(np.sqrt(mean_squared_error(y_true, y_pred))), 3),
        "accuracy_percent": within_tolerance(target, y_true, y_pred),
        "rows": int(len(y_true)),
    }
    # R2 is unreliable on very few rows, so it is shown only from 10 rows up
    out["r2_percent"] = (
        round(float(r2_score(y_true, y_pred)) * 100, 2)
        if len(y_true) >= 10 else None
    )
    return out


def fmt(value, suffix=""):
    return "n/a" if value is None else f"{value}{suffix}"


# ── real image calibration ───────────────────────────────────────────────────

def load_real_images():
    if not REAL_IMAGE_CSV.exists():
        return None
    real = pd.read_csv(REAL_IMAGE_CSV)
    cols = ["greenness_score", "leaf_coverage_percent"]
    if any(c not in real.columns for c in cols):
        return None
    real = real.dropna(subset=cols)
    return real if len(real) >= 10 else None


def calibrate_to_real(df, real):
    """Rank-map synthetic image columns onto the real camera's range."""
    out = df.copy()
    gap = {}
    for col in ("greenness_score", "leaf_coverage_percent"):
        gap[col] = {
            "synthetic_mean": round(float(df[col].mean()), 2),
            "synthetic_max": round(float(df[col].max()), 2),
            "real_mean": round(float(real[col].mean()), 2),
            "real_max": round(float(real[col].max()), 2),
        }
        ranks = df[col].rank(method="average", pct=True).to_numpy()
        out[col] = np.round(np.quantile(real[col].to_numpy(), ranks), 2)
    # keep the same relation the live pipeline uses: norm = coverage / 100
    out["leaf_area_norm"] = np.round(out["leaf_coverage_percent"] / 100.0, 4)
    return out, gap


def load_baseline(csv_path=CSV_PATH, calibrate=True):
    """Return (baseline_df, info). Generates the CSV if it is missing."""
    csv_path = Path(csv_path)
    if not csv_path.exists():
        print("CSV not found. Generating the documented baseline...")
        from generate_growth_dataset import generate
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        generate(n_rows=3000, seed=42).to_csv(csv_path, index=False)

    df = pd.read_csv(csv_path)
    missing = [c for c in FEATURES + TARGETS if c not in df.columns]
    if missing:
        raise ValueError("CSV missing columns: " + ", ".join(missing))
    df = df.replace([np.inf, -np.inf], np.nan)

    info = {"csv": str(csv_path), "calibrated": False, "real_images": 0, "gap": {}}
    real = load_real_images() if calibrate else None
    if real is not None:
        df, gap = calibrate_to_real(df, real)
        info.update(calibrated=True, real_images=int(len(real)), gap=gap)
    return df, info


# ── report helpers ───────────────────────────────────────────────────────────

def write_report(lines, prefix, latest_name):
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    text = "\n".join(lines)
    (REPORT_DIR / f"{prefix}_{stamp}.txt").write_text(text, encoding="utf-8")
    (REPORT_DIR / latest_name).write_text(text, encoding="utf-8")
    return REPORT_DIR / f"{prefix}_{stamp}.txt"


def append_history(lines):
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    with HISTORY_PATH.open("a", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n" + "=" * 70 + "\n")


# ── training ─────────────────────────────────────────────────────────────────

def train(csv_path=CSV_PATH, calibrate=True):
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    df, info = load_baseline(csv_path, calibrate)
    df = df.dropna(subset=TARGETS).copy()
    if len(df) < 20:
        raise ValueError("At least 20 labelled rows are required.")

    X = df[FEATURES].apply(pd.to_numeric, errors="coerce")
    results, models, importances = {}, {}, {}

    for target in TARGETS:
        y = pd.to_numeric(df[target])
        X_tr, X_te, y_tr, y_te = train_test_split(
            X, y, test_size=0.20, random_state=42
        )
        model = make_pipeline()
        model.fit(X_tr, y_tr)
        res = metrics(y_te, model.predict(X_te), target)
        res["train_rows"] = int(len(X_tr))
        res["test_rows"] = int(len(X_te))

        cv = cross_val_score(make_pipeline(), X, y, cv=5, scoring="r2")
        res["cv_r2_percent_mean"] = round(float(cv.mean()) * 100, 2)
        res["cv_r2_percent_std"] = round(float(cv.std()) * 100, 2)

        results[target] = res
        models[target] = model
        importances[target] = sorted(
            zip(FEATURES, model.named_steps["model"].feature_importances_),
            key=lambda kv: -kv[1],
        )
        print(f"{target}: {res}")

    trained_at = datetime.now().isoformat(timespec="seconds")
    bundle = {
        "models": models,
        "features": FEATURES,
        "sensor_features": SENSOR_FEATURES,
        "image_features": IMAGE_FEATURES,
        "targets": TARGETS,
        "metrics": results,
        "trained_at": trained_at,
        "trained_ts": time.time(),
        "training_csv": info["csv"],
        "image_calibrated": info["calibrated"],
        "real_images_used": info["real_images"],
        "live_rows_used": 0,
        "model_version": "multimodal-rf-v2",
        "note": (
            "Baseline labels are synthetic. Metrics below describe the "
            "synthetic baseline, not field performance."
        ),
    }
    joblib.dump(bundle, MODEL_PATH)

    lines = [
        "SMART AGRICULTURE - INITIAL TRAINING REPORT",
        f"Date: {trained_at}",
        f"Model version: {bundle['model_version']}",
        "",
        "DATA",
        f"  Baseline CSV rows : {len(df)}  (SYNTHETIC labels and image columns)",
        f"  Real photos used  : {info['real_images']}  (unlabelled, used only to calibrate image scale)",
        f"  Image calibration : {'ON' if info['calibrated'] else 'OFF'}",
        f"  Features          : {', '.join(FEATURES)}",
        "",
    ]
    if info["gap"]:
        lines.append("REAL vs SYNTHETIC IMAGE SCALE (before calibration)")
        for col, g in info["gap"].items():
            lines.append(
                f"  {col}: synthetic mean {g['synthetic_mean']} (max {g['synthetic_max']})"
                f"  | real mean {g['real_mean']} (max {g['real_max']})"
            )
        lines.append("")

    for target, r in results.items():
        lines += [
            f"TARGET: {target}",
            f"  R2 (20% hold-out)       : {fmt(r['r2_percent'], '%')}",
            f"  R2 (5-fold CV)          : {r['cv_r2_percent_mean']}% +/- {r['cv_r2_percent_std']}",
            f"  Accuracy ({TOLERANCE_TEXT[target]}) : {r['accuracy_percent']}%",
            f"  MAE                     : {r['mae']}",
            f"  RMSE                    : {r['rmse']}",
            f"  Train / test rows       : {r['train_rows']} / {r['test_rows']}",
            "  Top features            : "
            + ", ".join(f"{n} ({v:.2f})" for n, v in importances[target][:5]),
            "",
        ]
    lines += [
        "NOTES",
        "  - R2 is a regression metric; 'Accuracy' here is the share of",
        "    predictions inside the stated tolerance, not classification accuracy.",
        "  - These scores come from SYNTHETIC labels. Real performance is",
        "    measured on live data by retrain_growth_model.py.",
    ]

    path = write_report(lines, "training_report", "latest_training_report.txt")
    append_history([
        f"[{trained_at}] INITIAL TRAINING  baseline={len(df)} real_photos={info['real_images']}",
        *[f"  {t}: R2 {fmt(r['r2_percent'], '%')} | accuracy {r['accuracy_percent']}% | MAE {r['mae']}"
          for t, r in results.items()],
    ])
    print(f"\nSaved model : {MODEL_PATH}")
    print(f"Saved report: {path}")
    print(f"History     : {HISTORY_PATH}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default=str(CSV_PATH))
    parser.add_argument("--no-calibrate", action="store_true")
    args = parser.parse_args()
    train(Path(args.csv), calibrate=not args.no_calibrate)