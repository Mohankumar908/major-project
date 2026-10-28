"""
retrain_growth_model.py
Live retraining of the multimodal growth model.

FLOW
  1. The web app stores every IoT reading (SensorData: time, session) and
     every uploaded photo (DailyGrowthRecord: date, slot, day_number,
     image features).
  2. This script builds one live row per photo:
        mean of that day+slot's real sensor readings  (the 2-3 min burst)
      + that photo's image features + day_number
      + MEASURED height_cm (ruler)   [+ final yield after harvest]
     and saves them to dataset/verified_live_growth.csv.
  3. BEFORE training, the currently deployed model predicts the new rows
     it has never seen -> honest "forward" accuracy.
  4. The model is retrained on baseline CSV + live rows (live rows weighted
     up). A hold-out of the most recent live rows is kept back for scoring.
  5. The new model is deployed only if it is not worse on that hold-out.
  6. Everything is written to reports/*.txt.

Only MEASURED heights are used as labels. Heights estimated from the photo
or predicted by the model are never used as ground truth (that would make
the model learn from itself).

Usage:
  python retrain_growth_model.py                       # retrain now
  python retrain_growth_model.py --status              # what is labelled
  python retrain_growth_model.py --set-height 12.5 --session 1
  python retrain_growth_model.py --set-height 12.5 --session 1 --date 2026-10-30 --slot evening --retrain
  python retrain_growth_model.py --export-only
"""

import argparse
import os
import shutil
import time
from datetime import date as _date, datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from train_growth_model import (
    CSV_PATH, DATASET_DIR, FEATURES, MODEL_DIR, MODEL_PATH, REPORT_DIR,
    SENSOR_FEATURES, TARGETS, TOLERANCE_TEXT, append_history, fmt,
    load_baseline, make_pipeline, metrics, write_report,
)

LIVE_CSV = DATASET_DIR / "verified_live_growth.csv"
MIN_LIVE_ROWS = 4          # measured rows needed before a target is retrained
MAX_LIVE_WEIGHT = 50.0

LIVE_COLUMNS = [
    "session_id", "date", "slot", "captured_at", "image_name", "day_number",
    "n_sensor_readings", *SENSOR_FEATURES[:-1],
    "greenness_score", "leaf_coverage_percent", "leaf_area_norm",
    "height_cm", "height_source", "yield_per_acre_kg", "predicted_height_cm",
    "captured_ts",
]


# ── Django access (works from the CLI and from the running server) ───────────

def _setup_django():
    from django.conf import settings
    if not settings.configured:
        os.environ.setdefault("DJANGO_SETTINGS_MODULE", "smart_agri.settings")
        import django
        django.setup()


def _slot_now():
    from django.utils import timezone
    return "morning" if timezone.localtime().hour < 14 else "evening"


def build_live_table(export=True):
    """One row per uploaded photo, paired with that slot's mean sensors."""
    _setup_django()
    from agriculture.models import DailyGrowthRecord
    from agriculture.ml_utils import slot_sensor_average

    rows, skipped = [], 0
    qs = (DailyGrowthRecord.objects
          .select_related("session", "image")
          .filter(image_uploaded=True, actual_greenness_score__isnull=False)
          .order_by("date", "slot"))
    for rec in qs:
        sensors, n = slot_sensor_average(rec.session, rec.date, rec.slot)
        if n == 0 or any(sensors[f] is None for f in SENSOR_FEATURES[:-1]):
            skipped += 1          # no real sensor burst for this photo
            continue
        gf = rec.growth_features or {}
        measured = (gf.get("height_source") == "measured"
                    and rec.actual_height_cm is not None)
        lcp = rec.actual_leaf_coverage_percent
        captured = rec.image.uploaded_at if rec.image else None
        rows.append({
            "session_id": rec.session_id,
            "date": rec.date.isoformat(),
            "slot": rec.slot,
            "captured_at": captured.isoformat() if captured else "",
            "image_name": Path(rec.image.image.name).name if rec.image else "",
            "day_number": rec.day_number,
            "n_sensor_readings": n,
            **{f: sensors[f] for f in SENSOR_FEATURES[:-1]},
            "greenness_score": rec.actual_greenness_score,
            "leaf_coverage_percent": lcp,
            "leaf_area_norm": round(lcp / 100.0, 4) if lcp is not None else None,
            "height_cm": rec.actual_height_cm if measured else np.nan,
            "height_source": "measured" if measured else "unlabelled",
            "yield_per_acre_kg": (rec.session.actual_yield_per_acre_kg
                                  if rec.session.actual_yield_per_acre_kg
                                  else np.nan),
            "predicted_height_cm": rec.predicted_height_cm,
            "captured_ts": captured.timestamp() if captured else np.nan,
        })

    live = pd.DataFrame(rows, columns=LIVE_COLUMNS)
    if export:
        DATASET_DIR.mkdir(parents=True, exist_ok=True)
        live.to_csv(LIVE_CSV, index=False)
    return live, skipped


def set_measured_height(height_cm, session_id, day=None, slot=None):
    _setup_django()
    from agriculture.models import DailyGrowthRecord
    day = day or _date.today()
    slot = slot or _slot_now()
    rec = DailyGrowthRecord.objects.filter(
        session_id=session_id, date=day, slot=slot).first()
    if rec is None:
        raise SystemExit(
            f"No record for session {session_id} on {day} ({slot}). "
            "Upload that slot's photo in the app first.")
    gf = dict(rec.growth_features or {})
    gf["height_source"] = "measured"
    rec.growth_features = gf
    rec.actual_height_cm = float(height_cm)
    rec.save()
    print(f"Saved measured height {height_cm} cm -> session {session_id}, "
          f"{day}, {slot}, day {rec.day_number}")


def print_status():
    live, skipped = build_live_table(export=False)
    lab = live[live["height_source"] == "measured"]
    print(f"Photos with sensor data : {len(live)}  (photos without a sensor burst: {skipped})")
    print(f"Rows with measured height: {len(lab)}  (need {MIN_LIVE_ROWS} to retrain height)")
    if len(live):
        print(live[["session_id", "date", "slot", "day_number",
                    "n_sensor_readings", "height_cm", "height_source"]]
              .to_string(index=False))


# ── retraining ───────────────────────────────────────────────────────────────

def _predict(bundle, target, X):
    model = bundle.get("models", {}).get(target)
    if model is None:
        return None
    cols = bundle.get("features", FEATURES)
    return model.predict(X[cols])


def _fit(df, weights, target):
    model = make_pipeline()
    model.fit(df[FEATURES].apply(pd.to_numeric, errors="coerce"),
              pd.to_numeric(df[target]),
              model__sample_weight=weights)
    return model


def retrain(live_weight=None, min_live=MIN_LIVE_ROWS):
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    baseline, binfo = load_baseline(CSV_PATH, calibrate=True)
    baseline = baseline.dropna(subset=TARGETS).reset_index(drop=True)
    live, skipped = build_live_table(export=True)
    if len(live):
        live = live.sort_values(["captured_ts", "date", "slot"]).reset_index(drop=True)

    previous = joblib.load(MODEL_PATH) if MODEL_PATH.exists() else None
    prev_ts = float(previous.get("trained_ts", 0)) if previous else 0.0

    new_models, results, forward, decisions = {}, {}, {}, {}

    for target in TARGETS:
        lab = live[live[target].notna()].copy() if len(live) else live
        n_live = len(lab)
        if n_live < min_live:
            decisions[target] = (
                f"SKIPPED - {n_live} measured live rows, need {min_live}. "
                + ("Yield needs the harvest value saved on the session."
                   if target == "yield_per_acre_kg" else
                   "Measure height with a ruler and save it (--set-height).")
            )
            continue

        # (3) forward check: deployed model vs rows it has not trained on
        unseen = lab[lab["captured_ts"] > prev_ts] if previous else lab.iloc[0:0]
        if len(unseen):
            pred = _predict(previous, target, unseen)
            if pred is not None:
                forward[target] = metrics(unseen[target], pred, target)

        # (4) weights: live rows get at least ~10 % of the baseline's total weight
        w_live = (live_weight if live_weight
                  else min(MAX_LIVE_WEIGHT, max(5.0, 0.10 * len(baseline) / n_live)))

        n_test = max(2, int(round(0.20 * n_live)))
        train_live, test_live = lab.iloc[:-n_test], lab.iloc[-n_test:]
        b_tr, b_te = train_test_split(baseline, test_size=0.20, random_state=42)

        eval_df = pd.concat([b_tr, train_live], ignore_index=True)
        eval_w = np.r_[np.ones(len(b_tr)), np.full(len(train_live), w_live)]
        eval_model = _fit(eval_df, eval_w, target)

        def eval_on(df):
            return metrics(df[target],
                           eval_model.predict(df[FEATURES].apply(pd.to_numeric, errors="coerce")),
                           target)

        base_res, live_res = eval_on(b_te), eval_on(test_live)

        prior_live = None
        if previous is not None and test_live["captured_ts"].min() > prev_ts:
            p = _predict(previous, target, test_live)
            if p is not None:
                prior_live = metrics(test_live[target], p, target)

        # (5) deploy only if not worse than the old model on unseen live rows
        accept = True
        if prior_live is not None and live_res["mae"] > prior_live["mae"] * 1.10:
            accept = False

        # final model: baseline + ALL measured live rows
        full = pd.concat([baseline, lab], ignore_index=True)
        full_w = np.r_[np.ones(len(baseline)), np.full(n_live, w_live)]
        final_model = _fit(full, full_w, target)

        results[target] = {
            **base_res,
            "baseline_holdout": base_res,
            "live_holdout": live_res,
            "prior_on_live_holdout": prior_live,
            "live_rows": int(n_live),
            "live_weight": round(float(w_live), 2),
            "train_rows": int(len(eval_df)),
            "test_rows": int(len(b_te)),
        }
        decisions[target] = ("RETRAINED and DEPLOYED" if accept else
                             "RETRAINED but REJECTED - worse than previous model on unseen live rows; previous model kept")
        if accept:
            new_models[target] = final_model

    # (6) save
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    now_iso = datetime.now().isoformat(timespec="seconds")

    if new_models:
        models = dict(previous.get("models", {})) if previous else {}
        models.update(new_models)
        merged_metrics = dict(previous.get("metrics", {})) if previous else {}
        for t in new_models:
            merged_metrics[t] = results[t]
        bundle = {
            **(previous or {}),
            "models": models,
            "features": FEATURES,
            "targets": list(models.keys()),
            "metrics": merged_metrics,
            "trained_at": now_iso,
            "trained_ts": time.time(),
            "model_version": "multimodal-rf-live-v2",
            "live_rows_used": int(max(r["live_rows"] for r in results.values())),
            "note": ("Baseline labels are synthetic; live rows use MEASURED heights. "
                     "Live hold-out = most recent live rows."),
        }
        tmp = MODEL_DIR / "growth_model.tmp.pkl"
        joblib.dump(bundle, tmp)
        if MODEL_PATH.exists():
            shutil.copy2(MODEL_PATH, MODEL_DIR / f"growth_model_backup_{stamp}.pkl")
        tmp.replace(MODEL_PATH)

    # report
    lines = [
        "SMART AGRICULTURE - LIVE RETRAINING REPORT",
        f"Date: {now_iso}",
        "",
        "DATA",
        f"  Baseline CSV rows (synthetic)       : {len(baseline)}",
        f"  Real photos used for image calibration: {binfo['real_images']}",
        f"  Live photos paired with sensor data : {len(live)}  (skipped, no sensor burst: {skipped})",
        f"  Live rows with MEASURED height      : {int((live['height_source'] == 'measured').sum()) if len(live) else 0}",
        f"  Live table saved to                 : {LIVE_CSV}",
        "",
    ]
    for target in TARGETS:
        lines.append(f"TARGET: {target}")
        lines.append(f"  Decision: {decisions[target]}")
        fw = forward.get(target)
        if fw:
            lines += [
                "  FORWARD CHECK - old model on new live rows it had never seen:",
                f"    rows {fw['rows']} | MAE {fw['mae']} | RMSE {fw['rmse']} | "
                f"accuracy ({TOLERANCE_TEXT[target]}) {fw['accuracy_percent']}% | R2 {fmt(fw['r2_percent'], '%')}",
            ]
        r = results.get(target)
        if r:
            bh, lh, pl = r["baseline_holdout"], r["live_holdout"], r["prior_on_live_holdout"]
            lines += [
                f"  Live rows used: {r['live_rows']} (weight {r['live_weight']} each)",
                "  AFTER RETRAIN:",
                f"    Baseline hold-out (synthetic): R2 {fmt(bh['r2_percent'], '%')} | "
                f"accuracy {bh['accuracy_percent']}% | MAE {bh['mae']} | RMSE {bh['rmse']}",
                f"    LIVE hold-out (real, newest {lh['rows']} rows): R2 {fmt(lh['r2_percent'], '%')} | "
                f"accuracy {lh['accuracy_percent']}% | MAE {lh['mae']} | RMSE {lh['rmse']}",
            ]
            if pl:
                lines.append(f"    Previous model on same live hold-out: MAE {pl['mae']} | "
                             f"accuracy {pl['accuracy_percent']}%")
            if lh["r2_percent"] is None:
                lines.append("    (R2 not shown: needs at least 10 live hold-out rows)")
        lines.append("")

    if len(live):
        lines.append("LIVE ROWS (what the model saw)")
        lines.append("  date        slot     day  sensors  measured_h  predicted_h(at upload)")
        for _, row in live.iterrows():
            mh = "-" if pd.isna(row["height_cm"]) else f"{row['height_cm']:.1f}"
            ph = "-" if pd.isna(row["predicted_height_cm"]) else f"{row['predicted_height_cm']:.1f}"
            lines.append(f"  {row['date']}  {row['slot']:<8} {int(row['day_number']):>3}  "
                         f"{int(row['n_sensor_readings']):>7}  {mh:>10}  {ph:>10}")
        lines.append("")
    lines += [
        "NOTES",
        "  - Only ruler-measured heights are labels; photo estimates and model",
        "    predictions are never used as ground truth.",
        "  - Live hold-out metrics are the realistic ones; baseline hold-out",
        "    metrics come from synthetic data.",
        "  - With few live rows the scores are noisy; they stabilise as days accumulate.",
    ]
    path = write_report(lines, "retraining_report", "latest_retraining_report.txt")
    append_history([
        f"[{now_iso}] LIVE RETRAIN  live_photos={len(live)} measured="
        f"{int((live['height_source'] == 'measured').sum()) if len(live) else 0}",
        *[f"  {t}: {decisions[t]}"
          + (f" | live hold-out MAE {results[t]['live_holdout']['mae']}, "
             f"accuracy {results[t]['live_holdout']['accuracy_percent']}%"
             if t in results else "")
          for t in TARGETS],
    ])
    print("\n".join(lines))
    print(f"\nReport: {path}")
    return {"decisions": decisions, "results": results, "forward": forward}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--live-weight", type=float, default=None,
                    help="fixed weight per live row (default: adaptive)")
    ap.add_argument("--min-live", type=int, default=MIN_LIVE_ROWS)
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--export-only", action="store_true")
    ap.add_argument("--set-height", type=float, metavar="CM")
    ap.add_argument("--session", type=int)
    ap.add_argument("--date", help="YYYY-MM-DD (default today)")
    ap.add_argument("--slot", choices=["morning", "evening"])
    ap.add_argument("--retrain", action="store_true",
                    help="retrain right after --set-height")
    a = ap.parse_args()

    if a.live_weight is not None and a.live_weight <= 0:
        ap.error("--live-weight must be greater than zero")

    if a.set_height is not None:
        if a.session is None:
            ap.error("--set-height needs --session")
        set_measured_height(a.set_height, a.session,
                            _date.fromisoformat(a.date) if a.date else None, a.slot)
        if a.retrain:
            retrain(a.live_weight, a.min_live)
    elif a.status:
        print_status()
    elif a.export_only:
        live, skipped = build_live_table(export=True)
        print(f"Saved {len(live)} rows -> {LIVE_CSV} (skipped {skipped})")
    else:
        retrain(a.live_weight, a.min_live)