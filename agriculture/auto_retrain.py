"""
auto_retrain.py
Starts a background retrain once enough NEW measured live rows exist.

A "qualifying row" = a photo record whose height was
MEASURED with a ruler and saved (growth_features['height_source'] ==
'measured'). Photo-estimated heights never count.

Runs in a daemon thread so photo uploads stay fast. Every run writes
reports/*.txt through retrain_growth_model.retrain().
"""

import json
import threading
import traceback
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
STATE_PATH = BASE_DIR / 'ml_models' / 'retrain_state.json'

AUTO_RETRAIN_EVERY_N = 2   # retrain after every 2 NEW measured rows (~1 day)

_retrain_lock = threading.Lock()
_is_retraining = False


def _load_state():
    if STATE_PATH.exists():
        try:
            return json.loads(STATE_PATH.read_text())
        except Exception:
            pass
    return {'last_retrain_row_count': 0, 'last_retrain_at': None}


def _save_state(state):
    STATE_PATH.parent.mkdir(exist_ok=True)
    STATE_PATH.write_text(json.dumps(state))


def _count_qualifying_rows():
    from agriculture.models import DailyGrowthRecord
    qs = DailyGrowthRecord.objects.filter(
        image_uploaded=True,
        actual_height_cm__isnull=False,
    ).only('growth_features')
    return sum(1 for r in qs
               if (r.growth_features or {}).get('height_source') == 'measured')


def _run_retrain_in_background():
    global _is_retraining
    try:
        import datetime
        import retrain_growth_model as rg
        rg.retrain()
        state = _load_state()
        state['last_retrain_row_count'] = _count_qualifying_rows()
        state['last_retrain_at'] = datetime.datetime.now().isoformat()
        _save_state(state)
        print("[auto_retrain] Background retrain finished.")
    except Exception:
        print("[auto_retrain] Background retrain FAILED - model left unchanged:")
        traceback.print_exc()
    finally:
        with _retrain_lock:
            _is_retraining = False


def maybe_trigger_retrain():
    """Call after saving any new observation (cheap when nothing is due)."""
    global _is_retraining
    with _retrain_lock:
        if _is_retraining:
            return
        state = _load_state()
        current = _count_qualifying_rows()
        new_rows = current - state.get('last_retrain_row_count', 0)
        if new_rows < AUTO_RETRAIN_EVERY_N:
            return
        _is_retraining = True

    print(f"[auto_retrain] {new_rows} new measured rows - starting retrain.")
    threading.Thread(target=_run_retrain_in_background, daemon=True).start()