#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
run_daily_forecast.py — Canonical Daily Production Runner
===========================================================
Executes the full LA Temperature Forecasting pipeline in the correct order.

Authoritative Execution Order
------------------------------
  Part 0  →  Part 6  →  Part 1  →  Part 2A  →  Part 2  →  Part 2B*  →  Part 2C*  →  Part 3  →  Part 9

  * Part 2B and Part 2C are optional/experimental sleeves.
    Part 2B is non-blocking (pipeline continues if it fails).
    Part 2C only activates if Part 2B's bnn_sleeve_recommended=true.

Usage
-----
  python run_daily_forecast.py                # Normal daily run
  python run_daily_forecast.py --retrain      # Force model retrain (Part 2)
  python run_daily_forecast.py --direct       # Skip any orchestrator checks
  python run_daily_forecast.py --skip-train   # Run inference only (no retrain)
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from forecast_protocol import PACIFIC_TZ, aware_utc, pacific_today_timestamp, prediction_log_path, training_lineage_errors

# ---------------------------------------------------------------------------
# Environment
# ---------------------------------------------------------------------------
def _project_dir() -> Path:
    env_root = os.environ.get("LATEMP_ROOT", "").strip()
    if env_root:
        return Path(env_root).expanduser().resolve()
    try:
        return Path(__file__).resolve().parent
    except NameError:
        return Path.cwd().resolve()


PROJECT_DIR = _project_dir()
PROJECT_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("LATEMP_ROOT", str(PROJECT_DIR))

# ---------------------------------------------------------------------------
# Canonical file map
# ---------------------------------------------------------------------------
CANONICAL_FILES: Dict[str, str] = {
    "PART0":  "part0_data_infrastructure.py",
    "PART1":  "part1_feature_builder.py",
    "PART2":  "part2_deep_learning_forecaster.py",
    "PART2A": "part2a_atmospheric_alpha.py",
    "PART2B": "part2b_xgb_ensemble.py",
    "PART2C": "part2c_bnn_sleeve.py",
    "PART3":  "part3_forecast_governance.py",
    "PART6":  "part6_weather_regime_engine.py",
    "PART9":  "part9_live_attribution.py",
}

# Parts required for a valid run (2B and 2C are optional)
REQUIRED_PARTS = ["PART0", "PART1", "PART2", "PART2A", "PART3", "PART6", "PART9"]

# Execution order
PIPELINE_ORDER = ["PART0", "PART6", "PART1", "PART2A", "PART2", "PART2B", "PART2C", "PART3", "PART9"]

OPTIONAL_PARTS = {"PART2B", "PART2C"}


# ---------------------------------------------------------------------------
# File audit
# ---------------------------------------------------------------------------
def audit_files() -> Tuple[List[str], List[Tuple[str, bool]]]:
    missing = []
    status = []
    for label, filename in CANONICAL_FILES.items():
        path = (PROJECT_DIR / filename).resolve()
        exists = path.exists()
        status.append((label, exists))
        if not exists and label in REQUIRED_PARTS:
            missing.append(filename)
    return missing, status


# ---------------------------------------------------------------------------
# Subprocess execution
# ---------------------------------------------------------------------------
def run_part(label: str, extra_args: Optional[List[str]] = None) -> int:
    filename = CANONICAL_FILES.get(label)
    if filename is None:
        print(f"[Runner] Unknown part: {label}")
        return 1

    script = (PROJECT_DIR / filename).resolve()
    if not script.exists():
        if label in OPTIONAL_PARTS:
            print(f"[Runner] {label} ({filename}) not found — skipping (optional).")
            return 0
        print(f"[Runner] ERROR: {label} ({filename}) not found.")
        return 1

    cmd = [sys.executable, str(script)] + (extra_args or [])
    env = os.environ.copy()
    env["LATEMP_ROOT"] = str(PROJECT_DIR)

    print(f"\n{'='*60}")
    print(f"[Runner] Running {label}: {filename}")
    print(f"{'='*60}")

    proc = subprocess.run(cmd, cwd=str(PROJECT_DIR), env=env, check=False)
    print(f"[Runner] {label} exit code: {proc.returncode}")
    return proc.returncode


# ---------------------------------------------------------------------------
# Feature-schema drift detection
# ---------------------------------------------------------------------------
def _feature_cols_changed(project_dir: Path) -> Tuple[bool, str]:
    """Compare the just-rebuilt feature set against the saved model's feature set.

    Part 2A's alpha-feature filters (NaN-coverage, sparse-flag thresholds,
    exact-duplicate-vs-Part-1 dropping) are all data-dependent, so the live
    feature count can organically change from one day to the next even when
    no code changed (the project's own history includes a "feature count
    non-determinism" incident). The age-based retrain heuristic in main() is
    evaluated BEFORE Part 0/6/1/2A run, so it has no way to see this. Without
    this check, a same-day feature-schema change with a <7-day-old model
    would send Part 2 into --mode=predict, which hard-crashes on "Current
    feature_cols differ from saved feature_cols" and halts the whole
    pipeline (Part 2 is required, not optional). Called AFTER Part 2A has
    run, right before Part 2, so both meta files reflect the current run.
    Fails safe: any read error is treated as "changed" so Part 2 retrains
    rather than risking the same crash.
    """
    feature_meta_path = project_dir / "artifacts_part1" / "feature_meta.json"
    part2_meta_path = project_dir / "artifacts_part2" / "part2_meta.json"

    if not part2_meta_path.exists():
        return False, "no_saved_model_yet"  # already forces train via the "else" branch below
    if not feature_meta_path.exists():
        return True, "feature_meta_missing_after_part2a"

    try:
        with open(feature_meta_path) as f:
            current_cols = json.load(f).get("feature_cols")
        with open(part2_meta_path) as f:
            saved_cols = json.load(f).get("feature_cols")
    except Exception as exc:
        return True, f"meta_read_error:{type(exc).__name__}"

    if current_cols is None or saved_cols is None:
        return True, "feature_cols_key_missing"
    if list(current_cols) != list(saved_cols):
        n_current, n_saved = len(current_cols), len(saved_cols)
        return True, f"feature_cols_changed:{n_saved}->{n_current}"
    return False, "feature_cols_unchanged"


def published_forecast_exists(project_dir: Path) -> bool:
    """Verify a same-day issuance before skipping computation or reporting success."""
    import pandas as pd

    today = pacific_today_timestamp()
    canonical = project_dir / "artifacts_part2/prediction_log.csv"
    governed = project_dir / "artifacts_part3/prediction_log.csv"
    path = prediction_log_path(canonical, governed)
    report_path = governed.parent / "governance_report.json"
    report = json.loads(report_path.read_text(encoding="utf-8")) if report_path.is_file() else {}
    published_modes = {"NORMAL", "CAUTION"}
    report_published = (report.get("decision_date") == today.date().isoformat()
                        and report.get("publish_mode") in published_modes)
    if path is None:
        if report_published:
            raise ValueError("Governance reports a published decision but the prediction logs are missing")
        return False
    if path != canonical:
        raise ValueError("Missing canonical prediction log; cannot safely extend the governed history")
    log = pd.read_csv(path, float_precision="round_trip")
    dates = pd.to_datetime(log["decision_date"], errors="raise", format="mixed").dt.normalize()
    rows = log.loc[dates.eq(today)]
    if dates.isna().any() or dates.gt(today).any() or len(rows) > 1:
        raise ValueError("Invalid, future or duplicate decision date in the prediction log")
    if rows.empty or rows.iloc[0].get("publish_mode") not in published_modes:
        if report_published:
            raise ValueError("Governance reports a published decision missing from the prediction log")
        return False

    row = rows.iloc[0]
    if (not governed.is_file() or not report_published or report["publish_mode"] != row["publish_mode"]
            or not report.get("forecast_source") or report["forecast_source"] != row.get("forecast_source")):
        raise ValueError("Published forecast lacks matching governed ledger and governance report")
    finalized = row.get("forecast_finalized_at")
    if pd.isna(finalized) or finalized == "":
        finalized = row.get("governance_run_at")
    issued = aware_utc(finalized)
    if pd.isna(issued) or issued.tz_convert(PACIFIC_TZ).date() != today.date():
        raise ValueError("Published forecast lacks a valid issue time on its Pacific decision date")
    feature = pd.to_datetime(row.get("feature_date"), errors="coerce")
    if feature != today - pd.Timedelta(days=1):
        raise ValueError("Published forecast feature date is not the preceding Pacific day")
    for h in (1, 3, 5):
        target = pd.to_datetime(row.get(f"target_date_h{h}"), errors="coerce")
        value = pd.to_numeric(row.get(f"forecast_h{h}"), errors="coerce")
        if target != feature + pd.Timedelta(days=h) or not math.isfinite(value):
            raise ValueError(f"Published forecast has an invalid H={h} target date or temperature")
    return True


def summarize_run(message: str) -> None:
    print(f"[Runner] {message}")
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a", encoding="utf-8") as stream:
            stream.write(f"### Daily LA Temperature Forecast\n\n{message}\n")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> int:
    parser = argparse.ArgumentParser(description="LA Temperature Forecast daily runner")
    parser.add_argument("--retrain", action="store_true", help="Force model retraining")
    parser.add_argument("--skip-train", action="store_true", help="Load existing Part 2 model and append a fresh live prediction")
    parser.add_argument("--model", choices=["lstm", "transformer"], default="lstm")
    parser.add_argument("--direct", action="store_true", help="Skip pre-flight checks")
    args = parser.parse_args()

    print("[Runner] LA Temperature Forecast — Daily Runner")
    print(f"[Runner] Project root: {PROJECT_DIR}")
    decision_day = pacific_today_timestamp().date()
    print(f"[Runner] Los Angeles decision date: {decision_day}")

    # File audit
    print("\n=== FILE AUDIT ===")
    missing, status = audit_files()
    for label, exists in status:
        marker = "✅" if exists else ("⚪" if label in OPTIONAL_PARTS else "❌")
        print(f"  {marker} {label}: {CANONICAL_FILES[label]}")

    if missing:
        print(f"\n[Runner] ERROR: Required files missing: {missing}")
        return 1

    if published_forecast_exists(PROJECT_DIR):
        print("[Runner] Today's published forecast is preserved. Refreshing realized outcomes only.")
        result = run_part("PART9")
        if result == 0:
            summarize_run(f"The {decision_day} forecast was already issued. Refreshed realized outcomes only.")
        return result

    # Decide whether Part 2 should train or load an existing model.
    model_meta_path = PROJECT_DIR / "artifacts_part2" / "part2_meta.json"
    model_file = PROJECT_DIR / "artifacts_part2" / (
        "transformer_model.pt" if args.model == "transformer" else "lstm_model.pt"
    )

    needs_retrain = bool(args.retrain)
    lineage_errors = training_lineage_errors(PROJECT_DIR)
    if args.skip_train:
        if lineage_errors:
            print(f"[Runner] --skip-train refused: {lineage_errors}. Retrain the stack.")
            return 1
        needs_retrain = False
        print("\n[Runner] --skip-train set — Part 2 will run predict-only.")
    elif lineage_errors:
        print(f"[Runner] Training lineage requires a stack retrain: {lineage_errors}")
        needs_retrain = True
    elif needs_retrain:
        print("[Runner] --retrain set — refitting the regime and forecaster together.")
    elif not needs_retrain and model_meta_path.exists() and model_file.exists():
        import datetime
        with open(model_meta_path) as f:
            meta = json.load(f)
        saved_model_type = meta.get("model_type", args.model)
        if saved_model_type != args.model:
            print(
                f"\n[Runner] Saved model_type={saved_model_type}, requested={args.model} — will retrain."
            )
            needs_retrain = True
        else:
            trained_raw = meta.get("trained_at", "2000-01-01")
            trained_at = __import__("datetime").datetime.fromisoformat(trained_raw)
            if trained_at.tzinfo is None:
                trained_at = trained_at.replace(tzinfo=datetime.timezone.utc)
            age_days = (datetime.datetime.now(datetime.timezone.utc) - trained_at).days
            if age_days > 7:
                print(f"\n[Runner] Model is {age_days} days old — will retrain.")
                needs_retrain = True
            else:
                print(f"\n[Runner] Model is {age_days} days old — Part 2 will run predict-only.")
                needs_retrain = False
    else:
        print("\n[Runner] No saved model artifacts found — will train.")
        needs_retrain = True

    print("\n=== EXECUTION ORDER ===")
    print("Part 0 → Part 6 → Part 1 → Part 2A → Part 2 → Part 2B* → Part 2C* → Part 3 → Part 9")
    print("(* optional sleeves)")

    # Execute pipeline
    for label in PIPELINE_ORDER:
        extra = []
        if label == "PART6":
            extra = ["--mode=train" if needs_retrain else "--mode=predict"]
        if label == "PART2":
            if not needs_retrain and not args.skip_train:
                changed, reason = _feature_cols_changed(PROJECT_DIR)
                if changed:
                    print(f"\n[Runner] Feature set changed since last saved model "
                          f"({reason}) — upgrading to --mode=train for this run.")
                    needs_retrain = True
                    # Refit and rebuild every encoder-dependent feature before
                    # training the new neural checkpoint on a changed schema.
                    for rebuild in ["PART6", "PART1", "PART2A"]:
                        rebuild_args = ["--mode=train"] if rebuild == "PART6" else []
                        rebuild_rc = run_part(rebuild, extra_args=rebuild_args)
                        if rebuild_rc != 0:
                            return rebuild_rc
            part2_mode = "train" if needs_retrain else "predict"
            extra = [f"--model={args.model}", f"--mode={part2_mode}"]
            print(f"\n[Runner] Part 2 mode: {part2_mode}")

        rc = run_part(label, extra_args=extra)

        # Optional parts: non-blocking
        if label in OPTIONAL_PARTS:
            if rc != 0:
                print(f"[Runner] ⚠️  {label} failed (non-blocking) — continuing.")
            continue

        # Part 3 returns 1 if HOLD — pipeline halts
        if label == "PART3" and rc == 1:
            print("\n[Runner] ⛔ Governance returned HOLD — pipeline halted.")
            print("[Runner] Check artifacts_part3/governance_report.json for details.")
            return 1

        # Other required parts: fail fast
        if rc != 0:
            print(f"\n[Runner] ❌ {label} failed with exit code {rc}. Halting pipeline.")
            return rc

    if pacific_today_timestamp().date() != decision_day or not published_forecast_exists(PROJECT_DIR):
        raise RuntimeError(f"Pipeline finished without a verified forecast for its Los Angeles decision date {decision_day}")
    model_action = "trained" if needs_retrain else "used the saved checkpoint for prediction"
    summarize_run(f"Verified a new forecast for {decision_day}. Part 2 {model_action}.")
    print("\n" + "="*60)
    print("✅ Daily forecast pipeline completed successfully.")
    print("="*60)

    # Print today's predictions summary
    try:
        import pandas as pd
        log_path = PROJECT_DIR / "artifacts_part2" / "prediction_log.csv"
        if log_path.exists():
            df = pd.read_csv(log_path)
            if not df.empty:
                latest = df.iloc[-1]
                print("\n=== TODAY'S FORECAST ===")
                print(f"  Decision date: {latest.get('decision_date', '?')}")
                for h in [1, 3, 5]:
                    val = latest.get(f"forecast_h{h}")
                    if val and str(val) != "nan":
                        print(f"  H={h}: {float(val):.1f}°F")
                mode = latest.get("publish_mode", "UNKNOWN")
                print(f"  Governance mode: {mode}")
    except Exception:
        pass

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

