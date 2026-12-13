"""Regression coverage for daily maxima and the NWS forecast known at issue time."""
import json
import tempfile
import unittest
from datetime import date, timedelta
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd

import part0_data_infrastructure as data
import part2b_xgb_ensemble as ensemble
import part3_forecast_governance as governance
import part9_live_attribution as attribution
from forecast_protocol import NWS_BENCHMARK_METHOD, PACIFIC_TZ


EVENING = pd.Timestamp("2026-12-12T07:10:44Z")  # December 11, 23:10 PST
PREVIOUS = pd.Timestamp("2026-12-10T15:00:00Z")


def periods(day, *, temp=70.0):
    hours = pd.date_range(day, day + timedelta(days=1), freq="h", inclusive="left", tz=PACIFIC_TZ)
    return [
        {"startTime": t.isoformat(), "endTime": (t + pd.Timedelta(hours=1)).isoformat(),
         "temperatureUnit": "F", "temperature": temp}
        for t in hours
    ]


def fetch(hours, when, previous=None, *, error=None):
    response = Mock()
    response.json.return_value = {"properties": {"periods": hours}}
    with patch.object(data, "_get", return_value=response, side_effect=error), \
         patch.object(pd.Timestamp, "now", return_value=when), \
         patch.object(data, "load_nws_forecast", return_value=previous or {}):
        return data.fetch_nws_official_forecast()


class NWSAcquisitionTests(unittest.TestCase):
    def test_single_remaining_hour_and_truncated_last_day_are_excluded(self):
        late = periods(date(2026, 12, 11), temp=58)[-1:]
        full = periods(date(2026, 12, 12))
        early = periods(date(2026, 12, 13))[:6]
        snapshot = fetch(late + full + early, EVENING)
        self.assertEqual(snapshot["daily_high_f"], {"2026-12-12": 70.0})
        self.assertEqual(snapshot["daily_high_captured_at"], {"2026-12-12": EVENING.isoformat()})

    def test_full_local_day_handles_both_clock_changes_and_utc_payloads(self):
        for day, count in [(date(2026, 3, 8), 23), (date(2026, 11, 1), 25)]:
            with self.subTest(day=day):
                hours = periods(day, temp=50)
                self.assertEqual(len(hours), count)
                for hour in hours:
                    for field in ("startTime", "endTime"):
                        hour[field] = pd.Timestamp(hour[field]).tz_convert("UTC").isoformat()
                hours[2].update(temperatureUnit="C", temperature=25)
                self.assertEqual(data.complete_nws_daily_highs(hours), {day.isoformat(): 77})

    def test_bad_or_repeated_hour_prevents_a_full_day_maximum(self):
        day = date(2026, 12, 12)
        for edit in ({"temperature": np.inf}, {"temperature": None}, {"temperatureUnit": "K"},
                     {"startTime": "2026-12-12T01:00:00"}, {"endTime": "invalid"}):
            with self.subTest(edit=edit):
                hours = periods(day)
                hours[1].update(edit)
                self.assertEqual(data.complete_nws_daily_highs(hours), {})
        hours = periods(day)
        self.assertEqual(data.complete_nws_daily_highs(hours[:-1] + [hours[0]]), {})
        self.assertEqual(data.complete_nws_daily_highs(hours + [dict(hours[0], temperature=99)]), {})

    def test_complete_prior_snapshot_and_new_fully_covered_dates_keep_distinct_vintages(self):
        day = date(2026, 12, 11)
        tomorrow = day + timedelta(days=1)
        prior = fetch(periods(day, temp=72) + periods(tomorrow, temp=68), PREVIOUS)
        today = fetch(periods(day, temp=58)[-1:] + periods(tomorrow, temp=70), EVENING, prior)
        self.assertEqual(today["daily_high_f"], {day.isoformat(): 72, tomorrow.isoformat(): 70})
        self.assertEqual(today["daily_high_captured_at"], {
            day.isoformat(): PREVIOUS.isoformat(), tomorrow.isoformat(): EVENING.isoformat(),
        })
        retry = fetch([], EVENING, today, error=TimeoutError("test outage"))
        self.assertEqual(retry["daily_high_captured_at"], today["daily_high_captured_at"])
        self.assertEqual(retry["daily_high_f"], today["daily_high_f"])
        self.assertIn("error", retry)

    def test_cache_requires_matching_grid_method_finite_value_and_recent_capture(self):
        key = "2026-12-11"
        prior = fetch(periods(date.fromisoformat(key)), PREVIOUS)
        for change in ({"grid_x": 155}, {"benchmark_method": "unknown"}, {"daily_high_captured_at": {}},
                       {"daily_high_captured_at": {key: "2026-12-09T17:00:00Z"}},
                       {"daily_high_captured_at": {key: "2026-12-12T08:00:00Z"}},
                       {"daily_high_captured_at": {key: "2026-12-11T18:00:00"}},
                       {"daily_high_f": {key: np.inf}}):
            with self.subTest(change=change):
                self.assertEqual(fetch([], EVENING, {**prior, **change})["daily_high_f"], {})

    def test_grid_drift_updates_the_requested_grid_in_production(self):
        today = data.pacific_today()
        history = pd.DataFrame({"date": [today - timedelta(days=1)]})
        point = Mock()
        point.json.return_value = {"properties": {"gridId": "LOX", "gridX": 149, "gridY": 42}}
        with patch.object(data, "_get", return_value=point), patch.object(data, "load_historical", return_value=history), \
             patch.object(data, "fetch_nws_official_forecast", return_value={}) as forecast, \
             patch.object(data, "fetch_klax_observations"), patch.object(data, "fetch_openmeteo_forecast"), \
             patch.object(data, "save_artifacts") as save:
            self.assertEqual(data.main(), 0)
        forecast.assert_called_once_with("LOX", 149, 42)
        self.assertIs(save.call_args.args[-1]["match"], False)


class NWSIssueEvidenceTests(unittest.TestCase):
    def test_full_reference_survives_snapshot_ledger_governance_and_attribution(self):
        day = date(2026, 12, 11)
        snapshot = fetch(periods(day), PREVIOUS)
        snapshot = fetch(periods(day, temp=58)[-1:], EVENING, snapshot)
        with tempfile.TemporaryDirectory() as temp, patch.object(pd.Timestamp, "now", return_value=EVENING):
            root = Path(temp)
            (root / "nws_official_forecast.json").write_text(json.dumps(snapshot))
            with patch.object(ensemble, "PART0_DIR", root):
                records = ensemble.load_nws_reference_records(pd.Timestamp("2026-12-10"))
            self.assertEqual(records, {1: (70.0, PREVIOUS)})
            key = {"decision_date": "2026-12-11", "feature_date": "2026-12-10", "model": "LSTM"}
            pd.DataFrame([{**key, "nws_captured_at_h1": np.nan}]).to_csv(root / "prediction_log.csv", index=False)
            fields = {"nws_benchmark_method": NWS_BENCHMARK_METHOD, "nws_h1": records[1][0],
                      "nws_captured_at_h1": records[1][1].isoformat(), "forecast_h1": 73.0}
            with patch.object(ensemble, "PART2_DIR", root):
                ensemble.upsert_log_columns(fields, **key)
                frame = ensemble.load_prediction_log()
            check = governance.check_nws_sanity(frame.iloc[0])
            self.assertEqual(check.details["comparisons"]["h1"]["deviation_f"], 3.0)
            self.assertEqual(check.details["uncompared_horizons"], [3, 5])
            self.assertTrue(check.passed)
            frame["forecast_finalized_at"] = EVENING.isoformat()
            frame["realized_h1"] = 72.0
            metrics = attribution.compute_nws_accuracy(frame)
            self.assertEqual(metrics["nws_h1_mae_f"], 2.0)
            self.assertEqual(metrics["nws_h1_n_days"], 1)

    def test_later_snapshot_cannot_fill_an_ever_missing_or_legacy_benchmark(self):
        log = pd.DataFrame([{"feature_date": "2026-12-10", "nws_h3": np.nan, "realized_h3": 70.0},
                            {"feature_date": "2026-12-11", "nws_h3": 68.0, "realized_h3": 70.0}])
        later = {"daily_high_f": {"2026-12-13": 70.0}}
        self.assertEqual(attribution.compute_nws_accuracy(log, later), {})
        historical = attribution.compute_nws_accuracy(log, later, as_recorded=True)
        self.assertEqual(historical["nws_h3_n_days"], 1)
        self.assertEqual(historical["nws_h3_mae_f"], 2.0)

    def test_only_issued_current_method_references_can_authorize_an_overlay(self):
        days = pd.date_range("2026-09-01", periods=33, tz=PACIFIC_TZ)
        frame = pd.DataFrame({
            "decision_date": days.strftime("%Y-%m-%d"), "nws_benchmark_method": NWS_BENCHMARK_METHOD,
            "forecast_finalized_at": [(d + pd.Timedelta(hours=7)).isoformat() for d in days],
            "nws_captured_at_h1": [d.isoformat() for d in days], "realized_h1": 70.0,
            "nws_h1": 70.0, "forecast_pre_anchor_h1": 72.0,
        })
        frame.loc[30, "nws_benchmark_method"] = "legacy"
        frame.loc[31, "nws_captured_at_h1"] = (days[31] + pd.Timedelta(hours=8)).isoformat()
        frame.loc[32, "nws_captured_at_h1"] = None
        original = frame.copy(deep=True)
        allowed, details = ensemble.evaluate_nws_anchor_skill(frame)
        self.assertTrue(allowed[1])
        self.assertEqual(details["h1"]["n_paired"], 30)
        self.assertEqual(attribution.compute_nws_accuracy(frame)["nws_h1_n_days"], 30)
        allowed, details = ensemble.evaluate_nws_anchor_skill(frame.iloc[1:])
        self.assertFalse(allowed[1])
        self.assertEqual(details["h1"]["n_paired"], 29)
        pd.testing.assert_frame_equal(frame, original)
