#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Part 0 — Data Infrastructure
==============================
Fetches, caches, and normalizes weather data for the LA Temperature
Forecasting stack.

Data Sources (all free, no API key required)
---------------------------------------------
  1. Open-Meteo Archive API  — historical daily observations back to 1940
  2. Open-Meteo Forecast API — 7-day ahead gridded forecast
  3. NWS API (api.weather.gov) — official NWS point forecast (benchmark)
  4. NWS KLAX station observations — recent hourly obs

Artifacts Written
-----------------
  artifacts_part0/
      historical_daily.parquet     — full historical training record
      recent_observations.parquet  — last 30 days of KLAX hourly obs
      nws_official_forecast.json   — NWS 7-day official forecast (benchmark)
      openmeteo_forecast.parquet   — Open-Meteo 7-day gridded forecast
      data_meta.json               — fetch timestamps, row counts, schema version
"""

from __future__ import annotations

import json
import os
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import requests

from forecast_protocol import NWS_BENCHMARK_METHOD, PACIFIC_TZ, aware_utc, pacific_today, snapshot_nws_high
from weather_http import get_weather, transient_weather_error

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
SCHEMA_VERSION = "1.1.0-pacific-complete-day"

# KLAX coordinates (Los Angeles International Airport)
LAT = 33.9425
LON = -118.4081

# NWS grid point for KLAX (office=LOX, gridX=148, gridY=41)
#
# FIX (audit, confirmed via live api.weather.gov/points/33.9425,-118.4081
# lookup): the grid point was previously (155, 49) -- 7 cells east and 8
# cells north of the correct cell, i.e. well inland of LAX, past the marine
# layer boundary. This produced a sustained ~9-11F WARM bias in every
# nws_h1/h3/h5 value ever fetched (confirmed against live
# artifacts_part9/live_attribution_report.json: nws_h1_bias_f=-10.82,
# roughly uniform across H=1/H=3/H=5 -- a flat, location-shaped bias, not a
# forecast-skill-degrades-with-horizon shape). Because Part 2B's NWS anchor
# overlay pulls the published forecast toward this value whenever deviation
# is large, every anchor firing ("nws_strong_anchor", "nws_hard_anchor",
# "warm_gap_guard", "heat_guard") was dragging an accurate pre-anchor model
# forecast (MAE ~1.8F) toward this inland, artificially-hot reference,
# producing a published forecast MAE of ~8.8F -- worse than either the
# model alone or a correctly-anchored forecast would have been.
#
# NWS_STATION ("KLAX") is unaffected -- it identifies an observation
# station directly, not a grid cell, and was already correct.
#
# See NWS_GRID_CHECK below: Part 0 now verifies this pair against the live
# /points/ endpoint on every run and warns loudly (without blocking the
# pipeline) if it ever drifts again -- NWS's own API docs note grid
# assignments "may occasionally change" for a given coordinate.
NWS_OFFICE = "LOX"
NWS_GRID_X = 148
NWS_GRID_Y = 41
NWS_STATION = "KLAX"

# Open-Meteo endpoints
OM_ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
OM_FORECAST_URL = "https://api.open-meteo.com/v1/forecast"

# NWS endpoints
NWS_BASE = "https://api.weather.gov"
NWS_HEADERS = {
    "User-Agent": "LA-Temp-Forecast/1.0 (research; contact: user@example.com)",
    "Accept": "application/geo+json",
}

# Training window: pull data from 2018-01-01 onward
HISTORY_START = "2018-01-01"

# Open-Meteo daily variables
OM_DAILY_VARS = [
    "temperature_2m_max",
    "temperature_2m_min",
    "temperature_2m_mean",
    "apparent_temperature_max",
    "precipitation_sum",
    "wind_speed_10m_max",
    "wind_gusts_10m_max",
    "wind_direction_10m_dominant",
    "shortwave_radiation_sum",
    "et0_fao_evapotranspiration",
    "precipitation_hours",
    "sunshine_duration",
]

# Open-Meteo hourly variables (used for daily aggregation / pressure)
OM_HOURLY_VARS = [
    "surface_pressure",
    "relative_humidity_2m",
    "dew_point_2m",
    "cloud_cover",
    "wind_speed_10m",
    "wind_direction_10m",
]

# ---------------------------------------------------------------------------
# Environment helpers
# ---------------------------------------------------------------------------
def resolve_project_dir() -> Path:
    env_root = os.environ.get("LATEMP_ROOT", "").strip()
    if env_root:
        return Path(env_root).expanduser().resolve()
    try:
        return Path(__file__).resolve().parent
    except NameError:
        return Path.cwd().resolve()


PROJECT_DIR = resolve_project_dir()
ARTIFACTS_DIR = PROJECT_DIR / "artifacts_part0"
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("LATEMP_ROOT", str(PROJECT_DIR))


# ---------------------------------------------------------------------------
# HTTP helpers
# ---------------------------------------------------------------------------
def _get(url: str, params: Optional[Dict] = None, headers: Optional[Dict] = None,
         timeout: int = 30) -> requests.Response:
    return get_weather(url, params=params, headers=headers, timeout=timeout)


# ---------------------------------------------------------------------------
# Open-Meteo: historical daily data
# ---------------------------------------------------------------------------
def fetch_historical_daily(
    start_date: str = HISTORY_START,
    end_date: Optional[str] = None,
    lat: float = LAT,
    lon: float = LON,
) -> pd.DataFrame:
    """Pull daily temperature/weather observations from Open-Meteo archive."""
    if end_date is None:
        end_date = (pacific_today() - timedelta(days=1)).strftime("%Y-%m-%d")

    print(f"[Part 0] Fetching Open-Meteo historical daily: {start_date} → {end_date}")

    params: Dict[str, Any] = {
        "latitude": lat,
        "longitude": lon,
        "start_date": start_date,
        "end_date": end_date,
        "daily": ",".join(OM_DAILY_VARS),
        "temperature_unit": "fahrenheit",
        "wind_speed_unit": "mph",
        "precipitation_unit": "inch",
        "timezone": "America/Los_Angeles",
    }

    resp = _get(OM_ARCHIVE_URL, params=params)
    payload = resp.json()

    daily = payload.get("daily", {})
    if not daily:
        raise RuntimeError("Open-Meteo archive returned empty daily block.")

    df = pd.DataFrame(daily)
    df["date"] = pd.to_datetime(df["time"]).dt.normalize()
    df = df.drop(columns=["time"])
    df = df.sort_values("date").reset_index(drop=True)

    # Canonical column renames
    col_map = {
        "temperature_2m_max": "temp_high_f",
        "temperature_2m_min": "temp_low_f",
        "temperature_2m_mean": "temp_mean_f",
        "apparent_temperature_max": "feels_like_max_f",
        "precipitation_sum": "precip_in",
        "wind_speed_10m_max": "wind_speed_max_mph",
        "wind_gusts_10m_max": "wind_gust_max_mph",
        "wind_direction_10m_dominant": "wind_dir_dominant_deg",
        "shortwave_radiation_sum": "solar_radiation_mj",
        "et0_fao_evapotranspiration": "et0_in",
        "precipitation_hours": "precip_hours",
        "sunshine_duration": "sunshine_seconds",
    }
    df = df.rename(columns={k: v for k, v in col_map.items() if k in df.columns})

    print(f"  → {len(df)} daily rows, columns: {list(df.columns)}")
    return df


# ---------------------------------------------------------------------------
# Open-Meteo: hourly data for pressure/humidity (aggregated to daily)
# ---------------------------------------------------------------------------
def fetch_hourly_aggregated(
    start_date: str = HISTORY_START,
    end_date: Optional[str] = None,
    lat: float = LAT,
    lon: float = LON,
) -> pd.DataFrame:
    """Pull hourly data and aggregate to daily mean/range for pressure, humidity, dew point."""
    if end_date is None:
        end_date = (pacific_today() - timedelta(days=1)).strftime("%Y-%m-%d")

    print(f"[Part 0] Fetching Open-Meteo hourly for aggregation: {start_date} → {end_date}")

    params: Dict[str, Any] = {
        "latitude": lat,
        "longitude": lon,
        "start_date": start_date,
        "end_date": end_date,
        "hourly": ",".join(OM_HOURLY_VARS),
        "temperature_unit": "fahrenheit",
        "wind_speed_unit": "mph",
        "timezone": "America/Los_Angeles",
    }

    resp = _get(OM_ARCHIVE_URL, params=params)
    payload = resp.json()

    hourly = payload.get("hourly", {})
    if not hourly:
        print("  [WARN] Open-Meteo returned empty hourly block — skipping.")
        return pd.DataFrame()

    df_h = pd.DataFrame(hourly)
    df_h["datetime"] = pd.to_datetime(df_h["time"])
    df_h["date"] = df_h["datetime"].dt.normalize()
    df_h = df_h.drop(columns=["time"])

    # Daily aggregations
    agg = df_h.groupby("date").agg(
        pressure_mean_hpa=("surface_pressure", "mean"),
        pressure_min_hpa=("surface_pressure", "min"),
        pressure_max_hpa=("surface_pressure", "max"),
        humidity_mean_pct=("relative_humidity_2m", "mean"),
        humidity_min_pct=("relative_humidity_2m", "min"),
        dew_point_mean_f=("dew_point_2m", "mean"),
        dew_point_max_f=("dew_point_2m", "max"),
        cloud_cover_mean_pct=("cloud_cover", "mean"),
        wind_speed_mean_mph=("wind_speed_10m", "mean"),
    ).reset_index()

    print(f"  → {len(agg)} daily aggregated rows from hourly data")
    return agg


# ---------------------------------------------------------------------------
# Open-Meteo: 7-day forecast
# ---------------------------------------------------------------------------
def fetch_openmeteo_forecast(lat: float = LAT, lon: float = LON) -> pd.DataFrame:
    """Pull the current Open-Meteo 7-day forecast for LA."""
    print("[Part 0] Fetching Open-Meteo 7-day forecast...")

    params: Dict[str, Any] = {
        "latitude": lat,
        "longitude": lon,
        "daily": ",".join(OM_DAILY_VARS),
        "forecast_days": 7,
        "temperature_unit": "fahrenheit",
        "wind_speed_unit": "mph",
        "precipitation_unit": "inch",
        "timezone": "America/Los_Angeles",
    }

    # This supplementary outlook is archived for reference. The forecast
    # models use observed history, whose retrieval remains mandatory.
    try:
        resp = _get(OM_FORECAST_URL, params=params)
    except requests.RequestException as error:
        if not transient_weather_error(error):
            raise
        reason = f"HTTP {error.response.status_code}" if error.response is not None else type(error).__name__
        print(f"[Part 0] Supplementary Open-Meteo outlook unavailable ({reason}).")
        unavailable = pd.DataFrame()
        unavailable.attrs["unavailable_reason"] = reason
        return unavailable
    payload = resp.json()

    daily = payload.get("daily", {})
    df = pd.DataFrame(daily)
    df["date"] = pd.to_datetime(df["time"]).dt.normalize()
    df = df.drop(columns=["time"])

    col_map = {
        "temperature_2m_max": "temp_high_f",
        "temperature_2m_min": "temp_low_f",
        "temperature_2m_mean": "temp_mean_f",
        "apparent_temperature_max": "feels_like_max_f",
        "precipitation_sum": "precip_in",
        "wind_speed_10m_max": "wind_speed_max_mph",
        "wind_gusts_10m_max": "wind_gust_max_mph",
        "wind_direction_10m_dominant": "wind_dir_dominant_deg",
    }
    df = df.rename(columns={k: v for k, v in col_map.items() if k in df.columns})

    print(f"  → {len(df)} forecast days")
    return df


# ---------------------------------------------------------------------------
# NWS: grid point self-check
# ---------------------------------------------------------------------------
def verify_nws_grid_point(
    lat: float = LAT,
    lon: float = LON,
    expected_office: str = NWS_OFFICE,
    expected_grid_x: int = NWS_GRID_X,
    expected_grid_y: int = NWS_GRID_Y,
) -> Dict[str, Any]:
    """Confirm the hardcoded NWS grid point still matches what NWS's own
    /points/{lat},{lon} lookup returns for these coordinates.

    Added after an audit found NWS_GRID_X/NWS_GRID_Y hardcoded to a cell
    ~7-8 grid squares inland of the correct LAX cell, producing a sustained
    ~9-11F warm bias in every NWS value fetched -- invisible in code review
    alone since the values are still valid-looking temperatures for
    somewhere, just the wrong somewhere. NWS's own API documentation notes
    that grid assignments "may occasionally change" for a given coordinate,
    so this checks fresh on every run rather than trusting the hardcoded
    pair indefinitely.

    An unavailable lookup leaves the configured grid in use.
    A successful lookup supplies the grid for this run, including after drift.
    """
    result: Dict[str, Any] = {
        "checked": False,
        "match": None,
        "expected": {"office": expected_office, "grid_x": expected_grid_x, "grid_y": expected_grid_y},
        "live": None,
        "note": None,
    }
    try:
        url = f"{NWS_BASE}/points/{lat},{lon}"
        resp = _get(url, headers=NWS_HEADERS, timeout=15)
        props = resp.json().get("properties", {})
        live_office = props.get("gridId")
        live_x = props.get("gridX")
        live_y = props.get("gridY")

        if (not isinstance(live_office, str) or len(live_office) != 3
                or not live_office.isascii() or not live_office.isalpha()
                or type(live_x) is not int or type(live_y) is not int):
            raise ValueError("Incomplete NWS point grid")
        result["checked"] = True
        result["live"] = {"office": live_office, "grid_x": live_x, "grid_y": live_y}
        result["match"] = (
            live_office == expected_office
            and live_x == expected_grid_x
            and live_y == expected_grid_y
        )

        if result["match"]:
            print(f"[Part 0] NWS grid point check: OK "
                  f"({expected_office}/{expected_grid_x},{expected_grid_y} confirmed live).")
        else:
            print(
                f"[Part 0] WARNING: NWS grid point has DRIFTED. "
                f"Hardcoded: {expected_office}/{expected_grid_x},{expected_grid_y} | "
                f"Live lookup for ({lat},{lon}): {live_office}/{live_x},{live_y}. "
                f"Using the live grid for this forecast."
            )
    except Exception as exc:
        result["note"] = f"grid check failed (non-blocking): {type(exc).__name__}: {exc}"
        print(f"[Part 0] WARN: {result['note']}")

    return result


# ---------------------------------------------------------------------------
# NWS: official point forecast (benchmark)
# ---------------------------------------------------------------------------
def complete_nws_daily_highs(periods: list) -> Dict[str, float]:
    """Maxima of complete local calendar days in one NWS hourly forecast."""
    by_day = {}
    hour = pd.Timedelta(hours=1)
    for period in periods:
        if not isinstance(period, dict):
            continue
        start = aware_utc(period.get("startTime"))
        end = aware_utc(period.get("endTime"))
        if pd.isna(start) or start != start.floor("h") or end - start != hour:
            continue
        raw_temp = period.get("temperature")
        temp = float(raw_temp) if type(raw_temp) in (int, float) else np.nan
        unit = period.get("temperatureUnit")
        if unit == "C":
            temp = temp * 1.8 + 32.0
        elif unit != "F":
            temp = np.nan
        day = start.tz_convert(PACIFIC_TZ).date()
        hours = by_day.setdefault(day, {})
        # A repeated timestamp cannot stand in for a missing hour. Separate
        # offsets during the autumn clock change are distinct UTC timestamps.
        hours[start] = temp if start not in hours else np.nan

    highs = {}
    for day, hours in sorted(by_day.items()):
        expected = pd.date_range(day, day + timedelta(days=1), freq="h", tz=PACIFIC_TZ, inclusive="left")
        if hours.keys() == set(expected.tz_convert("UTC")) and all(np.isfinite(t) for t in hours.values()):
            highs[day.isoformat()] = max(hours.values())
    return highs


def fetch_nws_official_forecast(
    office: str = NWS_OFFICE,
    grid_x: int = NWS_GRID_X,
    grid_y: int = NWS_GRID_Y,
) -> Dict[str, Any]:
    """Keep the most recent complete hourly forecast available for each LA date."""
    url = f"{NWS_BASE}/gridpoints/{office}/{grid_x},{grid_y}/forecast/hourly"
    print(f"[Part 0] Fetching NWS official forecast: {url}")
    result = {"source": "NWS", "office": office, "grid_x": grid_x, "grid_y": grid_y,
              "benchmark_method": NWS_BENCHMARK_METHOD, "raw_period_count": 0}
    daily_highs = {}
    try:
        resp = _get(url, headers=NWS_HEADERS, params={"units": "us"})
        periods = resp.json()["properties"]["periods"]
        daily_highs = complete_nws_daily_highs(periods)
        result["raw_period_count"] = len(periods)
    except Exception as exc:
        print(f"  [WARN] NWS forecast fetch failed: {exc}")
        result["error"] = str(exc)

    now = pd.Timestamp.now(tz="UTC")
    today = now.tz_convert(PACIFIC_TZ).date()
    daily_highs = {day: high for day, high in daily_highs.items() if day >= today.isoformat()}
    captured_at = {day: now.isoformat() for day in daily_highs}
    # An afternoon/evening response cannot cover this morning. A complete
    # forecast captured on this or the previous LA date retains its true vintage.
    try:
        previous = load_nws_forecast()
    except (OSError, ValueError):
        previous = {}
    if (isinstance(previous, dict) and previous.get("source") == "NWS"
            and (previous.get("office"), previous.get("grid_x"), previous.get("grid_y")) == (office, grid_x, grid_y)
            and isinstance(previous.get("daily_high_f"), dict)):
        for day in previous["daily_high_f"]:
            if day in daily_highs:
                continue
            record = snapshot_nws_high(previous, day, now)
            if record is not None:
                daily_highs[day], captured = record
                captured_at[day] = captured.isoformat()
    result.update(fetched_at=now.isoformat(), daily_high_f=daily_highs, daily_high_captured_at=captured_at)
    print(f"  → {len(daily_highs)} complete forecast days from NWS")
    return result


# ---------------------------------------------------------------------------
# NWS: recent KLAX station observations
# ---------------------------------------------------------------------------
def fetch_klax_observations(station: str = NWS_STATION, days_back: int = 30) -> pd.DataFrame:
    """Pull recent hourly observations from KLAX via NWS API."""
    url = f"{NWS_BASE}/stations/{station}/observations"
    start_iso = (pacific_today() - timedelta(days=days_back)).strftime("%Y-%m-%dT00:00:00Z")
    print(f"[Part 0] Fetching KLAX observations: last {days_back} days")

    try:
        resp = _get(url, params={"start": start_iso, "limit": 500}, headers=NWS_HEADERS)
        payload = resp.json()

        features = payload.get("features", [])
        records = []
        for feat in features:
            props = feat.get("properties", {})
            obs_time = pd.to_datetime(props.get("timestamp", ""), errors="coerce")
            if pd.isna(obs_time):
                continue

            def _val(key: str, properties: Dict = props) -> Optional[float]:
                v = properties.get(key, {})
                if isinstance(v, dict):
                    return v.get("value")
                return None

            # Convert Celsius to Fahrenheit where needed
            temp_c = _val("temperature")
            dew_c = _val("dewpoint")
            temp_f = (temp_c * 9 / 5 + 32) if temp_c is not None else None
            dew_f = (dew_c * 9 / 5 + 32) if dew_c is not None else None

            wind_mps = _val("windSpeed")
            wind_mph = (wind_mps * 2.237) if wind_mps is not None else None

            records.append({
                "datetime": obs_time.tz_localize(None) if obs_time.tzinfo else obs_time,
                "temp_f": temp_f,
                "dew_point_f": dew_f,
                "humidity_pct": _val("relativeHumidity"),
                "pressure_hpa": _val("seaLevelPressure"),
                "wind_speed_mph": wind_mph,
                "wind_dir_deg": _val("windDirection"),
                "visibility_m": _val("visibility"),
            })

        df = pd.DataFrame(records).sort_values("datetime").reset_index(drop=True)
        print(f"  → {len(df)} KLAX observation records")
        return df

    except Exception as exc:
        print(f"  [WARN] KLAX observations fetch failed: {exc}")
        return pd.DataFrame()


# ---------------------------------------------------------------------------
# Merge and build master historical DataFrame
# ---------------------------------------------------------------------------
# Columns that are direct daily observations, not supplementary
# hourly-aggregated data. These must NEVER be forward-filled: temp_high_f in
# particular is TARGET_COL in Part 1, and silently duplicating a prior day's
# high into a real gap would corrupt the label that target_h1/h3/h5 are
# built from, rather than correctly leaving it absent.
_CORE_OBSERVATION_COLS = {
    "temp_high_f", "temp_low_f", "temp_mean_f", "feels_like_max_f",
    "precip_in", "wind_speed_max_mph", "wind_gust_max_mph",
    "wind_dir_dominant_deg", "solar_radiation_mj", "et0_in",
    "precip_hours", "sunshine_seconds",
}


def build_master_historical(
    df_daily: pd.DataFrame,
    df_hourly_agg: pd.DataFrame,
) -> pd.DataFrame:
    """Merge daily and hourly-aggregated DataFrames on date."""
    df = df_daily.copy()

    if not df_hourly_agg.empty:
        df = df.merge(df_hourly_agg, on="date", how="left")

    # Ensure date column is normalized datetime
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    df = df.sort_values("date").reset_index(drop=True)

    # Forward-fill small gaps (up to 2 days) for SUPPLEMENTARY numeric columns
    # only (hourly-aggregated pressure/humidity/dew point/cloud/wind). Core
    # daily observations -- especially temp_high_f, the model target -- are
    # excluded so a real gap stays a real gap instead of a fabricated repeat.
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    fillable_cols = [c for c in numeric_cols if c not in _CORE_OBSERVATION_COLS]
    if fillable_cols:
        pre_fill_na = df[fillable_cols].isna()
        df[fillable_cols] = df[fillable_cols].ffill(limit=2)
        filled_mask = pre_fill_na & df[fillable_cols].notna()
        n_filled = int(filled_mask.to_numpy().sum())
        if n_filled:
            filled_dates = df.loc[filled_mask.any(axis=1), "date"].dt.strftime("%Y-%m-%d").tolist()
            print(f"[Part 0] Forward-filled {n_filled} supplementary value(s) "
                  f"across {len(filled_dates)} date(s): {filled_dates}")
    skipped_gaps = int(df[list(_CORE_OBSERVATION_COLS & set(df.columns))].isna().to_numpy().sum())
    if skipped_gaps:
        print(f"[Part 0] WARNING: {skipped_gaps} missing value(s) remain in core "
              f"observation columns (temp_high_f and peers) -- these are left as "
              f"real gaps, not forward-filled. Rows with a missing temp_high_f "
              f"will correctly fail to produce a labeled target in Part 1.")

    print(f"[Part 0] Master historical record: {len(df)} rows, {len(df.columns)} columns")
    print(f"  Date range: {df['date'].min().date()} → {df['date'].max().date()}")
    return df


# ---------------------------------------------------------------------------
# Calendar continuity check
# ---------------------------------------------------------------------------
def _check_calendar_continuity(df_historical: pd.DataFrame) -> Dict[str, Any]:
    """Check calendar continuity for lag and rolling feature assumptions.

    Part 1 now looks up targets by explicit calendar date, so a missing date
    cannot shift a label onto the wrong horizon. This check still reports gaps
    that affect positional lags and rolling feature windows.
    """
    result: Dict[str, Any] = {"continuous": True, "n_gap_days": 0, "gap_ranges": []}
    if df_historical.empty or len(df_historical) < 2:
        return result

    dates = pd.to_datetime(df_historical["date"]).sort_values().reset_index(drop=True)
    full_range = pd.date_range(dates.iloc[0], dates.iloc[-1], freq="D")
    missing = full_range.difference(dates)

    if len(missing):
        result["continuous"] = False
        result["n_gap_days"] = int(len(missing))
        result["gap_ranges"] = [d.strftime("%Y-%m-%d") for d in missing[:20]]
        print(
            f"[Part 0] WARNING: historical_daily.parquet has {len(missing)} missing "
            f"calendar day(s) — lag and rolling features span a data gap. "
            f"First gap dates: {result['gap_ranges']}"
        )
    return result


# ---------------------------------------------------------------------------
# Persistence helpers
# ---------------------------------------------------------------------------
def save_artifacts(
    df_historical: pd.DataFrame,
    df_obs: pd.DataFrame,
    nws_forecast: Dict[str, Any],
    df_om_forecast: pd.DataFrame,
    nws_grid_check: Optional[Dict[str, Any]] = None,
) -> None:
    """Write all Part 0 artifacts to disk."""
    hist_path = ARTIFACTS_DIR / "historical_daily.parquet"
    df_historical.to_parquet(hist_path, index=False)
    print(f"[Part 0] Saved historical_daily.parquet ({len(df_historical)} rows)")

    if not df_obs.empty:
        obs_path = ARTIFACTS_DIR / "recent_observations.parquet"
        df_obs.to_parquet(obs_path, index=False)
        print(f"[Part 0] Saved recent_observations.parquet ({len(df_obs)} rows)")

    nws_path = ARTIFACTS_DIR / "nws_official_forecast.json"
    with open(nws_path, "w") as f:
        json.dump(nws_forecast, f, indent=2, default=str)
    print("[Part 0] Saved nws_official_forecast.json")

    fc_path = ARTIFACTS_DIR / "openmeteo_forecast.parquet"
    if df_om_forecast.empty:
        fc_path.unlink(missing_ok=True)
    else:
        df_om_forecast.to_parquet(fc_path, index=False)
        print("[Part 0] Saved openmeteo_forecast.parquet")

    calendar_continuity = _check_calendar_continuity(df_historical)

    meta = {
        "schema_version": SCHEMA_VERSION,
        "fetched_at": pd.Timestamp.now().isoformat(),
        "historical_rows": len(df_historical),
        "historical_start": str(df_historical["date"].min().date()),
        "historical_end": str(df_historical["date"].max().date()),
        "historical_columns": list(df_historical.columns),
        "obs_rows": len(df_obs),
        "nws_forecast_days": len(nws_forecast.get("daily_high_f", {})),
        "om_forecast_days": len(df_om_forecast),
        "om_forecast_status": "unavailable" if df_om_forecast.empty else "available",
        "om_forecast_unavailable_reason": df_om_forecast.attrs.get("unavailable_reason"),
        "lat": LAT,
        "lon": LON,
        "station": NWS_STATION,
        "calendar_continuity": calendar_continuity,
        "nws_grid_check": nws_grid_check or {"checked": False, "note": "not run"},
    }
    with open(ARTIFACTS_DIR / "data_meta.json", "w") as f:
        json.dump(meta, f, indent=2)
    print("[Part 0] Saved data_meta.json")


def load_historical() -> pd.DataFrame:
    """Load the cached historical daily parquet. Returns empty DataFrame if missing."""
    path = ARTIFACTS_DIR / "historical_daily.parquet"
    if not path.exists():
        return pd.DataFrame()
    df = pd.read_parquet(path)
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    return df


def load_nws_forecast() -> Dict[str, Any]:
    path = ARTIFACTS_DIR / "nws_official_forecast.json"
    if not path.exists():
        return {}
    with open(path) as f:
        return json.load(f)


def load_om_forecast() -> pd.DataFrame:
    path = ARTIFACTS_DIR / "openmeteo_forecast.parquet"
    if not path.exists():
        return pd.DataFrame()
    return pd.read_parquet(path)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> int:
    print(f"[Part 0] Project root: {PROJECT_DIR}")
    print(f"[Part 0] Artifacts dir: {ARTIFACTS_DIR}")

    # Check for incremental update opportunity
    df_existing = load_historical()
    if not df_existing.empty:
        last_date = pd.Timestamp(df_existing["date"].max()).date()
        today = pacific_today()
        if last_date >= today - timedelta(days=1):
            print(f"[Part 0] Historical cache is current (last: {last_date}).")
            start_date = HISTORY_START
            do_full = False
        else:
            start_date = (last_date + timedelta(days=1)).strftime("%Y-%m-%d")
            do_full = True
    else:
        start_date = HISTORY_START
        do_full = True

    # Fetch historical data
    if do_full or df_existing.empty:
        df_daily = fetch_historical_daily(start_date=start_date)
        df_hourly = fetch_hourly_aggregated(start_date=start_date)
        df_new = build_master_historical(df_daily, df_hourly)

        if not df_existing.empty and not df_new.empty:
            df_historical = pd.concat([df_existing, df_new], ignore_index=True)
            df_historical = df_historical.drop_duplicates(subset=["date"]).sort_values("date").reset_index(drop=True)
        else:
            df_historical = df_new if not df_new.empty else df_existing
    else:
        df_historical = df_existing

    # Always fetch live data
    df_obs = fetch_klax_observations(days_back=30)
    nws_grid_check = verify_nws_grid_point()
    grid = nws_grid_check.get("live") or nws_grid_check["expected"]
    nws_forecast = fetch_nws_official_forecast(grid["office"], grid["grid_x"], grid["grid_y"])
    df_om_forecast = fetch_openmeteo_forecast()

    # Save everything
    save_artifacts(df_historical, df_obs, nws_forecast, df_om_forecast, nws_grid_check)

    print(f"\n[Part 0] ✅ Complete. {len(df_historical)} historical rows ready.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
