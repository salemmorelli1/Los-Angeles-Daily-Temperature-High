# LA Temperature Forecast

A production-grade deep learning pipeline for forecasting the **Los Angeles daily temperature high** at H=1, H=3, and H=5 days ahead.

The [November 27 acquisition audit](docs/WEATHER_ACQUISITION_AUDIT_2026-11-27.md)
traces the missed production run to an Open-Meteo HTTP 429 response. Weather
requests now use bounded transient retries and honor `Retry-After`. Realization
backfills reuse the matching Part 0 daily-high cache, preserve recorded outcomes,
and request only missing completed-day targets. An older forecast is explicitly
marked as archived, even after a successful backfill or Pages deployment.
Run `bash verify_audit.sh` in a clean Python 3.12 checkout to reproduce the CPU
tests, artifact checks and offline publication verification used by CI.

Each row in `artifacts_part9/skill_history.parquet` summarizes absolute forecast
errors for target days completed before that Los Angeles decision date. Its
30- and 90-day windows use calendar days. The ledger records the eventual
outcome but does not track when the archive first made it available.

The [November 4 dashboard audit](docs/FORECAST_DASHBOARD_AUDIT_2026-11-04.md)
corrects the target-day labels and chart calendar, breaks lines across missing
forecasts, and explains the recorded persistence fallback beside the forecast.
The browser verifies each loaded artifact against `publication.json` and shows
an unavailable state if the snapshot cannot be verified. The default chart uses
the current published method; retained mixed-method history is selectable.

Run `python audit_forecast.py` for a read-only explanation of the latest frozen
forecast, decision-time approval counts, later realized counts, uncertainty
display flags, and history gaps. `integrity_status: PASS` can coexist with
`publish_mode: CAUTION`: integrity does not grant model or interval approval.
The audit never fetches outcomes, retrains, changes thresholds, or rewrites a
published forecast. H=1 targets `feature_date + 1`, often the decision day;
the dashboard labels the target relative to the Los Angeles calendar.

The [October 11 forecast-provenance audit](docs/FORECAST_PROVENANCE_AUDIT_2026-10-11.md) corrects regime-fit leakage and freezes preprocessing with the neural checkpoint between retrains. The first new-day run after this change automatically refits both stages. Existing forecasts and outcomes are retained; reruns preserve published values and update realized outcomes only. Learned-model approval keeps the existing 30-pair threshold and uses published evidence from the revised method, without retroactively relabeling old forecasts.

For the exact Python 3.12 CPU environment used by Linux/Windows CI, uninstall the legacy `xgboost` distribution from your virtual environment, install `torch==2.14.1` from `https://download.pytorch.org/whl/cpu`, then `requirements-ci-lock.txt` (including `xgboost-cpu==3.4.1`). The retained legacy artifacts produce an explicit retraining warning until the corrected production bundle is fitted; new bundle mismatches fail validation and governance.

The [October 18 production-publication audit](docs/PRODUCTION_PUBLICATION_AUDIT_2026-10-18.md)
corrects the Pages handoff and current-method attribution. Successful main-branch
forecast/backfill completion now triggers Pages even when a bot pushed the data.
The deployed page reads one verified local snapshot, rather than independently
fetching files from moving `main`. Writers synchronize the full checkout and
reject concurrent changes instead of choosing one side of an artifact conflict.

Attribution displays published `purged-frozen-regime-v3` forecasts separately
from retained mixed-method historical diagnostics. The paper model candidate
and governed persistence forecast remain separate tracks. The unchanged
promotion gate needs **30 finite pairs plus its validation and confidence-interval
requirements**; the old report's unused 60-sample label was incorrect telemetry.

Build and verify the dashboard offline from the committed ledger, without
fetching new outcomes, retraining, or changing source artifacts:

```bash
python build_dashboard.py --output _site
python build_dashboard.py --output _site --verify
python -m http.server 8000 --directory _site
```

Open `http://localhost:8000/` to preview that exact built publication. A preview
loads its local bundle and never borrows newer files from the repository.
Node.js enables the executable JavaScript/DOM contract tests in the Python
suite; both GitHub runner operating systems execute them. Local runs without
Node explicitly mark these tests as skipped.

Use a fresh output directory for each build. `publication.json` records the
source commit, local modification status, builder fingerprints, decision date,
cohort, and hashes of every deployed file. Pages and backfill use the smaller
`requirements-publication-lock.txt` environment, which CI tests independently
of the model stack on Linux and Windows.

Built on the same modular architecture as the PriceCall stack — with trading strategy and execution components replaced by meteorological physics, regime detection, and forecast verification against NWS official forecasts.



## Corrected production contracts

This version applies the pipeline-contract fixes from the code audit:

- Forecast target dates are now `target_date_h = feature_date + h calendar days`.
- Part 1 keeps the live feature tail even when future targets are not yet observable.
- Part 2 trains only on fully labeled rows, but live prediction uses the newest feature row.
- Part 2 validation metrics labeled `_f` are computed in real Fahrenheit units, not scaled units.
- Part 2 supports `--mode train` and `--mode predict`; the daily runner now uses predict-only when retraining is not needed.
- Part 2C skips Transformer artifacts safely, fixes MC-dropout uncertainty scaling, and publishes intervals only when calibrated/conformalized.
- Part 9 backfills realized values against explicit target-date columns instead of `decision_date + h`.
- Part 2B fails closed when XGB validation evidence is missing, retains the Part 2 model before external fallbacks, and permits NWS anchoring only when paired realized MAE shows that NWS is better for that horizon.
- Part 3 returns a nonzero exit status for `HOLD`, so the daily runner actually stops publication.
- The dual-cron selector keys off the triggering schedule rather than delayed wall-clock start time, preventing false-green runs in which every production step is skipped.

**No API key required.** All data sources are free and open:
- [Open-Meteo](https://open-meteo.com/) — historical archive + 7-day forecast
- [NWS API](https://api.weather.gov/) — official NWS point forecast (benchmark)

---

## Architecture

```
Part 0  Data Infrastructure      (Open-Meteo archive + NWS API)
  ↓
Part 6  Weather Regime Engine     (HMM statistical regimes: REGIME_0 / REGIME_1 / REGIME_2)
  ↓
Part 1  Feature Builder           (lags, rolling stats, calendar, regime)
  ↓
Part 2A Atmospheric Alpha         (pressure gradients, ENSO, Santa Ana index)
  ↓
Part 2  Deep Learning Forecaster  (LSTM or Transformer, H=1/3/5)
  ↓
Part 2B XGBoost Ensemble*         (gradient boosting sleeve, optional)
  ↓
Part 2C BNN Uncertainty*          (Monte Carlo Dropout, confidence intervals)
  ↓
Part 3  Forecast Governance       (staleness gates, bounds checks, publish mode)
  ↓
Part 9  Live Attribution          (MAE/RMSE/Skill vs NWS + climatology)
```

`*` Optional sleeves. Part 2C runs for an LSTM stack when Part 2B's validation gate passes; `bnn_sleeve_recommended` remains diagnostic telemetry.

Part 6 regime names are intentionally neutral in model features. Physical labels such as “marine layer” are stored only as metadata suggestions when the state statistics support them.

### NWS anchoring disclosure

The NWS daily high is the maximum across every hourly forecast period in the Los Angeles calendar day, including 23- and 25-hour days. When a new response covers only part of the day, the pipeline can use a complete forecast captured for the same grid on this or the previous Los Angeles date. The ledger records that original capture time. If coverage cannot be established, the NWS comparison is unavailable for that horizon. Older hourly maxima remain visible in historical diagnostics.

Part 2B may apply an NWS anchoring overlay only when at least 30 paired realized forecasts show that NWS beats the independent pre-anchor model by at least 0.25°F MAE for that horizon. The gate uses at most the latest 90 paired rows and fails closed when evidence is missing. NWS remains available as a fallback when learned forecasts are unavailable. When `forecast_source` contains `nws_anchor`, skill comparisons against NWS are **not independent** for those anchored rows, so Part 9 reports both canonical and pre-anchor model attribution.


---

## Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt

# PyTorch (CPU-only, faster download):
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

### 2. Run the full pipeline

```bash
python run_daily_forecast.py
```

### 3. Run with Transformer backbone instead of LSTM

```bash
python run_daily_forecast.py --model transformer
```

### 4. Force model retrain

```bash
python run_daily_forecast.py --retrain
```
### 5. Run Part 2 directly

```bash
# Train/retrain and append live prediction
python part2_deep_learning_forecaster.py --model lstm --mode train

# Load existing model and append live prediction only
python part2_deep_learning_forecaster.py --model lstm --mode predict
```


---

## Project Structure

```
LA_Temp_Forecast/
├── part0_data_infrastructure.py    # Data fetching and caching
├── part1_feature_builder.py        # Feature engineering pipeline
├── part2_deep_learning_forecaster.py  # LSTM / Transformer model
├── part2a_atmospheric_alpha.py     # Advanced atmospheric features
├── part2b_xgb_ensemble.py          # XGBoost baseline (optional)
├── part2c_bnn_sleeve.py            # Bayesian uncertainty (optional)
├── part3_forecast_governance.py    # Governance and quality gates
├── part6_weather_regime_engine.py  # HMM regime detection
├── part9_live_attribution.py       # Accuracy metrics and backfill
├── run_daily_forecast.py           # Master daily runner
├── tests/                           # Governance and fallback regression tests
├── requirements.txt
├── README.md
└── .gitignore
```

**Generated artifacts** (committed by the production workflow for dashboard publishing):
```
artifacts_part0/   historical_daily.parquet, nws_official_forecast.json, ...
artifacts_part1/   feature_matrix.parquet, train_val_test_split.json
artifacts_part2/   lstm_model.pt, prediction_log.csv, ...
artifacts_part2a/  alpha_features.parquet
artifacts_part2b/  xgb_h1.pkl, xgb_h3.pkl, xgb_h5.pkl, part2b_summary.json
artifacts_part2c/  bnn_predictions.parquet, calibration_report.json
artifacts_part3/   governance_report.json, governance_history.parquet
artifacts_part6/   regime_tape.parquet, regime_model.pkl
artifacts_part9/   live_attribution_report.json, attribution_tape.parquet
```

> The daily production workflow commits `artifacts_part*/` outputs so GitHub Pages can render the dashboard from fresh forecast artifacts. Large binaries can later be moved to Releases if repository size becomes a constraint.


---

## Target Variable

**`temp_high_f`** — daily maximum temperature in °F at grid point for Los Angeles (LAX, 33.94°N, 118.41°W), sourced from Open-Meteo using the ERA5-Land reanalysis + ECMWF forecast blend.

---

## Data Sources

| Source | What it provides | Key endpoint |
|--------|-----------------|--------------|
| **Open-Meteo Archive** | Historical daily obs 2018–present | `archive-api.open-meteo.com/v1/archive` |
| **Open-Meteo Forecast** | 7-day gridded forecast | `api.open-meteo.com/v1/forecast` |
| **NWS API** | Full-day highs derived from the official hourly point forecast | `api.weather.gov/gridpoints/LOX/148,41/forecast/hourly` |
| **NWS KLAX Obs** | Recent KLAX hourly observations | `api.weather.gov/stations/KLAX/observations` |
| **NOAA ENSO** | Monthly Niño 3.4 anomaly index | `psl.noaa.gov/data/correlation/nina34.anom.data` |

All sources are **free, open, and require no API key.**

---

## Model Details

### Part 2 — LSTM Forecaster
- **Architecture**: 2-layer stacked LSTM → BatchNorm → 3 independent forecast heads (H=1, H=3, H=5)
- **Input**: 14-day look-back window of ~100+ engineered features
- **Training**: Adam + ReduceLROnPlateau scheduler, early stopping, and horizon-weighted MSE. The heat-weighted asymmetric objective is retained only as a disabled experiment after it failed the accepted audit.
- **Typical performance**: H=1 MAE ≈ 2–4°F (vs NWS H=1 ≈ 2–3°F)

### Part 6 — Weather Regime Engine
The Gaussian HMM emits neutral statistical states (`REGIME_0`, `REGIME_1`, `REGIME_2`). Physical names are added only when state means satisfy the validation rules. In the current accepted run, the validated physical columns are:

| Physical label | Source state | Validation status | Current interpretation |
|----------------|--------------|-------------------|------------------------|
| **DRY_CLEAR** | `REGIME_1` | Validated | Lower humidity, low cloud cover, wide diurnal range, higher pressure, near-zero precipitation |
| **MARINE_LAYER** | `REGIME_2` | Validated | Cool, humid, cloudy, lower diurnal range |
| **SANTA_ANA** | none | Not validated in current run | No probability column is written unless a state satisfies the Santa Ana validation rules |
| **UNVALIDATED** | `REGIME_0` | Neutral statistical state | Kept as `prob_regime_0` because no physical label was justified |

Validated physical probability columns replace their matching `prob_regime_*` source columns to avoid perfect duplicate features. Unvalidated states remain neutral as `prob_regime_*`.

### Part 2C — BNN Uncertainty
Monte Carlo Dropout with N=200 samples supplies diagnostic uncertainty, and split-conformal residuals determine the 90% band width. Bands centered on the canonical forecast are labeled display/risk bands rather than unconditional 90% predictive-interval guarantees.

---

## 📊 Governance Modes

| Mode | Meaning |
|------|---------|
| `NORMAL` | All checks pass — forecast is authoritative |
| `CAUTION` | Minor flags (stale data, wide CI) — forecast published with warnings |
| `HOLD` | Critical failure — forecast withheld, investigate immediately |

---

## Part Activation Sequence

For first-time setup, all parts run in sequence. For daily operation:
- **Part 0** always runs (incremental data update)
- **Part 6** re-runs weekly or when triggered
- **Part 1** runs after Part 0 or Part 2A
- **Part 2** re-trains automatically when model age > 7 days
- **Part 2B** always runs (fast, non-blocking)
- **Part 2C** runs for LSTM when Part 2B's validation gate passes; it skips Transformer runs
- **Part 3** and **Part 9** always run

---

## Compared to PriceCall

| PriceCall | LA Temp Forecast | Notes |
|-----------|-----------------|-------|
| Part 7 Portfolio Construction | — | Dropped (no allocation needed) |
| Part 8 Execution Model | — | Dropped (no trades) |
| Part 10 Trading Bot | — | Dropped (no orders) |
| FRED / yfinance data | Open-Meteo + NWS | Different data sources |
| VOO/IEF price predictions | Temp high H=1/3/5 | Different target variable |
| Regime: risk-on/off | Regime: marine/dry/santa_ana | Same HMM approach |
| Alpha: financial factors | Alpha: pressure, ENSO, wind | Different physics |
| BNN confidence | BNN temperature CI | Same MC Dropout method |

---

## Environment Variable

Set `LATEMP_ROOT` to override the project directory:

```bash
export LATEMP_ROOT=/path/to/your/project
python run_daily_forecast.py
```

## Reproduce the October 27 Actions audit

With Python 3.12 activated and a clean checkout, run `bash verify_audit.sh`.
Windows Git Bash and Ubuntu CI run this same script in fresh isolated model
and publication environments. It tests Pages conflict recovery against fixtures,
runs the model regressions and artifact contracts, and builds/verifies an offline
site. It does not fetch new weather, issue forecasts, retrain retained models,
or deploy a site. Each invocation creates a new preview below `.venv/`.

The [deployment audit](docs/PAGES_DEPLOYMENT_AUDIT_2026-10-27.md) documents the
observed HTTP 400 Pages conflict and the bounded recovery. Deployments retain
the existing main-only, fail-closed publication rules; PRs validate without
deploying. Run Pages on main after the reviewed correction is merged.

---

## License

MIT


