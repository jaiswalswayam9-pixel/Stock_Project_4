# QuantumForecast AI

QuantumForecast AI is a professional time-series stock forecasting platform. It ranks equities by market capitalization, ingests five years of daily price history, engineers technical features, and evaluates five statistical forecasting models. Results are stored in SQLite and visualized through a premium dark finance dashboard.

---

## Features

- **Market-cap ranking** from `stock_score_2026-05-26.csv` with automatic column detection
- **Top 20 equities** (or top 5 in test mode) with 5-year daily OHLCV from Yahoo Finance
- **Feature engineering**: returns, SMA/EMA, Bollinger Bands, RSI, MACD, lags, trend signals
- **Five forecasting models**: Naive, ARIMA, SARIMA, SARIMAX, Holt-Winters
- **Robust pipeline**: per-model try/except so one failure never stops the run
- **Metrics**: MAE, RMSE, MAPE, R² with 80/20 train-test validation
- **Outputs**: CSV exports, SQLite tables, per-stock forecast PNGs, global analytics charts
- **Flask dashboard**: home KPIs, forecast explorer, model comparison, stock details, database browser
- **REST APIs** for stocks, forecasts, model results, and best models

---

## Architecture

```text
stock_score CSV → fetch_top20_data.py → CSV + SQLite (stocks, prices, processed)
                                      ↓
                         train_timeseries_models.py → forecast_engine.py
                                      ↓
              model_summary.csv, best_model_per_stock.csv, stock_forecasts.csv
              static/graphs/*.png, model_results + forecast_results tables
                                      ↓
                              app.py (Flask) → templates + APIs
```

---

## Folder Structure

```text
WEEK4_PROJECT/
├── app.py
├── fetch_top20_data.py
├── forecast_engine.py
├── train_timeseries_models.py
├── requirements.txt
├── README.md
├── stock_score_2026-05-26.csv
├── top20_stocks.csv
├── quantumforecast.db
├── model_summary.csv
├── best_model_per_stock.csv
├── stock_forecasts.csv
├── data/
│   ├── stock_prices.csv
│   └── processed_stock_data.csv
├── static/
│   ├── style.css
│   ├── dashboard.js
│   └── graphs/
└── templates/
    ├── index.html
    ├── forecast_dashboard.html
    ├── model_comparison.html
    ├── stock_details.html
    └── database.html
```

---

## Models Used

| Model | Configuration | Notes |
|-------|---------------|-------|
| Naive Forecast | Last observed value | Baseline |
| ARIMA | order=(5,1,0) | Stable defaults, no auto-ARIMA |
| SARIMA | (1,1,1)×(1,1,1,5) | Weekly seasonality (5 trading days) |
| SARIMAX | Same as SARIMA + Volume, Daily_Return | Exogenous variables |
| Holt-Winters | Dynamic seasonality | ≥504 rows: yearly (252); 20–503: weekly (5); &lt;20: double exponential |

Target series: **Close** (yfinance `auto_adjust=True` provides adjusted prices).

---

## Metrics Used

- **MAE** — Mean Absolute Error
- **RMSE** — Root Mean Squared Error (used to rank models)
- **MAPE** — Mean Absolute Percentage Error (%)
- **R²** — Coefficient of determination on the test split

---

## Setup

```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

### Test mode (faster — 5 stocks)

In `fetch_top20_data.py` and `train_timeseries_models.py`, set:

```python
TEST_MODE = True
```

### Production (20 stocks)

```python
TEST_MODE = False
```

---

## Run Commands

```bash
python fetch_top20_data.py
python train_timeseries_models.py
python app.py
```

Open [http://127.0.0.1:5000](http://127.0.0.1:5000)

---

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/api/stocks` | All stocks with best model and metrics |
| GET | `/api/forecast/<symbol>` | Historical prices + forecast rows |
| GET | `/api/model-results` | Full model comparison table |
| GET | `/api/best-models` | Best model per stock |

---

## Output Files

| File | Description |
|------|-------------|
| `top20_stocks.csv` | Selected equities by market cap |
| `data/stock_prices.csv` | Raw OHLCV history |
| `data/processed_stock_data.csv` | Engineered features |
| `quantumforecast.db` | SQLite database |
| `model_summary.csv` | All model metrics per stock |
| `best_model_per_stock.csv` | Winning model per symbol |
| `stock_forecasts.csv` | 30-day forward forecasts |
| `static/graphs/{SYMBOL}_forecast.png` | Best-model validation chart |
| `static/graphs/*.png` | Per-model and global analytics charts |

---

## Screenshots

Add dashboard screenshots here after running the pipeline:

1. Home dashboard — KPI cards and stock table
2. Model Comparison — heatmap and metrics table
3. Forecast Dashboard — best-model cards per stock
4. Stock Details — price chart and model graphs

---

## Future Improvements

- LSTM / Transformer deep learning models
- Real-time price streaming via WebSockets
- News sentiment as SARIMAX exogenous features
- Walk-forward cross-validation
- Portfolio-level risk metrics (VaR, Sharpe)
