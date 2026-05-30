# =============================================================================
# QuantumForecast AI — app.py
# Flask web application: dashboard routes + JSON REST APIs
# =============================================================================

import os
import json
import sqlite3
import warnings
import numpy as np
import pandas as pd
from flask import Flask, render_template, jsonify, request, abort

warnings.filterwarnings("ignore")

# ── App setup ─────────────────────────────────────────────────────────────────
BASE_DIR  = os.path.dirname(os.path.abspath(__file__))
DB_PATH   = os.path.join(BASE_DIR, "quantumforecast.db")
DATA_DIR  = os.path.join(BASE_DIR, "data")
GRAPHS    = os.path.join(BASE_DIR, "static", "graphs")

app = Flask(__name__)
app.config["JSON_SORT_KEYS"] = False


# =============================================================================
# Helper utilities
# =============================================================================
def get_db():
    """Return a SQLite connection with row_factory for dict-like access."""
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def query_db(sql: str, args=(), one=False):
    """Execute a query and return list of dicts (or single dict)."""
    conn = get_db()
    try:
        cur  = conn.execute(sql, args)
        rows = [dict(r) for r in cur.fetchall()]
        return rows[0] if (one and rows) else rows
    except Exception as e:
        print(f"[DB ERROR] {e}")
        return [] if not one else {}
    finally:
        conn.close()


def safe_float(v, decimals=4):
    """Convert value to rounded float; return None on failure."""
    try:
        f = float(v)
        return None if (np.isnan(f) or np.isinf(f)) else round(f, decimals)
    except Exception:
        return None


def clean_row(row: dict) -> dict:
    """Sanitise all numeric fields in a dict for JSON serialisation."""
    return {k: safe_float(v) if isinstance(v, (float, np.floating)) else v
            for k, v in row.items()}


def db_exists() -> bool:
    return os.path.exists(DB_PATH)


def load_best_models() -> pd.DataFrame:
    if db_exists():
        try:
            conn = sqlite3.connect(DB_PATH)
            df   = pd.read_sql("SELECT * FROM best_models", conn)
            conn.close()
            return df
        except Exception:
            pass
    path = os.path.join(BASE_DIR, "best_model_per_stock.csv")
    return pd.read_csv(path) if os.path.exists(path) else pd.DataFrame()


def load_stock_prices() -> pd.DataFrame:
    if db_exists():
        try:
            conn = sqlite3.connect(DB_PATH)
            df   = pd.read_sql("SELECT * FROM stock_prices", conn)
            conn.close()
            df["Date"] = pd.to_datetime(df["Date"])
            return df
        except Exception:
            pass
    path = os.path.join(DATA_DIR, "stock_prices.csv")
    if os.path.exists(path):
        df = pd.read_csv(path)
        df["Date"] = pd.to_datetime(df["Date"])
        return df
    return pd.DataFrame()


def load_model_summary() -> pd.DataFrame:
    if db_exists():
        try:
            conn = sqlite3.connect(DB_PATH)
            df   = pd.read_sql("SELECT * FROM model_results", conn)
            conn.close()
            return df
        except Exception:
            pass
    path = os.path.join(BASE_DIR, "model_summary.csv")
    return pd.read_csv(path) if os.path.exists(path) else pd.DataFrame()


def load_forecast_results(symbol: str = None) -> pd.DataFrame:
    if db_exists():
        try:
            conn = sqlite3.connect(DB_PATH)
            if symbol:
                df = pd.read_sql(
                    "SELECT * FROM forecast_results WHERE Symbol=? ORDER BY Date",
                    conn, params=(symbol,)
                )
            else:
                df = pd.read_sql("SELECT * FROM forecast_results ORDER BY Symbol, Date", conn)
            conn.close()
            return df
        except Exception:
            pass
    path = os.path.join(BASE_DIR, "stock_forecasts.csv")
    if os.path.exists(path):
        df = pd.read_csv(path)
        if symbol:
            df = df[df["Symbol"] == symbol]
        return df
    return pd.DataFrame()


def load_top20() -> pd.DataFrame:
    if db_exists():
        try:
            conn = sqlite3.connect(DB_PATH)
            df   = pd.read_sql("SELECT * FROM stocks", conn)
            conn.close()
            return df
        except Exception:
            pass
    path = os.path.join(BASE_DIR, "top20_stocks.csv")
    return pd.read_csv(path) if os.path.exists(path) else pd.DataFrame()


# =============================================================================
# ── DASHBOARD PAGES ──────────────────────────────────────────────────────────
# =============================================================================

@app.route("/")
def index():
    """Main dashboard — KPI cards + market overview table."""
    best_df   = load_best_models()
    prices_df = load_stock_prices()
    top20_df  = load_top20()

    stocks    = []
    kpi_total = 0
    kpi_models = 0
    kpi_best_model = "N/A"
    kpi_analysis_summary = "Run the data pipeline and training scripts to begin analysis."
    kpi_lowest_mape_stock = "N/A"
    kpi_highest_r2_stock = "N/A"

    summary_df = load_model_summary()

    if not best_df.empty and not prices_df.empty:
        kpi_total = len(best_df)

        if not summary_df.empty:
            kpi_models = len(summary_df)
            valid_summary = summary_df[summary_df["RMSE"] < 9000] if "RMSE" in summary_df.columns else summary_df
            if not valid_summary.empty:
                avg_by_model = valid_summary.groupby("Model")["RMSE"].mean().sort_values()
                if not avg_by_model.empty:
                    kpi_best_model = avg_by_model.index[0]
        elif db_exists():
            total_row = query_db("SELECT COUNT(*) as cnt FROM model_results", one=True)
            kpi_models = total_row.get("cnt", 0) if total_row else 0
            best_model_row = query_db(
                "SELECT Model, AVG(RMSE) as avg_rmse FROM model_results "
                "GROUP BY Model ORDER BY avg_rmse LIMIT 1", one=True
            )
            kpi_best_model = best_model_row["Model"] if best_model_row else "N/A"

        if db_exists():
            lowest_mape_row = query_db(
                "SELECT Symbol, MAPE FROM best_models ORDER BY MAPE LIMIT 1", one=True
            )
            if lowest_mape_row:
                kpi_lowest_mape_stock = (
                    f"{lowest_mape_row['Symbol']} ({lowest_mape_row['MAPE']:.2f}%)"
                )
            highest_r2_row = query_db(
                "SELECT Symbol, R2 FROM best_models ORDER BY R2 DESC LIMIT 1", one=True
            )
            if highest_r2_row:
                kpi_highest_r2_stock = (
                    f"{highest_r2_row['Symbol']} ({highest_r2_row['R2']:.4f})"
                )
        elif not best_df.empty:
            best_mape = best_df.loc[best_df["MAPE"].idxmin()]
            kpi_lowest_mape_stock = f"{best_mape['Symbol']} ({best_mape['MAPE']:.2f}%)"
            best_r2 = best_df.loc[best_df["R2"].idxmax()]
            kpi_highest_r2_stock = f"{best_r2['Symbol']} ({best_r2['R2']:.4f})"

        if not best_df.empty:
            top_pick = best_df.sort_values("RMSE").iloc[0]
            kpi_analysis_summary = (
                f"{top_pick['Symbol']} leads with {top_pick['Best_Model']} "
                f"(RMSE {top_pick['RMSE']:.2f}, R² {top_pick['R2']:.3f}). "
                f"{kpi_total} equities evaluated across 5 forecasting models."
            )

        # Load latest prices for stock cards
        latest = prices_df.sort_values("Date").groupby("Symbol").last().reset_index()

        for _, brow in best_df.iterrows():
            sym  = brow["Symbol"]
            row  = latest[latest["Symbol"] == sym]
            price = float(row["Close"].iloc[0]) if not row.empty else 0.0

            # Simple 30-day price series for sparkline
            hist = prices_df[prices_df["Symbol"] == sym].sort_values("Date").tail(30)
            spark = hist["Close"].round(2).tolist() if not hist.empty else []

            change = 0.0
            if len(spark) >= 2:
                change = round(((spark[-1] - spark[-2]) / spark[-2]) * 100, 2)

            stocks.append({
                "symbol":      sym,
                "company":     top20_df[top20_df["Symbol"] == sym]["Company"].values[0]
                               if not top20_df.empty and "Company" in top20_df.columns
                               and len(top20_df[top20_df["Symbol"] == sym]) > 0
                               else sym,
                "price":       round(price, 2),
                "change":      change,
                "best_model":  brow.get("Best_Model", brow.get("Best_Model", "N/A")),
                "rmse":        round(float(brow.get("RMSE", 0)), 4),
                "r2":          round(float(brow.get("R2", 0)), 4),
                "mape":        round(float(brow.get("MAPE", 0)), 2),
                "sparkline":   spark,
            })

    return render_template(
        "index.html",
        stocks=stocks,
        kpi_total=kpi_total,
        kpi_models=kpi_models,
        kpi_best_model=kpi_best_model,
        kpi_analysis_summary=kpi_analysis_summary,
        kpi_lowest_mape_stock=kpi_lowest_mape_stock,
        kpi_highest_r2_stock=kpi_highest_r2_stock,
        data_ready=db_exists() or not best_df.empty,
    )


@app.route("/forecast")
def forecast_dashboard():
    """Forecast dashboard — best model cards + forecast graphs."""
    best_df = load_best_models()
    best_cards = []
    if not best_df.empty:
        for _, row in best_df.iterrows():
            sym = row["Symbol"]
            graph_path = os.path.join(GRAPHS, f"{sym}_forecast.png")
            best_cards.append({
                "symbol": sym,
                "best_model": row.get("Best_Model", "N/A"),
                "rmse": safe_float(row.get("RMSE")),
                "mape": safe_float(row.get("MAPE")),
                "r2": safe_float(row.get("R2")),
                "graph_url": f"/static/graphs/{sym}_forecast.png"
                               if os.path.exists(graph_path) else None,
            })
    symbols = best_df["Symbol"].tolist() if not best_df.empty else []
    return render_template(
        "forecast_dashboard.html",
        symbols=symbols,
        best_cards=best_cards,
        data_ready=db_exists() or not best_df.empty,
    )


@app.route("/model-comparison")
def model_comparison():
    """Model comparison page — metrics table + RMSE bar chart for all stocks."""
    summary_df = load_model_summary()
    best_df    = load_best_models()

    if not summary_df.empty:
        summary_rows = summary_df.to_dict(orient="records")
        summary_rows = [clean_row(r) for r in summary_rows]
    else:
        summary_rows = [clean_row(r) for r in
                        query_db("SELECT * FROM model_results ORDER BY Symbol, RMSE")]

    if not best_df.empty:
        best_rows = [clean_row(r) for r in best_df.to_dict(orient="records")]
    else:
        best_rows = [clean_row(r) for r in
                     query_db("SELECT * FROM best_models ORDER BY RMSE")]

    # Mark best model per stock for highlighting
    best_pairs = {(r.get("Symbol"), r.get("Best_Model")) for r in best_rows}

    return render_template(
        "model_comparison.html",
        summary=summary_rows,
        best=best_rows,
        best_pairs=best_pairs,
        data_ready=db_exists() or bool(summary_rows),
    )


@app.route("/stock/<symbol>")
def stock_details(symbol):
    """Individual stock detail page."""
    symbol = symbol.upper()
    best_df   = load_best_models()
    prices_df = load_stock_prices()
    top20_df  = load_top20()

    if prices_df.empty:
        return render_template("stock_details.html", symbol=symbol,
                               data_ready=False, stock=None)

    hist = prices_df[prices_df["Symbol"] == symbol].sort_values("Date")
    if hist.empty:
        abort(404)

    # Latest price info
    latest = hist.iloc[-1]
    prev   = hist.iloc[-2] if len(hist) > 1 else latest
    price  = round(float(latest["Close"]), 2)
    change = round(((float(latest["Close"]) - float(prev["Close"])) / float(prev["Close"])) * 100, 2)

    # Best model info
    brow = {}
    if not best_df.empty:
        match = best_df[best_df["Symbol"] == symbol]
        if not match.empty:
            brow = match.iloc[0].to_dict()

    # Model results for this stock
    model_rows = [clean_row(r) for r in
                  query_db("SELECT * FROM model_results WHERE Symbol=?", (symbol,))]

    # All model results for comparison mini-chart
    summary = [clean_row(r) for r in
               query_db("SELECT * FROM model_results WHERE Symbol=? ORDER BY RMSE", (symbol,))]

    # Price history for chart (last 252 trading days)
    chart_data = hist.tail(252)[["Date", "Close", "Open", "High", "Low", "Volume"]].copy()
    chart_data["Date"] = chart_data["Date"].dt.strftime("%Y-%m-%d")
    chart_json = chart_data.to_dict(orient="records")

    # Graph filenames
    graph_files = {}
    main_forecast = os.path.join(GRAPHS, f"{symbol}_forecast.png")
    if os.path.exists(main_forecast):
        graph_files["Best Forecast"] = f"/static/graphs/{symbol}_forecast.png"

    for model in ["Naive Forecast", "ARIMA", "SARIMA", "SARIMAX", "Holt-Winters"]:
        fname = f"{symbol}_{model.replace(' ', '_')}.png"
        fpath = os.path.join(GRAPHS, fname)
        if os.path.exists(fpath):
            graph_files[model] = f"/static/graphs/{fname}"

    # Recent forecast values (best model, next 10 days)
    forecast_df = load_forecast_results(symbol)
    recent_forecasts = []
    if not forecast_df.empty:
        best_model_name = brow.get("Best_Model", "")
        if "Forecast_Type" in forecast_df.columns:
            fcast = forecast_df[forecast_df["Forecast_Type"] == "future"]
        else:
            fcast = forecast_df
        if best_model_name and "Model" in fcast.columns:
            fcast = fcast[fcast["Model"] == best_model_name]
        recent_forecasts = fcast.head(10).to_dict(orient="records")
    elif os.path.exists(os.path.join(BASE_DIR, "stock_forecasts.csv")):
        fcsv = pd.read_csv(os.path.join(BASE_DIR, "stock_forecasts.csv"))
        fcsv = fcsv[fcsv["Symbol"] == symbol]
        if "Forecast_Type" in fcsv.columns:
            fcsv = fcsv[fcsv["Forecast_Type"] == "future"]
        if not fcsv.empty and brow.get("Best_Model"):
            fcsv = fcsv[fcsv["Model"] == brow["Best_Model"]]
        recent_forecasts = fcsv.head(10).to_dict(orient="records")

    company = sym_company(symbol, top20_df)

    stock = {
        "symbol":      symbol,
        "company":     company,
        "price":       price,
        "change":      change,
        "best_model":  brow.get("Best_Model", "N/A"),
        "rmse":        safe_float(brow.get("RMSE", 0)),
        "mae":         safe_float(brow.get("MAE", 0)),
        "mape":        safe_float(brow.get("MAPE", 0)),
        "r2":          safe_float(brow.get("R2", 0)),
        "graph_files": graph_files,
        "comp_graph":  f"/static/graphs/{symbol}_comparison.png"
                       if os.path.exists(os.path.join(GRAPHS, f"{symbol}_comparison.png"))
                       else None,
    }

    return render_template(
        "stock_details.html",
        symbol=symbol,
        stock=stock,
        chart_json=json.dumps(chart_json),
        model_rows=model_rows,
        summary=summary,
        recent_forecasts=recent_forecasts,
        data_ready=db_exists(),
    )


@app.route("/database")
def database_view():
    """SQLite records browser — paginated table viewer."""
    page     = int(request.args.get("page", 1))
    table    = request.args.get("table", "stock_prices")
    per_page = 50
    offset   = (page - 1) * per_page

    valid_tables = ["stocks", "stock_prices", "processed_data", "model_results", "forecast_results"]
    if table not in valid_tables:
        table = "stock_prices"

    rows  = query_db(f"SELECT * FROM {table} LIMIT ? OFFSET ?", (per_page, offset))
    count = query_db(f"SELECT COUNT(*) as cnt FROM {table}", one=True)
    total = count.get("cnt", 0) if count else 0
    pages = (total // per_page) + (1 if total % per_page else 0)

    return render_template(
        "database.html",
        rows=rows,
        table=table,
        tables=valid_tables,
        page=page,
        pages=pages,
        total=total,
        data_ready=db_exists(),
    )


# =============================================================================
# ── REST API ENDPOINTS ────────────────────────────────────────────────────────
# =============================================================================

@app.route("/api/stocks")
def api_stocks():
    """GET /api/stocks — list of all stocks with latest price + best model."""
    best_df   = load_best_models()
    prices_df = load_stock_prices()

    if best_df.empty:
        return jsonify({"status": "no_data", "stocks": []})

    latest = (prices_df.sort_values("Date")
              .groupby("Symbol").last().reset_index()
              if not prices_df.empty else pd.DataFrame())

    result = []
    for _, row in best_df.iterrows():
        sym = row["Symbol"]
        price = None
        if not latest.empty:
            match = latest[latest["Symbol"] == sym]
            if not match.empty:
                price = safe_float(match["Close"].iloc[0], 2)
        result.append({
            "symbol":     sym,
            "best_model": row.get("Best_Model", "N/A"),
            "rmse":       safe_float(row.get("RMSE")),
            "mae":        safe_float(row.get("MAE")),
            "mape":       safe_float(row.get("MAPE")),
            "r2":         safe_float(row.get("R2")),
            "latest_price": price,
        })

    return jsonify({"status": "ok", "count": len(result), "stocks": result})


@app.route("/api/forecast/<symbol>")
def api_forecast(symbol):
    """GET /api/forecast/<symbol> — historical price history + future forecasts for a stock."""
    symbol = symbol.upper()
    prices_df = load_stock_prices()

    if prices_df.empty:
        return jsonify({"status": "no_data"})

    hist = prices_df[prices_df["Symbol"] == symbol].sort_values("Date")
    if hist.empty:
        return jsonify({"status": "not_found", "symbol": symbol})

    # Return last 100 trading days for historical chart
    hist_tail = hist.tail(100)[["Date", "Close"]].copy()
    hist_tail["Date"] = hist_tail["Date"].dt.strftime("%Y-%m-%d")

    # Forecast rows from DB or CSV
    forecast_rows = query_db(
        "SELECT Date, Actual, Predicted, Model, Forecast_Type FROM forecast_results "
        "WHERE Symbol=? AND Forecast_Type='future' ORDER BY Date, Model",
        (symbol,)
    )
    if not forecast_rows:
        fcsv = load_forecast_results(symbol)
        if not fcsv.empty:
            if "Forecast_Type" in fcsv.columns:
                fcsv = fcsv[fcsv["Forecast_Type"] == "future"]
            forecast_rows = fcsv.to_dict(orient="records")

    return jsonify({
        "status":  "ok",
        "symbol":  symbol,
        "history": hist_tail.to_dict(orient="records"),
        "forecasts": forecast_rows
    })


@app.route("/api/model-results")
def api_model_results():
    """GET /api/model-results — full model results table."""
    df = load_model_summary()
    if not df.empty:
        rows = [clean_row(r) for r in df.to_dict(orient="records")]
    else:
        rows = [clean_row(r) for r in query_db("SELECT * FROM model_results ORDER BY Symbol, RMSE")]
    return jsonify({"status": "ok", "count": len(rows), "results": rows})


@app.route("/api/best-models")
def api_best_models():
    """GET /api/best-models — best model per stock."""
    df = load_best_models()
    if not df.empty:
        rows = [clean_row(r) for r in df.to_dict(orient="records")]
    else:
        rows = [clean_row(r) for r in query_db("SELECT * FROM best_models ORDER BY RMSE")]
    return jsonify({"status": "ok", "count": len(rows), "best_models": rows})


# =============================================================================
# Helpers
# =============================================================================
def sym_company(symbol, top20_df):
    if top20_df.empty or "Company" not in top20_df.columns:
        return symbol
    match = top20_df[top20_df["Symbol"] == symbol]
    return match["Company"].values[0] if not match.empty else symbol


# =============================================================================
# Run Flask Server
# =============================================================================
if __name__ == "__main__":
    print("=" * 55)
    print("  QuantumForecast AI — Flask Server")
    print("  http://127.0.0.1:5000")
    print("=" * 55)
    app.run(debug=True, host="127.0.0.1", port=5000)
