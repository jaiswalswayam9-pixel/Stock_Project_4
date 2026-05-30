# =============================================================================
# QuantumForecast AI — train_timeseries_models.py
# Training loop: trains Naive, ARIMA, SARIMA, SARIMAX, Holt-Winters for every stock
# Generates detailed stock graphs, model_summary.csv, best_model_per_stock.csv,
# stock_forecasts.csv, and global visualisations (heatmaps, rankings).
# =============================================================================

import os
import sqlite3
import warnings
import shutil
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")   # non-interactive backend for saving figures
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

from forecast_engine import (
    NaiveForecaster,
    ARIMAForecaster,
    SARIMAForecaster,
    SARIMAXForecaster,
    HoltWintersForecaster,
    select_best_model,
)

warnings.filterwarnings("ignore")

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
DATA_DIR    = os.path.join(BASE_DIR, "data")
GRAPHS_DIR  = os.path.join(BASE_DIR, "static", "graphs")
DB_PATH     = os.path.join(BASE_DIR, "quantumforecast.db")
CSV_PROC    = os.path.join(DATA_DIR, "processed_stock_data.csv")
SUMMARY_CSV = os.path.join(BASE_DIR, "model_summary.csv")
BEST_CSV    = os.path.join(BASE_DIR, "best_model_per_stock.csv")
FCAST_CSV   = os.path.join(BASE_DIR, "stock_forecasts.csv")

os.makedirs(GRAPHS_DIR, exist_ok=True)

# ── Test Mode ─────────────────────────────────────────────────────────────────
# Set TEST_MODE = True  → train/evaluate top 5 stocks only (quick validation)
# Set TEST_MODE = False → full run on all top 20 stocks
TEST_MODE = False

# ── Premium dark style ────────────────────────────────────────────────────────
DARK_BG   = "#0d1117"
CARD_BG   = "#161b22"
ACCENT    = "#00d4ff"
GREEN     = "#00ff88"
RED       = "#ff4d6d"
ORANGE    = "#ff9f43"
PURPLE    = "#7c3aed"
TEXT      = "#e6edf3"
GRID      = "#21262d"


def apply_dark_style(ax, fig):
    """Apply a premium dark finance theme to a matplotlib figure."""
    fig.patch.set_facecolor(DARK_BG)
    ax.set_facecolor(CARD_BG)
    ax.tick_params(colors=TEXT, labelsize=9)
    ax.xaxis.label.set_color(TEXT)
    ax.yaxis.label.set_color(TEXT)
    ax.title.set_color(ACCENT)
    for spine in ax.spines.values():
        spine.set_edgecolor(GRID)
    ax.grid(True, color=GRID, linewidth=0.5, linestyle="--", alpha=0.6)


# =============================================================================
# 1. Load processed data from SQLite (or CSV fallback)
# =============================================================================
def load_target_symbols(processed_df: pd.DataFrame) -> list:
    """Load symbol list from top20_stocks.csv / stocks table (production order)."""
    limit = 5 if TEST_MODE else 20
    top20_path = os.path.join(BASE_DIR, "top20_stocks.csv")

    if os.path.exists(top20_path):
        top_df = pd.read_csv(top20_path)
        if "Symbol" in top_df.columns:
            symbols = top_df["Symbol"].astype(str).tolist()[:limit]
            available = set(processed_df["Symbol"].unique())
            matched = [s for s in symbols if s in available]
            if matched:
                print(f"[INFO] Using {len(matched)} symbols from top20_stocks.csv")
                return matched

    if os.path.exists(DB_PATH):
        try:
            conn = sqlite3.connect(DB_PATH)
            stocks_df = pd.read_sql("SELECT Symbol FROM stocks", conn)
            conn.close()
            if not stocks_df.empty:
                symbols = stocks_df["Symbol"].astype(str).tolist()[:limit]
                available = set(processed_df["Symbol"].unique())
                matched = [s for s in symbols if s in available]
                if matched:
                    print(f"[INFO] Using {len(matched)} symbols from stocks table")
                    return matched
        except Exception:
            pass

    return processed_df["Symbol"].unique().tolist()[:limit]


def load_processed_data() -> pd.DataFrame:
    try:
        conn = sqlite3.connect(DB_PATH)
        df = pd.read_sql("SELECT * FROM processed_data", conn)
        conn.close()
        print(f"[DB] Loaded processed_data from SQLite ({len(df)} rows)")
    except Exception:
        print(f"[CSV] Loading processed_stock_data.csv ...")
        df = pd.read_csv(CSV_PROC)

    df["Date"] = pd.to_datetime(df["Date"])
    df = df.sort_values(["Symbol", "Date"]).reset_index(drop=True)
    return df


# =============================================================================
# 2. Plot: Actual vs Predicted (Validation Test Split)
# =============================================================================
def save_forecast_plot(symbol, result, model_name):
    """Save a styled actual-vs-predicted chart for a model result."""
    fig, ax = plt.subplots(figsize=(11, 4.5))
    apply_dark_style(ax, fig)

    train = result["train"]
    test  = result["test"]
    pred  = result["predicted"]

    ax.plot(train.index, train.values, color=TEXT,   linewidth=1.0, label="Training Data", alpha=0.6)
    ax.plot(test.index,  test.values,  color=GREEN,  linewidth=1.5, label="Actual Price")
    ax.plot(pred.index,  pred.values,  color=ACCENT, linewidth=1.5, label=f"{model_name} Forecast",
            linestyle="--")

    m = result["metrics"]
    title = (f"{symbol} — {model_name} Forecast Validation  |  "
             f"RMSE: {m['RMSE']:.2f}  MAE: {m['MAE']:.2f}  "
             f"MAPE: {m['MAPE']:.2f}%  R2: {m['R2']:.3f}")
    ax.set_title(title, fontsize=10, fontweight="bold", pad=12)
    ax.set_xlabel("Date")
    ax.set_ylabel("Price (USD)")
    ax.legend(facecolor=CARD_BG, edgecolor=GRID, labelcolor=TEXT, fontsize=9)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    plt.setp(ax.xaxis.get_majorticklabels(), rotation=20, ha="right")

    plt.tight_layout()
    fname = os.path.join(GRAPHS_DIR, f"{symbol}_{model_name.replace(' ', '_')}.png")
    plt.savefig(fname, dpi=110, bbox_inches="tight", facecolor=DARK_BG)
    plt.close(fig)
    return fname


# =============================================================================
# 3. Plot: Best model forecast + model comparison bar chart
# =============================================================================
def save_best_forecast_plot(symbol, model_name):
    """Copy the best model chart to {SYMBOL}_forecast.png."""
    src = os.path.join(GRAPHS_DIR, f"{symbol}_{model_name.replace(' ', '_')}.png")
    dst = os.path.join(GRAPHS_DIR, f"{symbol}_forecast.png")
    if os.path.exists(src):
        shutil.copy2(src, dst)
    return dst


def save_comparison_plot(symbol, all_results):
    """Save a bar chart comparing RMSE across all models for a stock."""
    labels = [r["model"] for r in all_results]
    rmses  = [r["metrics"]["RMSE"] for r in all_results]
    colors = [ORANGE, ACCENT, GREEN, PURPLE, RED][:len(labels)]

    fig, ax = plt.subplots(figsize=(7, 3.8))
    apply_dark_style(ax, fig)

    bars = ax.bar(labels, rmses, color=colors, edgecolor=GRID, linewidth=0.5, width=0.4)
    for bar, val in zip(bars, rmses):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + max(rmses) * 0.01,
                f"{val:.2f}", ha="center", va="bottom", color=TEXT, fontsize=8, fontweight="bold")

    ax.set_title(f"{symbol} — Model Comparison (Validation RMSE)", fontsize=10, fontweight="bold")
    ax.set_ylabel("RMSE (lower = better)")
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, color=TEXT, fontsize=9)

    plt.tight_layout()
    fname = os.path.join(GRAPHS_DIR, f"{symbol}_comparison.png")
    plt.savefig(fname, dpi=110, bbox_inches="tight", facecolor=DARK_BG)
    plt.close(fig)


# =============================================================================
# 4. Generate Global Analytics Plots
# =============================================================================
def generate_global_charts(summary_df, best_df):
    """Generate high-end, dark-themed charts showing global platform performance."""
    print("\n[INFO] Generating global analytics charts...")
    
    # ── 4A: Best Model Distribution ──────────────────────────────────────────
    try:
        model_counts = best_df["Best_Model"].value_counts()
        fig, ax = plt.subplots(figsize=(6, 4))
        apply_dark_style(ax, fig)
        
        colors = [PURPLE, ACCENT, GREEN, ORANGE, RED]
        bars = ax.barh(model_counts.index, model_counts.values, color=colors[:len(model_counts)], 
                       edgecolor=GRID, height=0.5)
        for bar in bars:
            width = bar.get_width()
            ax.text(width + 0.1, bar.get_y() + bar.get_height()/2, f" {int(width)}", 
                    va='center', ha='left', color=TEXT, fontweight="bold", fontsize=9)
            
        ax.set_title("Forecast Leaderboard: Winning Model Distribution", fontsize=11, fontweight="bold", pad=12)
        ax.set_xlabel("Number of Stocks Selected As Best")
        ax.xaxis.get_major_locator().set_params(integer=True)
        plt.tight_layout()
        plt.savefig(os.path.join(GRAPHS_DIR, "best_model_distribution.png"), dpi=110, facecolor=DARK_BG)
        plt.close(fig)
        print("  [OK] Saved best_model_distribution.png")
    except Exception as e:
        print(f"  [WARN] Failed best_model_distribution: {e}")

    # ── 4B: MAPE Ranking ─────────────────────────────────────────────────────
    try:
        mape_sorted = best_df.sort_values("MAPE").reset_index(drop=True)
        fig, ax = plt.subplots(figsize=(10, 4.5))
        apply_dark_style(ax, fig)
        
        bars = ax.bar(mape_sorted["Symbol"], mape_sorted["MAPE"], color=GREEN, edgecolor=GRID, width=0.5)
        for bar, val in zip(bars, mape_sorted["MAPE"]):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + max(mape_sorted["MAPE"])*0.01,
                    f"{val:.1f}%", ha='center', va='bottom', color=TEXT, fontsize=7.5, rotation=30)
            
        ax.set_title("Forecast Accuracy Ranking (Lowest MAPE %)", fontsize=11, fontweight="bold", pad=12)
        ax.set_ylabel("Mean Absolute Percentage Error (MAPE)")
        plt.tight_layout()
        plt.savefig(os.path.join(GRAPHS_DIR, "mape_ranking.png"), dpi=110, facecolor=DARK_BG)
        plt.close(fig)
        print("  [OK] Saved mape_ranking.png")
    except Exception as e:
        print(f"  [WARN] Failed mape_ranking: {e}")

    # ── 4C: RMSE Ranking ─────────────────────────────────────────────────────
    try:
        rmse_sorted = best_df.sort_values("RMSE").reset_index(drop=True)
        fig, ax = plt.subplots(figsize=(10, 4.5))
        apply_dark_style(ax, fig)
        
        bars = ax.bar(rmse_sorted["Symbol"], rmse_sorted["RMSE"], color=ACCENT, edgecolor=GRID, width=0.5)
        for bar, val in zip(bars, rmse_sorted["RMSE"]):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + max(rmse_sorted["RMSE"])*0.01,
                    f"{val:.1f}", ha='center', va='bottom', color=TEXT, fontsize=7.5, rotation=30)
            
        ax.set_title("Forecast Error Ranking (RMSE Leaderboard)", fontsize=11, fontweight="bold", pad=12)
        ax.set_ylabel("Root Mean Squared Error (RMSE)")
        plt.tight_layout()
        plt.savefig(os.path.join(GRAPHS_DIR, "rmse_ranking.png"), dpi=110, facecolor=DARK_BG)
        plt.close(fig)
        print("  [OK] Saved rmse_ranking.png")
    except Exception as e:
        print(f"  [WARN] Failed rmse_ranking: {e}")

    # ── 4D: Performance Heatmap (MAPE per Model per Stock) ───────────────────
    try:
        # Pivot summary_df to make symbol index and model columns
        pivot_df = summary_df.pivot(index="Symbol", columns="Model", values="MAPE")
        
        # Sort stocks by best model's MAPE for beautiful visualization order
        pivot_df = pivot_df.loc[best_df.sort_values("MAPE")["Symbol"]]
        
        fig, ax = plt.subplots(figsize=(9, 6.5))
        fig.patch.set_facecolor(DARK_BG)
        ax.set_facecolor(CARD_BG)
        
        # Plot heatmap using matplotlib's imshow
        data_matrix = pivot_df.values
        # Filter out extreme error values to keep color scale clean
        capped_matrix = np.clip(data_matrix, 0, 10.0)
        
        im = ax.imshow(capped_matrix, cmap="plasma", aspect="auto")
        
        # Grid adjustments
        ax.set_xticks(np.arange(len(pivot_df.columns)))
        ax.set_yticks(np.arange(len(pivot_df.index)))
        ax.set_xticklabels(pivot_df.columns, color=TEXT, fontsize=9.5, fontweight="600")
        ax.set_yticklabels(pivot_df.index, color=TEXT, fontsize=9, fontweight="600")
        
        # Style grid/labels
        ax.tick_params(colors=TEXT)
        ax.set_title("Forecast Accuracy Heatmap (MAPE % Error)", fontsize=11, fontweight="bold", color=ACCENT, pad=15)
        
        # Annotate cell values in heatmap
        for i in range(len(pivot_df.index)):
            for j in range(len(pivot_df.columns)):
                val = data_matrix[i, j]
                text_color = DARK_BG if capped_matrix[i, j] > 5.0 else TEXT
                ax.text(j, i, f"{val:.2f}%" if not np.isnan(val) else "N/A",
                        ha="center", va="center", color=text_color, fontsize=8, fontweight="bold")
                
        # Color bar
        cbar = fig.colorbar(im, ax=ax, shrink=0.8, pad=0.03)
        cbar.ax.yaxis.set_tick_params(color=TEXT)
        plt.setp(plt.getp(cbar.ax.axes, 'yticklabels'), color=TEXT, fontsize=8)
        cbar.set_label("MAPE % Error (capped at 10%)", color=TEXT, fontsize=9, labelpad=10)

        plt.tight_layout()
        plt.savefig(os.path.join(GRAPHS_DIR, "performance_heatmap.png"), dpi=110, facecolor=DARK_BG)
        plt.close(fig)
        print("  [OK] Saved performance_heatmap.png")
    except Exception as e:
        print(f"  [WARN] Failed performance_heatmap: {e}")


# =============================================================================
# 5. Main training loop
# =============================================================================
def train_all_stocks():
    print("=" * 70)
    print("  QuantumForecast AI — Model Training & Evaluation Engine")
    print("=" * 70)

    # CLI Arguments for Two-Stage Execution Mode
    mode_label = "TEST (Top 5)" if TEST_MODE else "PRODUCTION (Top 20)"
    print(f"[MODE] {mode_label}")

    # Load processed data and target symbols
    df = load_processed_data()
    symbols = load_target_symbols(df)
    
    print(f"\n[INFO] Training models for {len(symbols)} stocks\n")

    all_rows    = []
    best_rows   = []
    forecast_rows = []
    db_forecast_rows = []

    MODEL_NAMES = [
        "Naive Forecast", "ARIMA", "SARIMA", "SARIMAX", "Holt-Winters"
    ]

    for symbol in symbols:
        print(f"-- {symbol} {'-' * (42 - len(symbol))}")
        grp   = df[df["Symbol"] == symbol].set_index("Date").sort_index()
        close = grp["Close"].dropna()

        if len(close) < 60:
            print(f"   [SKIP] Insufficient data ({len(close)} rows)\n")
            continue

        # Exogenous features for SARIMAX (Volume & Daily_Return)
        exog_df = grp[["Volume", "Daily_Return"]].copy()
        exog_df["Daily_Return"] = exog_df["Daily_Return"].fillna(0)
        exog_df["Volume"] = exog_df["Volume"].ffill().fillna(0)

        # ── Instantiate 5 forecasters ─────────────────────────────────────────
        models = [
            NaiveForecaster(close),
            ARIMAForecaster(close, order=(5, 1, 0)),
            SARIMAForecaster(close, order=(1, 1, 1), seasonal_order=(1, 1, 1, 5)),
            SARIMAXForecaster(close, exog=exog_df, order=(1, 1, 1), seasonal_order=(1, 1, 1, 5)),
            HoltWintersForecaster(close),
        ]

        results = []
        for model in models:
            print(f"   Training {model.MODEL_NAME:<18}", end=" -> ")
            
            # Robust try-except model training and metrics calculations
            try:
                res = model.evaluate(test_size=0.2)
                m   = res["metrics"]
                print(f"RMSE={m['RMSE']:.2f}  MAE={m['MAE']:.2f}  "
                      f"MAPE={m['MAPE']:.2f}%  R2={m['R2']:.3f}")

                # Save actual-vs-predicted validation chart
                save_forecast_plot(symbol, res, model.MODEL_NAME)

                results.append(res)
                all_rows.append({
                    "Symbol":    symbol,
                    "Model":     model.MODEL_NAME,
                    "MAE":       m["MAE"],
                    "RMSE":      m["RMSE"],
                    "MAPE":      m["MAPE"],
                    "R2":        m["R2"],
                    "Error":     "",
                })

                # Validation actual vs predicted rows for stock_forecasts.csv
                for dt in res["test"].index:
                    forecast_rows.append({
                        "Symbol":        symbol,
                        "Date":          dt.strftime("%Y-%m-%d"),
                        "Actual":        round(float(res["test"].loc[dt]), 4),
                        "Predicted":     round(float(res["predicted"].loc[dt]), 4),
                        "Model":         model.MODEL_NAME,
                        "Forecast_Type": "validation",
                    })
                    db_forecast_rows.append({
                        "Date":          dt.strftime("%Y-%m-%d"),
                        "Symbol":        symbol,
                        "Actual":        round(float(res["test"].loc[dt]), 4),
                        "Predicted":     round(float(res["predicted"].loc[dt]), 4),
                        "Model":         model.MODEL_NAME,
                        "Forecast_Type": "validation",
                    })
            except Exception as e:
                err_msg = str(e)[:120]
                print(f"FAILED ({err_msg})")
                all_rows.append({
                    "Symbol":    symbol,
                    "Model":     model.MODEL_NAME,
                    "MAE":       9999.0,
                    "RMSE":      9999.0,
                    "MAPE":      999.0,
                    "R2":        -99.0,
                    "Error":     err_msg,
                })

        if not results:
            print(f"   [WARN] No models succeeded for {symbol}\n")
            continue

        # ── Compute model ranks per stock ─────────────────────────────────────
        # Filter all_rows for current stock
        stock_rows = [r for r in all_rows if r["Symbol"] == symbol]
        # Sort current stock's models by RMSE ascending
        stock_rows_sorted = sorted(stock_rows, key=lambda x: x["RMSE"])
        # Update local ranks (1 to 5)
        for rank_idx, r in enumerate(stock_rows_sorted):
            r["Rank"] = rank_idx + 1

        # ── Compare & select best model ───────────────────────────────────────
        save_comparison_plot(symbol, results)
        best = select_best_model(results)
        save_best_forecast_plot(symbol, best["model"])
        bm   = best["metrics"]
        print(f"\n   >> BEST MODEL: {best['model']}  "
              f"(RMSE={bm['RMSE']:.2f}  R2={bm['R2']:.3f})\n")

        best_rows.append({
            "Symbol":     symbol,
            "Best_Model": best["model"],
            "MAE":        bm["MAE"],
            "RMSE":       bm["RMSE"],
            "MAPE":       bm["MAPE"],
            "R2":         bm["R2"],
        })

        # ── Future 30-day Forecasting for all models ─────────────────────────
        future_steps = 30
        for model in models:
            try:
                future_series = model.forecast_future(steps=future_steps)
                for dt, val in future_series.items():
                    forecast_rows.append({
                        "Symbol":        symbol,
                        "Date":          dt.strftime("%Y-%m-%d"),
                        "Actual":        "",
                        "Predicted":     round(float(val), 4),
                        "Model":         model.MODEL_NAME,
                        "Forecast_Type": "future",
                    })
                    db_forecast_rows.append({
                        "Date":          dt.strftime("%Y-%m-%d"),
                        "Symbol":        symbol,
                        "Actual":        None,
                        "Predicted":     round(float(val), 4),
                        "Model":         model.MODEL_NAME,
                        "Forecast_Type": "future",
                    })
            except Exception as e:
                print(f"   [WARN] Future forecast failed for {model.MODEL_NAME}: {e}")

        # Ensure every model has a summary row even if all failed silently
        recorded_models = {r["Model"] for r in all_rows if r["Symbol"] == symbol}
        for model_name in MODEL_NAMES:
            if model_name not in recorded_models:
                all_rows.append({
                    "Symbol": symbol, "Model": model_name,
                    "MAE": 9999.0, "RMSE": 9999.0, "MAPE": 999.0,
                    "R2": -99.0, "Error": "Model did not produce results",
                })

    # ==========================================================================
    # 6. Save CSV Outputs
    # ==========================================================================
    summary_df = pd.DataFrame(all_rows)
    best_df    = pd.DataFrame(best_rows)
    forecast_df = pd.DataFrame(forecast_rows)

    if not summary_df.empty and "Rank" not in summary_df.columns:
        summary_df["Rank"] = summary_df.groupby("Symbol")["RMSE"].rank(method="min").astype(int)

    summary_df.to_csv(SUMMARY_CSV, index=False)
    best_df.to_csv(BEST_CSV, index=False)
    forecast_df.to_csv(FCAST_CSV, index=False)
    
    print(f"\n[SAVED] model_summary.csv        ({len(summary_df)} rows)")
    print(f"[SAVED] best_model_per_stock.csv  ({len(best_df)} rows)")
    print(f"[SAVED] stock_forecasts.csv       ({len(forecast_df)} rows)")
    print(f"[CHECK] Expected ~{len(symbols) * 5} model summary rows for {len(symbols)} stocks")

    # ==========================================================================
    # 7. Generate Global Visualisation Graphs
    # ==========================================================================
    generate_global_charts(summary_df, best_df)

    # ==========================================================================
    # 8. Persist to SQLite Database (tables: model_results, forecast_results)
    # ==========================================================================
    conn = sqlite3.connect(DB_PATH)
    
    # Save model summary
    summary_df.to_sql("model_results", conn, if_exists="replace", index=False)
    
    # Save best models
    best_df.to_sql("best_models", conn, if_exists="replace", index=False)
    
    # Save formatted actual & forecasted database series
    db_fcast_df = pd.DataFrame(db_forecast_rows)
    db_fcast_df.to_sql("forecast_results", conn, if_exists="replace", index=False)
    
    conn.close()
    print(f"[DB]    Saved model_results, best_models, & forecast_results tables")

    # ==========================================================================
    # 9. Leaderboard Console Print
    # ==========================================================================
    print("\n" + "=" * 70)
    print("  MODEL LEADERBOARD — Best Model per Stock")
    print("=" * 70)
    print(f"{'Symbol':<8} {'Best Model':<20} {'RMSE':>10} {'MAPE%':>8} {'R2':>8}")
    print("-" * 60)
    for _, row in best_df.iterrows():
        print(f"{row['Symbol']:<8} {row['Best_Model']:<20} "
              f"{row['RMSE']:>10.4f} {row['MAPE']:>8.2f} {row['R2']:>8.4f}")

    print(f"\n[DONE] Training complete — {len(best_df)} stocks processed successfully.")
    print(f"[DONE] Graphs and charts saved to: {GRAPHS_DIR}")


if __name__ == "__main__":
    train_all_stocks()
