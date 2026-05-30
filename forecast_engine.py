# =============================================================================
# QuantumForecast AI — forecast_engine.py
# Core forecasting engine: Naive, ARIMA, SARIMA, SARIMAX, Holt-Winters models
# =============================================================================

import warnings
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.holtwinters import ExponentialSmoothing

warnings.filterwarnings("ignore")


# =============================================================================
# Utility: Compute metrics
# =============================================================================
def compute_metrics(actual, predicted):
    """
    Compute MAE, RMSE, MAPE, R2 between actual and predicted series.
    Returns a dict of rounded metric values.
    """
    actual = np.array(actual, dtype=float)
    predicted = np.array(predicted, dtype=float)

    # Avoid division by zero in MAPE
    mask = actual != 0
    if len(actual[mask]) == 0:
        mape = 999.0
    else:
        mape = np.mean(np.abs((actual[mask] - predicted[mask]) / actual[mask])) * 100

    mae  = mean_absolute_error(actual, predicted)
    rmse = np.sqrt(mean_squared_error(actual, predicted))
    
    try:
        r2 = r2_score(actual, predicted)
    except Exception:
        r2 = -99.0

    return {
        "MAE":  round(float(mae),  4),
        "RMSE": round(float(rmse), 4),
        "MAPE": round(float(mape), 4),
        "R2":   round(float(r2),   4),
    }


# =============================================================================
# Base forecaster interface
# =============================================================================
class BaseForecaster:
    """
    Abstract base class for all forecasters.
    Each subclass must implement fit(), predict(), forecast_future().
    """
    MODEL_NAME = "Base"

    def __init__(self, series: pd.Series):
        self.series = series.dropna()
        self.model_fit = None

    def fit(self):
        raise NotImplementedError

    def predict(self, steps: int):
        raise NotImplementedError

    def forecast_future(self, steps: int = 30):
        raise NotImplementedError

    def evaluate(self, test_size: float = 0.2):
        """
        Split series into train/test, fit on train, predict test length,
        return metrics dict + train/test/predicted series.
        """
        n = len(self.series)
        split = int(n * (1 - test_size))
        train = self.series.iloc[:split]
        test  = self.series.iloc[split:]

        try:
            self._fit_on(train)
            predicted = self._predict_on(len(test))

            predicted_series = pd.Series(
                predicted[:len(test)],
                index=test.index
            )
            metrics = compute_metrics(test.values, predicted_series.values)
        except Exception as e:
            # If model fails, fill with Naive Forecast and log
            print(f"      [WARN] {self.MODEL_NAME} failed: {e}. Falling back to Naive.")
            try:
                # Fallback to Naive Forecast in case of failure
                last_val = train.iloc[-1]
                predicted_series = pd.Series([last_val] * len(test), index=test.index)
                metrics = compute_metrics(test.values, predicted_series.values)
            except Exception:
                predicted_series = pd.Series([np.nan] * len(test), index=test.index)
                metrics = {"MAE": 9999.0, "RMSE": 9999.0, "MAPE": 999.0, "R2": -99.0}

        return {
            "model": self.MODEL_NAME,
            "train": train,
            "test":  test,
            "predicted": predicted_series,
            "metrics": metrics,
        }

    def _fit_on(self, series):
        raise NotImplementedError

    def _predict_on(self, steps):
        raise NotImplementedError


# =============================================================================
# Naive Forecast (Baseline Model)
# =============================================================================
class NaiveForecaster(BaseForecaster):
    MODEL_NAME = "Naive Forecast"

    def __init__(self, series):
        super().__init__(series)
        self.last_value = None

    def _fit_on(self, series):
        self.last_value = float(series.iloc[-1])

    def _predict_on(self, steps):
        return np.array([self.last_value] * steps)

    def forecast_future(self, steps=30):
        self._fit_on(self.series)
        future_index = pd.date_range(
            start=self.series.index[-1] + pd.Timedelta(days=1),
            periods=steps, freq="B"
        )
        return pd.Series([self.last_value] * steps, index=future_index)


# =============================================================================
# ARIMA Forecaster
# =============================================================================
class ARIMAForecaster(BaseForecaster):
    MODEL_NAME = "ARIMA"

    def __init__(self, series, order=(5, 1, 0)):
        super().__init__(series)
        self.order = order

    def _fit_on(self, series):
        try:
            model = ARIMA(series, order=self.order)
            self.model_fit = model.fit()
        except Exception as e:
            raise RuntimeError(f"ARIMA fit failed: {e}") from e

    def _predict_on(self, steps):
        forecast = self.model_fit.forecast(steps=steps)
        return forecast.values

    def forecast_future(self, steps=30):
        self._fit_on(self.series)
        forecast = self.model_fit.forecast(steps=steps)
        future_index = pd.date_range(
            start=self.series.index[-1] + pd.Timedelta(days=1),
            periods=steps, freq="B"
        )
        return pd.Series(forecast.values, index=future_index)


# =============================================================================
# SARIMA Forecaster
# =============================================================================
class SARIMAForecaster(BaseForecaster):
    MODEL_NAME = "SARIMA"

    def __init__(self, series, order=(1, 1, 1), seasonal_order=(1, 1, 1, 5)):
        super().__init__(series)
        self.order = order
        self.seasonal_order = seasonal_order

    def _fit_on(self, series):
        try:
            model = SARIMAX(
                series,
                order=self.order,
                seasonal_order=self.seasonal_order,
                enforce_stationarity=False,
                enforce_invertibility=False,
            )
            self.model_fit = model.fit(disp=False)
        except Exception as e:
            raise RuntimeError(f"SARIMA fit failed: {e}") from e

    def _predict_on(self, steps):
        forecast = self.model_fit.forecast(steps=steps)
        return forecast.values

    def forecast_future(self, steps=30):
        self._fit_on(self.series)
        forecast = self.model_fit.forecast(steps=steps)
        future_index = pd.date_range(
            start=self.series.index[-1] + pd.Timedelta(days=1),
            periods=steps, freq="B"
        )
        return pd.Series(forecast.values, index=future_index)


# =============================================================================
# SARIMAX Forecaster (with exogenous Volume and Daily_Return)
# =============================================================================
class SARIMAXForecaster(BaseForecaster):
    MODEL_NAME = "SARIMAX"

    def __init__(self, series, exog=None, order=(1, 1, 1), seasonal_order=(1, 1, 1, 5)):
        super().__init__(series)
        self.exog = exog
        self.order = order
        self.seasonal_order = seasonal_order
        self._exog_mean = None
        self._exog_std = None

    def _prepare_exog(self, exog, fit_stats=False):
        """Align, fill, and optionally standardize exogenous features."""
        if exog is None:
            return None
        aligned = exog.reindex(self.series.index).ffill().fillna(0).copy()
        if "Volume" in aligned.columns:
            aligned["Volume"] = np.log1p(aligned["Volume"].clip(lower=0))
        if fit_stats:
            self._exog_mean = aligned.mean()
            self._exog_std = aligned.std().replace(0, 1)
        if self._exog_mean is not None:
            aligned = (aligned - self._exog_mean) / self._exog_std
        return aligned

    def _fit_on(self, series, exog=None):
        try:
            model = SARIMAX(
                series,
                exog=exog,
                order=self.order,
                seasonal_order=self.seasonal_order,
                enforce_stationarity=False,
                enforce_invertibility=False,
            )
            self.model_fit = model.fit(disp=False)
        except Exception as e:
            raise RuntimeError(f"SARIMAX fit failed: {e}") from e

    def _predict_on(self, steps, exog=None):
        forecast = self.model_fit.forecast(steps=steps, exog=exog)
        return forecast.values

    def evaluate(self, test_size=0.2):
        """Override to handle exogenous variables split."""
        n = len(self.series)
        split = int(n * (1 - test_size))
        train = self.series.iloc[:split]
        test  = self.series.iloc[split:]

        try:
            if self.exog is not None:
                exog_aligned = self._prepare_exog(self.exog, fit_stats=True)
                train_exog = exog_aligned.iloc[:split]
                test_exog  = exog_aligned.iloc[split:]
            else:
                train_exog = test_exog = None

            self._fit_on(train, exog=train_exog)
            predicted_vals = self._predict_on(len(test), exog=test_exog)
            predicted_series = pd.Series(predicted_vals[:len(test)], index=test.index)
            metrics = compute_metrics(test.values, predicted_series.values)
        except Exception as e:
            print(f"      [WARN] SARIMAX failed: {e}. Falling back to Naive.")
            try:
                last_val = train.iloc[-1]
                predicted_series = pd.Series([last_val] * len(test), index=test.index)
                metrics = compute_metrics(test.values, predicted_series.values)
            except Exception:
                predicted_series = pd.Series([np.nan] * len(test), index=test.index)
                metrics = {"MAE": 9999.0, "RMSE": 9999.0, "MAPE": 999.0, "R2": -99.0}

        return {
            "model": self.MODEL_NAME,
            "train": train,
            "test":  test,
            "predicted": predicted_series,
            "metrics": metrics,
        }

    def forecast_future(self, steps=30):
        exog_future = None
        if self.exog is not None:
            exog_aligned = self._prepare_exog(self.exog, fit_stats=True)
            last_row = exog_aligned.iloc[-1]
            exog_future = pd.DataFrame([last_row] * steps).reset_index(drop=True)

        exog_fit = self._prepare_exog(self.exog, fit_stats=True) if self.exog is not None else None
        self._fit_on(self.series, exog=exog_fit)
        
        forecast = self.model_fit.forecast(steps=steps, exog=exog_future)
        future_index = pd.date_range(
            start=self.series.index[-1] + pd.Timedelta(days=1),
            periods=steps, freq="B"
        )
        return pd.Series(forecast.values, index=future_index)


# =============================================================================
# Holt-Winters Exponential Smoothing Forecaster
# =============================================================================
class HoltWintersForecaster(BaseForecaster):
    MODEL_NAME = "Holt-Winters"

    def __init__(self, series, seasonal_periods=252, trend="add", seasonal="add"):
        super().__init__(series)
        self.seasonal_periods = seasonal_periods
        self.trend   = trend
        self.seasonal = seasonal

    def _fit_on(self, series):
        n = len(series)
        try:
            # Weekly seasonality (5 trading days) for stable laptop performance.
            # Use double exponential smoothing only when history is very short.
            if n >= 20:
                seasonal = "add" if (series > 0).all() else None
                seasonal_periods = 5 if seasonal else None
            else:
                seasonal = None
                seasonal_periods = None

            model = ExponentialSmoothing(
                series,
                trend="add",
                seasonal=seasonal,
                seasonal_periods=seasonal_periods,
                initialization_method="estimated",
            )
            self.model_fit = model.fit(optimized=True)
        except Exception as e:
            raise RuntimeError(f"Holt-Winters fit failed: {e}") from e

    def _predict_on(self, steps):
        forecast = self.model_fit.forecast(steps)
        return forecast.values

    def forecast_future(self, steps=30):
        self._fit_on(self.series)
        forecast = self.model_fit.forecast(steps)
        future_index = pd.date_range(
            start=self.series.index[-1] + pd.Timedelta(days=1),
            periods=steps, freq="B"
        )
        return pd.Series(forecast.values, index=future_index)


# =============================================================================
# Model selector: pick best model by lowest RMSE
# =============================================================================
def select_best_model(results: list) -> dict:
    """
    Given a list of evaluate() result dicts, return the one with lowest RMSE.
    """
    valid = [r for r in results if r["metrics"]["RMSE"] < 9000]
    if not valid:
        return results[0]
    return min(valid, key=lambda r: r["metrics"]["RMSE"])
