"""Forecasting models for commodity prices."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd

from commodity_rag.config import AppSettings, settings


ForecastModel = Literal["auto", "prophet", "xgboost", "naive"]


@dataclass(frozen=True)
class ForecastResult:
    model: str
    horizon_months: int
    frame: pd.DataFrame


class CommodityForecaster:
    """Forecast commodity prices with optional model backends."""

    def __init__(self, config: AppSettings = settings) -> None:
        self.config = config

    def forecast(self, df: pd.DataFrame, horizon_months: int = 3, model: ForecastModel = "auto") -> ForecastResult:
        """Forecast prices for the requested horizon."""
        frame = df.dropna(subset=["date", "close"]).sort_values("date").copy()
        if frame.empty:
            raise ValueError("No price history available for forecasting")
        if model in {"auto", "prophet"}:
            try:
                return self._bounded_result(self._forecast_prophet(frame, horizon_months), frame)
            except ImportError:
                if model == "prophet":
                    raise
        if model in {"auto", "xgboost"}:
            try:
                return self._bounded_result(self._forecast_xgboost(frame, horizon_months), frame)
            except ImportError:
                if model == "xgboost":
                    raise
        return self._bounded_result(self._forecast_naive(frame, horizon_months), frame)

    def forecast_horizons(self, df: pd.DataFrame, horizons: tuple[int, ...] = (3, 6, 12)) -> dict[int, ForecastResult]:
        return {horizon: self.forecast(df, horizon_months=horizon) for horizon in horizons}

    def _forecast_prophet(self, df: pd.DataFrame, horizon_months: int) -> ForecastResult:
        from prophet import Prophet

        train = df[["date", "close"]].rename(columns={"date": "ds", "close": "y"})
        model = Prophet(interval_width=0.9)
        model.fit(train)
        future = model.make_future_dataframe(periods=horizon_months, freq="MS")
        forecast = model.predict(future).tail(horizon_months)
        output = forecast[["ds", "yhat", "yhat_lower", "yhat_upper"]].rename(columns={"ds": "date", "yhat": "forecast"})
        return ForecastResult(model="prophet", horizon_months=horizon_months, frame=output)

    def _forecast_xgboost(self, df: pd.DataFrame, horizon_months: int) -> ForecastResult:
        import numpy as np
        from xgboost import XGBRegressor

        monthly = df.set_index("date")["close"].resample("MS").last().dropna()
        lag_count = min(12, max(3, len(monthly) // 4))
        data = pd.DataFrame({"y": monthly})
        for lag in range(1, lag_count + 1):
            data[f"lag_{lag}"] = data["y"].shift(lag)
        data = data.dropna()
        if len(data) < 12:
            return self._forecast_naive(df, horizon_months)
        model = XGBRegressor(n_estimators=200, max_depth=3, learning_rate=0.05, objective="reg:squarederror")
        features = [f"lag_{lag}" for lag in range(1, lag_count + 1)]
        model.fit(data[features], data["y"])
        history = list(monthly.values)
        dates = pd.date_range(monthly.index.max() + pd.offsets.MonthBegin(1), periods=horizon_months, freq="MS")
        forecasts: list[float] = []
        for _ in range(horizon_months):
            x = np.array(history[-lag_count:][::-1]).reshape(1, -1)
            prediction = float(model.predict(x)[0])
            forecasts.append(prediction)
            history.append(prediction)
        return ForecastResult(model="xgboost", horizon_months=horizon_months, frame=pd.DataFrame({"date": dates, "forecast": forecasts}))

    def _forecast_naive(self, df: pd.DataFrame, horizon_months: int) -> ForecastResult:
        monthly = df.set_index("date")["close"].resample("MS").last().dropna()
        last_price = float(monthly.iloc[-1])
        returns = np.log(monthly / monthly.shift(1)).replace([np.inf, -np.inf], np.nan).dropna()
        recent = returns.tail(min(36, len(returns)))
        if not recent.empty:
            lower_q, upper_q = recent.quantile([0.05, 0.95])
            recent = recent.clip(lower=lower_q, upper=upper_q)
        trend = float(np.clip(recent.mean() if not recent.empty else 0.0, -self.config.forecasting.max_monthly_drift, self.config.forecasting.max_monthly_drift))
        dates = pd.date_range(monthly.index.max() + pd.offsets.MonthBegin(1), periods=horizon_months, freq="MS")
        forecasts = [last_price * float(np.exp(trend * index)) for index in range(1, horizon_months + 1)]
        return ForecastResult(model="naive_trend", horizon_months=horizon_months, frame=pd.DataFrame({"date": dates, "forecast": forecasts}))

    def _bounded_result(self, result: ForecastResult, history: pd.DataFrame) -> ForecastResult:
        frame = result.frame.copy()
        clean_history = history.dropna(subset=["close"]).copy()
        clean_history = clean_history[clean_history["close"] > 0]
        if clean_history.empty:
            return result
        last_price = float(clean_history.sort_values("date")["close"].iloc[-1])
        floor = round(max(0.0001, last_price * self.config.forecasting.min_forecast_multiple), 4)
        ceiling = round(max(floor, last_price * self.config.forecasting.max_forecast_multiple), 4)
        for column in ["forecast", "yhat_lower", "yhat_upper"]:
            if column in frame.columns:
                frame[column] = pd.to_numeric(frame[column], errors="coerce").clip(lower=floor, upper=ceiling).round(4)
        if {"forecast", "yhat_lower", "yhat_upper"}.issubset(frame.columns):
            frame["yhat_lower"] = frame[["yhat_lower", "forecast"]].min(axis=1)
            frame["yhat_upper"] = frame[["yhat_upper", "forecast"]].max(axis=1)
        return ForecastResult(model=result.model, horizon_months=result.horizon_months, frame=frame)

    def forecast_lstm_placeholder(self) -> None:
        """Reserved integration point for a future trained LSTM backend."""
        raise NotImplementedError("LSTM forecasting requires a trained sequence model and is not enabled by default.")
