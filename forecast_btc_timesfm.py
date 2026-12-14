"""Zero-shot Bitcoin price forecasting and walk-forward evaluation using TimesFM 2.5."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import timesfm
import torch

MODEL_ID = "google/timesfm-2.5-200m-pytorch"
QUANTILE_COLS = [f"q{q}" for q in range(10, 100, 10)]


def load_btc_series(csv_path: Path, sep: str = ",") -> pd.DataFrame:
    """Load and chronologically sort historical Bitcoin daily OHLCV data."""
    df = pd.read_csv(csv_path, sep=sep)
    df["date"] = pd.to_datetime(df["timeOpen"], utc=True).dt.tz_localize(None)
    df = df.sort_values("date").drop_duplicates(subset=["date"]).reset_index(drop=True)
    return df[["date", "open", "high", "low", "close", "volume"]]


def build_model(max_context: int = 512, max_horizon: int = 256) -> timesfm.TimesFM_2p5_200M_torch:
    """Load TimesFM 2.5 200M PyTorch weights and compile forecast config."""
    # torch_compile=False avoids Triton dependency issues on Windows.
    model = timesfm.TimesFM_2p5_200M_torch.from_pretrained(
        MODEL_ID,
        torch_compile=False,
    )
    model.compile(
        timesfm.ForecastConfig(
            max_context=max_context,
            max_horizon=max_horizon,
            normalize_inputs=True,
            use_continuous_quantile_head=True,
            force_flip_invariance=True,
            infer_is_positive=True,
            fix_quantile_crossing=True,
        )
    )
    return model


def forecast_future(
    model: timesfm.TimesFM_2p5_200M_torch,
    values: np.ndarray,
    horizon: int,
    max_context: int,
    log_transform: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Forecast `horizon` steps ahead from the latest `max_context` points."""
    series = np.log(values) if log_transform else values
    context = series[-max_context:].astype(np.float32)
    point_fc, quantile_fc = model.forecast(horizon=horizon, inputs=[context])
    pt, qt = point_fc[0], quantile_fc[0]
    if log_transform:
        pt = np.exp(pt)
        qt = np.exp(qt)
    return pt, qt


def rolling_backtest(
    model: timesfm.TimesFM_2p5_200M_torch,
    values: np.ndarray,
    horizon: int,
    max_context: int,
    log_transform: bool = False,
) -> np.ndarray:
    """Run batched 1-step-ahead walk-forward backtest over the last `horizon` days."""
    series = np.log(values) if log_transform else values
    split_start = len(series) - horizon
    contexts = [
        series[max(0, split_start + i - max_context) : split_start + i].astype(np.float32)
        for i in range(horizon)
    ]
    point_fc, _ = model.forecast(horizon=1, inputs=contexts)
    preds = point_fc[:, 0]
    return np.exp(preds) if log_transform else preds


def compute_metrics(actual: np.ndarray, predicted: np.ndarray, prev_actual: np.ndarray) -> dict[str, float]:
    """Compute MAE, RMSE, MAPE (%), and directional accuracy (%) vs previous close."""
    err = predicted - actual
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err**2)))
    mape = float(np.mean(np.abs(err) / np.clip(actual, 1e-8, None)) * 100.0)
    actual_dir = np.sign(actual - prev_actual)
    pred_dir = np.sign(predicted - prev_actual)
    dir_acc = float(np.mean(actual_dir == pred_dir) * 100.0)
    return {"MAE": mae, "RMSE": rmse, "MAPE_%": mape, "DirAcc_%": dir_acc}


def format_forecast_df(
    dates: pd.DatetimeIndex,
    point_fc: np.ndarray,
    quantile_fc: np.ndarray,
) -> pd.DataFrame:
    """Combine forecast dates, point predictions, and decile quantiles."""
    # quantile_fc[:, 0] is the mean; columns 1..9 correspond to q10..q90.
    data = {"date": dates, "point_forecast": point_fc}
    for idx, col in enumerate(QUANTILE_COLS, start=1):
        if idx < quantile_fc.shape[1]:
            data[col] = quantile_fc[:, idx]
    return pd.DataFrame(data)


def save_plot(
    df: pd.DataFrame,
    backtest_df: pd.DataFrame,
    future_df: pd.DataFrame,
    metrics_model: dict[str, float],
    metrics_naive: dict[str, float],
    backtest_mode: str,
    output_png: Path,
    lookback_days: int = 120,
) -> None:
    """Save a 2-panel chart: walk-forward backtest vs naive, and future quantile fan."""
    fig, (ax_bt, ax_fut) = plt.subplots(1, 2, figsize=(15, 5.5))

    # Panel 1: Backtest comparison
    ax_bt.plot(
        backtest_df["date"],
        backtest_df["actual"],
        label="Actual Close",
        color="#111827",
        linewidth=2.0,
    )
    ax_bt.plot(
        backtest_df["date"],
        backtest_df["timesfm"],
        label=f"TimesFM 2.5 (MAPE {metrics_model['MAPE_%']:.2f}%)",
        color="#2563eb",
        linestyle="--",
        linewidth=1.8,
    )
    ax_bt.plot(
        backtest_df["date"],
        backtest_df["naive"],
        label=f"Naive y(t-1) (MAPE {metrics_naive['MAPE_%']:.2f}%)",
        color="#9ca3af",
        linestyle=":",
        linewidth=1.6,
    )
    ax_bt.set_title(f"Backtest ({backtest_mode}, last {len(backtest_df)}d)", fontsize=12)
    ax_bt.set_xlabel("Date")
    ax_bt.set_ylabel("Price (USD)")
    ax_bt.tick_params(axis="x", rotation=25)
    ax_bt.grid(True, linestyle=":", alpha=0.5)
    ax_bt.legend(loc="best", fontsize=9)

    # Panel 2: Future forecast with quantile bands
    recent = df.tail(lookback_days)
    ax_fut.plot(recent["date"], recent["close"], label="Historical Close", color="#111827", linewidth=1.8)
    ax_fut.plot(
        future_df["date"],
        future_df["point_forecast"],
        label="TimesFM 2.5 Forecast",
        color="#2563eb",
        linewidth=2.0,
    )
    ax_fut.fill_between(
        future_df["date"],
        future_df["q10"],
        future_df["q90"],
        color="#2563eb",
        alpha=0.15,
        label="10%–90% Quantile",
    )
    ax_fut.fill_between(
        future_df["date"],
        future_df["q20"],
        future_df["q80"],
        color="#2563eb",
        alpha=0.25,
        label="20%–80% Quantile",
    )
    ax_fut.set_title(f"{len(future_df)}-Day Forward Forecast", fontsize=12)
    ax_fut.set_xlabel("Date")
    ax_fut.set_ylabel("Price (USD)")
    ax_fut.tick_params(axis="x", rotation=25)
    ax_fut.grid(True, linestyle=":", alpha=0.5)
    ax_fut.legend(loc="best", fontsize=9)

    fig.suptitle("Bitcoin (BTC-USD) Zero-Shot Forecasting with TimesFM 2.5", fontsize=14, y=1.02)
    fig.tight_layout()
    output_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_png, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Forecast Bitcoin prices using TimesFM 2.5.")
    parser.add_argument(
        "-i",
        "--input",
        type=Path,
        default=Path("data/bitcoin_historical_data.csv"),
        help="Input historical CSV path (default: data/bitcoin_historical_data.csv)",
    )
    parser.add_argument("--sep", default=",", help="Input CSV delimiter (default: ',')")
    parser.add_argument("--horizon", type=int, default=30, help="Forecast horizon in days (default: 30)")
    parser.add_argument("--context", type=int, default=512, help="Context window in days (default: 512)")
    parser.add_argument(
        "--backtest-mode",
        choices=["rolling", "direct"],
        default="rolling",
        help="rolling = 1-day-ahead walk-forward; direct = open-loop multi-step (default: rolling)",
    )
    parser.add_argument(
        "--log-transform",
        action="store_true",
        help="Apply natural log transform before forecasting and exp() on outputs",
    )
    parser.add_argument(
        "-o",
        "--output-csv",
        type=Path,
        default=Path("outputs/btc_timesfm_forecast.csv"),
        help="Output forecast CSV path",
    )
    parser.add_argument(
        "--output-plot",
        type=Path,
        default=Path("outputs/btc_timesfm_forecast.png"),
        help="Output forecast plot PNG path",
    )
    args = parser.parse_args()

    print(f"PyTorch CUDA available: {torch.cuda.is_available()}")
    df = load_btc_series(args.input, sep=args.sep)
    if len(df) <= args.horizon + 1:
        raise ValueError(f"Dataset too short ({len(df)} rows) for horizon={args.horizon}.")

    model = build_model(max_context=args.context, max_horizon=max(256, args.horizon))
    close = df["close"].to_numpy()
    test_actual = close[-args.horizon :]
    prev_actual = close[-args.horizon - 1 : -1]
    test_dates = pd.DatetimeIndex(df["date"].iloc[-args.horizon :])

    if args.backtest_mode == "rolling":
        bt_preds = rolling_backtest(
            model, close, args.horizon, args.context, log_transform=args.log_transform
        )
    else:
        bt_preds, _ = forecast_future(
            model, close[: -args.horizon], args.horizon, args.context, log_transform=args.log_transform
        )

    backtest_df = pd.DataFrame(
        {
            "date": test_dates,
            "actual": test_actual,
            "timesfm": bt_preds,
            "naive": prev_actual,
        }
    )
    metrics_model = compute_metrics(test_actual, bt_preds, prev_actual)
    metrics_naive = compute_metrics(test_actual, prev_actual, prev_actual)

    fut_point, fut_quant = forecast_future(
        model, close, args.horizon, args.context, log_transform=args.log_transform
    )
    future_dates = pd.date_range(
        start=df["date"].iloc[-1] + pd.Timedelta(days=1),
        periods=args.horizon,
        freq="D",
    )
    future_df = format_forecast_df(future_dates, fut_point, fut_quant)

    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    future_df.to_csv(args.output_csv, index=False)
    save_plot(
        df,
        backtest_df,
        future_df,
        metrics_model,
        metrics_naive,
        args.backtest_mode,
        args.output_plot,
    )

    print(
        f"TimesFM ({args.backtest_mode}, {args.horizon}d) -> "
        f"MAE: ${metrics_model['MAE']:,.2f} | RMSE: ${metrics_model['RMSE']:,.2f} | "
        f"MAPE: {metrics_model['MAPE_%']:.2f}% | DirAcc: {metrics_model['DirAcc_%']:.1f}%"
    )
    print(
        f"Naive   (y(t-1),  {args.horizon}d) -> "
        f"MAE: ${metrics_naive['MAE']:,.2f} | RMSE: ${metrics_naive['RMSE']:,.2f} | "
        f"MAPE: {metrics_naive['MAPE_%']:.2f}%"
    )
    print(f"Saved forecast CSV to {args.output_csv}")
    print(f"Saved forecast plot to {args.output_plot}")


if __name__ == "__main__":
    main()
