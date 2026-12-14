"""4-year Bitcoin halving-cycle rolling backtest using TimesFM 2.5 (1461-day context)."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import timesfm

from forecast_btc_timesfm import build_model, load_btc_series

HALVING_CYCLES = [
    ("Cycle 1 (2012 Halving)", "2012-11-28", "2016-07-08"),
    ("Cycle 2 (2016 Halving)", "2016-07-09", "2020-05-10"),
    ("Cycle 3 (2020 Halving)", "2020-05-11", "2024-04-19"),
    ("Cycle 4 (2024 Halving)", "2024-04-20", "2026-12-31"),
]

# 4 years = 1461 days; pad max_context to a multiple of 32 (TimesFM patch size).
FOUR_YEAR_DAYS = 1461
MAX_CONTEXT = 1472


def batched_forecast(
    model: timesfm.TimesFM_2p5_200M_torch,
    contexts: list[np.ndarray],
    horizon: int,
    batch_size: int = 32,
    log_transform: bool = False,
) -> np.ndarray:
    """Run batched TimesFM forecasts, optionally in log-price space."""
    preds: list[np.ndarray] = []
    for start in range(0, len(contexts), batch_size):
        batch = contexts[start : start + batch_size]
        if log_transform:
            batch = [np.log(np.clip(c, 1e-8, None)).astype(np.float32) for c in batch]
        pt, _ = model.forecast(horizon=horizon, inputs=batch)
        if log_transform:
            pt = np.exp(pt)
        preds.append(pt)
    return np.vstack(preds)


def evaluate_cycle(
    df: pd.DataFrame,
    model: timesfm.TimesFM_2p5_200M_torch,
    cycle_name: str,
    start_date: str,
    end_date: str,
    horizon: int,
    step_days: int,
    context_days: int,
) -> tuple[dict[str, float | str], pd.DataFrame]:
    """Evaluate rolling 4-year-context forecasts across one halving cycle."""
    dates = df["date"]
    close = df["close"].to_numpy()
    mask = (dates >= pd.Timestamp(start_date)) & (dates <= pd.Timestamp(end_date))
    cycle_indices = np.where(mask)[0]

    eval_starts = [
        idx
        for idx in range(cycle_indices[0], cycle_indices[-1] - horizon + 1, step_days)
        if idx >= 60
    ]

    contexts = [close[max(0, idx - context_days) : idx].astype(np.float32) for idx in eval_starts]
    actuals = np.vstack([close[idx : idx + horizon] for idx in eval_starts])
    # Constant naive baseline for the multi-step window: last observed close at idx - 1.
    naive_windows = np.vstack([np.full(horizon, close[idx - 1]) for idx in eval_starts])

    pred_raw = batched_forecast(model, contexts, horizon=horizon, log_transform=False)
    pred_log = batched_forecast(model, contexts, horizon=horizon, log_transform=True)

    def mape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
        return float(np.mean(np.abs(y_pred - y_true) / np.clip(y_true, 1e-8, None)) * 100.0)

    def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
        return float(np.mean(np.abs(y_pred - y_true)))

    def dir_acc_1d(y_true: np.ndarray, y_pred: np.ndarray, prev: np.ndarray) -> float:
        return float(np.mean(np.sign(y_true[:, 0] - prev[:, 0]) == np.sign(y_pred[:, 0] - prev[:, 0])) * 100.0)

    summary: dict[str, float | str] = {
        "cycle": cycle_name,
        "windows": len(eval_starts),
        "mape_1d_raw_%": mape(actuals[:, :1], pred_raw[:, :1]),
        "mape_1d_log_%": mape(actuals[:, :1], pred_log[:, :1]),
        "mape_1d_naive_%": mape(actuals[:, :1], naive_windows[:, :1]),
        f"mape_{horizon}d_raw_%": mape(actuals, pred_raw),
        f"mape_{horizon}d_log_%": mape(actuals, pred_log),
        f"mape_{horizon}d_naive_%": mape(actuals, naive_windows),
        f"mae_{horizon}d_raw": mae(actuals, pred_raw),
        f"mae_{horizon}d_log": mae(actuals, pred_log),
        "dir_acc_1d_raw_%": dir_acc_1d(actuals, pred_raw, naive_windows),
        "dir_acc_1d_log_%": dir_acc_1d(actuals, pred_log, naive_windows),
    }

    window_rows = []
    for i, idx in enumerate(eval_starts):
        for h in range(horizon):
            window_rows.append(
                {
                    "cycle": cycle_name,
                    "window_id": i,
                    "date": dates.iloc[idx + h],
                    "actual": float(actuals[i, h]),
                    "pred_raw": float(pred_raw[i, h]),
                    "pred_log": float(pred_log[i, h]),
                    "naive": float(naive_windows[i, h]),
                }
            )
    return summary, pd.DataFrame(window_rows)


def save_halving_plot(
    df: pd.DataFrame,
    summary_df: pd.DataFrame,
    pred_df: pd.DataFrame,
    horizon: int,
    output_png: Path,
) -> None:
    """Plot full BTC history with halving lines, rolling forecasts, and per-cycle MAPE."""
    fig, (ax_top, ax_bot) = plt.subplots(
        2, 1, figsize=(14, 9), gridspec_kw={"height_ratios": [1.5, 1.0]}
    )

    ax_top.plot(df["date"], df["close"], color="#111827", linewidth=1.4, label="Actual Close (USD)")
    for name, start_date, _ in HALVING_CYCLES:
        dt = pd.Timestamp(start_date)
        ax_top.axvline(dt, color="#dc2626", linestyle="--", alpha=0.7, linewidth=1.2)
        ax_top.text(dt, df["close"].max() * 0.85, f" {name.split('(')[0].strip()}", color="#dc2626", fontsize=9)

    for _, grp in pred_df.groupby(["cycle", "window_id"]):
        ax_top.plot(grp["date"], grp["pred_log"], color="#2563eb", alpha=0.55, linewidth=1.2)
    ax_top.plot([], [], color="#2563eb", linewidth=1.5, label=f"TimesFM 2.5 ({horizon}d Rolling Log Forecast)")

    ax_top.set_yscale("log")
    ax_top.set_title("Bitcoin 4-Year Halving Cycle Rolling Backtest (1461-Day Context, Log Scale)", fontsize=13)
    ax_top.set_ylabel("Price (USD, Log Scale)")
    ax_top.grid(True, which="both", linestyle=":", alpha=0.45)
    ax_top.legend(loc="upper left")

    x = np.arange(len(summary_df))
    width = 0.25
    col_raw = f"mape_{horizon}d_raw_%"
    col_log = f"mape_{horizon}d_log_%"
    col_naive = f"mape_{horizon}d_naive_%"

    ax_bot.bar(x - width, summary_df[col_raw], width, label="TimesFM Raw", color="#60a5fa")
    ax_bot.bar(x, summary_df[col_log], width, label="TimesFM Log", color="#2563eb")
    ax_bot.bar(x + width, summary_df[col_naive], width, label="Naive Baseline", color="#9ca3af")

    ax_bot.set_xticks(x)
    ax_bot.set_xticklabels([c.replace(" (", "\n(") for c in summary_df["cycle"]])
    ax_bot.set_ylabel(f"{horizon}-Day Window MAPE (%)")
    ax_bot.set_title(f"{horizon}-Day Multi-Step MAPE by Halving Cycle", fontsize=12)
    ax_bot.grid(True, axis="y", linestyle=":", alpha=0.5)
    ax_bot.legend()

    fig.tight_layout()
    output_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_png, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Backtest TimesFM 2.5 across 4-year BTC halving cycles.")
    parser.add_argument("-i", "--input", type=Path, default=Path("data/bitcoin_historical_data.csv"))
    parser.add_argument("--horizon", type=int, default=30, help="Forecast horizon per window in days (default: 30)")
    parser.add_argument("--step", type=int, default=30, help="Stride between rolling windows in days (default: 30)")
    parser.add_argument("--context", type=int, default=FOUR_YEAR_DAYS, help="Context window in days (default: 1461)")
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=Path("outputs/halving_cycle_backtest_summary.csv"),
    )
    parser.add_argument(
        "--output-plot",
        type=Path,
        default=Path("outputs/halving_cycle_backtest.png"),
    )
    args = parser.parse_args()

    df = load_btc_series(args.input)
    model = build_model(max_context=max(MAX_CONTEXT, args.context), max_horizon=max(32, args.horizon))

    summaries = []
    all_preds = []
    for name, start_date, end_date in HALVING_CYCLES:
        print(f"Evaluating {name} ({start_date} -> {end_date})...")
        summary, preds = evaluate_cycle(
            df,
            model,
            name,
            start_date,
            end_date,
            horizon=args.horizon,
            step_days=args.step,
            context_days=args.context,
        )
        summaries.append(summary)
        all_preds.append(preds)

    summary_df = pd.DataFrame(summaries)
    pred_df = pd.concat(all_preds, ignore_index=True)

    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    summary_df.to_csv(args.output_csv, index=False)
    save_halving_plot(df, summary_df, pred_df, args.horizon, args.output_plot)

    print("\n=== Halving Cycle Backtest Summary ===")
    print(summary_df.to_string(index=False))
    print(f"\nSaved summary CSV to {args.output_csv}")
    print(f"Saved plot to {args.output_plot}")


if __name__ == "__main__":
    main()
