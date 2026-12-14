# Bitcoin Historical Analysis & Zero-Shot Forecasting (TimesFM 2.5)

End-to-end pipeline for scraping complete daily Bitcoin (BTC-USD) historical market data from CoinMarketCap (`2010-07-13` to present) and evaluating zero-shot price forecasting using Google Research's [TimesFM 2.5](https://github.com/google-research/timesfm) (`google/timesfm-2.5-200m-pytorch`).

![Bitcoin TimesFM 2.5 Forecast](outputs/btc_timesfm_forecast.png)

## Project Structure

```text
.
├── data/
│   └── bitcoin_historical_data.csv   # Scraped daily OHLCV, market cap, and circulating supply
├── outputs/
│   ├── btc_timesfm_forecast.csv      # 30-day forward point & quantile (q10-q90) forecasts
│   └── btc_timesfm_forecast.png      # Walk-forward backtest vs. naive baseline & forecast fan chart
├── scrape_btc_history.py             # CoinMarketCap historical daily scraper (2010-07-13 -> today)
├── forecast_btc_timesfm.py           # TimesFM 2.5 walk-forward backtester & forward forecaster
├── main.ipynb                        # Exploratory data analysis notebook
├── requirements.txt
└── .gitignore
```

## Setup

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Usage

### 1. Scrape Full Historical Data
Fetches daily OHLCV, volume, market cap, and circulating supply in 365-day chunks from CoinMarketCap's historical API:

```bash
python scrape_btc_history.py
```

Optional flags:
- `-o, --output`: Output CSV path (default: `data/bitcoin_historical_data.csv`)
- `--sep`: Delimiter, e.g. `,` or `;` (default: `,`)

### 2. Run TimesFM 2.5 Forecasting & Backtest
Runs batched 1-day-ahead walk-forward backtesting against a naive persistence baseline (`y_t = y_{t-1}`) and generates a 30-day forward forecast with decile quantile bands (`q10`–`q90`):

```bash
python forecast_btc_timesfm.py
```

Optional flags:
- `--horizon 30`: Forecast horizon in days
- `--context 512`: Historical context window in days
- `--backtest-mode rolling|direct`: `rolling` (1-day-ahead walk-forward) or `direct` (open-loop multi-step)
- `--log-transform`: Forecast in log-price space and exponentiate outputs

## Backtest Results & Key Findings (Last 30 Days)

| Model / Strategy | MAE | RMSE | MAPE | Directional Accuracy |
|---|---:|---:|---:|---:|
| **TimesFM 2.5 (Rolling 1-day)** | \$1,630.99 | \$2,451.75 | 3.11% | 43.3% |
| **Naive Baseline (`y(t-1)`)** | **\$1,577.53** | **\$2,401.86** | **3.00%** | — |

**Key takeaway:** While 1-day-ahead rolling forecasts visually track the price curve closely (~3.1% MAPE), univariate zero-shot foundation models do not outperform a simple random-walk persistence baseline on daily BTC close prices—highlighting why baseline comparisons and directional accuracy checks are essential in financial time-series evaluation.

## License

This project is licensed under the [MIT License](LICENSE).
