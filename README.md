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

### 3. Run 4-Year Halving-Cycle Rolling Backtest
Evaluates TimesFM 2.5 using a 4-year (`1,461`-day) context window across all 4 historical Bitcoin halving cycles (`2012`, `2016`, `2020`, `2024`) in both raw and log-price space:

```bash
python backtest_halving_cycles.py
```

![Bitcoin 4-Year Halving Cycle Backtest](outputs/halving_cycle_backtest.png)

## Backtest Results & Key Findings

### A. Latest 30-Day Rolling Walk-Forward

| Model / Strategy | MAE | RMSE | MAPE | Directional Accuracy |
|---|---:|---:|---:|---:|
| **TimesFM 2.5 (Rolling 1-day)** | \$1,630.99 | \$2,451.75 | 3.11% | 43.3% |
| **Naive Baseline (`y(t-1)`)** | **\$1,577.53** | **\$2,401.86** | **3.00%** | — |

### B. 4-Year Halving Cycle Backtest (1,461-Day Context, 30-Day Windows)

| Halving Cycle | Windows | 1d MAPE (Log) | 1d MAPE (Naive) | 30d MAPE (Log) | 30d MAPE (Naive) |
|---|---:|---:|---:|---:|---:|
| **Cycle 1 (2012–2016)** | 43 | 2.78% | **2.52%** | **12.25%** | 12.30% |
| **Cycle 2 (2016–2020)** | 46 | 2.98% | **2.78%** | 13.32% | **12.33%** |
| **Cycle 3 (2020–2024)** | 47 | **1.96%** | 1.97% | 10.35% | **9.99%** |
| **Cycle 4 (2024–2026)** | 32 | 1.69% | **1.67%** | **6.19%** | 6.30% |

**Key takeaways:**
- Multi-step 30-day MAPE improves steadily across cycles (`12.25%` → `6.19%`) as Bitcoin market liquidity matures.
- Forecasting in `log(close)` space stabilizes exponential price scaling across 4-year windows and slightly beats the naive baseline in Cycle 1 and Cycle 4 (`6.19%` vs `6.30%`).
- Overall, univariate zero-shot foundation models closely track random-walk persistence on daily crypto prices; pairing with covariates or regime features is recommended for alpha generation.

## License

This project is licensed under the [MIT License](LICENSE).
