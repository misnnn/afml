# AFML - Financial Machine Learning Framework Based on Marcos López de Prado

🌐 **Language / Язык:** **English** | [Русский](README.ru.md)

A modular implementation of the methodologies from **Marcos López de Prado's** *Advances in Financial Machine Learning* (AFML) for trading perpetual crypto futures.

The trading engine (`scripts/run_bot.py`) runs locally in the console, logs events to `bot_events.jsonl`, and provides a single hook class `BotEventHandler` where you can easily plug in your own Telegram, Discord, or webhook integration.

---

## How the Algorithm Works (Step-by-Step by AFML Chapters)

1. **Information-Driven Dollar Bars (`src/afml/bars.py` - Chapter 2):**
   Standard time bars (`1m`, `1h`) oversample quiet markets and undersample high-volatility periods, introducing fat tails and serial autocorrelation. `BinanceKlineFetcher` aggregates trades into **Dollar Bars** using an adaptive threshold (a 7-day rolling daily dollar volume) and automatically calibrates the optimal daily bar frequency (`50..110`), minimizing kurtosis, Jarque–Bera normality deviation, and serial autocorrelation.
2. **Memory-Preserving Stationarity & Microstructure (`src/afml/features.py` - Chapters 5 and 19):**
   - **Fixed-Window Fractional Differentiation (FFD):** Standard integer differencing (`d = 1`) makes a series stationary, but completely wipes out long-term price memory. Using fast FFT convolution (`fftconvolve`), `stationarize()` finds the minimum fractional order d ∈ (0, 1) at which the series passes both **ADF** and **KPSS** tests while preserving trend memory.
   - **Order Flow Features:** Close Location Value (`CLV`), Order Flow Imbalance (`OFI_25`), Volume-Synchronized Probability of Informed Trading (`VPIN_25`), Trade Intensity (`TI`), Log Average Trade Size (`log_ATS`), Parkinson volatility, and Kaufman's efficiency ratio.
3. **CUSUM Filter & Triple-Barrier Labeling (`src/afml/labeling.py` - Chapters 2, 3, and 4):**
   - **Symmetric CUSUM Filter:** A Numba-accelerated event filter that detects structural breaks whenever cumulative log-price deviations exceed a dynamic threshold \(h \cdot \sigma_t\).
   - **Primary Model (`generate_primary_signals`):** Determines only the trade direction \(\text{side} \in \{-1, +1\}\) based on fast/slow EMA alignment and OFI.
   - **Triple-Barrier Method (`triple_barrier`):** Simulates a realistic pullback limit entry within a `fill_window` of bars, sets Take-Profit (2.5σ), Stop-Loss (2.0σ), and vertical time barriers, and assigns a binary **Meta-Labeling** target (`meta_label = 1` if net trade return after fees is positive).
   - **Sample Uniqueness Weights (`calc_sample_weights`):** Builds a matrix of concurrent trades over time and weights each sample inversely to its number of overlaps so gradient boosting doesn't overfit on duplicate intervals.
4. **Leak-Free Cross-Validation & Meta-Ensemble (`src/afml/models.py` - Chapters 3.6, 6, and 7):**
   `PurgedEmbargoSplit` removes all training samples whose `[t, t1]` barriers overlap with the test fold (**Purging**) and adds a protective buffer after the test set (**Embargo**). Hyperparameters are tuned via Optuna, and probabilities from `LightGBM + XGBoost + CatBoost` classifiers are blended by minimizing weighted Log-Loss.
5. **Bet Sizing & Overfitting Diagnostics (`src/afml/bet_sizing.py`, `src/afml/validation.py` - Chapters 10, 11, 12, and 14):**
   - **Probability-Based Bet Sizing:** Converts the calibrated probability of success \(p \in [0, 1]\) into a discretized bet size multiplier \(m = 2\Phi\left(\frac{p - 0.5}{\sqrt{p(1-p)}}\right) - 1\), layered on top of a volatility-based risk limit (`RiskManager`).
   - **CPCV, PBO & DSR:** Reconstructs \(\phi = \binom{N-1}{k-1}\) complete OOS equity trajectories via **Combinatorial Purged Cross-Validation**, estimating the **Probability of Backtest Overfitting (PBO)** and **Deflated Sharpe Ratio (DSR)** adjusted for non-normality and multiple testing.

---

## Repository Structure

```text
afml/
├── notebooks/
│   └── afml_walkthrough.ipynb   # Interactive notebook showcasing all features and plots
├── scripts/
│   ├── train.py                 # CLI pipeline: Dollar Bars -> Labeling -> Optuna -> CPCV
│   └── run_bot.py               # Local console bot with an extensible BotEventHandler
├── src/afml/
│   ├── __init__.py              # Public package API
│   ├── config.py                # Paths, stationary feature list, logger
│   ├── bars.py                  # Binance fetcher and Dollar Bar calibration
│   ├── features.py              # FFD stationarization and microstructural features
│   ├── labeling.py              # CUSUM, Triple Barrier, Meta-Labeling, Sample Weights
│   ├── models.py                # PurgedEmbargoSplit, Optuna, classifier meta-ensemble
│   ├── bet_sizing.py            # AFML Bet Sizing and RiskManager
│   ├── validation.py            # Walk-Forward simulator, CPCV, PBO, PSR / DSR
│   ├── execution.py             # Bybit V5 Linear order execution client
│   └── plotting.py              # Trade barrier charts and CPCV OOS path plots
├── pyproject.toml
├── .env.example
├── .gitignore
├── README.md
└── README.ru.md
```

---

## Quick Start

### 1. Package Installation
```bash
git clone https://github.com<your-username>/afml.git
cd afml
pip install -e .
```

### 2. Interactive Walkthrough (Jupyter Notebook)
Open `notebooks/afml_walkthrough.ipynb` to run the entire pipeline: check feature stationarity, inspect trade plots with Take-Profit / Stop-Loss levels, and plot the CPCV Sharpe Ratio distribution.

### 3. CLI Training & Validation
```bash
python scripts/train.py --ticker BTCUSDT --days 500 --trials 20 --top-q 15
```
Trained models (`models.joblib`) and calibrated thresholds (`meta.json`) will be saved to `artifacts/BTCUSDT/`.

### 4. Running the Local Console Bot
```bash
cp .env.example .env
# Add BYBIT_API_KEY and BYBIT_API_SECRET to .env

# Runs on Bybit Demo by default
python scripts/run_bot.py --tickers BTCUSDT ETHUSDT SOLUSDT BNBUSDT
```

### Connecting Your Own Telegram / Discord Bot
All events (`START`, `INIT`, `SIGNAL`, `OPEN`, `CLOSE_TPSL`, `CLOSE_VERTICAL`) pass through `BotEventHandler.on_event(event: dict)` and are logged to `data/logs/bot_events.jsonl`. To forward alerts to your Telegram bot, simply subclass `BotEventHandler` in `scripts/run_bot.py`:

```python
class TelegramEventHandler(BotEventHandler):
    async def on_event(self, event: dict) -> None:
        await super().on_event(event)  # Keep console output and JSONL logging
        if event['type'] in {'OPEN', 'CLOSE_TPSL', 'CLOSE_VERTICAL'}:
            await your_tg_bot.send_message(chat_id=CHAT_ID, text=event['message'])
```
