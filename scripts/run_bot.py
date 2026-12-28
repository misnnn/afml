import argparse
import asyncio
from datetime import datetime, timezone
import json
import os
from pathlib import Path

from dotenv import load_dotenv
import polars as pl
from rich import print

from afml import (
    ARTIFACTS_DIR,
    LOGS_DIR,
    BinanceKlineFetcher,
    BybitClient,
    RiskManager,
    bet_size_from_prob,
    cusum_filter,
    generate_primary_signals,
    load_ensemble,
    predict_meta_ensemble,
)

load_dotenv()

POLL_SECONDS = 60


class BotEventHandler:
    """
    Default local console & JSONL event logger.
    Subclass and override `on_event(event)` to plug in Telegram, Discord, Slack, or webhooks.
    """

    def __init__(self, log_path: Path = LOGS_DIR / 'bot_events.jsonl') -> None:
        self.log_path = log_path
        self.log_path.parent.mkdir(parents=True, exist_ok=True)

    async def on_event(self, event: dict) -> None:
        ts = event.get('timestamp', datetime.now(timezone.utc).isoformat())
        kind = event.get('type', 'INFO')
        ticker = event.get('ticker', '')
        msg = event.get('message', '')
        print(f'[{ts}] [{kind}] [{ticker}] {msg}')

        with open(self.log_path, mode='a', encoding='utf-8') as f:
            f.write(json.dumps(event, ensure_ascii=False) + '\n')


class LiveSignalEngine:
    """Loads saved Meta-Labeling ensemble artifacts for live Dollar Bar scoring."""

    def __init__(self, ticker: str) -> None:
        model_dir = ARTIFACTS_DIR / ticker
        self.meta = json.loads((model_dir / 'meta.json').read_text(encoding='utf-8'))
        self.artifacts = load_ensemble(model_dir)
        self.threshold = float(self.meta['prob_threshold'])
        self.trade_mode = str(self.meta.get('trade_mode', 'ALL')).upper()

    def predict_prob(self, row_df: pl.DataFrame) -> float:
        return float(predict_meta_ensemble(row_df, self.artifacts)[0])


async def trade_ticker(
    ticker: str,
    client: BybitClient,
    risk: RiskManager,
    handler: BotEventHandler,
) -> None:
    """Independent event-driven Dollar Bar execution loop for a single contract."""
    fetcher = BinanceKlineFetcher()
    engine = LiveSignalEngine(ticker)

    last_bar_ts = None
    entry_bar_ts = None
    was_open = False
    first_run = True

    while True:
        try:
            now = datetime.now(timezone.utc)
            now_str = now.strftime('%Y-%m-%d %H:%M:%S UTC')
            pos = client.get_open_position(ticker)

            # 1. Detect barrier exit (Take-Profit or Stop-Loss triggered on exchange)
            if was_open and pos is None:
                pnl = client.get_last_closed_pnl(ticker)
                risk.record_pnl(pnl, now)
                was_open = False
                entry_bar_ts = None
                await handler.on_event({
                    'type': 'CLOSE_TPSL',
                    'timestamp': now_str,
                    'ticker': ticker,
                    'pnl': round(pnl, 4),
                    'daily_pnl': round(risk.daily_pnl, 4),
                    'message': f'Closed via TP/SL | Trade PnL: {pnl:+.2f} USDT | Daily PnL: {risk.daily_pnl:+.2f} USDT',
                })

            # 2. Sample latest Dollar Bars
            df = await fetcher.fetch_dollar_bars(ticker, update_raw=True, rebuild_processed=True)
            df = df.with_row_index('bar_id')

            last_row = df.tail(1)
            bar_ts = str(last_row['timestamp'].item())
            price = float(last_row['close'].item())

            if bar_ts == last_bar_ts:
                await asyncio.sleep(POLL_SECONDS)
                continue
            last_bar_ts = bar_ts

            if first_run:
                first_run = False
                if pos is not None:
                    was_open = True
                    entry_bar_ts = bar_ts
                await handler.on_event({
                    'type': 'INIT',
                    'timestamp': now_str,
                    'ticker': ticker,
                    'price': price,
                    'message': f'Synchronized at bar {bar_ts} | Price: {price:,.2f}',
                })
                await asyncio.sleep(POLL_SECONDS)
                continue

            # 3. Check Vertical Barrier (time exit in Dollar Bars)
            if pos is not None and entry_bar_ts is not None:
                bars_held = df.filter(pl.col('timestamp').cast(pl.Utf8) > entry_bar_ts).height
                max_bars = int(engine.meta.get('num_bars_vert', 24))
                if bars_held >= max_bars:
                    client.close_position(ticker, pos['side'], pos['size'])
                    await asyncio.sleep(2)
                    pnl = client.get_last_closed_pnl(ticker)
                    risk.record_pnl(pnl, now)
                    was_open = False
                    entry_bar_ts = None
                    await handler.on_event({
                        'type': 'CLOSE_VERTICAL',
                        'timestamp': now_str,
                        'ticker': ticker,
                        'bars_held': bars_held,
                        'pnl': round(pnl, 4),
                        'daily_pnl': round(risk.daily_pnl, 4),
                        'message': f'Vertical barrier exit ({bars_held}/{max_bars} bars) | PnL: {pnl:+.2f} USDT',
                    })
                    await asyncio.sleep(POLL_SECONDS)
                    continue

            # 4. Primary Model: CUSUM structural break + EMA/OFI alignment
            events = generate_primary_signals(cusum_filter(df.tail(300)))
            if events.is_empty() or int(events['bar_id'].max()) != int(last_row['bar_id'].item()):
                print(f'[{now:%H:%M:%S}] [{ticker}] Dollar bar {bar_ts} | No primary CUSUM event.')
                await asyncio.sleep(POLL_SECONDS)
                continue

            side = int(events.tail(1)['side'].item())
            if (engine.trade_mode == 'LONG' and side != 1) or (engine.trade_mode == 'SHORT' and side != -1):
                await asyncio.sleep(POLL_SECONDS)
                continue

            # 5. Secondary Meta-Model: probability scoring & AFML Bet Sizing
            dir_str = 'LONG' if side == 1 else 'SHORT'
            prob = engine.predict_prob(last_row)
            bet_scale = float(bet_size_from_prob(prob, step_size=risk.cfg.step_size))

            await handler.on_event({
                'type': 'SIGNAL',
                'timestamp': now_str,
                'ticker': ticker,
                'side': dir_str,
                'prob': round(prob, 4),
                'threshold': engine.threshold,
                'bet_scale': bet_scale,
                'message': f'{dir_str} signal | Meta-Prob: {prob:.4f} (thr={engine.threshold:.3f}) | BetSize={bet_scale:.2f}',
            })

            if prob < engine.threshold or bet_scale <= 0.0:
                await asyncio.sleep(POLL_SECONDS)
                continue

            equity = client.get_usdt_equity()
            open_list = [{'ticker': ticker}] if pos else []
            allowed, reason = risk.can_open(ticker, equity, open_list, now)
            if not allowed:
                print(f'   [{ticker}] [RiskManager] Blocked: {reason}')
                await asyncio.sleep(POLL_SECONDS)
                continue

            sigma = max(float(last_row['STD_50'].item()), float(engine.meta['min_barrier']))
            sl_pct = 2.0 * sigma
            tp_pct = 2.5 * sigma
            notional = risk.calc_notional(equity, sl_pct, prob=prob)

            res = client.open_order(ticker, side, notional, price, tp_pct, sl_pct)
            was_open = True
            entry_bar_ts = bar_ts

            await handler.on_event({
                'type': 'OPEN',
                'timestamp': now_str,
                'ticker': ticker,
                'side': dir_str,
                'entry': price,
                'notional': round(notional, 2),
                'qty': res['qty'],
                'tp': res['tp'],
                'sl': res['sl'],
                'message': f'OPEN {dir_str} | Notional: ${notional:,.2f} ({res["qty"]}) | TP: {res["tp"]} | SL: {res["sl"]}',
            })

        except Exception as exc:
            print(f'[{ticker}] [ERROR] {exc}')

        await asyncio.sleep(POLL_SECONDS)


async def main(tickers: list[str], demo: bool = True) -> None:
    api_key = os.getenv('BYBIT_API_KEY', '')
    api_secret = os.getenv('BYBIT_API_SECRET', '')

    client = BybitClient(api_key, api_secret, demo=demo)
    risk = RiskManager()
    handler = BotEventHandler()

    equity = client.get_usdt_equity()
    await handler.on_event({
        'type': 'START',
        'timestamp': datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC'),
        'ticker': ','.join(tickers),
        'equity': equity,
        'message': f'AFML Console Bot started (demo={demo}) | Equity: ${equity:,.2f}',
    })

    await asyncio.gather(*(trade_ticker(t, client, risk, handler) for t in tickers))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Run AFML event-driven console bot.')
    parser.add_argument('--tickers', nargs='+', default=['BTCUSDT', 'ETHUSDT', 'SOLUSDT', 'BNBUSDT'])
    parser.add_argument('--live', action='store_true', help='Use live Bybit account instead of Demo')
    args = parser.parse_args()

    try:
        asyncio.run(main(tickers=args.tickers, demo=not args.live))
    except KeyboardInterrupt:
        print('\nBot stopped manually by user.')
