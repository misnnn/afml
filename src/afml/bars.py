import asyncio
from datetime import datetime, timedelta, timezone
import json

import aiohttp
import numpy as np
import orjson
import polars as pl
from scipy.stats import jarque_bera, kurtosis
from tqdm.asyncio import tqdm_asyncio

from .config import ARTIFACTS_DIR, PROCESSED_DIR, RAW_DIR
from .features import clean_dataset, generate_features, stationarize


class BinanceKlineFetcher:
    """Async market data downloader and adaptive Dollar Bar builder (AFML Ch. 2)."""

    URL = 'https://api.binance.com/api/v3/klines'
    LIMIT = 1000

    def __init__(self, max_requests: int = 10) -> None:
        self._semaphore = asyncio.Semaphore(max_requests)

    async def _fetch_chunk(
        self,
        session: aiohttp.ClientSession,
        ticker: str,
        interval: str,
        start_ms: int,
        end_ms: int,
    ) -> list:
        params = {
            'symbol': ticker,
            'interval': interval,
            'startTime': start_ms,
            'endTime': end_ms,
            'limit': self.LIMIT,
        }
        async with self._semaphore:
            for _ in range(3):
                try:
                    async with session.get(self.URL, params=params) as response:
                        if response.status == 200:
                            return orjson.loads(await response.read())
                        if response.status == 429:
                            retry_after = int(response.headers.get('Retry-After', 2))
                            await asyncio.sleep(retry_after)
                        else:
                            await asyncio.sleep(0.3)
                except Exception:
                    await asyncio.sleep(1.0)
            return []

    async def fetch_dollar_bars(
        self,
        ticker: str,
        interval: str = '1m',
        days: int = 200,
        bars_per_day: int | None = None,
        update_raw: bool = True,
        rebuild_processed: bool = False,
    ) -> pl.DataFrame:
        """
        Download raw OHLCV data incrementally, calibrate Dollar Bar sampling frequency,
        compute microstructural & FFD features, and return a clean stationary bar DataFrame.
        """
        raw_path = RAW_DIR / f'{ticker}.parquet'
        meta_path = ARTIFACTS_DIR / ticker / 'meta.json'
        proc_path = PROCESSED_DIR / f'{ticker}.parquet'

        end_dt = datetime.now(timezone.utc)
        end_ms = int(end_dt.timestamp() * 1000)
        convert = {'1m': 60_000, '5m': 300_000, '1h': 3_600_000}
        interval_ms = convert.get(interval, 60_000)
        step_ms = self.LIMIT * interval_ms

        df_old = None
        if raw_path.exists():
            df_old = pl.read_parquet(raw_path)
            last_ts = df_old['timestamp'].max()
            start_ms = int(last_ts.replace(tzinfo=timezone.utc).timestamp() * 1000) + interval_ms
        else:
            start_ms = int((end_dt - timedelta(days=days)).timestamp() * 1000)

        new_downloaded = False
        if (df_old is None or update_raw) and start_ms < end_ms - interval_ms:
            chunks = []
            curr_ms = start_ms
            while curr_ms < end_ms:
                chunks.append((curr_ms, min(curr_ms + step_ms - 1, end_ms)))
                curr_ms += step_ms

            async with aiohttp.ClientSession() as session:
                tasks = [self._fetch_chunk(session, ticker, interval, s, e) for s, e in chunks]
                results = await tqdm_asyncio.gather(
                    *tasks, desc=f'[{ticker}]', disable=(len(tasks) <= 10)
                )

            raw_klines = [kline for chunk in results if chunk for kline in chunk]
            if raw_klines:
                schema = [
                    'timestamp', 'open', 'high', 'low', 'close', 'volume',
                    'close_time', 'quote_volume', 'trades', 'taker_base', 'taker_quote', 'ignore',
                ]
                df_new = (
                    pl.DataFrame(raw_klines, schema=schema, orient='row')
                    .lazy()
                    .select([
                        pl.col('timestamp').cast(pl.Datetime('ms')),
                        pl.col('open').cast(pl.Float32),
                        pl.col('high').cast(pl.Float32),
                        pl.col('low').cast(pl.Float32),
                        pl.col('close').cast(pl.Float32),
                        pl.col('volume').cast(pl.Float32),
                        pl.col('quote_volume').cast(pl.Float32).alias('dollar_volume'),
                        pl.col('trades').cast(pl.UInt32),
                        pl.col('taker_base').cast(pl.Float32),
                        pl.lit(ticker).alias('ticker'),
                    ])
                    .sort(['ticker', 'timestamp'])
                    .unique(subset=['timestamp'])
                    .collect()
                )
                df_raw = (
                    (pl.concat([df_old, df_new]) if df_old is not None else df_new)
                    .unique(subset=['timestamp'])
                    .sort('timestamp')
                )
                df_raw.write_parquet(raw_path, compression='zstd', compression_level=3)
                new_downloaded = True
            else:
                df_raw = df_old
        else:
            df_raw = df_old

        if df_raw is None or df_raw.is_empty():
            raise ValueError(f'No raw data available for {ticker}')

        meta = json.loads(meta_path.read_text(encoding='utf-8')) if meta_path.exists() else {}
        if 'bars_per_day' not in meta or bars_per_day is not None or rebuild_processed:
            scale_cfg = calibrate_dollar_bar_scale(df_raw)
            if bars_per_day is not None:
                scale_cfg['bars_per_day'] = bars_per_day
            meta.update(scale_cfg)
            meta.pop('stationarity_d', None)
            meta_path.parent.mkdir(parents=True, exist_ok=True)
            meta_path.write_text(json.dumps(meta, indent=4, ensure_ascii=False), encoding='utf-8')

        if proc_path.exists() and not new_downloaded and not rebuild_processed:
            return pl.read_parquet(proc_path)

        df_proc = create_dollar_bars(df_raw, bars_per_day=int(meta.get('bars_per_day', 100)))
        df_proc = generate_features(df_proc)

        # Calibrate fractional differentiation order d strictly on the training portion
        calib_slice = df_proc.head(int(len(df_proc) * 0.7))
        if meta.get('stationarity_d') is None:
            _, used_d = stationarize(calib_slice)
        else:
            used_d = meta['stationarity_d']

        df_proc, _ = stationarize(df_proc, fixed_d=used_d)
        df_proc = clean_dataset(df_proc)

        meta['stationarity_d'] = used_d
        meta_path.parent.mkdir(parents=True, exist_ok=True)
        meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding='utf-8')

        df_proc.write_parquet(proc_path, compression='zstd', compression_level=3)
        return df_proc


def create_dollar_bars(df: pl.DataFrame, bars_per_day: int = 100) -> pl.DataFrame:
    """
    Sample information-driven Dollar Bars with an adaptive 7-day trailing dollar volume threshold
    (AFML Ch. 2.3.1.3).
    """
    if df.is_empty():
        return pl.DataFrame()

    vol = (
        df.lazy()
        .sort(['ticker', 'timestamp'])
        .group_by_dynamic('timestamp', every='1d', group_by='ticker')
        .agg(pl.col('dollar_volume').sum())
        .with_columns(
            pl.col('dollar_volume').rolling_mean(window_size=7).shift(1).over('ticker').alias('daily_vol')
        )
        .select(['ticker', 'timestamp', 'daily_vol'])
        .sort(['ticker', 'timestamp'])
    )

    return (
        df.lazy()
        .sort(['ticker', 'timestamp'])
        .join_asof(vol, on='timestamp', by='ticker', strategy='backward', check_sortedness=False)
        .with_columns(threshold=pl.col('daily_vol').forward_fill().fill_null(0) / bars_per_day)
        .filter(pl.col('threshold') > 0)
        .with_columns(
            bar_id=(pl.col('dollar_volume') / pl.col('threshold')).cum_sum().over('ticker').floor().cast(pl.Int64)
        )
        .group_by(['ticker', 'bar_id'], maintain_order=True)
        .agg([
            pl.col('timestamp').last(),
            pl.col('open').first(),
            pl.col('high').max(),
            pl.col('low').min(),
            pl.col('close').last(),
            pl.col('volume').sum(),
            pl.col('dollar_volume').sum(),
            pl.col('trades').sum(),
            pl.col('taker_base').sum(),
        ])
        .sort(['ticker', 'timestamp'])
        .drop('bar_id')
        .collect()
    )


def calibrate_dollar_bar_scale(
    df_raw: pl.DataFrame,
    fee_rate: float = 0.0004,
    train_frac: float = 0.7,
) -> dict:
    """
    Select optimal daily Dollar Bar sampling frequency by minimizing return excess kurtosis,
    Jarque-Bera normality deviation, and serial autocorrelation on the training split (AFML Ch. 2).
    """
    df_tr = df_raw.head(int(len(df_raw) * train_frac))
    total_days = max(1.0, (df_tr['timestamp'].max() - df_tr['timestamp'].min()).total_seconds() / 86400)
    d_vol = (
        df_tr['dollar_volume'].to_numpy()
        if 'dollar_volume' in df_tr.columns
        else (df_tr['close'] * df_tr['volume']).to_numpy()
    )
    closes_raw = df_tr['close'].to_numpy()

    min_bar_amp = fee_rate * 2 * 1.5
    best_cfg = None
    best_score = float('inf')

    for n in range(50, 111, 10):
        thresh = np.sum(d_vol) / (total_days * n)
        cum_vol = np.cumsum(d_vol)
        total_vol = float(cum_vol[-1])
        bar_idx = np.unique(
            np.clip(np.searchsorted(cum_vol, np.arange(thresh, total_vol, thresh)), 0, len(closes_raw) - 1)
        )
        if len(bar_idx) < 500:
            continue

        rets = np.diff(np.log(closes_raw[bar_idx]))
        bar_amp = float(np.median(np.abs(rets)))
        if bar_amp < min_bar_amp:
            continue

        kurt = abs(float(kurtosis(rets, fisher=True)))
        jb_stat = float(jarque_bera(rets).statistic)
        acf1 = abs(float(np.corrcoef(rets[:-1], rets[1:])[0, 1]))
        acf2 = abs(float(np.corrcoef(rets[:-2], rets[2:])[0, 1]))
        score = 0.25 * kurt + 30.0 * (acf1 + 0.5 * acf2) + (15.0 / np.sqrt(n))

        if score < best_score:
            best_score = score
            best_cfg = {
                'bars_per_day': int(n),
                'min_barrier': round(max(bar_amp * 0.85, 0.0028), 5),
                'num_bars_vert': int(np.clip(round(n * 0.45), 14, 32)),
                'median_bar_amp_pct': round(bar_amp * 100, 3),
                'jb_stat': round(jb_stat, 2),
                'acf1': round(acf1, 4),
            }

    return best_cfg or {'bars_per_day': 50, 'min_barrier': 0.0028, 'num_bars_vert': 22}
