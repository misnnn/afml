import numba as nb
import numpy as np
import polars as pl

from .config import logger


@nb.njit(fastmath=True)
def _cusum_cycle(y: np.ndarray, sigma: np.ndarray, h: float) -> np.ndarray:
    """Symmetric CUSUM filter loop with dynamic volatility threshold (AFML Snippet 2.4)."""
    n = y.shape[0]
    events = np.zeros(n, dtype=np.int8)

    s_pos = 0.0
    s_neg = 0.0

    for t in range(1, n):
        local_h = h * sigma[t]
        if np.isnan(local_h) or local_h <= 0:
            continue

        diff = y[t] - y[t - 1]
        s_pos = max(0.0, s_pos + diff)
        s_neg = min(0.0, s_neg + diff)

        if s_pos >= local_h:
            s_pos = 0.0
            events[t] = 1
        elif s_neg <= -local_h:
            s_neg = 0.0
            events[t] = -1

    return events


@nb.njit(fastmath=True)
def _mwis_dp(
    t_start: np.ndarray,
    t_end: np.ndarray,
    w: np.ndarray,
    min_gap: int = 300_000,
) -> np.ndarray:
    """Dynamic programming solver for Maximum Weight Independent Set of non-overlapping events."""
    n = len(t_end)
    dp = np.zeros(n + 1, dtype=np.float64)
    take = np.zeros(n + 1, dtype=np.int32)

    p = np.zeros(n, dtype=np.int32)
    for i in range(n):
        target = t_start[i] - min_gap
        l, r = 0, i - 1
        idx = -1
        while l <= r:
            mid = (l + r) // 2
            if t_end[mid] <= target:
                idx = mid
                l = mid + 1
            else:
                r = mid - 1
        p[i] = idx

    for i in range(1, n + 1):
        prev_idx = p[i - 1]
        incl_w = w[i - 1] + (dp[prev_idx + 1] if prev_idx != -1 else 0.0)
        excl_w = dp[i - 1]

        if incl_w > excl_w:
            dp[i] = incl_w
            take[i] = 1
        else:
            dp[i] = excl_w
            take[i] = 0

    selected = []
    curr = n
    while curr > 0:
        if take[curr] == 1:
            selected.append(curr - 1)
            curr = p[curr - 1] + 1
        else:
            curr -= 1

    return np.array(selected[::-1], dtype=np.int32)


@nb.njit(fastmath=True)
def _calc_t_stat(y: np.ndarray) -> tuple[float, float]:
    """Compute closed-form OLS slope and t-statistic against linear time index."""
    n = len(y)
    if n < 3:
        return 0.0, 0.0

    mean_y = np.mean(y)
    mean_i = (n - 1) / 2.0
    s_xx = n * (n * n - 1) / 12.0

    s_xy = 0.0
    s_yy = 0.0
    for i in range(n):
        y_center = y[i] - mean_y
        s_xy += (i - mean_i) * y_center
        s_yy += y_center * y_center

    if s_yy <= 1e-15:
        return 0.0, 0.0

    beta1_hat = s_xy / s_xx
    rss = s_yy - (s_xy * s_xy) / s_xx
    if rss <= 1e-15:
        return beta1_hat, 0.0

    se_beta1 = np.sqrt((rss / (n - 2)) / s_xx)
    t_stat = beta1_hat / se_beta1
    return beta1_hat, t_stat


def cusum_filter(df: pl.DataFrame, h: float = 0.8) -> pl.DataFrame:
    """Sample structural break events via the symmetric CUSUM filter (AFML Ch. 2.5.2.1)."""
    if df.is_empty():
        logger.error(f'Empty DataFrame passed to cusum_filter: shape={df.shape}')
        raise ValueError('Input DataFrame is empty.')

    y = np.log(df['close'].to_numpy())
    sigma = df['STD_50'].to_numpy()
    events = _cusum_cycle(y, sigma, h)
    return df.with_columns(pl.Series(name='cusum_event', values=events))


def generate_primary_signals(df_cusum: pl.DataFrame, ofi_thr: float = 0.02) -> pl.DataFrame:
    """
    Primary model determining trade direction (`side` in {-1, 1}) on CUSUM events
    for downstream Meta-Labeling (AFML Ch. 3.6).
    """
    return (
        df_cusum.with_columns([
            pl.col('close').ewm_mean(span=12).alias('_ema_fast'),
            pl.col('close').ewm_mean(span=36).alias('_ema_slow'),
            (
                (pl.col('volume') * pl.col('CLV')).rolling_sum(window_size=5)
                / (pl.col('volume').rolling_sum(window_size=5) + 1e-8)
            ).alias('_ofi_5'),
        ])
        .filter(pl.col('cusum_event') != 0)
        .with_columns(
            pl.when(
                (pl.col('cusum_event') == 1)
                & (pl.col('_ema_fast') > pl.col('_ema_slow'))
                & (pl.col('_ofi_5') > ofi_thr)
            )
            .then(1)
            .when(
                (pl.col('cusum_event') == -1)
                & (pl.col('_ema_fast') < pl.col('_ema_slow'))
                & (pl.col('_ofi_5') < -ofi_thr)
            )
            .then(-1)
            .otherwise(0)
            .cast(pl.Int8)
            .alias('side')
        )
        .filter(pl.col('side') != 0)
        .select(['bar_id', 'side'])
    )


def triple_barrier(
    df: pl.DataFrame,
    events: pl.DataFrame,
    pt_sl: tuple[float, float] = (2.5, 2.0),
    num_bars_vert: int = 27,
    min_barrier: float = 0.003,
    lookback: int = 20,
    pullback_mult: float = 0.15,
    fill_window: int = 2,
    fee_rate: float = 0.0011,
    sl_slippage: float = 0.0005,
) -> pl.DataFrame:
    """
    Triple-Barrier Method with Meta-Labeling target (AFML Ch. 3.4 - 3.6):
    - Simulates realistic limit entry fill within `fill_window` bars after signal.
    - Sets Profit-Take, Stop-Loss, and Vertical barriers from actual fill price.
    - Produces barrier touch outcome `bin` in {-1, 0, 1}, realized `ret`, and binary `meta_label`
      (1 if net return after `fee_rate` > 0, else 0).
    """
    if df.is_empty() or events.is_empty():
        raise ValueError(f'Empty input: df.shape={df.shape}, events.shape={events.shape}')

    pt_mult, sl_mult = pt_sl[0], pt_sl[1]

    df = df.with_columns(
        ewm_vol=pl.col('close').log().diff().ewm_std(span=lookback, min_samples=lookback).fill_null(min_barrier)
    )

    sig = (
        events.join(df.select(['bar_id', 'close', 'ewm_vol']), on='bar_id', how='inner')
        .with_columns(target=pl.max_horizontal(pl.col('ewm_vol'), pl.lit(min_barrier)))
        .with_columns(limit_price=pl.col('close') * (1.0 - pl.col('side') * pullback_mult * pl.col('target')))
    )

    fills_scan = (
        sig.select(['bar_id', 'side', 'target', 'limit_price'])
        .join_where(
            df.select([
                pl.col('bar_id').alias('fill_bar_id'),
                pl.col('timestamp').alias('t'),
                'open',
                'high',
                'low',
            ]),
            pl.col('fill_bar_id') > pl.col('bar_id'),
            pl.col('fill_bar_id') <= pl.col('bar_id') + fill_window,
        )
        .filter(
            pl.when(pl.col('side') == 1)
            .then(pl.col('low') <= pl.col('limit_price'))
            .otherwise(pl.col('high') >= pl.col('limit_price'))
        )
        .with_columns(
            entry_price=pl.when(pl.col('side') == 1)
            .then(pl.min_horizontal('open', 'limit_price'))
            .otherwise(pl.max_horizontal('open', 'limit_price'))
        )
        .sort('fill_bar_id')
        .group_by('bar_id', maintain_order=True)
        .first()
    )

    entered = (
        fills_scan.with_columns([
            (pl.col('entry_price') * pt_mult * pl.col('target')).alias('pt_diff'),
            (pl.col('entry_price') * sl_mult * pl.col('target')).alias('sl_diff'),
            (pl.col('fill_bar_id') + num_bars_vert).alias('vert_barrier_id'),
        ])
        .with_columns([
            (pl.col('entry_price') + pl.col('side') * pl.col('pt_diff')).alias('pt_price'),
            (pl.col('entry_price') - pl.col('side') * pl.col('sl_diff')).alias('sl_price'),
        ])
    )

    joined = entered.select(['bar_id', 'fill_bar_id', 'side', 'pt_price', 'sl_price', 'vert_barrier_id']).join_where(
        df.select([pl.col('bar_id').alias('bar_id_right'), 'high', 'low']),
        pl.col('bar_id_right') > pl.col('fill_bar_id'),
        pl.col('bar_id_right') <= pl.col('vert_barrier_id'),
    )

    touches = joined.with_columns([
        pl.when(pl.col('side') == 1)
        .then(pl.col('high') >= pl.col('pt_price'))
        .otherwise(pl.col('low') <= pl.col('pt_price'))
        .alias('is_pt'),
        pl.when(pl.col('side') == 1)
        .then(pl.col('low') <= pl.col('sl_price'))
        .otherwise(pl.col('high') >= pl.col('sl_price'))
        .alias('is_sl'),
    ])

    labels = (
        touches.group_by('bar_id')
        .agg([
            pl.col('bar_id_right').filter(pl.col('is_pt')).min().alias('pt_touch_id'),
            pl.col('bar_id_right').filter(pl.col('is_sl')).min().alias('sl_touch_id'),
            pl.col('vert_barrier_id').first().alias('vert_touch_id'),
        ])
        .with_columns([
            pl.col('pt_touch_id').fill_null(float('inf')),
            pl.col('sl_touch_id').fill_null(float('inf')),
        ])
        .with_columns(first_touch_id=pl.min_horizontal(['pt_touch_id', 'sl_touch_id', 'vert_touch_id']))
        .with_columns(
            bin=pl.when(pl.col('first_touch_id') == pl.col('sl_touch_id'))
            .then(-1)
            .when(pl.col('first_touch_id') == pl.col('pt_touch_id'))
            .then(1)
            .otherwise(0)
        )
    )

    out = (
        entered.join(labels.select(['bar_id', 'first_touch_id', 'bin']), on='bar_id', how='left')
        .with_columns([
            pl.col('first_touch_id').fill_null(pl.col('vert_barrier_id')),
            pl.col('bin').fill_null(0),
        ])
        .join(
            df.select([
                pl.col('bar_id').cast(pl.Float64).alias('first_touch_id'),
                pl.col('timestamp').alias('t1'),
                pl.col('close').alias('close_exit'),
            ]),
            on='first_touch_id',
            how='left',
        )
        .with_columns([
            pl.when(pl.col('bin') == 1)
            .then(pl.col('pt_diff') / pl.col('entry_price'))
            .when(pl.col('bin') == -1)
            .then(-(pl.col('sl_diff') / pl.col('entry_price')) - sl_slippage)
            .otherwise(pl.col('side') * ((pl.col('close_exit') - pl.col('entry_price')) / pl.col('entry_price')))
            .fill_null(0.0)
            .cast(pl.Float64)
            .alias('ret')
        ])
        .with_columns(
            pl.when((pl.col('ret') - fee_rate) > 0.0)
            .then(pl.lit(1, dtype=pl.Int8))
            .otherwise(pl.lit(0, dtype=pl.Int8))
            .alias('meta_label')
        )
    )

    return out.select([
        'bar_id',
        'fill_bar_id',
        't',
        'side',
        't1',
        'entry_price',
        'target',
        'pt_diff',
        'sl_diff',
        'vert_barrier_id',
        'pt_price',
        'sl_price',
        'first_touch_id',
        'bin',
        'ret',
        'meta_label',
    ])


def calc_sample_weights(df: pl.DataFrame, labels: pl.DataFrame) -> pl.DataFrame:
    """
    Compute average label uniqueness sample weights based on concurrent active trades
    (AFML Ch. 4.3, Snippets 4.1 - 4.2).
    """
    n_bars = len(df)
    concurrency = np.zeros(n_bars + 1, dtype=np.int32)
    starts = labels['bar_id'].to_numpy()
    ends = labels['first_touch_id'].to_numpy().astype(np.int32)

    for s, e in zip(starts, ends):
        concurrency[s : min(e + 1, n_bars)] += 1

    weights = np.array(
        [np.mean(1.0 / np.maximum(concurrency[s : min(e + 1, n_bars)], 1)) for s, e in zip(starts, ends)],
        dtype=np.float32,
    )
    return labels.with_columns(pl.Series('sample_weight', weights))


def trend_scanning(
    df: pl.DataFrame,
    events_idx: np.ndarray | None = None,
    look_forward_window: int = 10,
    min_sample: int = 3,
    step: int = 1,
    tau: float = 1.96,
) -> pl.DataFrame:
    """Trend-Scanning labeling by maximizing forward OLS t-statistic across horizons."""
    if df.is_empty():
        raise ValueError('Input DataFrame is empty.')

    price_arr = df['close_log'].to_numpy()
    timestamp_arr = df['timestamp'].to_numpy()
    bar_ids = df['bar_id'].to_numpy()

    n_total = len(price_arr)
    max_valid_t = n_total - 1 - look_forward_window

    schema = {
        'bar_id': df['bar_id'].dtype,
        't1_id': df['bar_id'].dtype,
        't': df['timestamp'].dtype,
        't1': df['timestamp'].dtype,
        't_value': pl.Float64,
        'ret': pl.Float64,
        'bin': pl.Int8,
    }

    if max_valid_t < 0:
        return pl.DataFrame(schema=schema)

    event_indices = np.arange(0, max_valid_t + 1, step) if events_idx is None else events_idx[events_idx <= max_valid_t]
    if len(event_indices) == 0:
        return pl.DataFrame(schema=schema)

    results_t, results_t1, results_t_value = [], [], []
    for t in event_indices:
        max_abs_t = -1.0
        best_t_value = 0.0
        best_l = min_sample

        for l in range(min_sample, look_forward_window + 1, step):
            y = price_arr[t : t + l + 1]
            _, t_stat = _calc_t_stat(y)
            if abs(t_stat) > max_abs_t:
                max_abs_t = abs(t_stat)
                best_t_value = t_stat
                best_l = l

        results_t.append(t)
        results_t1.append(t + best_l)
        results_t_value.append(best_t_value)

    t_arr = np.array(results_t, dtype=np.int64)
    t1_arr = np.array(results_t1, dtype=np.int64)
    t_val_arr = np.array(results_t_value, dtype=np.float64)
    ret = np.exp(price_arr[t1_arr] - price_arr[t_arr]) - 1.0

    return pl.DataFrame({
        'bar_id': bar_ids[t_arr],
        't1_id': bar_ids[t1_arr],
        't': timestamp_arr[t_arr],
        't1': timestamp_arr[t1_arr],
        't_value': t_val_arr,
        'ret': ret,
    }).with_columns(
        pl.when(pl.col('t_value') > tau)
        .then(pl.lit(1, dtype=pl.Int8))
        .when(pl.col('t_value') < -tau)
        .then(pl.lit(-1, dtype=pl.Int8))
        .otherwise(pl.lit(0, dtype=pl.Int8))
        .alias('bin')
    )


def overlapping_mwis_filter(df: pl.DataFrame, min_gap: int = 0) -> pl.DataFrame:
    """Filter overlapping intervals maximizing total |t_value| via MWIS dynamic programming."""
    if df.is_empty():
        raise ValueError('Input DataFrame is empty.')

    df_sorted = df.with_columns(abs_tval=pl.col('t_value').abs()).sort('t1')
    t_start = df_sorted['t'].to_numpy().astype(np.int64)
    t_end = df_sorted['t1'].to_numpy().astype(np.int64)
    w = df_sorted['abs_tval'].to_numpy().astype(np.float64)

    selected_pos = _mwis_dp(t_start, t_end, w, min_gap)
    return df_sorted[selected_pos].sort('bar_id').drop(['abs_tval'])
