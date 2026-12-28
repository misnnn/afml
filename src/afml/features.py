from datetime import datetime, timedelta
import warnings

import numpy as np
import polars as pl
from scipy.signal import fftconvolve
from statsmodels.tools.sm_exceptions import InterpolationWarning
from statsmodels.tsa.stattools import adfuller, kpss


def generate_features(df: pl.DataFrame) -> pl.DataFrame:
    """
    Compute microstructural features (CLV, OFI, VPIN, Trade Intensity, Log Average Trade Size)
    and volatility regime estimators on information-driven bars (AFML Ch. 19).
    """
    return (
        df.lazy()
        .sort('timestamp')
        .with_columns([
            (pl.col('timestamp').diff().dt.total_milliseconds() / 1000)
            .fill_null(0)
            .cast(pl.Float32)
            .alias('delta_t'),
            pl.col('close').log().cast(pl.Float32).alias('close_log'),
            pl.col('close').log().diff().cast(pl.Float32).alias('returns'),
            pl.col('close').cum_sum().cast(pl.Float32).alias('close_cumsum'),
            pl.col('close').ewm_mean(span=50, adjust=True).cast(pl.Float32).alias('EMA_50'),
            (pl.col('taker_base') / pl.col('trades').clip(lower_bound=1e-8))
            .cast(pl.Float32)
            .alias('TBD'),
            (
                2 * (pl.col('close') - pl.col('low') + 1e-8)
                / (pl.col('high') - pl.col('low') + 2 * 1e-8) - 1
            )
            .cast(pl.Float32)
            .alias('CLV'),
            ((1 + pl.col('dollar_volume') / pl.col('trades')).clip(lower_bound=1).log())
            .cast(pl.Float32)
            .alias('log_ATS'),
        ])
        .with_columns([
            (pl.col('trades') / pl.col('delta_t')).cast(pl.Float32).alias('TI'),
            (
                (pl.col('volume') * pl.col('CLV')).rolling_sum(window_size=25)
                / pl.col('volume').rolling_sum(window_size=25)
            )
            .cast(pl.Float32)
            .alias('OFI_25'),
            (
                (pl.col('volume') * pl.col('CLV').abs()).rolling_sum(window_size=25)
                / pl.col('volume').rolling_sum(window_size=25)
            )
            .cast(pl.Float32)
            .alias('VPIN_25'),
            pl.col('returns').ewm_std(span=20, adjust=False).cast(pl.Float32).alias('EWMA_20'),
            pl.col('returns').ewm_std(span=20, min_samples=20).fill_null(0.003).cast(pl.Float32).alias('ewm_vol'),
            pl.col('returns').rolling_std(window_size=50).cast(pl.Float32).alias('STD_50'),
            ((pl.col('close') - pl.col('EMA_50')) / (pl.col('EMA_50') + 1e-8))
            .cast(pl.Float32)
            .alias('ema_dist'),
        ])
        .with_columns([
            (pl.col('EWMA_20') / (pl.col('STD_50') + 1e-8)).cast(pl.Float32).alias('vol_ratio'),
            (pl.col('VPIN_25') - pl.col('VPIN_25').shift(5)).cast(pl.Float32).alias('vpin_change'),
        ])
        .with_columns([
            (
                (pl.col('close') - pl.col('close').ewm_mean(span=200, adjust=False))
                / (pl.col('close').ewm_mean(span=200, adjust=False) + 1e-8)
            )
            .cast(pl.Float32)
            .alias('ema_dist_200'),
            (
                (pl.col('close') - pl.col('low').rolling_min(100))
                / (pl.col('high').rolling_max(100) - pl.col('low').rolling_min(100) + 1e-8)
            )
            .cast(pl.Float32)
            .alias('price_pos_100'),
            (pl.col('STD_50') / (pl.col('returns').rolling_std(window_size=250) + 1e-8))
            .cast(pl.Float32)
            .alias('vol_regime'),
            (pl.col('taker_base') / (pl.col('volume') + 1e-8)).cast(pl.Float32).alias('taker_ratio'),
            (pl.col('OFI_25') - pl.col('OFI_25').shift(5)).cast(pl.Float32).alias('ofi_diff_5'),
            pl.col('OFI_25').rolling_sum(window_size=10).cast(pl.Float32).alias('ofi_sum_10'),
            pl.rolling_corr(pl.col('returns'), pl.col('returns').shift(1), window_size=20)
            .fill_nan(0.0)
            .cast(pl.Float32)
            .alias('ret_autocorr_20'),
        ])
        .with_columns([
            (pl.col('delta_t').clip(lower_bound=1.0).ewm_mean(span=50) / pl.col('delta_t').clip(lower_bound=1.0))
            .cast(pl.Float32)
            .alias('bar_speed_ratio'),
            (pl.col('ofi_sum_10').abs() / (pl.col('close').pct_change(10).abs() + 1e-5))
            .cast(pl.Float32)
            .alias('absorption_ratio'),
        ])
        .with_columns([
            (pl.col('bar_speed_ratio') / (pl.col('vol_ratio') + 0.1)).cast(pl.Float32).alias('squeeze_thrust'),
        ])
        .with_columns([
            (pl.col('TI') / (pl.col('TI').rolling_mean(50) + 1e-8)).cast(pl.Float32).alias('TI'),
            (pl.col('TBD') / (pl.col('TBD').rolling_mean(50) + 1e-8)).cast(pl.Float32).alias('TBD'),
            (pl.col('delta_t') / (pl.col('delta_t').rolling_mean(50) + 1e-8)).cast(pl.Float32).alias('delta_t'),
        ])
        .with_columns([
            (
                (pl.col('high') - pl.max_horizontal('open', 'close'))
                / (pl.col('high') - pl.col('low') + 1e-8)
            )
            .cast(pl.Float32)
            .alias('upper_wick_ratio'),
            (
                (pl.min_horizontal('open', 'close') - pl.col('low'))
                / (pl.col('high') - pl.col('low') + 1e-8)
            )
            .cast(pl.Float32)
            .alias('lower_wick_ratio'),
            (
                (pl.col('high') / (pl.col('low') + 1e-8)).log().pow(2).rolling_mean(20)
                / (4.0 * 0.69314718)
            )
            .sqrt()
            .cast(pl.Float32)
            .alias('parkinson_vol'),
            (
                (pl.col('close') - pl.col('close').shift(10)).abs()
                / (pl.col('close').diff().abs().rolling_sum(10) + 1e-8)
            )
            .cast(pl.Float32)
            .alias('price_efficiency_10'),
        ])
        .collect()
    )


def clean_dataset(df: pl.DataFrame) -> pl.DataFrame:
    """Drop initial warm-up NaNs/Nulls aligned to the start of the first complete UTC day."""
    first_valid = df.drop_nulls().drop_nans().select(pl.col('timestamp').head(1)).item()
    target_date = (
        first_valid.date() + timedelta(days=1)
        if first_valid.time() != datetime.min.time()
        else first_valid.date()
    )
    return df.filter(pl.col('timestamp').dt.date() >= target_date)


def get_weights_ffd(d: float, threshold: float = 1e-4) -> np.ndarray:
    """Compute Fixed-Window Fractional Differentiation weights (AFML Ch. 5.4.2, Snippet 5.3)."""
    w = [1.0]
    k = 1
    while True:
        w_k = -w[-1] * ((d - k + 1) / k)
        if abs(w_k) < threshold:
            break
        w.append(w_k)
        k += 1
    return np.array(w, dtype=np.float64)


def fractional_diff(series: pl.Series, d: float, threshold: float = 1e-4) -> pl.Series:
    """Apply Fixed-Window Fractional Differentiation via fast FFT convolution (AFML Ch. 5)."""
    if d == 0:
        return series.clone()

    arr = series.to_numpy().astype(np.float64)
    if d == 1:
        return pl.Series(name=series.name, values=np.diff(arr, prepend=np.nan), dtype=pl.Float64)

    w = get_weights_ffd(d, threshold=threshold)
    width = len(w)
    if len(arr) < width:
        return pl.Series(series.name, [None] * len(arr), dtype=pl.Float64)

    res_valid = fftconvolve(arr, w[::-1], mode='valid')
    res_full = np.concatenate([np.full(width - 1, np.nan), res_valid])
    return pl.Series(name=series.name, values=res_full, dtype=pl.Float64)


def stationarize(
    df: pl.DataFrame,
    cols_to_diff: tuple[str, ...] = ('close_log', 'close_cumsum', 'EMA_50'),
    fixed_d: dict[str, float] | None = None,
) -> tuple[pl.DataFrame, dict[str, float]]:
    """
    Find minimum fractional differentiation order d in (0, 1) passing ADF & KPSS stationarity tests
    while preserving maximum long-range memory (AFML Ch. 5.5, Snippet 5.4).
    """
    target_cols = [col for col in cols_to_diff if col in df.columns]

    if fixed_d is not None:
        d_s = {col: float(fixed_d[col]) for col in target_cols if col in fixed_d}
    else:
        d_s = {}
        with warnings.catch_warnings():
            warnings.filterwarnings('ignore', category=InterpolationWarning)
            for col in target_cols:
                series = df[col].filter(df[col].is_finite()).head(10_000)
                found = 0.85
                for d_val in np.linspace(0.01, 0.85, 20):
                    d = round(float(d_val), 2)
                    clean_data = fractional_diff(series, d).drop_nulls().drop_nans().to_numpy()
                    try:
                        adf_p = adfuller(clean_data, autolag='AIC', result_object=False)[1]
                        kpss_p = kpss(clean_data, regression='c', result_object=False)[1]
                        if (adf_p < 0.05) and (kpss_p > 0.05):
                            found = d
                            break
                    except Exception:
                        continue
                d_s[col] = found

    df_out = df.with_columns([fractional_diff(df[col], d_s[col]).alias(col) for col in d_s])
    return df_out, d_s


def analyze_stationarity(df: pl.DataFrame) -> pl.DataFrame:
    """Run Augmented Dickey-Fuller stationarity diagnostics across all numeric features."""
    exclude = {'ticker', 'timestamp', 'open', 'high', 'low', 'close'}
    features = [col for col in df.columns if col not in exclude]
    results = []

    with warnings.catch_warnings(), np.errstate(divide='ignore', invalid='ignore'):
        warnings.simplefilter('ignore')
        for col in features:
            series = df[col].filter(df[col].is_finite()).to_numpy()
            if len(series) < 20 or series.std() < 1e-12:
                continue
            try:
                res = adfuller(series, autolag='AIC', result_object=False)
                results.append({
                    'feature': col,
                    'adf_stat': float(res[0]),
                    'p_value': float(res[1]),
                    'critical_5%': float(res[4]['5%']),
                    'is_stationary': bool(res[1] < 0.05),
                })
            except Exception:
                continue

    if not results:
        return pl.DataFrame(schema={'feature': pl.String, 'mean_p_value': pl.Float64, 'stationary_tickers': pl.Float64})

    return (
        pl.DataFrame(results)
        .group_by('feature')
        .agg([
            pl.col('p_value').round(4).mean().alias('mean_p_value'),
            pl.col('is_stationary').mean().alias('stationary_tickers'),
        ])
        .sort('stationary_tickers', descending=True)
    )
