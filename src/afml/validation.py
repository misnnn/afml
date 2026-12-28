from itertools import combinations
from math import comb

import numpy as np
import polars as pl
from scipy.stats import kurtosis, norm, skew

from .bet_sizing import bet_size_from_prob
from .models import _build_classifier, _compute_mask, _fit_fold, _prepare_xy


def prepare_eval_df(
    df: pl.DataFrame,
    dataset: pl.DataFrame,
    oof_preds: np.ndarray,
    sl_slippage: float = 0.0005,
) -> pl.DataFrame:
    """Build evaluation DataFrame using actual limit-order fill prices and barrier returns."""
    if 'ret' in dataset.columns and 'fill_bar_id' in dataset.columns:
        return dataset.with_columns([
            pl.Series('prob', oof_preds),
            pl.col('fill_bar_id').alias('entry_bar_id'),
            pl.col('ret').alias('gross_ret'),
        ])

    n_bars = len(df)
    bar_ids = dataset['bar_id'].to_numpy().astype(int)
    entry_ids = np.minimum(bar_ids + 1, n_bars - 1)
    first_touch = np.minimum(dataset['first_touch_id'].to_numpy().astype(int), n_bars - 1)
    actual_entry = df['open'].to_numpy()[entry_ids]
    close_exit = df['close'].to_numpy()[first_touch]
    side = dataset['side'].to_numpy()
    b = dataset['bin'].to_numpy()

    pt_ret = side * ((dataset['pt_price'].to_numpy() - actual_entry) / actual_entry)
    sl_ret = side * ((dataset['sl_price'].to_numpy() - actual_entry) / actual_entry) - sl_slippage
    vert_ret = side * ((close_exit - actual_entry) / actual_entry)
    gross_ret = np.where(b == 1, pt_ret, np.where(b == -1, sl_ret, vert_ret))

    return dataset.with_columns([
        pl.Series('prob', oof_preds),
        pl.Series('entry_bar_id', entry_ids),
        pl.Series('gross_ret', gross_ret),
    ])


def _walk_forward_thresholds(
    probs: np.ndarray,
    starts: np.ndarray,
    ends: np.ndarray,
    top_q: float,
    min_warmup: int = 150,
) -> np.ndarray:
    """Compute expanding walk-forward quantile thresholds strictly from already closed trades."""
    n = len(probs)
    thrs = np.full(n, np.inf, dtype=np.float64)
    if top_q >= 100.0:
        return np.full(n, -np.inf, dtype=np.float64)

    q_level = 100.0 - top_q
    for i in range(min_warmup, n):
        past_mask = ends[:i] < starts[i]
        if np.sum(past_mask) >= max(50, min_warmup // 2):
            thrs[i] = float(np.percentile(probs[:i][past_mask], q_level))
    return thrs


def _build_daily_returns(
    exit_timestamps: list,
    trade_returns: np.ndarray,
    start_ts,
    end_ts,
) -> np.ndarray:
    """Construct a continuous calendar-day return series (filling zero-trade days with 0.0)."""
    if start_ts is None or end_ts is None or len(trade_returns) == 0:
        return np.array([], dtype=np.float64)

    df_days = pl.DataFrame({
        'date': pl.date_range(start_ts.date(), end_ts.date(), interval='1d', eager=True)
    })
    df_trades = (
        pl.DataFrame({
            'date': [ts.date() for ts in exit_timestamps],
            'ret': trade_returns,
        })
        .group_by('date')
        .agg(pl.col('ret').sum())
    )

    joined = df_days.join(df_trades, on='date', how='left').with_columns(pl.col('ret').fill_null(0.0))
    return joined['ret'].to_numpy()


def probabilistic_sharpe_ratio(
    daily_rets: np.ndarray,
    benchmark_sr: float = 0.0,
    n_trials: int = 1,
) -> float:
    """
    Probabilistic / Deflated Sharpe Ratio (Bailey & López de Prado, AFML Ch. 14.7):
    Probability that the true Sharpe ratio exceeds `benchmark_sr` after adjusting
    for skewness, excess kurtosis, and multiple-testing selection bias (`n_trials`).
    """
    n = len(daily_rets)
    if n < 30 or np.std(daily_rets) < 1e-12:
        return 0.0

    sr_daily = float(np.mean(daily_rets) / np.std(daily_rets, ddof=1))
    sk = float(skew(daily_rets))
    kt = float(kurtosis(daily_rets, fisher=False))

    if n_trials > 1:
        euler_gamma = 0.5772156649
        z1 = norm.ppf(1.0 - 1.0 / n_trials)
        z2 = norm.ppf(1.0 - 1.0 / (n_trials * np.e))
        sr_max_daily = np.sqrt(1.0 / max(n - 1, 1)) * ((1.0 - euler_gamma) * z1 + euler_gamma * z2)
        benchmark_daily = max(benchmark_sr / np.sqrt(365.0), sr_max_daily)
    else:
        benchmark_daily = benchmark_sr / np.sqrt(365.0)

    denom_sq = max(1e-8, 1.0 - sk * sr_daily + ((kt - 1.0) / 4.0) * (sr_daily**2))
    z_stat = ((sr_daily - benchmark_daily) * np.sqrt(n - 1)) / np.sqrt(denom_sq)
    return float(norm.cdf(z_stat))


def simulate_sequential_bot(
    df_eval: pl.DataFrame,
    prob_thr: float | None = None,
    top_q: float | None = None,
    fee_rate: float = 0.0011,
    only_side: int | None = None,
    cooldown_bars: int = 4,
    use_bet_sizing: bool = False,
    step_size: float = 0.1,
    return_daily: bool = False,
) -> tuple:
    """
    Leak-free sequential single-position backtest simulator:
    - Computes expanding walk-forward thresholds when `top_q` is set.
    - Optionally scales trade returns by AFML probability bet size (Ch. 10).
    - Enforces post-exit `cooldown_bars` to prevent duplicate entries in the same impulse.
    """
    sub = df_eval.sort('bar_id')
    if only_side is not None:
        sub = sub.filter(pl.col('side') == only_side)

    if sub.is_empty():
        empty = np.array([], dtype=np.float64)
        return (empty, empty, empty) if return_daily else (empty, empty)

    starts = sub['entry_bar_id'].to_numpy() if 'entry_bar_id' in sub.columns else sub['bar_id'].to_numpy()
    ends = sub['first_touch_id'].to_numpy()
    probs = sub['prob'].to_numpy()
    rets = sub['gross_ret'].to_numpy() - fee_rate
    bins = sub['bin'].to_numpy()
    t_exits = sub['t1'].to_list()

    if top_q is not None:
        thr_arr = _walk_forward_thresholds(probs, starts, ends, top_q=top_q)
    else:
        fixed_thr = 0.5 if prob_thr is None else float(prob_thr)
        thr_arr = np.full(len(probs), fixed_thr, dtype=np.float64)

    taken_rets, taken_bins, taken_exits = [], [], []
    free_at_bar = -1

    for s, e, r, b_val, p, thr, t_ex in zip(starts, ends, rets, bins, probs, thr_arr, t_exits):
        if s > free_at_bar and p >= thr:
            size = float(bet_size_from_prob(p, step_size=step_size)) if use_bet_sizing else 1.0
            if size <= 0.0:
                continue
            taken_rets.append(float(r) * size)
            taken_bins.append(int(b_val))
            taken_exits.append(t_ex)
            free_at_bar = int(e) + cooldown_bars

    r_arr = np.array(taken_rets, dtype=np.float64)
    b_arr = np.array(taken_bins, dtype=np.int8)

    if not return_daily:
        return r_arr, b_arr

    daily_r = _build_daily_returns(taken_exits, r_arr, df_eval['t'].min(), df_eval['t1'].max())
    return r_arr, b_arr, daily_r


def _calc_metrics(
    sub: pl.DataFrame,
    fee_rate: float,
    only_side: int | None,
    prob_thr: float | None = None,
    top_q: float | None = None,
    cooldown_bars: int = 4,
    use_bet_sizing: bool = False,
    n_trials: int = 6,
) -> dict:
    r, bn, daily_r = simulate_sequential_bot(
        sub,
        prob_thr=prob_thr,
        top_q=top_q,
        fee_rate=fee_rate,
        only_side=only_side,
        cooldown_bars=cooldown_bars,
        use_bet_sizing=use_bet_sizing,
        return_daily=True,
    )
    if len(r) == 0 or len(daily_r) == 0:
        return {'trades': 0, 'wr': 0.0, 'pf': 0.0, 'ret': 0.0, 'dd': 0.0, 'sharpe': 0.0, 'psr': 0.0}

    eq = np.cumsum(r)
    max_dd = float(np.max(np.maximum.accumulate(eq) - eq) * 100)
    total_ret = float(np.sum(r) * 100)
    win_rate = float((bn == 1).mean() * 100)

    wins = np.sum(r[r > 0])
    losses = abs(np.sum(r[r < 0]))
    pf = float(wins / (losses + 1e-8))

    d_std = float(np.std(daily_r, ddof=1))
    sharpe = float((np.mean(daily_r) / d_std) * np.sqrt(365.0)) if d_std > 1e-12 else 0.0
    psr = probabilistic_sharpe_ratio(daily_r, benchmark_sr=0.0, n_trials=n_trials) * 100.0

    return {
        'trades': len(r),
        'wr': win_rate,
        'pf': pf,
        'ret': total_ret,
        'dd': max_dd,
        'sharpe': sharpe,
        'psr': psr,
    }


def print_backtest_report(
    df_eval: pl.DataFrame,
    fee_rate: float = 0.0011,
    cooldown_bars: int = 4,
    use_bet_sizing: bool = False,
) -> None:
    """Print walk-forward backtest report across Meta-Labeling probability quantiles."""
    print(f'=== WALK-FORWARD BACKTEST (Fee: {fee_rate*100:.2f}% RT | Cooldown: {cooldown_bars} bars) ===')
    print(
        f"{'Top %':>6} | {'Side':>6} | {'Trades':>6} | {'WinRate':>7} | "
        f"{'PF':>5} | {'Net %':>8} | {'Max DD':>7} | {'Sharpe':>6} | {'DSR %':>6}"
    )
    print('-' * 82)

    quantiles = (100, 50, 30, 20, 10, 5)
    for q in quantiles:
        for s_filter, label in ((None, 'ALL'), (1, 'LONG'), (-1, 'SHORT')):
            m = _calc_metrics(
                df_eval,
                fee_rate=fee_rate,
                only_side=s_filter,
                top_q=float(q),
                cooldown_bars=cooldown_bars,
                use_bet_sizing=use_bet_sizing,
                n_trials=len(quantiles) * 3,
            )
            if m['trades'] < 15:
                continue
            print(
                f"{q:5d}% | {label:>6} | {m['trades']:6d} | {m['wr']:6.2f}% | "
                f"{m['pf']:5.2f} | {m['ret']:+7.2f}% | {m['dd']:6.2f}% | "
                f"{m['sharpe']:6.2f} | {m['psr']:5.1f}%"
            )


def run_stress_report(
    df_eval: pl.DataFrame,
    threshold: float | None = None,
    top_q: float = 10.0,
    mode: str = 'ALL',
    base_fee: float = 0.0011,
    cooldown_bars: int = 4,
    use_bet_sizing: bool = False,
) -> None:
    """Run fee sensitivity stress tests and semi-annual regime breakdowns."""
    only_side = 1 if mode == 'LONG' else (-1 if mode == 'SHORT' else None)
    use_q = top_q if threshold is None else None
    title = f'Top {top_q:.0f}% (WF)' if threshold is None else f'Prob >= {threshold:.3f}'

    print(f'\n=== STRESS REPORT ({mode} | {title}) ===')
    print(
        f"{'Scenario':<20} | {'Trades':>6} | {'WinRate':>7} | "
        f"{'PF':>5} | {'Net %':>8} | {'Max DD':>7} | {'Sharpe':>6}"
    )
    print('-' * 76)

    for label, fee in [
        (f'Base ({base_fee*100:.2f}%)', base_fee),
        (f'Stress x1.5 ({base_fee*150:.2f}%)', base_fee * 1.5),
    ]:
        m = _calc_metrics(
            df_eval,
            fee_rate=fee,
            only_side=only_side,
            prob_thr=threshold,
            top_q=use_q,
            cooldown_bars=cooldown_bars,
            use_bet_sizing=use_bet_sizing,
            n_trials=1,
        )
        print(
            f"{label:<20} | {m['trades']:>6} | {m['wr']:>6.2f}% | "
            f"{m['pf']:>5.2f} | {m['ret']:>+7.2f}% | {m['dd']:>6.2f}% | {m['sharpe']:>6.2f}"
        )

    print('-' * 76)

    df_periods = df_eval.with_columns(
        pl.concat_str([
            pl.col('t').dt.year().cast(pl.Utf8),
            pl.lit('-H'),
            pl.when(pl.col('t').dt.month() <= 6).then(pl.lit('1')).otherwise(pl.lit('2')),
        ]).alias('period')
    )

    for period in sorted(df_periods['period'].unique().to_list()):
        sub_p = df_periods.filter(pl.col('period') == period)
        m = _calc_metrics(
            sub_p,
            fee_rate=base_fee,
            only_side=only_side,
            prob_thr=threshold,
            top_q=use_q,
            cooldown_bars=cooldown_bars,
            use_bet_sizing=use_bet_sizing,
            n_trials=1,
        )
        print(
            f"{period:<20} | {m['trades']:>6} | {m['wr']:>6.2f}% | "
            f"{m['pf']:>5.2f} | {m['ret']:>+7.2f}% | {m['dd']:>6.2f}% | {m['sharpe']:>6.2f}"
        )


def run_cpcv_validation(
    df: pl.DataFrame,
    dataset: pl.DataFrame,
    features: list[str],
    params_dict: dict | None = None,
    weights: tuple[float, float, float] = (1 / 3, 1 / 3, 1 / 3),
    n_groups: int = 6,
    k_test: int = 2,
    top_q: float = 10.0,
    fee_rate: float = 0.0011,
    sl_slippage: float = 0.0005,
    cooldown_bars: int = 4,
    use_bet_sizing: bool = False,
) -> dict:
    """
    Combinatorial Purged Cross-Validation (CPCV, AFML Ch. 12):
    - Generates C(n_groups, k_test) purged & embargoed splits.
    - Reconstructs phi = C(n_groups - 1, k_test - 1) complete OOS equity trajectories.
    - Estimates OOS Sharpe distribution and Probability of Backtest Overfitting (PBO, Ch. 11).
    """
    _, X_df, X_np, y, w, _ = _prepare_xy(dataset, features, n_groups, fee_rate=fee_rate)
    t0 = X_df['t'].to_numpy()
    t1 = X_df['t1'].to_numpy()
    embargo_step = (np.max(t0) - np.min(t0)) * 0.005

    n_samples = len(dataset)
    group_indices = np.array_split(np.arange(n_samples), n_groups)

    n_paths = comb(n_groups - 1, k_test - 1)
    path_preds = np.full((n_paths, n_samples), np.nan, dtype=np.float64)
    group_cursor = np.zeros(n_groups, dtype=int)

    p_custom = params_dict or {}
    names = ('lgb', 'xgb', 'cat')
    splits = list(combinations(range(n_groups), k_test))

    print(f'Running CPCV: N={n_groups} groups, k={k_test} -> {len(splits)} splits, {n_paths} OOS paths...')

    for test_groups in splits:
        test_idx = np.concatenate([group_indices[g] for g in test_groups])
        train_groups = [g for g in range(n_groups) if g not in test_groups]
        raw_train_idx = np.concatenate([group_indices[g] for g in train_groups])

        test_t1_max = t1[test_idx].max()
        embargo_limit = test_t1_max + embargo_step

        valid_mask = _compute_mask(
            t0[raw_train_idx],
            t1[raw_train_idx],
            t0[test_idx],
            t1[test_idx],
            test_t1_max,
            embargo_limit,
        )
        tr = raw_train_idx[valid_mask]
        va = test_idx

        blend_va = np.zeros(len(va), dtype=np.float64)
        for m, wt in zip(names, weights):
            clf = _build_classifier(m, p_custom.get(m))
            pred_m = _fit_fold(m, clf, X_np[tr], y[tr], w[tr] if w is not None else None, X_np[va], y[va])
            blend_va += wt * pred_m

        for g in test_groups:
            g_idx = group_indices[g]
            local_pos = np.searchsorted(va, g_idx)
            p_id = group_cursor[g]
            path_preds[p_id, g_idx] = blend_va[local_pos]
            group_cursor[g] += 1

    path_metrics = []
    path_equities = []

    for p_id in range(n_paths):
        preds_p = path_preds[p_id]
        df_eval_p = prepare_eval_df(df, dataset, preds_p, sl_slippage=sl_slippage)
        r, bn, daily_r = simulate_sequential_bot(
            df_eval_p,
            top_q=top_q,
            fee_rate=fee_rate,
            cooldown_bars=cooldown_bars,
            use_bet_sizing=use_bet_sizing,
            return_daily=True,
        )
        eq = np.cumsum(r)
        path_equities.append(eq)

        d_std = float(np.std(daily_r, ddof=1)) if len(daily_r) > 1 else 0.0
        sr = float((np.mean(daily_r) / d_std) * np.sqrt(365.0)) if d_std > 1e-12 else 0.0
        dd = float(np.max(np.maximum.accumulate(eq) - eq) * 100) if len(eq) > 0 else 0.0
        path_metrics.append({
            'path': p_id + 1,
            'trades': len(r),
            'win_rate': float((bn == 1).mean() * 100) if len(bn) > 0 else 0.0,
            'total_ret': float(np.sum(r) * 100),
            'max_dd': dd,
            'sharpe': sr,
        })

    df_paths = pl.DataFrame(path_metrics)
    sharpes = df_paths['sharpe'].to_numpy()
    pbo_prob = float(np.mean(sharpes <= 0.0) * 100.0)

    print(f'\n=== CPCV SUMMARY ({n_paths} Combinatorial OOS Paths | Top {top_q:.0f}%) ===')
    print(df_paths)
    print(
        f'Median Sharpe: {np.median(sharpes):.2f} | '
        f'Min Sharpe: {np.min(sharpes):.2f} | '
        f'Max Sharpe: {np.max(sharpes):.2f} | '
        f'PBO (Sharpe <= 0): {pbo_prob:.1f}%'
    )

    return {
        'paths_df': df_paths,
        'equities': path_equities,
        'sharpes': sharpes,
        'pbo': pbo_prob,
    }
