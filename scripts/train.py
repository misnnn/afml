import argparse
import asyncio
import json

import numpy as np
from rich import print

from afml import (
    ARTIFACTS_DIR,
    DEFAULT_FEATURES,
    BinanceKlineFetcher,
    calc_sample_weights,
    cusum_filter,
    generate_primary_signals,
    get_feature_importance,
    prepare_eval_df,
    print_backtest_report,
    run_cpcv_validation,
    run_optuna_tuning,
    run_stress_report,
    save_ensemble,
    train_meta_ensemble,
    triple_barrier,
)


async def train_pipeline(
    ticker: str,
    days: int = 500,
    fee_rate: float = 0.0011,
    n_trials: int = 20,
    top_q: float = 15.0,
    run_cpcv: bool = True,
) -> None:
    print(f'\n[bold cyan]=== AFML TRAINING PIPELINE: {ticker} ===[/bold cyan]')

    # 1. Sample Dollar Bars + FFD & Microstructural Features (Ch. 2, 5, 19)
    fetcher = BinanceKlineFetcher()
    df = await fetcher.fetch_dollar_bars(ticker, days=days, update_raw=True)
    df = df.with_row_index('bar_id')

    meta_path = ARTIFACTS_DIR / ticker / 'meta.json'
    meta = json.loads(meta_path.read_text(encoding='utf-8')) if meta_path.exists() else {}
    min_barrier = float(meta.get('min_barrier', 0.003))
    num_bars_vert = int(meta.get('num_bars_vert', 24))

    # 2. Primary Model Events (CUSUM + EMA/OFI) & Triple-Barrier Meta-Labeling (Ch. 2 & 3)
    df_cusum = cusum_filter(df, h=0.8)
    events = generate_primary_signals(df_cusum, ofi_thr=0.02)
    labels = triple_barrier(
        df,
        events,
        pt_sl=(2.5, 2.0),
        num_bars_vert=num_bars_vert,
        min_barrier=min_barrier,
        fee_rate=fee_rate,
    )

    # 3. Average Label Uniqueness Sample Weights (Ch. 4)
    labels = calc_sample_weights(df, labels)
    dataset = labels.join(df, on='bar_id', how='inner')
    print(f'Sampled Dollar Bars: {len(df):,} | Labeled Events: {len(dataset):,}')

    # 4. Optuna Hyperparameter Tuning & Purged K-Fold Meta-Ensemble (Ch. 6 & 7)
    optuna_cache = ARTIFACTS_DIR / ticker / 'optuna_params.json'
    best_params = run_optuna_tuning(
        dataset,
        features=DEFAULT_FEATURES,
        n_trials=n_trials,
        n_splits=5,
        metric='logloss',
        cache_path=optuna_cache,
    )

    oof_preds, artifacts = train_meta_ensemble(
        dataset,
        features=DEFAULT_FEATURES,
        n_splits=5,
        params_dict=best_params,
        fee_rate=fee_rate,
    )

    print('\n[bold]Top-10 Most Important Features:[/bold]')
    print(get_feature_importance(artifacts).head(10))

    # 5. Walk-Forward Evaluation & Stress Tests (Ch. 11 & 14)
    df_eval = prepare_eval_df(df, dataset, oof_preds)
    print_backtest_report(df_eval, fee_rate=fee_rate, use_bet_sizing=True)
    run_stress_report(df_eval, top_q=top_q, base_fee=fee_rate, use_bet_sizing=True)

    # 6. Combinatorial Purged Cross-Validation & PBO (Ch. 12)
    if run_cpcv:
        run_cpcv_validation(
            df=df,
            dataset=dataset,
            features=artifacts['features'],
            params_dict=best_params,
            weights=artifacts['weights'],
            n_groups=6,
            k_test=2,
            top_q=top_q,
            fee_rate=fee_rate,
            use_bet_sizing=True,
        )

    # 7. Persist Model Artifacts & Live Inference Threshold
    prob_thr = float(np.percentile(oof_preds, 100.0 - top_q))
    save_ensemble(
        artifacts,
        ARTIFACTS_DIR / ticker,
        extra_meta={
            'prob_threshold': round(prob_thr, 4),
            'trade_mode': 'ALL',
            'top_q': top_q,
        },
    )
    print(f'\n[bold green]Saved artifacts to {ARTIFACTS_DIR / ticker} (prob_threshold={prob_thr:.4f})[/bold green]')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train AFML Meta-Labeling pipeline.')
    parser.add_argument('--ticker', type=str, default='BTCUSDT', help='Binance perpetual symbol (e.g., BTCUSDT)')
    parser.add_argument('--days', type=int, default=500, help='Historical lookback days')
    parser.add_argument('--trials', type=int, default=20, help='Optuna trials per model')
    parser.add_argument('--top-q', type=float, default=15.0, help='Top quantile % for entry threshold')
    parser.add_argument('--no-cpcv', action='store_true', help='Skip CPCV validation')
    args = parser.parse_args()

    asyncio.run(
        train_pipeline(
            ticker=args.ticker,
            days=args.days,
            n_trials=args.trials,
            top_q=args.top_q,
            run_cpcv=not args.no_cpcv,
        )
    )
