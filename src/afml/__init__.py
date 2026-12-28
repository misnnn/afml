"""
AFML — Financial Machine Learning & Execution Framework
Strictly following Marcos López de Prado's "Advances in Financial Machine Learning".
"""

from .bars import (
    BinanceKlineFetcher,
    calibrate_dollar_bar_scale,
    create_dollar_bars,
)
from .bet_sizing import (
    RiskConfig,
    RiskManager,
    bet_size_from_prob,
)
from .config import (
    ARTIFACTS_DIR,
    DATA_DIR,
    DEFAULT_FEATURES,
    LOGS_DIR,
    PROCESSED_DIR,
    RAW_DIR,
    ROOT_DIR,
    logger,
    setup_logger,
)
from .execution import BybitClient
from .features import (
    analyze_stationarity,
    clean_dataset,
    fractional_diff,
    generate_features,
    get_weights_ffd,
    stationarize,
)
from .labeling import (
    calc_sample_weights,
    cusum_filter,
    generate_primary_signals,
    overlapping_mwis_filter,
    trend_scanning,
    triple_barrier,
)
from .models import (
    PurgedEmbargoSplit,
    get_feature_importance,
    load_ensemble,
    predict_meta_ensemble,
    run_optuna_tuning,
    save_ensemble,
    train_meta_ensemble,
)
from .plotting import (
    plot_cpcv_report,
    plot_last_trade,
)
from .validation import (
    prepare_eval_df,
    print_backtest_report,
    probabilistic_sharpe_ratio,
    run_cpcv_validation,
    run_stress_report,
    simulate_sequential_bot,
)

__version__ = '0.1.0'

__all__ = [
    # Config & Paths
    'ROOT_DIR',
    'DATA_DIR',
    'RAW_DIR',
    'PROCESSED_DIR',
    'ARTIFACTS_DIR',
    'LOGS_DIR',
    'DEFAULT_FEATURES',
    'logger',
    'setup_logger',
    # Chapter 2: Information-Driven Bars
    'BinanceKlineFetcher',
    'create_dollar_bars',
    'calibrate_dollar_bar_scale',
    # Chapters 5 & 19: FFD & Microstructural Features
    'generate_features',
    'clean_dataset',
    'get_weights_ffd',
    'fractional_diff',
    'stationarize',
    'analyze_stationarity',
    # Chapters 2, 3 & 4: CUSUM, Triple Barrier, Meta-Labeling & Sample Weights
    'cusum_filter',
    'generate_primary_signals',
    'triple_barrier',
    'calc_sample_weights',
    'trend_scanning',
    'overlapping_mwis_filter',
    # Chapters 6 & 7: Purged K-Fold, Optuna & Meta-Labeling Ensemble
    'PurgedEmbargoSplit',
    'run_optuna_tuning',
    'train_meta_ensemble',
    'predict_meta_ensemble',
    'save_ensemble',
    'load_ensemble',
    'get_feature_importance',
    # Chapter 10: Bet Sizing & Risk Management
    'bet_size_from_prob',
    'RiskConfig',
    'RiskManager',
    # Chapters 11, 12 & 14: CPCV, PBO & Probabilistic/Deflated Sharpe
    'prepare_eval_df',
    'probabilistic_sharpe_ratio',
    'simulate_sequential_bot',
    'print_backtest_report',
    'run_stress_report',
    'run_cpcv_validation',
    # Execution & Visualization
    'BybitClient',
    'plot_last_trade',
    'plot_cpcv_report',
]
