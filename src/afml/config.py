import logging
from pathlib import Path
import sys

ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT_DIR / 'data'
RAW_DIR = DATA_DIR / 'raw'
PROCESSED_DIR = DATA_DIR / 'processed'
ARTIFACTS_DIR = ROOT_DIR / 'artifacts'
LOGS_DIR = DATA_DIR / 'logs'

for _dir in (DATA_DIR, RAW_DIR, PROCESSED_DIR, ARTIFACTS_DIR, LOGS_DIR):
    _dir.mkdir(parents=True, exist_ok=True)


def setup_logger(name: str = 'AFML') -> logging.Logger:
    log = logging.getLogger(name)
    log.setLevel(logging.INFO)
    if not log.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(
            logging.Formatter(
                '[%(asctime)s] [%(levelname)s] [%(funcName)s]: %(message)s',
                datefmt='%Y-%m-%d %H:%M:%S',
            )
        )
        log.addHandler(handler)
    return log


logger = setup_logger()

# Stationary microstructural, volatility, and FFD features (AFML Chapters 5 & 19)
DEFAULT_FEATURES: list[str] = [
    'close_log',
    'close_cumsum',
    'EMA_50',
    'delta_t',
    'TBD',
    'log_ATS',
    'TI',
    'OFI_25',
    'VPIN_25',
    'STD_50',
    'ewm_vol',
    'ema_dist',
    'vol_ratio',
    'vpin_change',
    'ema_dist_200',
    'price_pos_100',
    'vol_regime',
    'ofi_diff_5',
    'ret_autocorr_20',
    'bar_speed_ratio',
    'absorption_ratio',
    'squeeze_thrust',
    'upper_wick_ratio',
    'lower_wick_ratio',
    'parkinson_vol',
    'price_efficiency_10',
]
