from dataclasses import dataclass
from datetime import datetime

import numpy as np
from scipy.stats import norm


def bet_size_from_prob(prob: float | np.ndarray, step_size: float = 0.1, min_size: float = 0.1) -> float | np.ndarray:
    """
    Convert Meta-Labeling probability p in [0, 1] into a discretized bet size m in [0, 1]
    using the Gaussian CDF transformation (AFML Ch. 10.3, Snippet 10.1):
        z = (p - 0.5) / sqrt(p * (1 - p))
        m = 2 * Phi(z) - 1
    """
    p = np.clip(prob, 1e-6, 1.0 - 1e-6)
    z = (p - 0.5) / np.sqrt(p * (1.0 - p))
    raw_size = np.maximum(0.0, 2.0 * norm.cdf(z) - 1.0)
    if step_size > 0:
        raw_size = np.round(raw_size / step_size) * step_size
    raw_size = np.where(prob > 0.5, np.maximum(raw_size, min_size), 0.0)
    return float(raw_size) if np.isscalar(prob) else np.clip(raw_size, 0.0, 1.0)


@dataclass
class RiskConfig:
    """Risk budget and leverage limits for position sizing."""

    risk_per_trade_pct: float = 0.01
    max_daily_loss_pct: float = 0.05
    max_leverage: float = 3.0
    step_size: float = 0.1


class RiskManager:
    """Combines AFML probability bet sizing with volatility-scaled stop-loss risk limits."""

    def __init__(self, cfg: RiskConfig | None = None) -> None:
        self.cfg = cfg or RiskConfig()
        self.daily_pnl: float = 0.0
        self.current_day: str = ''

    def _sync_day(self, now: datetime) -> None:
        day_str = now.strftime('%Y-%m-%d')
        if day_str != self.current_day:
            self.current_day = day_str
            self.daily_pnl = 0.0

    def record_pnl(self, pnl: float, now: datetime) -> None:
        self._sync_day(now)
        self.daily_pnl += pnl

    def can_open(self, ticker: str, equity: float, open_positions: list[dict], now: datetime) -> tuple[bool, str]:
        self._sync_day(now)
        if any(p['ticker'] == ticker for p in open_positions):
            return False, 'position already open for ticker'
        if self.daily_pnl <= -equity * self.cfg.max_daily_loss_pct:
            return False, f'daily loss limit reached ({self.daily_pnl:.2f} USDT)'
        return True, 'OK'

    def calc_notional(self, equity: float, sl_pct: float, prob: float | None = None) -> float:
        """Compute USDT notional scaled by stop-loss distance and optional AFML bet size."""
        risk_usdt = equity * self.cfg.risk_per_trade_pct
        max_notional = min(risk_usdt / max(sl_pct, 1e-4), equity * self.cfg.max_leverage)
        if prob is None:
            return max_notional
        scale = float(bet_size_from_prob(prob, step_size=self.cfg.step_size))
        return max_notional * scale
