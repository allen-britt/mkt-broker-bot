"""Risk management utilities."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from typing import Dict, Optional

import pandas as pd


@dataclass
class RiskSettings:
    account_equity: float
    max_risk_per_trade_pct: float
    max_daily_loss_pct: float
    max_weekly_loss_pct: float
    max_open_positions: int
    lockout_days_after_max_loss: int


@dataclass
class RiskState:
    settings: RiskSettings
    current_equity: float
    open_positions: int = 0
    daily_realized: float = 0.0
    weekly_realized: float = 0.0
    current_day: Optional[pd.Timestamp] = None
    current_week: Optional[int] = None
    lockout_until: Optional[pd.Timestamp] = None

    def max_risk_per_trade(self) -> float:
        return self.current_equity * (self.settings.max_risk_per_trade_pct / 100.0)

    def max_daily_loss(self) -> float:
        return self.current_equity * (self.settings.max_daily_loss_pct / 100.0)

    def max_weekly_loss(self) -> float:
        return self.current_equity * (self.settings.max_weekly_loss_pct / 100.0)


@dataclass
class SizedTrade:
    position_size: float
    risk_amount: float


class RiskManager:
    """Enforce risk constraints and sizing."""

    def __init__(self, settings: RiskSettings, allow_fractional_shares: bool = False) -> None:
        self.state = RiskState(settings=settings, current_equity=settings.account_equity)
        self.allow_fractional_shares = allow_fractional_shares

    def new_day(self, current: pd.Timestamp) -> None:
        if self.state.current_day is None or current.date() != self.state.current_day.date():
            self.state.daily_realized = 0.0
        if self.state.current_week != current.isocalendar()[1]:
            self.state.weekly_realized = 0.0
        self.state.current_day = current
        self.state.current_week = current.isocalendar()[1]

    def can_trade(self, timestamp: pd.Timestamp) -> bool:
        lockout = self.state.lockout_until
        if lockout and timestamp <= lockout:
            return False
        if self.state.open_positions >= self.state.settings.max_open_positions:
            return False
        if self.state.daily_realized <= -self.state.max_daily_loss():
            self._activate_lockout(timestamp)
            return False
        if self.state.weekly_realized <= -self.state.max_weekly_loss():
            self._activate_lockout(timestamp)
            return False
        return True

    def allocate(self, entry_price: float, stop_price: float) -> Optional[SizedTrade]:
        if entry_price <= 0 or stop_price <= 0:
            return None
        risk_per_share = max(entry_price - stop_price, 0.0)
        if risk_per_share <= 0:
            return None
        max_risk = self.state.max_risk_per_trade()
        shares = max_risk / risk_per_share
        if not self.allow_fractional_shares:
            shares = int(shares)
        if shares <= 0:
            return None
        risk_amount = min(max_risk, shares * risk_per_share)
        self.state.open_positions += 1
        return SizedTrade(position_size=shares, risk_amount=risk_amount)

    def register_trade_close(
        self,
        timestamp: pd.Timestamp,
        pnl: float,
    ) -> None:
        self.state.open_positions = max(self.state.open_positions - 1, 0)
        self.state.daily_realized += pnl
        self.state.weekly_realized += pnl
        self.state.current_equity += pnl
        if self.state.daily_realized <= -self.state.max_daily_loss():
            self._activate_lockout(timestamp)
        if self.state.weekly_realized <= -self.state.max_weekly_loss():
            self._activate_lockout(timestamp)

    def _activate_lockout(self, timestamp: pd.Timestamp) -> None:
        days = self.state.settings.lockout_days_after_max_loss
        if days <= 0:
            return
        lockout_until = timestamp + pd.Timedelta(days=days)
        if not self.state.lockout_until or lockout_until > self.state.lockout_until:
            self.state.lockout_until = lockout_until

    def reset_lockout_if_passed(self, timestamp: pd.Timestamp) -> None:
        if self.state.lockout_until and timestamp > self.state.lockout_until:
            self.state.lockout_until = None
