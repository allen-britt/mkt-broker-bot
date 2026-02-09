"""Pydantic models for application configuration."""

from __future__ import annotations

from typing import Literal, Optional

try:  # Support both Pydantic v1 and v2 import paths
    from pydantic import BaseModel, Field, validator
except ImportError:  # pragma: no cover - fallback for legacy installs
    from pydantic.v1 import BaseModel, Field, validator  # type: ignore


class ProjectSettings(BaseModel):
    name: str = "mkt-broker-bot"
    data_dir: str = "data_cache"
    runs_dir: str = "runs"


class DataSettings(BaseModel):
    universe: str = "sp500"
    custom_universe_path: Optional[str] = None
    start_date: str = "2015-01-01"
    end_date: Optional[str] = None
    ohlcv_source: Literal["yfinance"] = "yfinance"
    trading_calendar: str = "NYSE"
    update_on_run: bool = True


class FeatureLookbacks(BaseModel):
    short_ma: int = 20
    long_ma: int = 50
    rsi: int = 14
    atr: int = 14
    adx: int = 14


class FeatureSettings(BaseModel):
    lookbacks: FeatureLookbacks = Field(default_factory=FeatureLookbacks)
    vol_lookback: int = 21
    feature_cache: bool = True


class SentimentSettings(BaseModel):
    source_path: str | None = None
    bias_threshold: float = 0.25
    confidence_floor: float = 0.2
    coverage_floor: int = 3


class CandlestickSettings(BaseModel):
    enable: bool = True
    bullish_weight: float = 1.0
    bearish_weight: float = 1.0


class KnowledgeGraphPublishSettings(BaseModel):
    enabled: bool = False
    mode: Literal["webhook"] = "webhook"
    webhook_url: Optional[str] = None
    auth_token: Optional[str] = None
    timeout_seconds: int = 10

    @validator("webhook_url", always=True)
    def _require_url_when_enabled(cls, value: Optional[str], values: dict[str, object]) -> Optional[str]:
        if values.get("enabled") and not value:
            raise ValueError("knowledge graph webhook_url is required when publishing is enabled")
        return value


class KnowledgeGraphSettings(BaseModel):
    publish: KnowledgeGraphPublishSettings = Field(default_factory=KnowledgeGraphPublishSettings)


class StrategySettings(BaseModel):
    enabled: list[str] = Field(default_factory=lambda: [
        "trend_continuation",
        "mean_reversion",
        "vol_expansion",
    ])
    max_candidates: int = 50


class ScoringSettings(BaseModel):
    min_score_threshold: float = 0.6
    top_n: int = 20
    liquidity_min_avg_volume: int = 1_000_000
    volatility_atr_pct_bounds: dict[str, float] = Field(
        default_factory=lambda: {"min": 0.5, "max": 5.0}
    )

    @validator("volatility_atr_pct_bounds")
    def _validate_bounds(cls, v: dict[str, float]) -> dict[str, float]:
        min_val = v.get("min", 0.0)
        max_val = v.get("max", 0.0)
        if min_val < 0 or max_val <= 0 or max_val <= min_val:
            raise ValueError("Invalid volatility ATR%% bounds")
        return v


class RiskSettings(BaseModel):
    account_equity: float = 100_000.0
    max_risk_per_trade_pct: float = 1.0
    max_daily_loss_pct: float = 3.0
    max_weekly_loss_pct: float = 5.0
    max_open_positions: int = 5
    lockout_days_after_max_loss: int = 3


class ExecutionSettings(BaseModel):
    slippage_bps: float = 5
    commission_per_share: float = 0.005
    time_stop_days_default: int = 7


class DebugSettings(BaseModel):
    force_trades: bool = False
    score_threshold_override: Optional[float] = None
    allow_fractional_shares: bool = False


class WalkForwardSettings(BaseModel):
    train_window_days: int = 504
    test_window_days: int = 126
    min_history_days: int = 756
    rebalance_frequency_days: int = 63


class DashboardSettings(BaseModel):
    default_run: str = "latest"
    refresh_seconds: int = 60


class Settings(BaseModel):
    project: ProjectSettings = Field(default_factory=ProjectSettings)
    data: DataSettings = Field(default_factory=DataSettings)
    features: FeatureSettings = Field(default_factory=FeatureSettings)
    sentiment: SentimentSettings = Field(default_factory=SentimentSettings)
    analytics: CandlestickSettings = Field(default_factory=CandlestickSettings)
    knowledge_graph: KnowledgeGraphSettings = Field(default_factory=KnowledgeGraphSettings)
    strategies: StrategySettings = Field(default_factory=StrategySettings)
    scoring: ScoringSettings = Field(default_factory=ScoringSettings)
    risk: RiskSettings = Field(default_factory=RiskSettings)
    execution: ExecutionSettings = Field(default_factory=ExecutionSettings)
    debug: DebugSettings = Field(default_factory=DebugSettings)
    walk_forward: WalkForwardSettings = Field(default_factory=WalkForwardSettings)
    dashboard: DashboardSettings = Field(default_factory=DashboardSettings)
