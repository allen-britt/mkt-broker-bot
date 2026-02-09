"""End-to-end pipeline orchestration for mkt-broker-bot."""

from __future__ import annotations

import json
import warnings
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import pandas as pd

from ..analytics import (
    CandlestickConfig,
    compute_candlestick_features,
    load_sentiment_signals,
    merge_sentiment_features,
)
from ..config import Settings
from ..data.ingest import download_ohlcv
from ..data.store import StoreManager
from ..data.universe import UniverseConfig, load_universe
from ..evaluation.metrics import calculate_trade_summary, equity_curve_from_trades
from ..evaluation.reports import generate_report_markdown
from ..evaluation.walk_forward import WalkForwardSettings, run_walk_forward
from ..execution.paper_sim import ExecutionResult, PaperSimulator
from ..execution.risk import RiskManager, RiskSettings
from ..features.feature_frame import FeatureFrameConfig, build_feature_frame
from ..pipeline.context import build_context
from ..kg import build_graph_document, publish_graph_document
from ..scoring import Scorer, ScoredCandidate, calibration_table
from ..strategies.base import StrategyContext, TradePlan, build_strategies
from ..triage import (
    PatternConfig,
    apply_patterns,
    characterize_universe,
    detect_patterns,
    score_actionability,
)
from ..triage.models import ActionabilityRecord, CharacterizationRecord, PatternMatchRecord


@dataclass
class RunOptions:
    start: Optional[str] = None
    end: Optional[str] = None
    config_path: Optional[str] = None
    force_refresh: bool = False


@dataclass
class RunArtifacts:
    run_dir: Path
    candidates_path: Path
    trades_path: Path
    equity_path: Path
    metrics_path: Path
    calibration_path: Path | None
    walk_forward_path: Path
    audit_path: Path
    gate_breakdown_path: Path
    characterization_path: Path
    actionability_path: Path
    patterns_path: Path
    strategy_attempts_path: Path
    knowledge_graph_path: Path
    metadata_path: Path
    settings: Settings
    candidates: pd.DataFrame = field(repr=False)
    trades: pd.DataFrame = field(repr=False)
    equity_curve: pd.Series = field(repr=False)
    metrics: Dict[str, float] = field(repr=False)
    gate_breakdown: Dict[str, int] = field(repr=False)
    characterizations: pd.DataFrame = field(repr=False)
    actionability: pd.DataFrame = field(repr=False)
    patterns: pd.DataFrame = field(repr=False)
    strategy_attempts: pd.DataFrame = field(repr=False)


GATE_KEYS = [
    "tickers_total",
    "tickers_ignore",
    "tickers_return_later",
    "tickers_watchlist",
    "tickers_actionable",
    "tickers_pattern_scanned",
    "tickers_escalated_to_actionable",
    "plans_generated",
    "candidates_scored",
    "rejected_low_score",
    "rejected_missing_prices",
    "rejected_no_next_day_bar",
    "rejected_risk_or_size_zero",
    "accepted_for_execution",
    "tradeplans_built",
    "tradeplans_to_execute",
    "executed",
]


def _parse_optional_date(value: Optional[str]) -> Optional[pd.Timestamp]:
    if not value:
        return None
    ts = pd.Timestamp(value)
    if ts.tzinfo is not None:
        ts = ts.tz_convert(None)
    return ts.normalize()


def _ensure_datetime_index(df: pd.DataFrame) -> pd.DataFrame:
    frame = df.copy()
    idx = pd.to_datetime(frame.index)
    if getattr(idx, "tz", None) is not None:
        idx = idx.tz_convert(None)
    frame.index = idx.normalize()
    return frame


def _collect_dates(
    features_by_ticker: Dict[str, pd.DataFrame],
    start: Optional[pd.Timestamp],
    end: Optional[pd.Timestamp],
) -> List[pd.Timestamp]:
    dates: set[pd.Timestamp] = set()
    for frame in features_by_ticker.values():
        for date in frame.index:
            ts = pd.Timestamp(date)
            if ts.tzinfo is not None:
                ts = ts.tz_convert(None)
            ts = ts.normalize()
            if start and ts < start:
                continue
            if end and ts > end:
                continue
            dates.add(ts)
    return sorted(dates)


def _candidate_record(
    timestamp: pd.Timestamp,
    status: str,
    rank: Optional[int],
    candidate: Optional[ScoredCandidate],
    action: Optional[ActionabilityRecord] = None,
) -> Dict[str, object]:
    base = {
        "timestamp": timestamp.isoformat(),
        "status": status,
        "rank": rank,
        "actionability_score": action.actionability_score if action else None,
        "actionability_tier": action.final_tier if action else None,
    }
    if candidate is None:
        return base

    plan = candidate.plan
    features = candidate.features
    components = candidate.components.as_dict()

    feature_subset = {
        "feature_close": float(features.get("close", float("nan"))),
        "feature_rsi": float(features.get("rsi", float("nan"))),
        "feature_atr_pct": float(features.get("atr_pct", float("nan"))),
        "feature_sma_diff_pct": float(features.get("sma_diff_pct", float("nan"))),
        "feature_volume_avg_20d": float(features.get("volume_avg_20d", float("nan"))),
        "feature_regime": str(features.get("regime", "")),
        "feature_sentiment_bias": float(features.get("sentiment_bias", float("nan"))),
        "feature_sentiment_confidence": float(features.get("sentiment_confidence", float("nan"))),
        "feature_sentiment_trend": float(features.get("sentiment_trend", float("nan"))),
        "feature_sentiment_coverage": float(features.get("sentiment_coverage", float("nan"))),
        "feature_sentiment_label": str(features.get("sentiment_label", "")),
        "feature_pattern_signal": str(features.get("pattern_signal", "")),
        "feature_pattern_bull_score": float(features.get("pattern_bull_score", float("nan"))),
        "feature_pattern_bear_score": float(features.get("pattern_bear_score", float("nan"))),
    }

    return {
        **base,
        "ticker": plan.ticker,
        "strategy": plan.strategy_name,
        "regime": plan.regime,
        "score": candidate.total_score,
        "component_regime_match": components["regime_match"],
        "component_setup_quality": components["setup_quality"],
        "component_liquidity": components["liquidity"],
        "component_volatility_fit": components["volatility_fit"],
        "component_expectancy": components["expectancy"],
        "passed_filters": candidate.passed_filters,
        "fail_reason": candidate.fail_reason,
        "entry_rule": plan.entry_rule,
        "entry_price": plan.entry_price,
        "stop_price": plan.stop_price,
        "target_price": plan.target_price,
        "time_stop_days": plan.time_stop_days,
        "position_size_shares": plan.position_size_shares,
        "risk_per_trade_usd": plan.risk_per_trade_usd,
        "confidence_proxy": plan.confidence_proxy,
        "rationale": plan.rationale,
        "data_snapshot_hash": plan.data_snapshot_hash,
        **feature_subset,
    }


def _plan_has_valid_prices(plan: TradePlan) -> bool:
    prices = [plan.entry_price, plan.stop_price, plan.target_price]
    for price in prices:
        if price is None or pd.isna(price):
            return False
        if float(price) <= 0:
            return False
    return True


def _gate_strategy(strategy_name: str, features: pd.Series, settings: Settings) -> Optional[str]:
    sentiment_cfg = settings.sentiment
    bias = float(features.get("sentiment_bias", 0.0) or 0.0)
    confidence = float(features.get("sentiment_confidence", 0.0) or 0.0)
    coverage = float(features.get("sentiment_coverage", 0.0) or 0.0)
    pattern_signal = str(features.get("pattern_signal", "neutral") or "neutral")
    pattern_bull = float(features.get("pattern_bull_score", 0.0) or 0.0)
    pattern_bear = float(features.get("pattern_bear_score", 0.0) or 0.0)

    meets_sentiment = (
        bias >= sentiment_cfg.bias_threshold
        and confidence >= sentiment_cfg.confidence_floor
        and coverage >= sentiment_cfg.coverage_floor
    )
    strongly_bearish = (
        bias <= -sentiment_cfg.bias_threshold
        and confidence >= sentiment_cfg.confidence_floor
        and coverage >= sentiment_cfg.coverage_floor
    )

    if pattern_signal == "bearish_reversal" and strategy_name in {
        "trend_continuation",
        "vol_expansion",
        "mean_reversion",
    }:
        return "regime_mismatch"

    if strategy_name in {"trend_continuation", "vol_expansion"}:
        if not meets_sentiment:
            return "regime_mismatch"

    if strategy_name == "mean_reversion":
        if strongly_bearish and pattern_bull <= pattern_bear:
            return "regime_mismatch"

    return None


def run_pipeline(options: RunOptions) -> RunArtifacts:
    context = build_context(options.config_path)
    settings = context.settings
    store = context.store

    start_ts = _parse_optional_date(options.start)
    if start_ts is None:
        start_ts = pd.Timestamp(settings.data.start_date).normalize()
    end_ts = _parse_optional_date(options.end)

    tickers = load_universe(
        UniverseConfig(
            name=settings.data.universe,
            custom_list_path=settings.data.custom_universe_path,
        )
    )

    ohlcv_data = download_ohlcv(
        tickers,
        start=settings.data.start_date,
        end=settings.data.end_date,
        store=store,
        force_refresh=options.force_refresh,
    )

    for ticker, df in list(ohlcv_data.items()):
        frame = df.copy()
        idx = pd.to_datetime(frame.index)
        if getattr(idx, "tz", None) is not None:
            idx = idx.tz_convert(None)
        frame.index = idx.normalize()
        ohlcv_data[ticker] = frame

    sentiment_df = pd.DataFrame()
    sentiment_path = settings.sentiment.source_path
    if sentiment_path:
        try:
            sentiment_df = load_sentiment_signals(Path(sentiment_path))
        except FileNotFoundError:
            sentiment_df = pd.DataFrame()

    candle_config = CandlestickConfig(
        bullish_weight=settings.analytics.bullish_weight,
        bearish_weight=settings.analytics.bearish_weight,
    )
    candlesticks_enabled = settings.analytics.enable

    feature_config = FeatureFrameConfig(
        short_ma=settings.features.lookbacks.short_ma,
        long_ma=settings.features.lookbacks.long_ma,
        rsi=settings.features.lookbacks.rsi,
        atr=settings.features.lookbacks.atr,
        adx=settings.features.lookbacks.adx,
        vol_window=settings.features.vol_lookback,
    )

    features_by_ticker: Dict[str, pd.DataFrame] = {}
    for ticker, df in ohlcv_data.items():
        frame = build_feature_frame(df, feature_config)
        frame = _ensure_datetime_index(frame)

        if candlesticks_enabled:
            candle_df = compute_candlestick_features(
                df.loc[frame.index, ["open", "high", "low", "close"]],
                candle_config,
            ).reindex(frame.index)
            for col, default in (
                ("pattern_bull_score", 0.0),
                ("pattern_bear_score", 0.0),
                ("pattern_signal", "neutral"),
            ):
                if col not in candle_df:
                    candle_df[col] = default
                candle_df[col] = candle_df[col].fillna(default)
        else:
            candle_df = pd.DataFrame(
                {
                    "pattern_bull_score": 0.0,
                    "pattern_bear_score": 0.0,
                    "pattern_signal": "neutral",
                },
                index=frame.index,
            )

        frame = frame.join(candle_df)
        frame = merge_sentiment_features(frame, sentiment_df, ticker)

        if "sentiment_signal" in frame.columns:
            frame = frame.rename(columns={"sentiment_signal": "sentiment_label"})
        if "sentiment_bias" not in frame:
            frame["sentiment_bias"] = 0.0
        else:
            frame["sentiment_bias"] = frame["sentiment_bias"].fillna(0.0)
        if "sentiment_confidence" not in frame:
            frame["sentiment_confidence"] = 0.0
        else:
            frame["sentiment_confidence"] = frame["sentiment_confidence"].fillna(0.0)
        if "sentiment_trend" not in frame:
            frame["sentiment_trend"] = 0.0
        else:
            frame["sentiment_trend"] = frame["sentiment_trend"].fillna(0.0)
        if "sentiment_coverage" not in frame:
            frame["sentiment_coverage"] = 0.0
        else:
            frame["sentiment_coverage"] = frame["sentiment_coverage"].fillna(0.0)
        if "sentiment_label" not in frame:
            frame["sentiment_label"] = "neutral"
        else:
            frame["sentiment_label"] = frame["sentiment_label"].fillna("neutral")
        if "pattern_bull_score" not in frame:
            frame["pattern_bull_score"] = 0.0
        else:
            frame["pattern_bull_score"] = frame["pattern_bull_score"].fillna(0.0)
        if "pattern_bear_score" not in frame:
            frame["pattern_bear_score"] = 0.0
        else:
            frame["pattern_bear_score"] = frame["pattern_bear_score"].fillna(0.0)
        if "pattern_signal" not in frame:
            frame["pattern_signal"] = "neutral"
        else:
            frame["pattern_signal"] = frame["pattern_signal"].fillna("neutral")

        features_by_ticker[ticker] = frame

    empty_context = StrategyContext(
        settings=settings.strategies.model_dump(),
        execution=settings.execution.model_dump(),
        risk=settings.risk.model_dump(),
        walk_forward_stats={},
    )
    strategies = build_strategies(settings.strategies.enabled, empty_context)

    wf_settings = WalkForwardSettings(
        train_window_days=settings.walk_forward.train_window_days,
        test_window_days=settings.walk_forward.test_window_days,
        min_history_days=settings.walk_forward.min_history_days,
        rebalance_frequency_days=settings.walk_forward.rebalance_frequency_days,
    )

    wf_outcome = run_walk_forward(
        features_by_ticker,
        strategies,
        empty_context,
        wf_settings,
        start=start_ts,
        end=end_ts,
    )

    strategy_context = StrategyContext(
        settings=settings.strategies.model_dump(),
        execution=settings.execution.model_dump(),
        risk=settings.risk.model_dump(),
        walk_forward_stats=wf_outcome.stats,
    )

    debug_settings = settings.debug
    scoring_settings = settings.scoring.model_dump()
    if debug_settings.score_threshold_override is not None:
        scoring_settings["min_score_threshold"] = float(debug_settings.score_threshold_override)
    if debug_settings.force_trades and debug_settings.score_threshold_override is None:
        scoring_settings["min_score_threshold"] = 0.0

    scorer = Scorer(scoring_settings)
    pattern_config = PatternConfig()
    liquidity_threshold = float(settings.scoring.liquidity_min_avg_volume) * 100.0

    dates = _collect_dates(features_by_ticker, start_ts, end_ts)

    candidate_records: List[Dict[str, object]] = []
    selected_plans: List[TradePlan] = []
    all_characterizations: List[CharacterizationRecord] = []
    all_actionability: List[ActionabilityRecord] = []
    all_patterns: List[PatternMatchRecord] = []

    gate_counter: Counter[str] = Counter({key: 0 for key in GATE_KEYS})

    pattern_scanned_total: set[str] = set()
    escalated_total: set[str] = set()
    strategy_attempts: List[Dict[str, object]] = []

    latest_actionability: Dict[str, ActionabilityRecord] = {}

    for current_date in dates:
        characterizations = characterize_universe(features_by_ticker, current_date)
        all_characterizations.extend(characterizations)

        regime_counts = Counter(record.regime for record in characterizations if record.regime)
        market_regime_current = regime_counts.most_common(1)[0][0] if regime_counts else "unknown"

        action_records = score_actionability(
            characterizations,
            settings.strategies.enabled,
            market_regime=market_regime_current,
            liquidity_min_dollar_volume=liquidity_threshold,
        )

        ticker_to_action = {record.ticker: record for record in action_records}

        actionable_or_watchlist = [
            record.ticker for record in action_records if record.tier in {"actionable", "watchlist"}
        ]
        patterns = detect_patterns(
            features_by_ticker,
            current_date,
            actionable_or_watchlist,
            config=pattern_config,
        )

        scanned, escalated = apply_patterns(action_records, patterns)

        pattern_scanned_total.update(scanned)
        escalated_total.update(escalated)
        all_patterns.extend(patterns)

        all_actionability.extend(action_records)

        for record in action_records:
            prev = latest_actionability.get(record.ticker)
            if prev is None or pd.Timestamp(record.date) >= pd.Timestamp(prev.date):
                latest_actionability[record.ticker] = record

        actionable_today = {
            record.ticker
            for record in action_records
            if record.final_tier == "actionable"
        }

        if not actionable_today:
            candidate_records.append(
                _candidate_record(current_date, status="NO_TRADE", rank=None, candidate=None)
            )
            continue

        daily_scored: List["ScoredCandidate"] = []
        for ticker, frame in features_by_ticker.items():
            if current_date not in frame.index:
                continue
            if ticker not in actionable_today:
                continue
            slice_df = frame.loc[: current_date]
            features_row = frame.loc[current_date]
            for strategy in strategies:
                attempt = {
                    "timestamp": current_date.isoformat(),
                    "ticker": ticker,
                    "tier": ticker_to_action.get(ticker).final_tier if ticker in ticker_to_action else None,
                    "strategy": strategy.name,
                    "attempted": True,
                    "produced_plan": False,
                    "reason": "",
                }
                gate_reason = _gate_strategy(strategy.name, features_row, settings)
                if gate_reason:
                    attempt["reason"] = gate_reason
                    strategy_attempts.append(attempt)
                    continue
                try:
                    plans, reason = strategy.generate_with_reason(ticker, slice_df, strategy_context)
                except Exception as exc:  # pragma: no cover
                    plans = []
                    reason = f"exception:{exc}"
                if not reason:
                    reason = "success" if plans else "trigger_not_met"
                attempt["reason"] = reason
                attempt["produced_plan"] = bool(plans)
                strategy_attempts.append(attempt)
                if not plans:
                    continue
                for plan in plans:
                    plan_ts = pd.Timestamp(plan.timestamp)
                    if plan_ts.tzinfo is not None:
                        plan_ts = plan_ts.tz_convert(None)
                    plan_ts = plan_ts.normalize()
                    if plan_ts != current_date:
                        continue
                    gate_counter["plans_generated"] += 1
                    normalized_plan = plan.copy(update={"timestamp": plan_ts})
                    if not _plan_has_valid_prices(normalized_plan):
                        gate_counter["rejected_missing_prices"] += 1
                        continue
                    scored = scorer.score_candidate(normalized_plan, features_row)
                    daily_scored.append(scored)
                    gate_counter["candidates_scored"] += 1
                    if not scored.passed_filters and scored.fail_reason == "SCORE":
                        gate_counter["rejected_low_score"] += 1

        if not daily_scored:
            candidate_records.append(
                _candidate_record(current_date, status="NO_TRADE", rank=None, candidate=None)
            )
            continue

        ranked = scorer.rank(daily_scored)
        if not ranked:
            for scored in daily_scored:
                action_info = ticker_to_action.get(scored.plan.ticker)
                record = _candidate_record(current_date, "FILTERED", None, scored, action=action_info)
                candidate_records.append(record)
            candidate_records.append(
                _candidate_record(current_date, status="NO_TRADE", rank=None, candidate=None)
            )
            continue

        ranked_lookup = {
            (
                cand.plan.ticker,
                cand.plan.strategy_name,
                cand.plan.data_snapshot_hash,
            ): (idx, cand)
            for idx, cand in enumerate(ranked, start=1)
        }

        for scored in daily_scored:
            key = (
                scored.plan.ticker,
                scored.plan.strategy_name,
                scored.plan.data_snapshot_hash,
            )
            if key in ranked_lookup:
                rank_idx, ranked_candidate = ranked_lookup[key]
                updated_plan = ranked_candidate.plan.copy(
                    update={
                        "score": ranked_candidate.total_score,
                        "timestamp": pd.Timestamp(ranked_candidate.plan.timestamp).normalize(),
                    }
                )
                selected_plans.append(updated_plan)
                gate_counter["accepted_for_execution"] += 1
                action_info = ticker_to_action.get(ranked_candidate.plan.ticker)
                record = _candidate_record(
                    current_date,
                    "SELECTED",
                    rank_idx,
                    ranked_candidate,
                    action=action_info,
                )
            else:
                status = "PASSED_FILTERS" if scored.passed_filters else "FILTERED"
                action_info = ticker_to_action.get(scored.plan.ticker)
                record = _candidate_record(
                    current_date,
                    status,
                    None,
                    scored,
                    action=action_info,
                )
            candidate_records.append(record)

    if selected_plans:
        selected_plans.sort(key=lambda p: pd.Timestamp(p.timestamp))

    gate_counter["tradeplans_built"] = len(selected_plans)

    risk_settings = RiskSettings(
        account_equity=settings.risk.account_equity,
        max_risk_per_trade_pct=settings.risk.max_risk_per_trade_pct,
        max_daily_loss_pct=settings.risk.max_daily_loss_pct,
        max_weekly_loss_pct=settings.risk.max_weekly_loss_pct,
        max_open_positions=settings.risk.max_open_positions,
        lockout_days_after_max_loss=settings.risk.lockout_days_after_max_loss,
    )
    allow_fractional = debug_settings.allow_fractional_shares or debug_settings.force_trades
    risk_manager = RiskManager(risk_settings, allow_fractional_shares=allow_fractional)
    simulator = PaperSimulator(risk_manager, settings.execution.model_dump())

    executed_results: List[ExecutionResult] = []
    gate_counter["tradeplans_to_execute"] = len(selected_plans)
    if selected_plans:
        executed_results = simulator.simulate(selected_plans, ohlcv_data, gate_counter=gate_counter)

    trades_df = pd.DataFrame([result.__dict__ for result in executed_results])
    if not trades_df.empty:
        trades_df.sort_values(by="entry_date", inplace=True)
        trades_df.reset_index(drop=True, inplace=True)

    candidates_df = pd.DataFrame(candidate_records)
    candidates_df.sort_values(by=["timestamp", "rank"], inplace=True)
    candidates_df.reset_index(drop=True, inplace=True)

    equity_curve = pd.Series(dtype=float)
    metrics_dict: Dict[str, float] = {}
    if not trades_df.empty:
        equity_curve = equity_curve_from_trades(trades_df["pnl"].tolist(), risk_settings.account_equity)
        summary = calculate_trade_summary(trades_df, risk_settings.account_equity)
        metrics_dict = summary.__dict__

    calibration_df = calibration_table(trades_df) if not trades_df.empty else pd.DataFrame()

    characterizations_df = pd.DataFrame([rec.model_dump() for rec in all_characterizations])
    actionability_records = [rec.model_dump() for rec in all_actionability]
    actionability_df = pd.DataFrame(actionability_records)
    patterns_df = pd.DataFrame([rec.model_dump() for rec in all_patterns])
    attempts_df = pd.DataFrame(strategy_attempts)

    latest_df = pd.DataFrame([rec.model_dump() for rec in latest_actionability.values()])
    if not latest_df.empty:
        gate_counter["tickers_total"] = latest_df["ticker"].nunique()
        gate_counter["tickers_ignore"] = int((latest_df["final_tier"] == "ignore").sum())
        gate_counter["tickers_return_later"] = int((latest_df["final_tier"] == "return_later").sum())
        gate_counter["tickers_watchlist"] = int((latest_df["final_tier"] == "watchlist").sum())
        gate_counter["tickers_actionable"] = int((latest_df["final_tier"] == "actionable").sum())
    else:
        gate_counter["tickers_total"] = 0
        gate_counter["tickers_ignore"] = 0
        gate_counter["tickers_return_later"] = 0
        gate_counter["tickers_watchlist"] = 0
        gate_counter["tickers_actionable"] = 0
    gate_counter["tickers_pattern_scanned"] = len(pattern_scanned_total)
    gate_counter["tickers_escalated_to_actionable"] = len(escalated_total)

    run_dir = store.create_run_dir()

    # Persist artifacts
    candidates_path = run_dir / "ranked_candidates.csv"
    trades_path = run_dir / "executed_trades.csv"
    equity_path = run_dir / "equity_curve.csv"
    metrics_path = run_dir / "metrics.json"
    calibration_path = run_dir / "calibration.csv"
    walk_forward_path = run_dir / "walk_forward_trades.csv"
    audit_path = run_dir / "audit_log.json"
    metadata_path = run_dir / "run_metadata.json"
    characterization_path = run_dir / "characterization.csv"
    actionability_path = run_dir / "actionability_ranking.csv"
    patterns_path = run_dir / "patterns.csv"
    strategy_attempts_path = run_dir / "strategy_attempts.csv"
    knowledge_graph_path = run_dir / "knowledge_graph.json"

    gate_counts = {key: int(gate_counter.get(key, 0)) for key in GATE_KEYS}
    gate_df = pd.DataFrame([
        {"reason": key, "count": gate_counts[key]}
        for key in GATE_KEYS
    ])

    sample_path = run_dir / "tradeplans_sample.json"

    store.save_dataframe(candidates_df, candidates_path)
    store.save_dataframe(trades_df, trades_path)
    if not equity_curve.empty:
        equity_df = equity_curve.to_frame(name="equity")
        store.save_dataframe(equity_df, equity_path)
    else:
        equity_path.touch()

    store.save_json(metrics_dict, metrics_path)
    if not calibration_df.empty:
        store.save_dataframe(calibration_df, calibration_path)
    else:
        calibration_path.touch()

    gate_breakdown_path = run_dir / "gate_breakdown.csv"
    store.save_dataframe(gate_df, gate_breakdown_path)

    if not characterizations_df.empty:
        store.save_dataframe(characterizations_df, characterization_path)
    else:
        characterization_path.touch()

    if actionability_records:
        store.save_dataframe(actionability_df, actionability_path)
    else:
        actionability_path.touch()

    if not patterns_df.empty:
        store.save_dataframe(patterns_df, patterns_path)
    else:
        patterns_path.touch()

    if not attempts_df.empty:
        store.save_dataframe(attempts_df, strategy_attempts_path)
    else:
        strategy_attempts_path.touch()

    sample_data = [plan.model_dump() for plan in selected_plans[:5]]
    sample_path.write_text(json.dumps(sample_data, indent=2, default=str))

    if not wf_outcome.trades.empty:
        store.save_dataframe(wf_outcome.trades, walk_forward_path)
    else:
        walk_forward_path.touch()

    store.save_json({"audit": simulator.audit_log}, audit_path)

    tier_counts = (
        actionability_df["final_tier"].value_counts().to_dict() if not actionability_df.empty else {}
    )

    metadata = {
        "start": start_ts.isoformat() if start_ts else None,
        "end": end_ts.isoformat() if end_ts else None,
        "tickers": tickers,
        "total_candidates": int(len(candidates_df)),
        "selected_trades": int(len(trades_df)),
        "run_dir": str(run_dir),
        "gate_breakdown": gate_counts,
        "tier_counts": tier_counts,
    }
    store.save_json(metadata, metadata_path)

    graph_doc = build_graph_document(
        run_dir=run_dir,
        metadata=metadata,
        metrics=metrics_dict,
        candidates=candidates_df,
        actionability=actionability_df,
        patterns=patterns_df,
        attempts=attempts_df,
        trades=trades_df,
    )
    store.save_json(graph_doc.to_dict(), knowledge_graph_path)

    kg_publish_settings = settings.knowledge_graph.publish
    if kg_publish_settings.enabled:
        webhook_url = kg_publish_settings.webhook_url
        if not webhook_url:
            warnings.warn(
                "Knowledge graph publish enabled but webhook_url is missing; skipping",
                RuntimeWarning,
                stacklevel=2,
            )
        else:
            try:
                publish_graph_document(
                    graph_doc,
                    url=webhook_url,
                    auth_token=kg_publish_settings.auth_token,
                    timeout=kg_publish_settings.timeout_seconds,
                )
            except Exception as exc:  # pragma: no cover - network failures best-effort logged
                warnings.warn(
                    f"Knowledge graph publish failed: {exc}",
                    RuntimeWarning,
                    stacklevel=2,
                )

    report_markdown = generate_report_markdown(
        metadata=metadata,
        metrics=metrics_dict,
        calibration=calibration_df,
    )
    store.save_markdown(report_markdown, run_dir / "report.md")

    candidates_path = candidates_path
    trades_path = trades_path
    equity_path = equity_path
    metrics_path = metrics_path
    calibration_path = calibration_path if calibration_df.size else None

    return RunArtifacts(
        run_dir=run_dir,
        candidates_path=candidates_path,
        trades_path=trades_path,
        equity_path=equity_path,
        metrics_path=metrics_path,
        calibration_path=calibration_path,
        walk_forward_path=walk_forward_path,
        audit_path=audit_path,
        gate_breakdown_path=gate_breakdown_path,
        characterization_path=characterization_path,
        actionability_path=actionability_path,
        patterns_path=patterns_path,
        strategy_attempts_path=strategy_attempts_path,
        knowledge_graph_path=knowledge_graph_path,
        metadata_path=metadata_path,
        settings=settings,
        candidates=candidates_df,
        trades=trades_df,
        equity_curve=equity_curve,
        metrics=metrics_dict,
        gate_breakdown=gate_counts,
        characterizations=characterizations_df,
        actionability=actionability_df,
        patterns=patterns_df,
        strategy_attempts=attempts_df,
    )
