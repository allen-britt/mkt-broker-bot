"""Reporting helpers."""

from __future__ import annotations

from typing import Dict, Optional

import pandas as pd


def _metrics_section(metrics: Dict[str, float]) -> str:
    if not metrics:
        return "## Performance Metrics\n\nNo executed trades."
    lines = ["## Performance Metrics", ""]
    for key, value in metrics.items():
        lines.append(f"- **{key.replace('_', ' ').title()}**: {value:.4f}")
    lines.append("")
    return "\n".join(lines)


def _calibration_section(calibration: Optional[pd.DataFrame]) -> str:
    if calibration is None or calibration.empty:
        return "## Calibration\n\nNo calibration data available."
    lines = ["## Calibration", ""]
    lines.append("| Score Bin | Count | Win Rate | Avg Score | Avg Return |")
    lines.append("| --- | ---: | ---: | ---: | ---: |")
    for _, row in calibration.iterrows():
        lines.append(
            "| {bin} | {count} | {win:.2%} | {score:.3f} | {ret:.3%} |".format(
                bin=row["score_bin"],
                count=int(row["count"]),
                win=float(row["win_rate"]),
                score=float(row["avg_score"]),
                ret=float(row["avg_return"]),
            )
        )
    lines.append("")
    return "\n".join(lines)


def generate_report_markdown(
    metadata: Dict[str, object],
    metrics: Dict[str, float],
    calibration: Optional[pd.DataFrame],
) -> str:
    lines = ["# mkt-broker-bot Run Report", ""]

    lines.append("## Run Metadata")
    lines.append("")
    for key, value in metadata.items():
        lines.append(f"- **{key.replace('_', ' ').title()}**: {value}")
    lines.append("")

    lines.append(_metrics_section(metrics))
    lines.append("")
    lines.append(_calibration_section(calibration))

    return "\n".join(lines)
