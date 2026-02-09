"""Command-line interface for mkt-broker-bot."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from .pipeline.run import RunOptions, run_pipeline


def _command_run(args: argparse.Namespace) -> None:
    options = RunOptions(
        start=args.start,
        end=args.end,
        config_path=args.config,
        force_refresh=args.force_refresh,
    )
    artifacts = run_pipeline(options)

    print("Run completed. Artifacts saved to:")
    print(f"  {artifacts.run_dir}")
    print("Summary metrics:")
    if artifacts.metrics:
        for key, value in artifacts.metrics.items():
            print(f"  {key}: {value:.4f}")
    else:
        print("  No executed trades in this run.")


def _command_dashboard(args: argparse.Namespace) -> None:
    root = Path(__file__).resolve().parents[1]
    dashboard_path = root / "dashboard" / "app.py"
    if not dashboard_path.exists():
        raise FileNotFoundError(f"Dashboard app not found at {dashboard_path}")

    env = os.environ.copy()
    if args.run_dir:
        env["MKT_BROKER_BOT_RUN_DIR"] = str(Path(args.run_dir).resolve())
    cmd = [sys.executable, "-m", "streamlit", "run", str(dashboard_path)]
    print("Launching Streamlit dashboard...")
    subprocess.run(cmd, check=True, env=env)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="mkt-broker-bot CLI")
    subparsers = parser.add_subparsers(dest="command")

    run_parser = subparsers.add_parser("run", help="Execute full validation pipeline")
    run_parser.add_argument("--start", type=str, default=None, help="Override start date (YYYY-MM-DD)")
    run_parser.add_argument("--end", type=str, default=None, help="Override end date (YYYY-MM-DD)")
    run_parser.add_argument("--config", type=str, default=None, help="Path to settings.yaml")
    run_parser.add_argument("--force-refresh", action="store_true", help="Force re-download of OHLCV data")
    run_parser.set_defaults(func=_command_run)

    dash_parser = subparsers.add_parser("dashboard", help="Launch Streamlit dashboard")
    dash_parser.add_argument("--run-dir", type=str, default=None, help="Run directory to load initially")
    dash_parser.set_defaults(func=_command_dashboard)

    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)

    if not hasattr(args, "func"):
        parser.print_help()
        return

    try:
        args.func(args)
    except Exception as exc:  # pragma: no cover - CLI surface
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
