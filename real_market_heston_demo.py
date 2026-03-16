from __future__ import annotations

import argparse
import csv
import json
from dataclasses import asdict
from pathlib import Path
from typing import Iterable, Sequence

import matplotlib.pyplot as plt
import numpy as np

from derivatives_pricing_enhanced import HestonParams, MarketParams, VanillaOption
from heston_calibration import (
    CalibrationInstrument,
    CalibrationResult,
    HestonCalibrator,
    HestonFourierPricer,
    ImpliedVolSolver,
    OptionChainLoader,
)


def discover_expiries(
    ticker: str,
    count: int = 3,
    min_days: int = 14,
    max_days: int | None = 365,
) -> list[str]:
    """Fetch and filter available expiries from yfinance."""
    try:
        import yfinance as yf
    except ImportError as exc:
        raise ImportError("yfinance is required to discover expiries. Install it with `pip install yfinance`.") from exc

    tk = yf.Ticker(ticker)
    raw_expiries = list(getattr(tk, "options", []) or [])
    if not raw_expiries:
        raise ValueError(f"No listed option expiries found for ticker={ticker!r}.")

    today = np.datetime64("today", "D")
    selected: list[str] = []
    for expiry in raw_expiries:
        expiry_dt = np.datetime64(expiry, "D")
        days = int((expiry_dt - today).astype(int))
        if days < min_days:
            continue
        if max_days is not None and days > max_days:
            continue
        selected.append(expiry)
        if len(selected) >= count:
            break

    if not selected:
        raise ValueError(
            f"No expiries matched min_days={min_days} and max_days={max_days} for ticker={ticker!r}."
        )
    return selected


def gather_instruments(
    ticker: str,
    expiries: Sequence[str],
    rate: float,
    option_type: str = "call",
    max_contracts_per_expiry: int = 12,
    moneyness_range: tuple[float, float] = (0.85, 1.15),
    min_open_interest: int = 25,
) -> list[CalibrationInstrument]:
    instruments: list[CalibrationInstrument] = []
    for expiry in expiries:
        expiry_instruments = OptionChainLoader.fetch_chain(
            ticker=ticker,
            expiry=expiry,
            rate=rate,
            option_type=option_type,
            max_contracts=max_contracts_per_expiry,
            moneyness_range=moneyness_range,
            min_open_interest=min_open_interest,
        )
        instruments.extend(expiry_instruments)

    if not instruments:
        raise ValueError("No calibration instruments were gathered after filtering.")

    completed: list[CalibrationInstrument] = []
    for inst in instruments:
        market_iv = inst.market_iv
        if market_iv is None:
            market = MarketParams(inst.spot, inst.rate, inst.dividend)
            option = VanillaOption(inst.strike, inst.maturity, inst.option_type)
            try:
                market_iv = ImpliedVolSolver.from_price(inst.market_price, market, option)
            except Exception:
                market_iv = None

        completed.append(
            CalibrationInstrument(
                strike=inst.strike,
                maturity=inst.maturity,
                option_type=inst.option_type,
                market_price=inst.market_price,
                market_iv=market_iv,
                spot=inst.spot,
                rate=inst.rate,
                dividend=inst.dividend,
                volume=inst.volume,
                open_interest=inst.open_interest,
                bid=inst.bid,
                ask=inst.ask,
            )
        )
    return completed


def build_fit_rows(
    instruments: Sequence[CalibrationInstrument],
    params: HestonParams,
    integration_limit: float = 100.0,
    integration_steps: int = 800,
) -> list[dict[str, float | str | None]]:
    rows: list[dict[str, float | str | None]] = []
    for inst in instruments:
        market = MarketParams(inst.spot, inst.rate, inst.dividend)
        option = VanillaOption(inst.strike, inst.maturity, inst.option_type)
        model_price = HestonFourierPricer.price(
            market,
            option,
            params,
            integration_limit=integration_limit,
            n_steps=integration_steps,
        )
        try:
            model_iv = ImpliedVolSolver.from_price(model_price, market, option)
        except Exception:
            model_iv = None

        rows.append(
            {
                "maturity": inst.maturity,
                "strike": inst.strike,
                "option_type": inst.option_type,
                "spot": inst.spot,
                "rate": inst.rate,
                "dividend": inst.dividend,
                "market_price": inst.market_price,
                "model_price": model_price,
                "price_error": model_price - inst.market_price,
                "market_iv": inst.market_iv,
                "model_iv": model_iv,
                "iv_error": (None if inst.market_iv is None or model_iv is None else model_iv - inst.market_iv),
                "volume": inst.volume,
                "open_interest": inst.open_interest,
                "bid": inst.bid,
                "ask": inst.ask,
            }
        )
    return rows


def save_rows_csv(rows: Sequence[dict[str, float | str | None]], filepath: Path) -> None:
    filepath.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise ValueError("Cannot save an empty fit table.")
    fieldnames = list(rows[0].keys())
    with filepath.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def save_summary_json(
    ticker: str,
    expiries: Sequence[str],
    result: CalibrationResult,
    rows: Sequence[dict[str, float | str | None]],
    filepath: Path,
) -> None:
    price_errors = np.array([float(r["price_error"]) for r in rows], dtype=float)
    iv_errors = np.array([float(r["iv_error"]) for r in rows if r["iv_error"] is not None], dtype=float)
    summary = {
        "ticker": ticker,
        "expiries": list(expiries),
        "n_contracts": len(rows),
        "params": asdict(result.params),
        "objective_value": result.objective_value,
        "rmse_price": result.rmse_price,
        "rmse_iv": result.rmse_iv,
        "success": result.success,
        "message": result.message,
        "mae_price": float(np.mean(np.abs(price_errors))) if len(price_errors) else None,
        "max_abs_price_error": float(np.max(np.abs(price_errors))) if len(price_errors) else None,
        "mae_iv": float(np.mean(np.abs(iv_errors))) if len(iv_errors) else None,
        "max_abs_iv_error": float(np.max(np.abs(iv_errors))) if len(iv_errors) else None,
    }
    filepath.parent.mkdir(parents=True, exist_ok=True)
    with filepath.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)


def _group_rows_by_maturity(rows: Sequence[dict[str, float | str | None]]) -> list[tuple[float, list[dict[str, float | str | None]]]]:
    maturities = sorted({float(r["maturity"]) for r in rows})
    grouped: list[tuple[float, list[dict[str, float | str | None]]]] = []
    for maturity in maturities:
        subset = [r for r in rows if abs(float(r["maturity"]) - maturity) < 1e-12]
        subset.sort(key=lambda r: float(r["strike"]))
        grouped.append((maturity, subset))
    return grouped


def plot_iv_smiles(
    rows: Sequence[dict[str, float | str | None]],
    ticker: str,
    output_dir: Path,
) -> list[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    saved_paths: list[Path] = []

    for maturity, subset in _group_rows_by_maturity(rows):
        x = np.array([float(r["strike"]) for r in subset], dtype=float)
        market_iv = np.array([
            np.nan if r["market_iv"] is None else float(r["market_iv"]) for r in subset
        ], dtype=float)
        model_iv = np.array([
            np.nan if r["model_iv"] is None else float(r["model_iv"]) for r in subset
        ], dtype=float)

        plt.figure(figsize=(8, 5))
        plt.plot(x, market_iv, marker="o", linestyle="-", label="Market IV")
        plt.plot(x, model_iv, marker="s", linestyle="--", label="Heston fitted IV")
        plt.xlabel("Strike")
        plt.ylabel("Implied volatility")
        plt.title(f"{ticker} Heston fit | maturity={maturity:.3f} years")
        plt.grid(True, alpha=0.3)
        plt.legend()
        plt.tight_layout()

        maturity_tag = f"{maturity:.3f}".replace(".", "p")
        path = output_dir / f"{ticker.lower()}_iv_smile_{maturity_tag}y.png"
        plt.savefig(path, dpi=160)
        plt.close()
        saved_paths.append(path)

    return saved_paths


def plot_iv_residuals(
    rows: Sequence[dict[str, float | str | None]],
    ticker: str,
    output_dir: Path,
) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    x = np.array([float(r["strike"]) for r in rows if r["iv_error"] is not None], dtype=float)
    y = np.array([float(r["iv_error"]) for r in rows if r["iv_error"] is not None], dtype=float)

    plt.figure(figsize=(8, 5))
    plt.axhline(0.0, linestyle="--")
    plt.scatter(x, y)
    plt.xlabel("Strike")
    plt.ylabel("Model IV - Market IV")
    plt.title(f"{ticker} Heston IV residuals")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    path = output_dir / f"{ticker.lower()}_iv_residuals.png"
    plt.savefig(path, dpi=160)
    plt.close()
    return path


def run_real_market_demo(
    ticker: str,
    rate: float,
    expiries: Sequence[str] | None = None,
    auto_expiry_count: int = 3,
    option_type: str = "call",
    objective: str = "iv",
    max_contracts_per_expiry: int = 12,
    integration_limit: float = 90.0,
    integration_steps: int = 500,
    n_starts: int = 5,
    maxiter: int = 120,
    output_dir: str = "heston_market_report",
) -> dict[str, object]:
    if expiries is None or len(expiries) == 0:
        expiries = discover_expiries(ticker, count=auto_expiry_count)

    instruments = gather_instruments(
        ticker=ticker,
        expiries=expiries,
        rate=rate,
        option_type=option_type,
        max_contracts_per_expiry=max_contracts_per_expiry,
    )

    result = HestonCalibrator.calibrate(
        instruments,
        objective=objective,
        initial_guess=HestonParams(v0=0.04, kappa=2.0, theta=0.04, xi=0.5, rho=-0.7),
        n_starts=n_starts,
        maxiter=maxiter,
        integration_limit=integration_limit,
        integration_steps=integration_steps,
    )

    rows = build_fit_rows(
        instruments,
        result.params,
        integration_limit=integration_limit,
        integration_steps=integration_steps,
    )

    out = Path(output_dir)
    csv_path = out / f"{ticker.lower()}_fit_table.csv"
    json_path = out / f"{ticker.lower()}_summary.json"
    save_rows_csv(rows, csv_path)
    save_summary_json(ticker, expiries, result, rows, json_path)
    smile_paths = plot_iv_smiles(rows, ticker, out)
    residual_path = plot_iv_residuals(rows, ticker, out)

    return {
        "ticker": ticker,
        "expiries": list(expiries),
        "result": result,
        "rows": rows,
        "csv_path": csv_path,
        "json_path": json_path,
        "smile_paths": smile_paths,
        "residual_path": residual_path,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Calibrate Heston to a live option chain and save IV fit plots.")
    parser.add_argument("--ticker", type=str, default="SPY", help="Underlying ticker symbol, e.g. SPY or AAPL.")
    parser.add_argument("--rate", type=float, default=0.04, help="Flat continuously-compounded risk-free rate.")
    parser.add_argument(
        "--expiries",
        type=str,
        nargs="*",
        default=None,
        help="Optional explicit expiries like 2026-06-19 2026-09-18. If omitted, nearest liquid expiries are auto-selected.",
    )
    parser.add_argument("--auto-expiry-count", type=int, default=3, help="How many expiries to auto-select when none are given.")
    parser.add_argument("--option-type", type=str, choices=["call", "put"], default="call")
    parser.add_argument("--objective", type=str, choices=["price", "iv"], default="iv")
    parser.add_argument("--max-contracts", type=int, default=12, help="Max contracts per expiry after filtering.")
    parser.add_argument("--integration-limit", type=float, default=90.0)
    parser.add_argument("--integration-steps", type=int, default=500)
    parser.add_argument("--n-starts", type=int, default=5)
    parser.add_argument("--maxiter", type=int, default=120)
    parser.add_argument("--output-dir", type=str, default="heston_market_report")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    report = run_real_market_demo(
        ticker=args.ticker,
        rate=args.rate,
        expiries=args.expiries,
        auto_expiry_count=args.auto_expiry_count,
        option_type=args.option_type,
        objective=args.objective,
        max_contracts_per_expiry=args.max_contracts,
        integration_limit=args.integration_limit,
        integration_steps=args.integration_steps,
        n_starts=args.n_starts,
        maxiter=args.maxiter,
        output_dir=args.output_dir,
    )

    result: CalibrationResult = report["result"]  # type: ignore[assignment]
    print(f"Ticker: {report['ticker']}")
    print(f"Expiries: {', '.join(report['expiries'])}")
    print(f"Contracts used: {len(report['rows'])}")
    print(f"Params: {result.params}")
    print(f"RMSE price: {result.rmse_price:.6f}")
    print(f"RMSE iv: {result.rmse_iv:.6f}" if result.rmse_iv is not None else "RMSE iv: n/a")
    print(f"Summary JSON: {report['json_path']}")
    print(f"Fit table CSV: {report['csv_path']}")
    print("Smile plots:")
    for path in report["smile_paths"]:
        print(f"  - {path}")
    print(f"Residual plot: {report['residual_path']}")


if __name__ == "__main__":
    main()
