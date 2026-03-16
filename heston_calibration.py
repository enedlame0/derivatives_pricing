from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
from math import erf, exp, log, pi, sqrt
from typing import Iterable, Literal, Optional, Sequence

import numpy as np

from derivatives_pricing_enhanced import BlackScholes, HestonParams, MarketParams, VanillaOption

OptionType = Literal["call", "put"]


@dataclass(frozen=True)
class CalibrationInstrument:
    strike: float
    maturity: float
    option_type: OptionType
    market_price: float
    spot: float
    rate: float
    dividend: float = 0.0
    market_iv: Optional[float] = None
    volume: Optional[int] = None
    open_interest: Optional[int] = None
    bid: Optional[float] = None
    ask: Optional[float] = None

    @property
    def weight(self) -> float:
        liquidity = float((self.volume or 0) + (self.open_interest or 0))
        spread = None
        if self.bid is not None and self.ask is not None and self.ask >= self.bid >= 0.0:
            spread = self.ask - self.bid
        liquidity_boost = 1.0 + np.log1p(liquidity)
        spread_penalty = 1.0 / (1.0 + (spread or 0.0))
        return float(liquidity_boost * spread_penalty)


@dataclass(frozen=True)
class CalibrationResult:
    params: HestonParams
    objective_value: float
    rmse_price: float
    rmse_iv: Optional[float]
    n_instruments: int
    success: bool
    message: str


class ImpliedVolSolver:
    @staticmethod
    def _no_arbitrage_bounds(market: MarketParams, option: VanillaOption) -> tuple[float, float]:
        s, k, t = market.spot, option.strike, option.maturity
        disc_q = exp(-market.dividend * t)
        disc_r = exp(-market.rate * t)
        if option.option_type == "call":
            lower = max(0.0, s * disc_q - k * disc_r)
            upper = s * disc_q
        else:
            lower = max(0.0, k * disc_r - s * disc_q)
            upper = k * disc_r
        return lower, upper

    @staticmethod
    def from_price(
        price: float,
        market: MarketParams,
        option: VanillaOption,
        low: float = 1e-6,
        high: float = 5.0,
        tol: float = 1e-7,
        max_iter: int = 200,
    ) -> float:
        lower_bound, upper_bound = ImpliedVolSolver._no_arbitrage_bounds(market, option)
        if not (lower_bound - 1e-10 <= price <= upper_bound + 1e-10):
            raise ValueError(
                f"Option price {price:.6f} lies outside no-arbitrage bounds [{lower_bound:.6f}, {upper_bound:.6f}]."
            )

        lo, hi = low, high
        plo = BlackScholes.price(market, option, lo) - price
        phi = BlackScholes.price(market, option, hi) - price

        if abs(plo) < tol:
            return lo
        if abs(phi) < tol:
            return hi

        expand_count = 0
        while plo * phi > 0 and expand_count < 20:
            hi *= 1.5
            phi = BlackScholes.price(market, option, hi) - price
            expand_count += 1

        if plo * phi > 0:
            raise RuntimeError("Failed to bracket implied volatility.")

        for _ in range(max_iter):
            mid = 0.5 * (lo + hi)
            pmid = BlackScholes.price(market, option, mid) - price
            if abs(pmid) < tol:
                return mid
            if plo * pmid <= 0:
                hi, phi = mid, pmid
            else:
                lo, plo = mid, pmid
        return 0.5 * (lo + hi)


class HestonFourierPricer:
    @staticmethod
    def _cf(
        u: np.ndarray,
        market: MarketParams,
        maturity: float,
        params: HestonParams,
    ) -> np.ndarray:
        x = log(market.spot)
        kappa, theta, xi, rho, v0 = params.kappa, params.theta, params.xi, params.rho, params.v0

        if maturity <= 0:
            return np.exp(1j * u * x)

        if abs(xi) < 1e-6:
            sigma = sqrt(max(v0, 1e-12))
            mu = x + (market.rate - market.dividend - 0.5 * sigma * sigma) * maturity
            return np.exp(1j * u * mu - 0.5 * sigma * sigma * maturity * u * u)

        a = kappa * theta
        beta = kappa - rho * xi * 1j * u
        d = np.sqrt(beta * beta + xi * xi * (u * u + 1j * u))
        g = (beta - d) / (beta + d)
        exp_dt = np.exp(-d * maturity)
        C = (
            1j * u * (market.rate - market.dividend) * maturity
            + (a / (xi * xi)) * ((beta - d) * maturity - 2.0 * np.log((1.0 - g * exp_dt) / (1.0 - g)))
        )
        D = ((beta - d) / (xi * xi)) * ((1.0 - exp_dt) / (1.0 - g * exp_dt))
        return np.exp(C + D * v0 + 1j * u * x)

    @staticmethod
    def _probability(
        market: MarketParams,
        strike: float,
        maturity: float,
        params: HestonParams,
        j: int,
        integration_limit: float = 150.0,
        n_steps: int = 2500,
    ) -> float:
        phi = np.linspace(1e-6, integration_limit, n_steps)
        a = params.kappa * params.theta
        u = 0.5 if j == 1 else -0.5
        b = params.kappa - params.rho * params.xi if j == 1 else params.kappa

        if abs(params.xi) < 1e-6:
            sigma = sqrt(max(params.v0, 1e-12))
            opt = VanillaOption(strike=strike, maturity=maturity, option_type="call")
            d1, d2 = BlackScholes.d1_d2(market, opt, sigma)
            return BlackScholes._norm_cdf(d1 if j == 1 else d2)

        d = np.sqrt((params.rho * params.xi * 1j * phi - b) ** 2 - params.xi**2 * (2.0 * u * 1j * phi - phi**2))
        g = (b - params.rho * params.xi * 1j * phi + d) / (b - params.rho * params.xi * 1j * phi - d)
        exp_dt = np.exp(d * maturity)
        C = (
            1j * phi * (market.rate - market.dividend) * maturity
            + a / params.xi**2 * ((b - params.rho * params.xi * 1j * phi + d) * maturity - 2.0 * np.log((1.0 - g * exp_dt) / (1.0 - g)))
        )
        D = ((b - params.rho * params.xi * 1j * phi + d) / params.xi**2) * ((1.0 - exp_dt) / (1.0 - g * exp_dt))
        f = np.exp(C + D * params.v0 + 1j * phi * log(market.spot))
        integrand = np.real(np.exp(-1j * phi * log(strike)) * f / (1j * phi))
        return float(0.5 + np.trapezoid(integrand, phi) / pi)

    @classmethod
    def price(
        cls,
        market: MarketParams,
        option: VanillaOption,
        params: HestonParams,
        integration_limit: float = 150.0,
        n_steps: int = 2500,
    ) -> float:
        if option.maturity <= 0:
            return float(option.payoff(market.spot))

        p1 = cls._probability(market, option.strike, option.maturity, params, j=1, integration_limit=integration_limit, n_steps=n_steps)
        p2 = cls._probability(market, option.strike, option.maturity, params, j=2, integration_limit=integration_limit, n_steps=n_steps)
        call = market.spot * exp(-market.dividend * option.maturity) * p1 - option.strike * exp(-market.rate * option.maturity) * p2
        if option.option_type == "call":
            return float(call)
        parity = option.strike * exp(-market.rate * option.maturity) - market.spot * exp(-market.dividend * option.maturity)
        return float(call + parity)


class HestonCalibrator:
    @staticmethod
    def _default_bounds() -> list[tuple[float, float]]:
        return [
            (0.005, 0.50),   # v0
            (0.10, 12.00),   # kappa
            (0.005, 0.50),   # theta
            (0.01, 2.00),    # xi
            (-0.98, -0.01),  # rho
        ]

    @staticmethod
    def _vector_to_params(x: Sequence[float]) -> HestonParams:
        return HestonParams(v0=float(x[0]), kappa=float(x[1]), theta=float(x[2]), xi=float(x[3]), rho=float(x[4]))

    @staticmethod
    def _params_to_vector(params: HestonParams) -> np.ndarray:
        return np.array([params.v0, params.kappa, params.theta, params.xi, params.rho], dtype=float)

    @staticmethod
    def _objective(
        x: Sequence[float],
        instruments: Sequence[CalibrationInstrument],
        objective: Literal["price", "iv"],
        integration_limit: float,
        integration_steps: int,
        regularization: float,
    ) -> float:
        params = HestonCalibrator._vector_to_params(x)
        penalty = 0.0
        feller_gap = params.xi * params.xi - 2.0 * params.kappa * params.theta
        if feller_gap > 0:
            penalty += 50.0 * feller_gap * feller_gap

        residuals = []
        for inst in instruments:
            market = MarketParams(inst.spot, inst.rate, inst.dividend)
            option = VanillaOption(inst.strike, inst.maturity, inst.option_type, is_american=False)
            model_price = HestonFourierPricer.price(
                market,
                option,
                params,
                integration_limit=integration_limit,
                n_steps=integration_steps,
            )

            if objective == "iv" and inst.market_iv is not None:
                try:
                    model_iv = ImpliedVolSolver.from_price(model_price, market, option)
                    target = inst.market_iv
                    scale = max(target, 1e-4)
                    resid = (model_iv - target) / scale
                except Exception:
                    resid = 10.0
            else:
                scale = max(inst.market_price, 0.25)
                resid = (model_price - inst.market_price) / scale
            residuals.append(sqrt(inst.weight) * resid)

        x_arr = np.asarray(x, dtype=float)
        center = np.array([0.04, 2.0, 0.04, 0.5, -0.6])
        reg = regularization * float(np.sum((x_arr - center) ** 2))
        return float(np.mean(np.square(residuals)) + penalty + reg)

    @staticmethod
    def _compute_fit_metrics(
        params: HestonParams,
        instruments: Sequence[CalibrationInstrument],
        integration_limit: float,
        integration_steps: int,
    ) -> tuple[float, Optional[float]]:
        price_errs = []
        iv_errs = []
        for inst in instruments:
            market = MarketParams(inst.spot, inst.rate, inst.dividend)
            option = VanillaOption(inst.strike, inst.maturity, inst.option_type, is_american=False)
            model_price = HestonFourierPricer.price(
                market,
                option,
                params,
                integration_limit=integration_limit,
                n_steps=integration_steps,
            )
            price_errs.append(model_price - inst.market_price)
            if inst.market_iv is not None:
                try:
                    model_iv = ImpliedVolSolver.from_price(model_price, market, option)
                    iv_errs.append(model_iv - inst.market_iv)
                except Exception:
                    pass

        rmse_price = float(np.sqrt(np.mean(np.square(price_errs)))) if price_errs else float("nan")
        rmse_iv = float(np.sqrt(np.mean(np.square(iv_errs)))) if iv_errs else None
        return rmse_price, rmse_iv

    @classmethod
    def calibrate(
        cls,
        instruments: Sequence[CalibrationInstrument],
        objective: Literal["price", "iv"] = "iv",
        initial_guess: Optional[HestonParams] = None,
        bounds: Optional[Sequence[tuple[float, float]]] = None,
        n_starts: int = 8,
        random_seed: int = 42,
        maxiter: int = 250,
        integration_limit: float = 125.0,
        integration_steps: int = 1200,
        regularization: float = 1e-4,
    ) -> CalibrationResult:
        if not instruments:
            raise ValueError("Calibration requires at least one instrument.")

        bounds = list(bounds or cls._default_bounds())
        rng = np.random.default_rng(random_seed)
        start_points = []
        if initial_guess is not None:
            start_points.append(cls._params_to_vector(initial_guess))
        else:
            start_points.append(np.array([0.04, 2.0, 0.04, 0.50, -0.70], dtype=float))

        for _ in range(max(0, n_starts - len(start_points))):
            start_points.append(np.array([rng.uniform(lo, hi) for lo, hi in bounds], dtype=float))

        best_x = None
        best_fun = float("inf")
        best_message = "No optimization attempted."
        best_success = False

        try:
            from scipy.optimize import minimize
        except ImportError:
            minimize = None

        for x0 in start_points:
            x0 = np.clip(x0, [b[0] for b in bounds], [b[1] for b in bounds])
            if minimize is None:
                candidates = [x0] + [np.array([rng.uniform(lo, hi) for lo, hi in bounds]) for _ in range(maxiter)]
                for cand in candidates:
                    fun = cls._objective(cand, instruments, objective, integration_limit, integration_steps, regularization)
                    if fun < best_fun:
                        best_x, best_fun = cand.copy(), fun
                        best_message = "Random-search fallback completed."
                        best_success = True
                continue

            res = minimize(
                cls._objective,
                x0=x0,
                args=(instruments, objective, integration_limit, integration_steps, regularization),
                method="L-BFGS-B",
                bounds=bounds,
                options={"maxiter": maxiter},
            )
            if res.fun < best_fun:
                best_x = np.array(res.x, dtype=float)
                best_fun = float(res.fun)
                best_message = str(res.message)
                best_success = bool(res.success)

        if best_x is None:
            raise RuntimeError("Calibration failed to produce any candidate parameters.")

        params = cls._vector_to_params(best_x)
        rmse_price, rmse_iv = cls._compute_fit_metrics(params, instruments, integration_limit, integration_steps)
        return CalibrationResult(
            params=params,
            objective_value=best_fun,
            rmse_price=rmse_price,
            rmse_iv=rmse_iv,
            n_instruments=len(instruments),
            success=best_success,
            message=best_message,
        )


class OptionChainLoader:
    @staticmethod
    def _parse_expiry(expiry: str) -> date:
        return datetime.strptime(expiry, "%Y-%m-%d").date()

    @staticmethod
    def year_fraction(expiry: str, valuation_date: Optional[date] = None, basis: int = 365) -> float:
        valuation_date = valuation_date or date.today()
        expiry_date = OptionChainLoader._parse_expiry(expiry)
        return max((expiry_date - valuation_date).days / basis, 1.0 / basis)

    @staticmethod
    def fetch_chain(
        ticker: str,
        expiry: str,
        rate: float,
        option_type: OptionType = "call",
        valuation_date: Optional[date] = None,
        moneyness_range: tuple[float, float] = (0.8, 1.2),
        min_open_interest: int = 10,
        max_contracts: int = 15,
    ) -> list[CalibrationInstrument]:
        try:
            import yfinance as yf
        except ImportError as exc:
            raise ImportError("yfinance is required for live option chain loading. Install it with `pip install yfinance`.") from exc

        tk = yf.Ticker(ticker)
        spot_hist = tk.history(period="5d", auto_adjust=False)
        if spot_hist.empty:
            raise ValueError(f"No price history returned for ticker={ticker!r}.")
        spot = float(spot_hist["Close"].dropna().iloc[-1])
        dividend = float((tk.info or {}).get("dividendYield") or 0.0)
        maturity = OptionChainLoader.year_fraction(expiry, valuation_date=valuation_date)

        chain = tk.option_chain(expiry)
        table = chain.calls if option_type == "call" else chain.puts
        if table.empty:
            raise ValueError(f"No {option_type} chain returned for ticker={ticker!r} at expiry {expiry!r}.")

        lower_m, upper_m = moneyness_range
        table = table.copy()
        table = table[(table["strike"] >= lower_m * spot) & (table["strike"] <= upper_m * spot)]
        table = table[(table["bid"].fillna(0) > 0) | (table["ask"].fillna(0) > 0) | (table["lastPrice"].fillna(0) > 0)]
        if "openInterest" in table.columns:
            table = table[(table["openInterest"].fillna(0) >= min_open_interest)]

        table["distance_to_atm"] = (table["strike"] - spot).abs()
        table = table.sort_values(["distance_to_atm", "openInterest"], ascending=[True, False]).head(max_contracts)

        instruments: list[CalibrationInstrument] = []
        for _, row in table.iterrows():
            bid = float(row.get("bid", 0.0) or 0.0)
            ask = float(row.get("ask", 0.0) or 0.0)
            last = float(row.get("lastPrice", 0.0) or 0.0)
            market_price = 0.5 * (bid + ask) if bid > 0 and ask > 0 else last
            if market_price <= 0:
                continue
            iv = None if np.isnan(row.get("impliedVolatility", np.nan)) else float(row["impliedVolatility"])
            instruments.append(
                CalibrationInstrument(
                    strike=float(row["strike"]),
                    maturity=maturity,
                    option_type=option_type,
                    market_price=market_price,
                    market_iv=iv,
                    spot=spot,
                    rate=rate,
                    dividend=dividend,
                    volume=(None if np.isnan(row.get("volume", np.nan)) else int(row["volume"])),
                    open_interest=(None if np.isnan(row.get("openInterest", np.nan)) else int(row["openInterest"])),
                    bid=bid,
                    ask=ask,
                )
            )

        if not instruments:
            raise ValueError("No liquid contracts remained after filtering.")
        return instruments


def calibrate_heston_from_yfinance(
    ticker: str,
    expiries: Sequence[str],
    rate: float,
    option_type: OptionType = "call",
    valuation_date: Optional[date] = None,
    max_contracts_per_expiry: int = 10,
    objective: Literal["price", "iv"] = "iv",
    initial_guess: Optional[HestonParams] = None,
    n_starts: int = 8,
    maxiter: int = 250,
) -> tuple[CalibrationResult, list[CalibrationInstrument]]:
    instruments: list[CalibrationInstrument] = []
    for expiry in expiries:
        instruments.extend(
            OptionChainLoader.fetch_chain(
                ticker=ticker,
                expiry=expiry,
                rate=rate,
                option_type=option_type,
                valuation_date=valuation_date,
                max_contracts=max_contracts_per_expiry,
            )
        )
    result = HestonCalibrator.calibrate(
        instruments,
        objective=objective,
        initial_guess=initial_guess,
        n_starts=n_starts,
        maxiter=maxiter,
    )
    return result, instruments


if __name__ == "__main__":
    # Example: adjust ticker/expiries/rate locally once yfinance is installed.
    example_ticker = "SPY"
    example_expiries = ["2026-06-19", "2026-09-18"]
    flat_rate = 0.04

    print("Loading option chains and calibrating Heston parameters...")
    result, instruments = calibrate_heston_from_yfinance(
        ticker=example_ticker,
        expiries=example_expiries,
        rate=flat_rate,
        option_type="call",
        max_contracts_per_expiry=8,
        objective="iv",
        initial_guess=HestonParams(v0=0.04, kappa=2.0, theta=0.04, xi=0.6, rho=-0.7),
        n_starts=6,
        maxiter=150,
    )

    print(f"Calibrated on {result.n_instruments} contracts")
    print("Params:", result.params)
    print(f"Objective: {result.objective_value:.6f}")
    print(f"RMSE price: {result.rmse_price:.6f}")
    print(f"RMSE iv: {result.rmse_iv:.6f}" if result.rmse_iv is not None else "RMSE iv: n/a")
    print(f"Success: {result.success} | Message: {result.message}")
