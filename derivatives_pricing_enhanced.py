from __future__ import annotations

from dataclasses import dataclass
from math import erf, exp, log, sqrt
from typing import Callable, Literal, Optional

import numpy as np

OptionType = Literal["call", "put"]


@dataclass(frozen=True)
class VanillaOption:
    strike: float
    maturity: float
    option_type: OptionType = "call"
    is_american: bool = False

    def payoff(self, spot: np.ndarray | float) -> np.ndarray:
        arr = np.asarray(spot, dtype=float)
        if self.option_type == "call":
            return np.maximum(arr - self.strike, 0.0)
        return np.maximum(self.strike - arr, 0.0)


@dataclass(frozen=True)
class MarketParams:
    spot: float
    rate: float
    dividend: float = 0.0


@dataclass(frozen=True)
class MonteCarloConfig:
    n_paths: int = 50_000
    n_steps: int = 100
    seed: Optional[int] = 42
    antithetic: bool = True


@dataclass(frozen=True)
class HestonParams:
    v0: float
    kappa: float
    theta: float
    xi: float
    rho: float


@dataclass(frozen=True)
class JumpParams:
    intensity: float
    mu_j: float
    sigma_j: float

    @property
    def compensator(self) -> float:
        return float(np.exp(self.mu_j + 0.5 * self.sigma_j**2) - 1.0)


@dataclass(frozen=True)
class MarketOptionQuote:
    ticker: str
    expiry: str
    strike: float
    option_type: OptionType
    spot: float
    bid: float
    ask: float
    last_price: float
    implied_vol: Optional[float]
    volume: Optional[int]
    open_interest: Optional[int]
    dividend_yield: float

    @property
    def mid(self) -> float:
        if self.bid > 0 and self.ask > 0:
            return 0.5 * (self.bid + self.ask)
        return self.last_price


class MarketDataAdapter:
    """Simple live-data bridge using yfinance.

    This lets you connect the project to actual listed options without forcing
    the core pricing engine to depend on an external API during tests.
    """

    @staticmethod
    def fetch_option_quote(
        ticker: str,
        expiry: str,
        strike: float,
        option_type: OptionType = "call",
    ) -> MarketOptionQuote:
        try:
            import yfinance as yf
        except ImportError as exc:
            raise ImportError(
                "yfinance is required for live data. Install it with `pip install yfinance`."
            ) from exc

        tk = yf.Ticker(ticker)
        spot_hist = tk.history(period="5d", auto_adjust=False)
        if spot_hist.empty:
            raise ValueError(f"No price history returned for ticker={ticker!r}.")

        spot = float(spot_hist["Close"].dropna().iloc[-1])
        dividend_yield = float((tk.info or {}).get("dividendYield") or 0.0)

        chain = tk.option_chain(expiry)
        table = chain.calls if option_type == "call" else chain.puts
        if table.empty:
            raise ValueError(f"No {option_type} chain returned for {ticker} {expiry}.")

        idx = (table["strike"] - strike).abs().idxmin()
        row = table.loc[idx]

        return MarketOptionQuote(
            ticker=ticker,
            expiry=expiry,
            strike=float(row["strike"]),
            option_type=option_type,
            spot=spot,
            bid=float(row.get("bid", 0.0) or 0.0),
            ask=float(row.get("ask", 0.0) or 0.0),
            last_price=float(row.get("lastPrice", 0.0) or 0.0),
            implied_vol=(None if np.isnan(row.get("impliedVolatility", np.nan)) else float(row["impliedVolatility"])),
            volume=(None if np.isnan(row.get("volume", np.nan)) else int(row["volume"])),
            open_interest=(None if np.isnan(row.get("openInterest", np.nan)) else int(row["openInterest"])),
            dividend_yield=dividend_yield,
        )

    @staticmethod
    def estimate_realized_volatility(ticker: str, lookback: str = "1y", trading_days: int = 252) -> float:
        try:
            import yfinance as yf
        except ImportError as exc:
            raise ImportError(
                "yfinance is required for live data. Install it with `pip install yfinance`."
            ) from exc

        hist = yf.Ticker(ticker).history(period=lookback, auto_adjust=True)
        closes = hist["Close"].dropna()
        if len(closes) < 3:
            raise ValueError(f"Not enough price history to estimate realized volatility for {ticker!r}.")
        log_returns = np.log(closes / closes.shift(1)).dropna()
        return float(log_returns.std(ddof=1) * np.sqrt(trading_days))


class BlackScholes:
    @staticmethod
    def _norm_cdf(x: float) -> float:
        return 0.5 * (1.0 + erf(x / sqrt(2.0)))

    @staticmethod
    def _norm_pdf(x: float) -> float:
        return exp(-0.5 * x * x) / sqrt(2.0 * np.pi)

    @classmethod
    def d1_d2(cls, market: MarketParams, option: VanillaOption, sigma: float) -> tuple[float, float]:
        if option.maturity <= 0:
            raise ValueError("Option maturity must be positive.")
        if sigma <= 0:
            raise ValueError("Volatility must be positive.")
        s, k, t = market.spot, option.strike, option.maturity
        b = market.rate - market.dividend
        d1 = (log(s / k) + (b + 0.5 * sigma * sigma) * t) / (sigma * sqrt(t))
        d2 = d1 - sigma * sqrt(t)
        return d1, d2

    @classmethod
    def price(cls, market: MarketParams, option: VanillaOption, sigma: float) -> float:
        d1, d2 = cls.d1_d2(market, option, sigma)
        s, k, t = market.spot, option.strike, option.maturity
        r, q = market.rate, market.dividend
        disc_q = exp(-q * t)
        disc_r = exp(-r * t)
        if option.option_type == "call":
            return s * disc_q * cls._norm_cdf(d1) - k * disc_r * cls._norm_cdf(d2)
        return k * disc_r * cls._norm_cdf(-d2) - s * disc_q * cls._norm_cdf(-d1)

    @classmethod
    def greeks(cls, market: MarketParams, option: VanillaOption, sigma: float) -> dict[str, float]:
        d1, d2 = cls.d1_d2(market, option, sigma)
        s, k, t = market.spot, option.strike, option.maturity
        r, q = market.rate, market.dividend
        disc_q = exp(-q * t)
        disc_r = exp(-r * t)
        pdf = cls._norm_pdf(d1)

        if option.option_type == "call":
            delta = disc_q * cls._norm_cdf(d1)
            theta = (
                -(s * disc_q * pdf * sigma) / (2.0 * sqrt(t))
                - r * k * disc_r * cls._norm_cdf(d2)
                + q * s * disc_q * cls._norm_cdf(d1)
            )
            rho = k * t * disc_r * cls._norm_cdf(d2)
        else:
            delta = disc_q * (cls._norm_cdf(d1) - 1.0)
            theta = (
                -(s * disc_q * pdf * sigma) / (2.0 * sqrt(t))
                + r * k * disc_r * cls._norm_cdf(-d2)
                - q * s * disc_q * cls._norm_cdf(-d1)
            )
            rho = -k * t * disc_r * cls._norm_cdf(-d2)

        gamma = disc_q * pdf / (s * sigma * sqrt(t))
        vega = s * disc_q * pdf * sqrt(t)

        return {
            "price": cls.price(market, option, sigma),
            "delta": delta,
            "gamma": gamma,
            "vega": vega,
            "theta": theta,
            "rho": rho,
        }


class TreePricer:
    @staticmethod
    def price_crr(market: MarketParams, option: VanillaOption, sigma: float, n_steps: int = 500) -> float:
        dt = option.maturity / n_steps
        u = exp(sigma * sqrt(dt))
        d = 1.0 / u
        disc = exp(-market.rate * dt)
        growth = exp((market.rate - market.dividend) * dt)
        p = (growth - d) / (u - d)
        if not (0.0 < p < 1.0):
            raise ValueError("Risk-neutral probability outside (0,1). Increase steps or inspect inputs.")

        spots = np.array([market.spot * (u ** j) * (d ** (n_steps - j)) for j in range(n_steps + 1)], dtype=float)
        values = option.payoff(spots)

        for step in range(n_steps - 1, -1, -1):
            spots = spots[:-1] / d
            continuation = disc * (p * values[1:] + (1.0 - p) * values[:-1])
            if option.is_american:
                exercise = option.payoff(spots)
                values = np.maximum(exercise, continuation)
            else:
                values = continuation

        return float(values[0])


class PathSimulator:
    @staticmethod
    def _draw_normals(n_paths: int, n_steps: int, seed: Optional[int], antithetic: bool = True) -> np.ndarray:
        rng = np.random.default_rng(seed)
        if antithetic:
            half = n_paths // 2
            z = rng.standard_normal((half, n_steps))
            z = np.vstack([z, -z])
            if z.shape[0] < n_paths:
                z = np.vstack([z, rng.standard_normal((1, n_steps))])
            return z[:n_paths]
        return rng.standard_normal((n_paths, n_steps))

    @classmethod
    def simulate_gbm_paths(
        cls,
        market: MarketParams,
        option: VanillaOption,
        config: MonteCarloConfig,
        sigma: float,
        normals: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        dt = option.maturity / config.n_steps
        drift = (market.rate - market.dividend - 0.5 * sigma**2) * dt
        diffusion = sigma * sqrt(dt)

        shocks = normals if normals is not None else cls._draw_normals(config.n_paths, config.n_steps, config.seed, config.antithetic)
        if shocks.shape != (config.n_paths, config.n_steps):
            raise ValueError("Provided normals do not match (n_paths, n_steps).")

        log_returns = drift + diffusion * shocks
        log_paths = np.zeros((config.n_paths, config.n_steps + 1), dtype=float)
        log_paths[:, 0] = log(market.spot)
        log_paths[:, 1:] = log(market.spot) + np.cumsum(log_returns, axis=1)
        return np.exp(log_paths)

    @staticmethod
    def simulate_heston_paths(
        market: MarketParams,
        option: VanillaOption,
        config: MonteCarloConfig,
        params: HestonParams,
    ) -> tuple[np.ndarray, np.ndarray]:
        rng = np.random.default_rng(config.seed)
        dt = option.maturity / config.n_steps
        sqrt_dt = sqrt(dt)

        spots = np.empty((config.n_paths, config.n_steps + 1))
        vars_ = np.empty((config.n_paths, config.n_steps + 1))
        spots[:, 0] = market.spot
        vars_[:, 0] = params.v0

        z1 = PathSimulator._draw_normals(config.n_paths, config.n_steps, config.seed, config.antithetic)
        z2 = rng.standard_normal((config.n_paths, config.n_steps))
        w1 = z1
        w2 = params.rho * z1 + sqrt(max(1.0 - params.rho**2, 0.0)) * z2

        for t in range(config.n_steps):
            v_t = np.maximum(vars_[:, t], 0.0)
            sqrt_v_t = np.sqrt(v_t)
            vars_[:, t + 1] = np.maximum(
                vars_[:, t] + params.kappa * (params.theta - v_t) * dt + params.xi * sqrt_v_t * sqrt_dt * w2[:, t],
                0.0,
            )
            drift = (market.rate - market.dividend - 0.5 * v_t) * dt
            diffusion = sqrt_v_t * sqrt_dt * w1[:, t]
            spots[:, t + 1] = spots[:, t] * np.exp(drift + diffusion)

        return spots, vars_

    @staticmethod
    def simulate_svj_paths(
        market: MarketParams,
        option: VanillaOption,
        config: MonteCarloConfig,
        heston: HestonParams,
        jumps: JumpParams,
    ) -> tuple[np.ndarray, np.ndarray]:
        rng = np.random.default_rng(config.seed)
        dt = option.maturity / config.n_steps
        sqrt_dt = sqrt(dt)

        spots = np.empty((config.n_paths, config.n_steps + 1))
        vars_ = np.empty((config.n_paths, config.n_steps + 1))
        spots[:, 0] = market.spot
        vars_[:, 0] = heston.v0

        z1 = PathSimulator._draw_normals(config.n_paths, config.n_steps, config.seed, config.antithetic)
        z2 = rng.standard_normal((config.n_paths, config.n_steps))
        w1 = z1
        w2 = heston.rho * z1 + sqrt(max(1.0 - heston.rho**2, 0.0)) * z2

        drift_adjust = market.rate - market.dividend - jumps.intensity * jumps.compensator

        for t in range(config.n_steps):
            v_t = np.maximum(vars_[:, t], 0.0)
            sqrt_v_t = np.sqrt(v_t)
            vars_[:, t + 1] = np.maximum(
                vars_[:, t] + heston.kappa * (heston.theta - v_t) * dt + heston.xi * sqrt_v_t * sqrt_dt * w2[:, t],
                0.0,
            )

            jump_counts = rng.poisson(jumps.intensity * dt, size=config.n_paths)
            jump_sizes = np.where(
                jump_counts > 0,
                rng.normal(loc=jump_counts * jumps.mu_j, scale=np.sqrt(jump_counts) * jumps.sigma_j),
                0.0,
            )

            drift = (drift_adjust - 0.5 * v_t) * dt
            diffusion = sqrt_v_t * sqrt_dt * w1[:, t]
            spots[:, t + 1] = spots[:, t] * np.exp(drift + diffusion + jump_sizes)

        return spots, vars_


class MonteCarloPricer:
    @staticmethod
    def price_european_from_terminal(
        terminal_spots: np.ndarray,
        option: VanillaOption,
        rate: float,
        maturity: float,
    ) -> float:
        payoff = option.payoff(terminal_spots)
        return float(exp(-rate * maturity) * np.mean(payoff))

    @staticmethod
    def price_european_gbm(
        market: MarketParams,
        option: VanillaOption,
        sigma: float,
        config: MonteCarloConfig,
    ) -> float:
        paths = PathSimulator.simulate_gbm_paths(market, option, config, sigma)
        return MonteCarloPricer.price_european_from_terminal(paths[:, -1], option, market.rate, option.maturity)

    @staticmethod
    def price_european_heston(
        market: MarketParams,
        option: VanillaOption,
        params: HestonParams,
        config: MonteCarloConfig,
    ) -> float:
        paths, _ = PathSimulator.simulate_heston_paths(market, option, config, params)
        return MonteCarloPricer.price_european_from_terminal(paths[:, -1], option, market.rate, option.maturity)

    @staticmethod
    def price_european_svj(
        market: MarketParams,
        option: VanillaOption,
        heston: HestonParams,
        jumps: JumpParams,
        config: MonteCarloConfig,
    ) -> float:
        paths, _ = PathSimulator.simulate_svj_paths(market, option, config, heston, jumps)
        return MonteCarloPricer.price_european_from_terminal(paths[:, -1], option, market.rate, option.maturity)

    @staticmethod
    def finite_difference_greeks_gbm(
        market: MarketParams,
        option: VanillaOption,
        sigma: float,
        config: MonteCarloConfig,
        spot_bump: float = 0.5,
        vol_bump: float = 0.01,
        rate_bump: float = 0.0005,
        time_bump: float = 1.0 / 365.0,
    ) -> dict[str, float]:
        normals = PathSimulator._draw_normals(config.n_paths, config.n_steps, config.seed, config.antithetic)

        def mc_price(mkt: MarketParams, opt: VanillaOption, vol: float) -> float:
            paths = PathSimulator.simulate_gbm_paths(mkt, opt, config, vol, normals=normals)
            return MonteCarloPricer.price_european_from_terminal(paths[:, -1], opt, mkt.rate, opt.maturity)

        base = mc_price(market, option, sigma)

        up_market = MarketParams(spot=market.spot + spot_bump, rate=market.rate, dividend=market.dividend)
        down_market = MarketParams(spot=market.spot - spot_bump, rate=market.rate, dividend=market.dividend)
        p_up = mc_price(up_market, option, sigma)
        p_down = mc_price(down_market, option, sigma)
        delta = (p_up - p_down) / (2.0 * spot_bump)
        gamma = (p_up - 2.0 * base + p_down) / (spot_bump * spot_bump)

        v_up = mc_price(market, option, sigma + vol_bump)
        v_down = mc_price(market, option, max(sigma - vol_bump, 1e-8))
        vega = (v_up - v_down) / (2.0 * vol_bump)

        r_up = mc_price(MarketParams(market.spot, market.rate + rate_bump, market.dividend), option, sigma)
        r_down = mc_price(MarketParams(market.spot, market.rate - rate_bump, market.dividend), option, sigma)
        rho = (r_up - r_down) / (2.0 * rate_bump)

        shorter_t = max(option.maturity - time_bump, 1e-5)
        shorter = VanillaOption(option.strike, shorter_t, option.option_type, option.is_american)
        longer = VanillaOption(option.strike, option.maturity + time_bump, option.option_type, option.is_american)
        t_up = mc_price(market, longer, sigma)
        t_down = mc_price(market, shorter, sigma)
        theta = (t_down - t_up) / (2.0 * time_bump)

        return {
            "price": base,
            "delta": delta,
            "gamma": gamma,
            "vega": vega,
            "theta": theta,
            "rho": rho,
        }


class LeastSquaresMonteCarlo:
    @staticmethod
    def _basis_functions(x: np.ndarray, degree: int = 2) -> np.ndarray:
        cols = [np.ones_like(x)]
        for d in range(1, degree + 1):
            cols.append(x**d)
        return np.column_stack(cols)

    @classmethod
    def price_american_option(
        cls,
        paths: np.ndarray,
        option: VanillaOption,
        rate: float,
        degree: int = 2,
    ) -> float:
        if not option.is_american:
            raise ValueError("LSM is intended for American-style options. Set is_american=True.")

        n_paths, n_nodes = paths.shape
        n_steps = n_nodes - 1
        dt = option.maturity / n_steps
        discount = exp(-rate * dt)

        cashflows = option.payoff(paths[:, -1])
        exercise_time = np.full(n_paths, n_steps, dtype=int)

        for t in range(n_steps - 1, 0, -1):
            spot_t = paths[:, t]
            intrinsic = option.payoff(spot_t)
            itm = intrinsic > 0.0
            if not np.any(itm):
                continue

            x = spot_t[itm]
            y = cashflows[itm] * discount ** (exercise_time[itm] - t)
            X = cls._basis_functions(x, degree=degree)
            beta, *_ = np.linalg.lstsq(X, y, rcond=None)
            continuation = X @ beta

            exercise = intrinsic[itm] > continuation
            itm_indices = np.where(itm)[0]
            ex_indices = itm_indices[exercise]
            cashflows[ex_indices] = intrinsic[ex_indices]
            exercise_time[ex_indices] = t

        pv = cashflows * np.exp(-rate * dt * exercise_time)
        return float(np.mean(pv))


def calibrate_to_single_market_iv(
    quote: MarketOptionQuote,
    maturity_years: float,
    flat_rate: float,
) -> dict[str, float]:
    """Tiny helper that turns a live option quote into a model-ready input snapshot.

    This is intentionally lightweight: it does not perform full Heston/SVJ calibration.
    It is useful for running the project on actual listed option data immediately.
    """
    sigma = quote.implied_vol if quote.implied_vol is not None else None
    if sigma is None:
        raise ValueError("Market quote has no implied volatility. Pick another contract or source.")
    return {
        "market": MarketParams(spot=quote.spot, rate=flat_rate, dividend=quote.dividend_yield),
        "option": VanillaOption(strike=quote.strike, maturity=maturity_years, option_type=quote.option_type, is_american=False),
        "sigma": sigma,
        "market_mid": quote.mid,
    }


if __name__ == "__main__":
    market = MarketParams(spot=100.0, rate=0.03, dividend=0.0)
    option = VanillaOption(strike=100.0, maturity=1.0, option_type="call")
    sigma = 0.20
    config = MonteCarloConfig(n_paths=40_000, n_steps=120, seed=7, antithetic=True)

    bs = BlackScholes.greeks(market, option, sigma)
    mc_price = MonteCarloPricer.price_european_gbm(market, option, sigma, config)
    mc_greeks = MonteCarloPricer.finite_difference_greeks_gbm(market, option, sigma, config)

    american_put = VanillaOption(strike=100.0, maturity=1.0, option_type="put", is_american=True)
    gbm_paths = PathSimulator.simulate_gbm_paths(market, american_put, config, sigma)
    lsm_price = LeastSquaresMonteCarlo.price_american_option(gbm_paths, american_put, market.rate, degree=2)
    crr_price = TreePricer.price_crr(market, american_put, sigma, n_steps=800)

    heston = HestonParams(v0=0.04, kappa=2.0, theta=0.04, xi=0.50, rho=-0.70)
    heston_price = MonteCarloPricer.price_european_heston(market, option, heston, config)

    jumps = JumpParams(intensity=0.7, mu_j=-0.10, sigma_j=0.20)
    svj_price = MonteCarloPricer.price_european_svj(market, option, heston, jumps, config)

    print("Black-Scholes benchmark:", {k: round(v, 4) for k, v in bs.items()})
    print("MC GBM price:", round(mc_price, 4))
    print("MC GBM Greeks:", {k: round(v, 4) for k, v in mc_greeks.items()})
    print("LSM American put:", round(lsm_price, 4), "| CRR benchmark:", round(crr_price, 4))
    print("Heston European call:", round(heston_price, 4))
    print("SVJ European call:", round(svj_price, 4))
