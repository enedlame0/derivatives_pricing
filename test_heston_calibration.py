import unittest

from derivatives_pricing_enhanced import BlackScholes, HestonParams, MarketParams, VanillaOption
from heston_calibration import (
    CalibrationInstrument,
    HestonCalibrator,
    HestonFourierPricer,
    ImpliedVolSolver,
)


class TestHestonCalibration(unittest.TestCase):
    def setUp(self):
        self.market = MarketParams(spot=100.0, rate=0.03, dividend=0.0)

    def test_implied_vol_roundtrip(self):
        option = VanillaOption(strike=100.0, maturity=1.0, option_type="call")
        sigma = 0.22
        price = BlackScholes.price(self.market, option, sigma)
        iv = ImpliedVolSolver.from_price(price, self.market, option)
        self.assertAlmostEqual(iv, sigma, places=5)

    def test_heston_fourier_reduces_to_black_scholes_when_xi_is_tiny(self):
        sigma = 0.20
        option = VanillaOption(strike=100.0, maturity=1.0, option_type="call")
        heston = HestonParams(v0=sigma**2, kappa=3.0, theta=sigma**2, xi=1e-8, rho=-0.5)
        heston_price = HestonFourierPricer.price(self.market, option, heston, integration_limit=80.0, n_steps=400)
        bs_price = BlackScholes.price(self.market, option, sigma)
        self.assertAlmostEqual(heston_price, bs_price, places=5)

    def test_synthetic_surface_calibration_price_fit(self):
        true_params = HestonParams(v0=0.05, kappa=2.0, theta=0.04, xi=0.45, rho=-0.65)
        instruments = []
        for maturity in [0.5, 1.0]:
            for strike in [90.0, 100.0, 110.0]:
                option = VanillaOption(strike=strike, maturity=maturity, option_type="call")
                price = HestonFourierPricer.price(
                    self.market,
                    option,
                    true_params,
                    integration_limit=90.0,
                    n_steps=500,
                )
                iv = ImpliedVolSolver.from_price(price, self.market, option)
                instruments.append(
                    CalibrationInstrument(
                        strike=strike,
                        maturity=maturity,
                        option_type="call",
                        market_price=price,
                        market_iv=iv,
                        spot=self.market.spot,
                        rate=self.market.rate,
                        dividend=self.market.dividend,
                    )
                )

        result = HestonCalibrator.calibrate(
            instruments,
            objective="price",
            initial_guess=HestonParams(v0=0.03, kappa=1.5, theta=0.03, xi=0.30, rho=-0.50),
            n_starts=2,
            maxiter=40,
            integration_limit=70.0,
            integration_steps=300,
            regularization=1e-5,
            random_seed=7,
        )

        self.assertLess(result.rmse_price, 0.05)
        self.assertLess(abs(result.params.theta - true_params.theta), 0.02)
        self.assertLess(abs(result.params.v0 - true_params.v0), 0.02)
        self.assertLess(abs(result.params.rho - true_params.rho), 0.15)


if __name__ == "__main__":
    unittest.main()
