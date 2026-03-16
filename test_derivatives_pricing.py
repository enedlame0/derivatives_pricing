import unittest

from derivatives_pricing_enhanced import (
    BlackScholes,
    HestonParams,
    LeastSquaresMonteCarlo,
    MarketParams,
    MonteCarloConfig,
    MonteCarloPricer,
    PathSimulator,
    TreePricer,
    VanillaOption,
)


class TestDerivativesPricingBenchmarks(unittest.TestCase):
    def setUp(self):
        self.market = MarketParams(spot=100.0, rate=0.05, dividend=0.0)
        self.call = VanillaOption(strike=100.0, maturity=1.0, option_type="call")
        self.put = VanillaOption(strike=100.0, maturity=1.0, option_type="put")
        self.sigma = 0.20

    def test_black_scholes_reference_price(self):
        price = BlackScholes.price(self.market, self.call, self.sigma)
        self.assertAlmostEqual(price, 10.4506, places=3)

    def test_mc_gbm_close_to_black_scholes(self):
        config = MonteCarloConfig(n_paths=80_000, n_steps=120, seed=11, antithetic=True)
        mc = MonteCarloPricer.price_european_gbm(self.market, self.call, self.sigma, config)
        bs = BlackScholes.price(self.market, self.call, self.sigma)
        self.assertAlmostEqual(mc, bs, delta=0.20)

    def test_mc_greeks_close_to_black_scholes(self):
        config = MonteCarloConfig(n_paths=100_000, n_steps=120, seed=17, antithetic=True)
        mc = MonteCarloPricer.finite_difference_greeks_gbm(self.market, self.call, self.sigma, config)
        bs = BlackScholes.greeks(self.market, self.call, self.sigma)
        self.assertAlmostEqual(mc["delta"], bs["delta"], delta=0.03)
        self.assertAlmostEqual(mc["gamma"], bs["gamma"], delta=0.01)
        self.assertAlmostEqual(mc["vega"], bs["vega"], delta=1.00)
        self.assertAlmostEqual(mc["rho"], bs["rho"], delta=1.00)

    def test_heston_reduces_to_black_scholes_when_vol_of_vol_is_zero(self):
        config = MonteCarloConfig(n_paths=80_000, n_steps=150, seed=21, antithetic=True)
        sigma = 0.25
        heston = HestonParams(v0=sigma**2, kappa=5.0, theta=sigma**2, xi=0.0, rho=0.0)
        mc_heston = MonteCarloPricer.price_european_heston(self.market, self.call, heston, config)
        bs = BlackScholes.price(self.market, self.call, sigma)
        self.assertAlmostEqual(mc_heston, bs, delta=0.25)

    def test_lsm_american_call_no_dividend_matches_european(self):
        config = MonteCarloConfig(n_paths=90_000, n_steps=80, seed=31, antithetic=True)
        american_call = VanillaOption(strike=100.0, maturity=1.0, option_type="call", is_american=True)
        paths = PathSimulator.simulate_gbm_paths(self.market, american_call, config, self.sigma)
        lsm = LeastSquaresMonteCarlo.price_american_option(paths, american_call, self.market.rate, degree=2)
        bs = BlackScholes.price(self.market, self.call, self.sigma)
        self.assertAlmostEqual(lsm, bs, delta=0.30)

    def test_lsm_american_put_close_to_crr_tree(self):
        config = MonteCarloConfig(n_paths=120_000, n_steps=100, seed=41, antithetic=True)
        american_put = VanillaOption(strike=100.0, maturity=1.0, option_type="put", is_american=True)
        paths = PathSimulator.simulate_gbm_paths(self.market, american_put, config, self.sigma)
        lsm = LeastSquaresMonteCarlo.price_american_option(paths, american_put, self.market.rate, degree=2)
        tree = TreePricer.price_crr(self.market, american_put, self.sigma, n_steps=1000)
        self.assertAlmostEqual(lsm, tree, delta=0.35)


if __name__ == "__main__":
    unittest.main()
