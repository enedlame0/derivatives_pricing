import json
import tempfile
import unittest
from pathlib import Path

from derivatives_pricing_enhanced import HestonParams, MarketParams, VanillaOption
from heston_calibration import CalibrationInstrument, HestonFourierPricer, ImpliedVolSolver
from real_market_heston_demo import build_fit_rows, plot_iv_residuals, plot_iv_smiles, save_rows_csv, save_summary_json


class TestRealMarketHestonDemo(unittest.TestCase):
    def setUp(self):
        self.market = MarketParams(spot=100.0, rate=0.03, dividend=0.0)
        self.params = HestonParams(v0=0.05, kappa=2.0, theta=0.04, xi=0.45, rho=-0.65)
        self.instruments = []
        for maturity in [0.5, 1.0]:
            for strike in [90.0, 100.0, 110.0]:
                option = VanillaOption(strike=strike, maturity=maturity, option_type="call")
                price = HestonFourierPricer.price(self.market, option, self.params, integration_limit=90.0, n_steps=500)
                iv = ImpliedVolSolver.from_price(price, self.market, option)
                self.instruments.append(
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

    def test_report_artifacts_are_created(self):
        rows = build_fit_rows(self.instruments, self.params, integration_limit=90.0, integration_steps=500)
        self.assertEqual(len(rows), len(self.instruments))
        self.assertTrue(all("model_iv" in row for row in rows))

        with tempfile.TemporaryDirectory() as tmpdir:
            out = Path(tmpdir)
            csv_path = out / "fit.csv"
            json_path = out / "summary.json"

            save_rows_csv(rows, csv_path)
            save_summary_json(
                ticker="SYNTH",
                expiries=["2026-06-19", "2026-12-18"],
                result=type("DummyResult", (), {
                    "params": self.params,
                    "objective_value": 0.0,
                    "rmse_price": 0.0,
                    "rmse_iv": 0.0,
                    "success": True,
                    "message": "ok",
                })(),
                rows=rows,
                filepath=json_path,
            )
            smile_paths = plot_iv_smiles(rows, "SYNTH", out)
            residual_path = plot_iv_residuals(rows, "SYNTH", out)

            self.assertTrue(csv_path.exists())
            self.assertTrue(json_path.exists())
            self.assertEqual(len(smile_paths), 2)
            self.assertTrue(all(path.exists() for path in smile_paths))
            self.assertTrue(residual_path.exists())

            with json_path.open("r", encoding="utf-8") as f:
                summary = json.load(f)
            self.assertEqual(summary["ticker"], "SYNTH")
            self.assertEqual(summary["n_contracts"], len(rows))


if __name__ == "__main__":
    unittest.main()
