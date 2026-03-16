# Derivatives Pricing Enhanced

This folder contains a small derivatives-pricing project in Python with:

- Black-Scholes pricing and analytic Greeks
- Monte Carlo pricing under GBM
- Longstaff-Schwartz Monte Carlo (LSM) for American options
- Heston stochastic volatility path simulation
- Heston Fourier pricing and calibration
- Real-market option-chain demo using `yfinance`
- Unit tests against benchmark prices and Greeks

## Files

- `derivatives_pricing_enhanced.py` — core pricing models and Greeks
- `heston_calibration.py` — Heston Fourier pricer, implied vols, calibration
- `real_market_heston_demo.py` — live market calibration/reporting script
- `test_derivatives_pricing.py` — benchmark tests for the pricing engine
- `test_heston_calibration.py` — calibration tests
- `test_real_market_heston_demo.py` — reporting/demo tests

## Install

Create a virtual environment if you want, then install dependencies:

```bash
pip install -r requirements.txt
```

## Run the benchmark tests

From inside this folder:

```bash
python -m unittest test_derivatives_pricing.py
python -m unittest test_heston_calibration.py
python -m unittest test_real_market_heston_demo.py
```

Or run everything at once:

```bash
python -m unittest discover -p "test_*.py"
```

## Run the pricing engine demo

```bash
python derivatives_pricing_enhanced.py
```

## Run the live Heston market demo

Example:

```bash
python real_market_heston_demo.py --ticker SPY --rate 0.04
```

Example with explicit expiries:

```bash
python real_market_heston_demo.py \
  --ticker AAPL \
  --rate 0.04 \
  --expiries 2026-06-19 2026-09-18 \
  --objective iv \
  --max-contracts 10
```

### Available Command-Line Options

The `real_market_heston_demo.py` script accepts the following options:

| Option | Type | Default | Description |
|---|---|---|---|
| `--ticker` | `str` | `SPY` | Underlying ticker symbol, e.g., SPY or AAPL. |
| `--rate` | `float` | `0.04` | Flat continuously-compounded risk-free rate used for pricing. |
| `--expiries` | `str list` | `None` | Optional explicit expiries like `2026-06-19 2026-09-18`. If omitted, the nearest liquid expiries are auto-selected. |
| `--auto-expiry-count` | `int` | `3` | How many expiries to auto-select if `--expiries` is omitted. |
| `--option-type` | `str` | `call` | The type of options to calibrate on. Choices: `call` or `put`. |
| `--objective` | `str` | `iv` | The objective function to minimize during calibration. Choices: `iv` (implied volatility) or `price`. |
| `--max-contracts` | `int` | `12` | Max number of contracts per expiry after filtering. |
| `--integration-limit` | `float` | `90.0` | Upper limit for the numerical integration in the Heston Fourier pricer. |
| `--integration-steps` | `int` | `500` | Number of steps for the numerical integration. |
| `--n-starts` | `int` | `5` | Number of randomized initial guesses for the global calibration solver. |
| `--maxiter` | `int` | `120` | Maximum number of iterations for the local solver per start. |
| `--output-dir` | `str` | `heston_market_report` | Directory where the output CSV, JSON, and plots will be saved. |

## Output

The live-market demo writes its output into:

```bash
heston_market_report/
```

Typical output files:

- `*_fit_table.csv`
- `*_summary.json`
- `*_iv_smile_*.png`
- `*_iv_residuals.png`

## Notes

- The live-data scripts require internet access.
- The benchmark tests do not require internet access.
- If you run from this folder, the imports should work as-is.
