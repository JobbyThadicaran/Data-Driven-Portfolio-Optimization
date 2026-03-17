# Data-Driven Portfolio Optimization Engine

This repository provides a modular, walk-forward backtesting framework for quantitative portfolio optimization.

## Architecture

The project is structured into clear, decoupled modules for better maintainability and extensibility:

*   **`data/`**: Stores input datasets (e.g., `prices.csv`).
*   **`output/`**: Directory where generated plots and logs are saved.
*   **`src/`**: The main source code package.
    *   **`data_loader.py`**: Handles loading financial CSV data and transforming daily prices into aggregated, periodic log returns.
    *   **`strategies.py`**: Houses the mathematical optimization routines (Minimum Variance, Maximum Sharpe Ratio, Inverse Volatility) using `scipy.optimize`.
    *   **`metrics.py`**: Contains standard quantitative finance return/risk calculators (Sharpe Ratio, Sortino Ratio, Maximum Drawdown, Calmar Ratio).
    *   **`main.py`**: The central execution script orchestrating the rolling 12-month walk-forward backtest loop.
*   **`sample_data_generator.py`**: A utility script to generate mock daily price data for an equities asset (ES=F) and a fixed-income asset (ZN=F) to run the simulation without real market data.

## Getting Started

### 1. Requirements

Ensure you have Python installed, then install the dependencies:
```bash
pip install -r requirements.txt
```

### 2. Generate Sample Data

Before running the backtest, generate the mock dataset:
```bash
python sample_data_generator.py
```
This will create `data/prices.csv`.

### 3. Run the Backtesting Engine

Execute the main pipeline:
```bash
PYTHONPATH=. python src/main.py
```

## Sample Output

Running the pipeline over a 5-year simulated dataset with a 12-month rolling training window yields the following output:

```
[1] Starting Portfolio Backtesting Optimization...
Loading dataset from: data/prices.csv
SUCCESS: Data loaded. Contains 72 monthly periods.
Dataset bounds: 2018-01-31 to 2023-12-31

[2] Running Out-Of-Sample Walk-Forward Backtester (12-month rolling window)...
Optimization runs completed successfully.

[3] Final Out-of-Sample Performance Table
--------------------------------------------------
             Ann Ret (%) Ann Vol (%) Sharpe Sortino Max DD (%) Calmar
Min Variance        4.14        4.34   0.95    1.43      -4.80   0.86
Max Sharpe         10.85       10.20   1.06    2.09     -11.16   0.97
Inverse Vol         4.86        4.35   1.12    1.65      -4.57   1.06
--------------------------------------------------

[4] Leverage multiple needed to target exactly 10% annual return:
--------------------------------------------------
  Min Variance    :  2.41x multiplier
  Max Sharpe      :  0.92x multiplier
  Inverse Vol     :  2.06x multiplier
--------------------------------------------------

[5] Generating final visualization report...
SUCCESS: Plot reliably saved as 'output/oos_cumulative.png'

Pipeline execution complete.
```

The script also generates a cumulative return chart located at `output/oos_cumulative.png`.

## Strategy Overview

1.  **Minimum Variance**: Seeks the absolute lowest volatility portfolio, ignoring expected returns. Uses the covariance matrix exclusively.
2.  **Maximum Sharpe**: Attempts to maximize the excess return per unit of total risk. Requires both expected mean returns and covariance matrix estimates.
3.  **Inverse Volatility**: A robust, parameter-light approach assigning weights inversely proportional to each asset's standalone volatility. Ignores cross-asset correlations.
