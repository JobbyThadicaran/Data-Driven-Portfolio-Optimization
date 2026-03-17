import pandas as pd
import numpy as np

# Import functions from our newly created modular files instead of defining them in one giant file.
from src.data_loader import load_and_prepare_data
from src.strategies import compute_min_var_weights, compute_max_sharpe_weights, compute_inverse_vol_weights
from src.metrics import (
    annualised_return, 
    annualised_volatility, 
    sharpe_ratio, 
    sortino_ratio, 
    max_drawdown, 
    calmar_ratio
)

def walk_forward_backtest(monthly_returns, train_window=12, strategies=None):
    """
    Perform walk‑forward backtest for given strategies.

    Parameters
    ----------
    monthly_returns : pd.DataFrame
        Monthly log returns for each asset.
    train_window : int
        Number of months used for training.
    strategies : dict
        Dictionary mapping strategy names to weight functions.
        The weight function must accept a DataFrame of returns and return a numpy array.

    Returns
    -------
    dict
        Dictionary with strategy names as keys and a Series of out‑of‑sample monthly
        log returns (indexed by date) as values.
    """
    # If no custom strategies dict is provided, use all three defined.
    # We pass the imported functions as dictionary values.
    if strategies is None:
        strategies = {
            'Min Variance': compute_min_var_weights,
            'Max Sharpe': compute_max_sharpe_weights,
            'Inverse Vol': compute_inverse_vol_weights
        }

    # Initialize a dictionary to hold lists of returns for each out-of-sample month.
    results = {name: [] for name in strategies}
    
    # Calculate the total mathematical length of our historical dataset.
    n = len(monthly_returns)

    # Walk-forward loop:
    # We loop from the start index up to (Total Data Length - Training Window).
    # In each step, we look back 12 months to compute optimal weights, then test on the very next month.
    for i in range(n - train_window):
        # Subset the training data from current index `i` up to `i + train_window`.
        # This provides historical data for computing optimal portfolio weights based purely on the past.
        train = monthly_returns.iloc[i : i + train_window]
        
        # Subset the test data: just the single next month after the training window.
        # This represents the "unseen future" for testing the strategy performance.
        test = monthly_returns.iloc[i + train_window : i + train_window + 1]

        # Evaluate performance for all strategies on this exact historical snapshot.
        for name, weight_func in strategies.items():
            # Get weights using the historical training subset.
            weights = weight_func(train)
            
            # The test subset return is the dot product of the calculated weights array and the next month's actual returns.
            # Python arrays multiply element-wise, but using `@` achieves mathematical dot product (∑ w_i * r_i).
            # We access index [0] because the result is mathematically a 1-element array, but we want a float scalar.
            test_return = (test.values @ weights)[0]
            
            # Record the month timestamp and the out-of-sample return for that test month.
            results[name].append({'date': test.index[0], 'return': test_return})

    # Convert the collected results back into standard Pandas Series for subsequent calculations.
    oos = {}
    for name, records in results.items():
        # Create a DataFrame from the list of dictionaries and set 'date' as the index.
        df = pd.DataFrame(records).set_index('date')
        
        # Save as a pandas Series (a single column) and ensure the dates are chronologically ordered.
        oos[name] = df['return'].sort_index()

    # Return dictionary of strategy keys storing the out-of-sample periodic returns Series.
    return oos


if __name__ == "__main__":
    # Specify our mock dataset location.
    # Note: Ensure you generate this data using sample_data_generator.py first.
    DATA_PATH = "data/prices.csv"
    
    print("\n[1] Starting Portfolio Backtesting Optimization...")
    print(f"Loading dataset from: {DATA_PATH}")

    try:
        # Pass path to data loader function.
        monthly_ret = load_and_prepare_data(DATA_PATH)
        print(f"SUCCESS: Data loaded. Contains {monthly_ret.shape[0]} monthly periods.")
        print(f"Dataset bounds: {monthly_ret.index[0].date()} to {monthly_ret.index[-1].date()}\n")
    except FileNotFoundError:
        print(f"ERROR: Cannot find {DATA_PATH}. Run 'python sample_data_generator.py' to mock data.")
        exit(1)

    # Set parameters for testing structure: 12 months used for model fitting (train)
    train_months = 12
    print(f"[2] Running Out-Of-Sample Walk-Forward Backtester ({train_months}-month rolling window)...")
    
    # Run the backtesting engine simulation on historical inputs.
    oos_returns = walk_forward_backtest(monthly_ret, train_window=train_months)
    print("Optimization runs completed successfully.\n")

    # Evaluate final risk-adjusted mathematical performance indicators of all out-of-sample series.
    metrics = {}
    for name, series in oos_returns.items():
        # Retrieve computed analytical values.
        ann_ret = annualised_return(series)
        ann_vol = annualised_volatility(series)
        sr = sharpe_ratio(series)
        sort = sortino_ratio(series)
        mdd = max_drawdown(series)
        cal = calmar_ratio(series)

        # Store nicely formatted percentage/decimal string variations in a dictionary lookup.
        metrics[name] = {
            'Ann Ret (%)': f"{ann_ret*100:.2f}",
            'Ann Vol (%)': f"{ann_vol*100:.2f}",
            'Sharpe': f"{sr:.2f}",
            'Sortino': f"{sort:.2f}",
            'Max DD (%)': f"{mdd*100:.2f}",
            'Calmar': f"{cal:.2f}"
        }

    # Transpose dictionary into a table matrix display format (DataFrame.T).
    # Rows will be metrics, columns will be strategy names.
    df_metrics = pd.DataFrame(metrics).T
    print("[3] Final Out-of-Sample Performance Table")
    print("-" * 50)
    print(df_metrics.to_string())
    print("-" * 50)

    # Calculate optimal leverage ratio dynamically based on target return.
    target = 0.10  # 10% expected annualized outcome
    print(f"\n[4] Leverage multiple needed to target exactly {target*100:.0f}% annual return:")
    print("-" * 50)
    for name, series in oos_returns.items():
        # Calculate multiplication factor required on base return to reach expected outcome target.
        lev = target / annualised_return(series)
        print(f"  {name.ljust(15)} : {lev:>5.2f}x multiplier")
    print("-" * 50)

    print("\n[5] Generating final visualization report...")
    # Conditionally import Matplotlib; failure implies environment dependency not met.
    try:
        import matplotlib.pyplot as plt
        
        # Instantiate large chart formatting layout.
        plt.figure(figsize=(10, 5))
        
        # Plot each strategy time series into the single figure canvas.
        for name, series in oos_returns.items():
            # Derive levered scaling mechanism.
            lev = target / annualised_return(series)
            
            # Calculate compounded relative multiplier tracking value timeline.
            cum = (series * lev).cumsum() * 100   # Render into percentage relative scale.
            
            # Append plotting directive for this respective curve overlay.
            plt.plot(cum.index, cum.values, label=f"{name} ({lev:.1f}x)")
            
        plt.ylabel("Cumulative log return (%)")
        plt.title(f"Out-of-Sample Cumulative Returns (levered to {target*100:.0f}% target)")
        
        # Overlay graph with standard legend positioning.
        plt.legend()
        plt.grid(alpha=0.3)
        plt.tight_layout()
        
        # Export Matplotlib output binary file into destination directory output namespace.
        plot_path = "output/oos_cumulative.png"
        plt.savefig(plot_path)
        print(f"SUCCESS: Plot reliably saved as '{plot_path}'")
    except ImportError:
        # Handled gracefully if skipped purely due to user machine Python module errors.
        print("WARNING: 'matplotlib' not installed in Python environment – skipping chart generation.")

    print("\nPipeline execution complete.")
