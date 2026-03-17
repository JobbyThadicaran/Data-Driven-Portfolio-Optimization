import pandas as pd
import numpy as np

def generate_mock_data():
    """
    Generates a realistic dummy dataset for testing the portfolio optimization engine.
    Creates daily closing prices for two assets (ES=F and ZN=F) over 5 years.
    """
    print("Generating mock data for ES=F and ZN=F...")
    
    # Define a date range for 5 years of daily data
    dates = pd.date_range(start="2018-01-01", end="2023-12-31", freq='B')  # 'B' for business days
    n_days = len(dates)

    # Set a random seed so the dummy data is exactly reproducible every time it runs.
    np.random.seed(42)
    
    # Asset 1: S&P 500 E-mini (ES=F) mock data
    # Higher expected drift (return) but higher volatility
    es_drift = 0.0003
    es_vol = 0.012
    es_returns = np.random.normal(es_drift, es_vol, n_days)
    
    # Asset 2: 10-Year Treasury Note (ZN=F) mock data
    # Lower drift, lower volatility, slightly negatively correlated to Equities
    zn_drift = 0.0001
    zn_vol = 0.004
    # Introduce negative correlation by combining an independent random variable with inverted ES returns
    indep_zn = np.random.normal(zn_drift, zn_vol, n_days)
    zn_returns = -0.2 * es_returns + 0.8 * indep_zn
    
    # Convert daily geometric returns back into absolute price levels starting at $1000 each.
    es_prices = 1000 * np.exp(np.cumsum(es_returns))
    zn_prices = 1000 * np.exp(np.cumsum(zn_returns))

    # Assemble pandas DataFrame
    df = pd.DataFrame({
        'Date': dates,
        'ES=F': es_prices,
        'ZN=F': zn_prices
    }).set_index('Date')
    
    # Ensure export directory exists, though the setup script should handle it.
    import os
    os.makedirs('data', exist_ok=True)
    
    # Dump generated frame into CSV payload.
    export_path = "data/prices.csv"
    df.to_csv(export_path)
    print(f"Mock data successfully written to {export_path}")
    print(df.head())

if __name__ == "__main__":
    generate_mock_data()
