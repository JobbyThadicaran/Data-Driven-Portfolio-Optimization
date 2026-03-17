import pandas as pd
import numpy as np

def load_and_prepare_data(csv_path="data/prices.csv"):
    """
    Load daily price data from CSV, compute daily log returns,
    and resample to monthly log returns (by summing).
    Expected CSV columns: Date, ES=F, ZN=F
    """
    # Load the CSV file into a Pandas DataFrame. 
    # 'index_col' sets the 'Date' column as the row index.
    # 'parse_dates=True' ensures Pandas converts date strings to actual Datetime objects.
    prices = pd.read_csv(csv_path, index_col="Date", parse_dates=True)
    
    # Calculate daily log returns.
    # We shift the prices by 1 row to get yesterday's price.
    # Dividing today's price by yesterday's price gives simple geometric return.
    # We apply np.log() to convert simple returns into continuous log returns.
    # dropna() removes the first row which will have NaN values due to the shift.
    daily_returns = np.log(prices / prices.shift(1)).dropna()
    
    # Resample daily returns to monthly returns.
    # 'ME' stands for Month End frequency.
    # Because we are using log returns, they are additive over time. 
    # Therefore, summing daily log returns gives the monthly log return.
    monthly_returns = daily_returns.resample('ME').sum()
    
    # Return the processed DataFrame of monthly log returns.
    return monthly_returns
