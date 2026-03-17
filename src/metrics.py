import numpy as np

def annualised_return(monthly_returns):
    """
    Convert mean monthly log return to annualised return.
    """
    # Calculate average return per month, then scale it up to an annual rate by multiplying by 12.
    return monthly_returns.mean() * 12

def annualised_volatility(monthly_returns):
    """
    Convert monthly volatility to annualised volatility.
    """
    # Calculate standard deviation of monthly returns, then scale it by the square root of time (sqrt(12)).
    return monthly_returns.std() * np.sqrt(12)

def sharpe_ratio(monthly_returns):
    """
    Annualised Sharpe ratio (assuming risk-free rate = 0).
    """
    # Sharpe ratio measures risk-adjusted return: (Return - Risk-Free Rate) / Volatility.
    # We divide the annualised return by the annualised volatility.
    return annualised_return(monthly_returns) / annualised_volatility(monthly_returns)

def sortino_ratio(monthly_returns):
    """
    Sortino ratio uses only downside volatility (std of negative returns).
    Annualised return divided by annualised downside deviation.
    """
    # Filter the series to keep only the months where the return was negative (< 0).
    neg_returns = monthly_returns[monthly_returns < 0]
    
    # Calculate downside volatility: standard deviation of only negative returns scaled to annualized format.
    # If there are no negative returns (perfect strategy), downside volatility is mathematically undefined (NaN).
    if len(neg_returns) > 0:
        downside_vol = neg_returns.std() * np.sqrt(12)
    else:
        downside_vol = np.nan
        
    # Return annualized return divided by downside volatility.
    return annualised_return(monthly_returns) / downside_vol

def max_drawdown(monthly_returns):
    """
    Maximum drawdown from peak to trough, expressed as a negative fraction.
    Computed from the cumulative wealth index.
    """
    # Convert monthly log returns back to cumulative price multiplier (wealth index).
    # .cumsum() gets total logarithmic return, and np.exp() converts to arithmetic multiplier.
    wealth = np.exp(monthly_returns.cumsum())
    
    # Calculate a running maximum of the wealth index to keep track of previous peaks.
    peak = wealth.cummax()
    
    # Calculate the percentage drop from the highest peak reached up to that point.
    drawdown = (wealth - peak) / peak
    
    # The maximum drawdown is the lowest (most negative) point achieved in this series.
    return drawdown.min()

def calmar_ratio(monthly_returns):
    """
    Annualised return divided by absolute maximum drawdown.
    """
    # Calmar ratio compares expected return against the worst-case historical tail risk (Max Drawdown).
    # We take the absolute value of max drawdown so the output remains positive.
    return annualised_return(monthly_returns) / abs(max_drawdown(monthly_returns))

def compute_drawdown_series(monthly_returns):
    """
    Return a pandas Series of ongoing relative drawdown (non‑positive).
    Useful for plotting.
    """
    # Step 1: Create wealth relative curve.
    wealth = np.exp(monthly_returns.cumsum())
    
    # Step 2: Track highest peaks over time.
    peak = wealth.cummax()
    
    # Step 3: Compute continuous percent drop from peak curve.
    drawdown = (wealth - peak) / peak
    
    # Return the entire time series array for plotting purposes.
    return drawdown
