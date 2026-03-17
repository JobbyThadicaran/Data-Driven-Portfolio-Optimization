import numpy as np
from scipy.optimize import minimize

def compute_min_var_weights(returns):
    """
    Minimum Variance Portfolio (long-only).
    Solves: min_w w^T Σ w  subject to sum(w)=1, w_i >= 0.
    Uses only the covariance matrix of returns.
    """
    # Calculate the covariance matrix (Σ) of the returns.
    # The '.values' part converts it from a Pandas DataFrame to a NumPy array for computation.
    cov = returns.cov().values
    
    # Count the number of assets in our portfolio by checking the number of columns.
    n = len(returns.columns)

    def variance(w):
        # Objective function: Calculates the portfolio variance given weights w.
        # Formula: w^T * Σ * w
        # The '@' operator in Python performs matrix multiplication.
        return w @ cov @ w

    def variance_jac(w):
        # Gradient (Jacobian) of the objective function.
        # This helps the optimizer find the minimum faster.
        # The derivative of variance with respect to weights is 2 * Σ * w.
        return 2 * cov @ w

    # Define constraints for the optimizer:
    # We want a fully invested portfolio, meaning weights must sum to 1.
    # Therefore, np.sum(w) - 1 must equal 0.
    constraints = {'type': 'eq', 'fun': lambda w: np.sum(w) - 1}
    
    # Define bounds for the optimizer (Long-only portfolio):
    # Weights for all 'n' assets must be between 0 (0%) and 1 (100%).
    bounds = [(0, 1)] * n
    
    # Define an initial starting guess for the optimizer.
    # An equally weighted portfolio serves as a good neutral starting point.
    initial_guess = np.ones(n) / n

    # Run the Sequential Least Squares Programming (SLSQP) minimization algorithm.
    result = minimize(
        variance,                  # The function we are trying to minimize (variance)
        initial_guess,             # Starting weights
        jac=variance_jac,          # The gradient function to speed up convergence
        method='SLSQP',            # The algorithm used
        bounds=bounds,             # Constraint: weights between 0 and 1
        constraints=constraints,   # Constraint: weights sum to 1
        options={'ftol': 1e-9, 'disp': False} # Precision tolerance and hide output logs
    )
    
    # Return the optimal array of weights found by the minimize function.
    return result.x

def compute_max_sharpe_weights(returns):
    """
    Maximum Sharpe Ratio Portfolio (long-only).
    Maximises (w^T μ) / sqrt(w^T Σ w) by minimising its negative.
    Requires both mean returns and covariance matrix.
    """
    # Calculate the historical mean return (μ) for each asset.
    mu = returns.mean().values
    
    # Calculate the covariance matrix (Σ) of the returns.
    cov = returns.cov().values
    
    # Count the number of assets.
    n = len(returns.columns)

    def neg_sharpe(w):
        # Calculates the negative Sharpe Ratio.
        # We negate it because the scipy minimize function only finds minimums, 
        # and minimizing a negative Sharpe ratio is equivalent to maximizing the positive Sharpe ratio.
        
        # Calculate portfolio volatility (standard deviation), which is sqrt(variance).
        port_vol = np.sqrt(w @ cov @ w)
        
        # Calculate portfolio expected return: w^T * μ
        port_return = w @ mu
        
        # Calculate Sharpe ratio assuming a risk-free rate of 0 for simplicity.
        # Return negative Sharpe Ratio for minimizing.
        return - (port_return) / port_vol

    # Constraint: All weights must sum exactly to 1.
    constraints = {'type': 'eq', 'fun': lambda w: np.sum(w) - 1}
    
    # Bounds: Weights between 0% and 100% (Long only).
    bounds = [(0, 1)] * n
    
    # Initial guess: equally weighted.
    initial_guess = np.ones(n) / n

    # Run the optimization to find Minimum Negative Sharpe Ratio (Max Sharpe).
    result = minimize(
        neg_sharpe,                # Function to minimize (negative Sharpe ratio)
        initial_guess,             # Keep starting weights neutral
        method='SLSQP',            # Optimization method algorithm
        bounds=bounds,             # Weights constraint: [0, 1]
        constraints=constraints,   # Sum of weights constraint: 100%
        options={'ftol': 1e-9, 'disp': False} # Precision and logs
    )
    
    # Return optimized weights.
    return result.x

def compute_inverse_vol_weights(returns):
    """
    Inverse Volatility Portfolio (sometimes called risk parity approximation).
    Each asset receives weight proportional to 1/volatility.
    Ignores correlations – a simple, robust alternative.
    """
    # Calculate the individual volatility (standard deviation) for each asset over the window.
    vol = returns.std()
    
    # Calculate the inverse of the volatility (1/volatility).
    # Assets with lower volatility get a larger inverse value.
    inv_vol = 1.0 / vol
    
    # Normalize these inverse volatility scores so they sum to 1 (100%).
    # This turns them into proper portfolio weights.
    weights = inv_vol / inv_vol.sum()
    
    # Return weights as a NumPy array instead of a Pandas Series for consistency.
    return weights.values
