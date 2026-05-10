import numpy as np
from scipy.stats import norm
from scipy.optimize import brentq

# Black-Scholes IV helper
def bs_call(S, K, T, r, sigma):
    if T <= 0:
        return max(S - K, 0.0)

    d1 = (np.log(S/K) + (r + 0.5*sigma**2)*T) / (sigma*np.sqrt(T))
    d2 = d1 - sigma*np.sqrt(T)

    return S*norm.cdf(d1) - K*np.exp(-r*T)*norm.cdf(d2)

def implied_vol(price, S, K, T, r):
    def f(sig):
        return bs_call(S, K, T, r, sig) - price

    try:
        return brentq(f, 1e-6, 5.0)
    except:
        return np.nan

# Market IV Surface Generator (real or synthetic)
def build_market_surface():
    strikes = [80, 90, 100, 110, 120]
    maturities = [0.25, 0.5, 1.0, 2.0]

    surface = []

    for T in maturities:
        for K in strikes:
            # synthetic smile (replace with real data later)
            iv = (0.2 + 0.08 * np.exp(-((K-100)/25)**2) + 0.05 * np.sqrt(T))

            surface.append([K, T, iv])

    return np.array(surface, dtype=np.float32)