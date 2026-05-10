import numpy as np
import time


class CPUMonteCarloPricer:

    def __init__(self, S0, K, r, sigma, T, seed=0):
        self.S0 = S0
        self.K = K
        self.r = r
        self.sigma = sigma
        self.T = T

        np.random.seed(seed)

    def simulate_terminal_prices(self, n_paths):
        Z = np.random.standard_normal(n_paths)
        ST = self.S0 * np.exp((self.r - 0.5 * self.sigma**2) * self.T + self.sigma * np.sqrt(self.T) * Z)

        return ST

    def call_payoff(self, ST):
        return np.maximum(ST - self.K, 0.0)

    def price(self, n_paths, Z=None):
        start = time.time()

        if Z is None:
            Z = np.random.standard_normal(n_paths).astype(np.float32)

        S = self.S0 * np.exp(
            (self.r - 0.5 * self.sigma ** 2) * self.T + self.sigma * np.sqrt(self.T) * Z)

        payoff = np.maximum(S - self.K, 0.0)
        price = np.exp(-self.r * self.T) * np.mean(payoff)
        elapsed = time.time() - start

        return {
            "price": float(price),
            "elapsed_time": elapsed,
            "n_paths": n_paths
        }