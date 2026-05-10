import numpy as np
import time

class CPUAsianOptionPricer:

    def __init__(self, S0, K, r, sigma, T, n_steps, seed=42):

        self.S0 = np.float32(S0)
        self.K = np.float32(K)
        self.r = np.float32(r)
        self.sigma = np.float32(sigma)
        self.T = np.float32(T)
        self.n_steps = n_steps

        np.random.seed(seed)

    def price(self, n_paths, Z=None):

        start = time.time()
        dt = self.T / self.n_steps

        if Z is None:
            Z = np.random.standard_normal((n_paths, self.n_steps)).astype(np.float32)

        paths = np.zeros((n_paths, self.n_steps + 1), dtype=np.float32)
        paths[:, 0] = self.S0

        for t in range(1, self.n_steps + 1):
            z = Z[:, t - 1]
            paths[:, t] = (paths[:, t - 1] * np.exp((self.r - 0.5 * self.sigma**2) * dt + self.sigma * np.sqrt(dt) * z))

        average_price = np.mean(paths[:, 1:], axis=1)
        payoff = np.maximum(average_price - self.K, 0.0)

        price = (np.exp(-self.r * self.T) * np.mean(payoff))

        elapsed = time.time() - start

        return {
            "price": float(price),
            "elapsed_time": elapsed,
            "n_paths": n_paths
        }