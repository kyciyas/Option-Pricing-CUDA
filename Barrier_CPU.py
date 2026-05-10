import numpy as np
import time

class CPUBarrierOptionPricer:

    def __init__(self, S0, K, B, r, sigma, T, n_steps, seed=42):
        self.S0 = np.float32(S0)
        self.K = np.float32(K)
        self.B = np.float32(B)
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

        S = np.full(n_paths, self.S0, dtype=np.float32)
        knocked_out = np.zeros(n_paths, dtype=bool)

        for t in range(self.n_steps):
            z = Z[:, t]
            S *= np.exp((self.r - 0.5 * self.sigma**2) * dt + self.sigma * np.sqrt(dt) * z)
            knocked_out |= (S >= self.B)

        payoff = np.where(knocked_out, 0.0, np.maximum(S - self.K, 0.0))
        price = (np.exp(-self.r * self.T) * np.mean(payoff))
        elapsed = time.time() - start

        return {
            "price": float(price),
            "elapsed_time": elapsed,
            "n_paths": n_paths
        }