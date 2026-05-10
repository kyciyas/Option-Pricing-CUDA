import numpy as np
import time

class CPUHestonOptionPricer:

    def __init__(self, S0, K, r, T, v0, kappa, theta, xi, rho, n_steps):

        self.S0 = np.float32(S0)
        self.K = np.float32(K)
        self.r = np.float32(r)
        self.T = np.float32(T)

        self.v0 = np.float32(v0)
        self.kappa = np.float32(kappa)
        self.theta = np.float32(theta)
        self.xi = np.float32(xi)
        self.rho = np.float32(rho)

        self.n_steps = n_steps

    def price(self, n_paths, Z=None):

        start = time.time()

        dt = self.T / self.n_steps

        S = np.full(n_paths, self.S0, dtype=np.float32)
        v = np.full(n_paths, self.v0, dtype=np.float32)

        if Z is None:
            Z1 = np.random.standard_normal((n_paths, self.n_steps)).astype(np.float32)
            Z2 = np.random.standard_normal((n_paths, self.n_steps)).astype(np.float32)
        else:
            Z1, Z2 = Z

        for t in range(self.n_steps):

            w1 = Z1[:, t]
            w2 = self.rho * Z1[:, t] + np.sqrt(1 - self.rho**2) * Z2[:, t]

            v = np.maximum(v + self.kappa * (self.theta - v) * dt + self.xi * np.sqrt(v * dt) * w2, 0.0)
            S = S * np.exp((self.r - 0.5 * v) * dt + np.sqrt(v * dt) * w1)

        payoff = np.maximum(S - self.K, 0.0)

        price = np.exp(-self.r * self.T) * np.mean(payoff)

        return {
            "price": float(price),
            "elapsed_time": time.time() - start,
            "n_paths": n_paths
        }