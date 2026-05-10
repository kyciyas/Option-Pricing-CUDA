import numpy as np


class MonteCarloGreeks:

    def __init__(self, pricer):
        self.pricer = pricer

    def _generate_random_numbers(self, n_paths):
        # Heston (2-factor)
        if hasattr(self.pricer, "v0") and hasattr(self.pricer, "kappa"):
            Z1 = np.random.standard_normal(n_paths * self.pricer.n_steps).astype(np.float32)
            Z2 = np.random.standard_normal(n_paths * self.pricer.n_steps).astype(np.float32)

            return (Z1, Z2)

        # path-dependent models
        if hasattr(self.pricer, "n_steps"):
            return np.random.standard_normal(n_paths * self.pricer.n_steps).astype(np.float32)

        # European
        return np.random.standard_normal(n_paths).astype(np.float32)

    def _price_with_param(self, param_name, param_value, n_paths, Z):
        original_value = getattr(self.pricer, param_name)

        setattr(self.pricer, param_name, np.float32(param_value))
        price = self.pricer.price(n_paths, Z=Z)["price"]

        setattr(self.pricer, param_name, original_value)

        return price

    def delta(self, n_paths, epsilon=1e-2):

        Z = self._generate_random_numbers(n_paths)

        S0 = self.pricer.S0

        price_up = self._price_with_param("S0", S0 + epsilon, n_paths, Z)
        price_down = self._price_with_param("S0", S0 - epsilon, n_paths, Z)

        return (price_up - price_down) / (2 * epsilon)

    def gamma(self, n_paths, epsilon=1e-1):

        Z = self._generate_random_numbers(n_paths)

        S0 = self.pricer.S0

        price_up = self._price_with_param("S0", S0 + epsilon, n_paths, Z)
        price_mid = self._price_with_param("S0", S0, n_paths, Z)
        price_down = self._price_with_param("S0", S0 - epsilon, n_paths, Z)

        return (price_up - 2 * price_mid + price_down) / (epsilon ** 2)

    def vega(self, n_paths, epsilon=1e-3):

        Z = self._generate_random_numbers(n_paths)

        # HESTON
        if hasattr(self.pricer, "v0"):
            param = "v0"
            base = self.pricer.v0

        # BLACK-SCHOLES
        else:
            param = "sigma"
            base = self.pricer.sigma

        price_up = self._price_with_param(param, base + epsilon, n_paths, Z)
        price_down = self._price_with_param(param, base - epsilon, n_paths, Z)

        return (price_up - price_down) / (2 * epsilon)

    def theta(self, n_paths, epsilon=1e-3):

        Z = self._generate_random_numbers(n_paths)

        T = self.pricer.T

        price_now = self._price_with_param("T", T, n_paths, Z)
        price_later = self._price_with_param("T", T - epsilon, n_paths, Z)

        return (price_later - price_now) / epsilon