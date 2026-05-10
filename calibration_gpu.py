import numpy as np
from IV_Surface import implied_vol

# Convert Heston price → IV surface error
def heston_to_iv(pricer, K, T, n_paths=20000):

    pricer.K = np.float32(K)
    pricer.T = np.float32(T)

    result = pricer.price(n_paths=n_paths)
    price = result["price"]

    return implied_vol(price, S=pricer.S0, K=K, T=T, r=pricer.r)

# LOSS FUNCTION (IV surface matching)
def surface_loss(pricer, market_surface):

    error = 0.0

    for row in market_surface:
        K, T, market_iv = row
        model_iv = heston_to_iv(pricer, K, T)

        if np.isnan(model_iv):
            continue
        error += (model_iv - market_iv) ** 2

    return error


# GRID CALIBRATION (GPU pricer reused)
def calibrate(pricer, param_grid, market_surface):

    best_params = None
    best_error = 1e10

    for p in param_grid:

        kappa, theta, xi, rho, v0 = p

        pricer.kappa = kappa
        pricer.theta = theta
        pricer.xi = xi
        pricer.rho = rho
        pricer.v0 = v0

        err = surface_loss(pricer, market_surface)

        if err < best_error:
            best_error = err
            best_params = p

    return best_params, best_error