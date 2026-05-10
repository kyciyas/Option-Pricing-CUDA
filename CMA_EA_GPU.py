import numpy as np
import cma

from IV_Surface import build_market_surface
from calibration_gpu import surface_loss

# GPU-backed CMA-ES objective
def cma_objective(x, pricer, market_surface):
    kappa, theta, xi, rho, v0 = x

    pricer.kappa = np.float32(kappa)
    pricer.theta = np.float32(theta)
    pricer.xi    = np.float32(xi)
    pricer.rho   = np.float32(rho)
    pricer.v0    = np.float32(v0)

    # GPU inside loss
    return surface_loss(pricer, market_surface)

# CMA-ES GPU CALIBRATION (DESK VERSION)
def cma_es_gpu_calibrate(pricer):
    market_surface = build_market_surface()

    # initial guess (important for convergence)
    x0 = np.array([2.0, 0.04, 0.3, -0.5, 0.04])

    # step sizes (sigma)
    sigma0 = 0.2

    # CMA-ES setup (desk standard)
    es = cma.CMAEvolutionStrategy(x0, sigma0,
        {
            "popsize": 12,
            "maxiter": 50,
            "verb_disp": 1
        }
    )

    # OPTIMIZATION LOOP
    while not es.stop():
        solutions = es.ask()
        fitness = [cma_objective(x, pricer, market_surface) for x in solutions]
        es.tell(solutions, fitness)
        best_idx = np.argmin(fitness)

        print(
            f"best iter error = {fitness[best_idx]:.6f} | "
            f"params = {solutions[best_idx]}"
        )

    return es.result.xbest, es.result.fbest