import European_CPU
import European_GPU
import Greeks
import Asian_CPU
import Asian_GPU
import Barrier_CPU
import Barrier_GPU
import Heston_CPU
import Heston_GPU
import Calibrator

import calibration_gpu
from IV_Surface import build_market_surface
from CMA_EA_GPU import cma_es_gpu_calibrate
from GPU_CMA_Heston import GPU_CMA_Heston

import itertools
import numpy as np

def european():
    pricer_CPU = European_CPU.CPUMonteCarloPricer(S0=100.0, K=100.0, r=0.05, sigma=0.2, T=1.0)
    result = pricer_CPU.price(n_paths=1_000_000)

    print("=" * 40)
    print("CPU Monte Carlo Pricing")
    print("=" * 40)

    print(f"Paths        : {result['n_paths']}")
    print(f"Option Price : {result['price']:.4f}")
    print(f"Elapsed Time : {result['elapsed_time']:.4f} sec")

    greeks = Greeks.MonteCarloGreeks(pricer_CPU)

    delta = greeks.delta(n_paths=1_000_000)
    gamma = greeks.gamma(n_paths=1_000_000, epsilon=1e-1)
    vega  = greeks.vega(n_paths=1_000_000)
    theta = greeks.theta(n_paths=1_000_000)

    print()
    print("=" * 40)
    print("CPU Greeks")
    print("=" * 40)

    print(f"Delta : {delta:.4f}")
    print(f"Gamma : {gamma:.4f}")
    print(f"Vega  : {vega:.4f}")
    print(f"Theta : {theta:.4f}")

    pricer_GPU = European_GPU.GPUMonteCarloPricer(S0=100.0, K=100.0, r=0.05, sigma=0.2, T=1.0)
    result = pricer_GPU.price(n_paths=10_000_000)

    print()
    print("=" * 40)
    print("GPU Monte Carlo Pricing")
    print("=" * 40)

    print(f"Paths        : {result['n_paths']}")
    print(f"Option Price : {result['price']:.4f}")
    print(f"Elapsed Time : {result['elapsed_time']:.4f} sec")

    greeks = Greeks.MonteCarloGreeks(pricer_GPU)

    delta = greeks.delta(n_paths=10_000_000)
    gamma = greeks.gamma(n_paths=10_000_000, epsilon=1e-1)
    vega  = greeks.vega(n_paths=10_000_000)
    theta = greeks.theta(n_paths=10_000_000)

    print()
    print("=" * 40)
    print("GPU Greeks")
    print("=" * 40)

    print(f"Delta : {delta:.4f}")
    print(f"Gamma : {gamma:.4f}")
    print(f"Vega  : {vega:.4f}")
    print(f"Theta : {theta:.4f}")

def asian():
    cpu_pricer = Asian_CPU.CPUAsianOptionPricer(S0=100.0, K=100.0, r=0.05, sigma=0.2, T=1.0, n_steps=252)
    gpu_pricer = Asian_GPU.GPUAsianOptionPricer(S0=100.0, K=100.0, r=0.05, sigma=0.2, T=1.0, n_steps=252)

    cpu_result = cpu_pricer.price(n_paths=100_000)
    gpu_result = gpu_pricer.price(n_paths=1_000_000)

    greeks = Greeks.MonteCarloGreeks(gpu_pricer)

    delta = greeks.delta(n_paths=1_000_000)
    gamma = greeks.gamma(n_paths=1_000_000, epsilon=1e-1)
    vega = greeks.vega(n_paths=1_000_000)
    theta = greeks.theta(n_paths=1_000_000)

    print("=" * 50)
    print("CPU Asian Option Pricing")
    print("=" * 50)

    print(f"Paths        : {cpu_result['n_paths']}")
    print(f"Option Price : {cpu_result['price']:.4f}")
    print(f"Elapsed Time : {cpu_result['elapsed_time']:.4f} sec")

    print()

    print("=" * 50)
    print("GPU Asian Option Pricing")
    print("=" * 50)

    print(f"Paths        : {gpu_result['n_paths']}")
    print(f"Option Price : {gpu_result['price']:.4f}")
    print(f"Elapsed Time : {gpu_result['elapsed_time']:.4f} sec")

    print()

    print("=" * 50)
    print("Asian Option Greeks")
    print("=" * 50)

    print(f"Delta : {delta:.4f}")
    print(f"Gamma : {gamma:.4f}")
    print(f"Vega  : {vega:.4f}")
    print(f"Theta : {theta:.4f}")

def barrier():
    cpu_pricer = Barrier_CPU.CPUBarrierOptionPricer(S0=100.0, K=100.0, B=130.0, r=0.05, sigma=0.2, T=1.0, n_steps=252)
    gpu_pricer = Barrier_GPU.GPUBarrierOptionPricer(S0=100.0, K=100.0, B=130.0, r=0.05, sigma=0.2, T=1.0, n_steps=252)

    cpu_result = cpu_pricer.price(n_paths=100_000)
    gpu_result = gpu_pricer.price(n_paths=1_000_000)

    greeks = Greeks.MonteCarloGreeks(gpu_pricer)

    delta = greeks.delta(n_paths=1_000_000)
    gamma = greeks.gamma(n_paths=1_000_000, epsilon=1e-1)
    vega = greeks.vega(n_paths=1_000_000)
    theta = greeks.theta(n_paths=1_000_000)

    print("=" * 50)
    print("CPU Barrier Option Pricing")
    print("=" * 50)

    print(f"Paths        : {cpu_result['n_paths']}")
    print(f"Option Price : {cpu_result['price']:.4f}")
    print(f"Elapsed Time : {cpu_result['elapsed_time']:.4f} sec")

    print()

    print("=" * 50)
    print("GPU Barrier Option Pricing")
    print("=" * 50)

    print(f"Paths        : {gpu_result['n_paths']}")
    print(f"Option Price : {gpu_result['price']:.4f}")
    print(f"Elapsed Time : {gpu_result['elapsed_time']:.4f} sec")

    print()

    print("=" * 50)
    print("Barrier Option Greeks")
    print("=" * 50)

    print(f"Delta : {delta:.4f}")
    print(f"Gamma : {gamma:.4f}")
    print(f"Vega  : {vega:.4f}")
    print(f"Theta : {theta:.4f}")

def heston():

    cpu_pricer = Heston_CPU.CPUHestonOptionPricer(S0=100.0, K=100.0, r=0.05, T=1.0, v0=0.04, kappa=2.0, theta=0.04, xi=0.3, rho=-0.7, n_steps=252)

    gpu_pricer = Heston_GPU.GPUHestonOptionPricer(S0=100.0, K=100.0, r=0.05, T=1.0, v0=0.04, kappa=2.0, theta=0.04, xi=0.3, rho=-0.7, n_steps=252)

    cpu_result = cpu_pricer.price(n_paths=100_000)
    gpu_result = gpu_pricer.price(n_paths=1_000_000)

    greeks = Greeks.MonteCarloGreeks(gpu_pricer)

    delta = greeks.delta(n_paths=1_000_000)
    gamma = greeks.gamma(n_paths=1_000_000, epsilon=1e-1)
    vega = greeks.vega(n_paths=1_000_000)
    theta = greeks.theta(n_paths=1_000_000)

    print("=" * 50)
    print("CPU Heston Option Pricing")
    print("=" * 50)

    print(f"Paths        : {cpu_result['n_paths']}")
    print(f"Option Price : {cpu_result['price']:.4f}")
    print(f"Elapsed Time : {cpu_result['elapsed_time']:.4f} sec")

    print()

    print("=" * 50)
    print("GPU Heston Option Pricing")
    print("=" * 50)

    print(f"Paths        : {gpu_result['n_paths']}")
    print(f"Option Price : {gpu_result['price']:.4f}")
    print(f"Elapsed Time : {gpu_result['elapsed_time']:.4f} sec")

    print()

    print("=" * 50)
    print("Heston Greeks")
    print("=" * 50)

    print(f"Delta : {delta:.4f}")
    print(f"Gamma : {gamma:.4f}")
    print(f"Vega  : {vega:.4f}")
    print(f"Theta : {theta:.4f}")

def gpu_calibrate_heston():
    pricer = Heston_GPU.GPUHestonOptionPricer(S0=100.0, K=100.0, r=0.05, T=1.0, v0=0.04, kappa=2.0, theta=0.04, xi=0.3, rho=-0.7, n_steps=252)

    kappa_grid = [1.5, 2.0]
    theta_grid = [0.03, 0.04]
    xi_grid    = [0.2, 0.3]
    rho_grid   = [-0.5, -0.7]
    v0_grid    = [0.02, 0.04]

    param_grid = np.array(list(itertools.product(kappa_grid, theta_grid, xi_grid, rho_grid, v0_grid)), dtype=np.float32)
    market_prices = np.array([[80, 0.5, 12.0], [90, 0.5, 8.0], [100, 0.5, 5.0], [110, 0.5, 3.0], [120, 0.5, 1.0], [80, 1.0, 14.0], [90, 1.0, 10.0], [100, 1.0, 7.0], [110, 1.0, 4.0], [120, 1.0, 2.0],], dtype=np.float32)
    best_params, best_error = Calibrator.calibrate_gpu(pricer, param_grid, market_prices)

    print("=" * 50)
    print("GPU Heston Calibration Result")
    print("=" * 50)

    print("Best Params:", best_params)
    print("Best Error :", best_error)

def full_gpu_cal_heston():
    optimizer = Heston_GPU.GPUHestonOptimizer(S0=100.0, r=0.05, T=1.0, n_steps=252)

    # PARAM GRID (GPU parallel search space)
    kappa_grid = [1.5, 2.0]
    theta_grid = [0.03, 0.04]
    xi_grid    = [0.2, 0.3]
    rho_grid   = [-0.5, -0.7]
    v0_grid    = [0.02, 0.04]

    param_grid = np.array(list(itertools.product(kappa_grid, theta_grid, xi_grid, rho_grid, v0_grid)),dtype=np.float32)
    market_prices = np.array([10.5, 8.2, 6.1, 4.0, 2.5], dtype=np.float32)
    best_params, best_error = optimizer.calibrate(param_grid=param_grid, market_prices=market_prices, n_paths=2000)

    print("=" * 50)
    print("FULL GPU Heston Calibration")
    print("=" * 50)

    print("Best Params :", best_params)
    print("Best Error  :", best_error)

def heston_iv_calibration():
    pricer = Heston_GPU.GPUHestonOptionPricer(S0=100.0, K=100.0, r=0.05, T=1.0, v0=0.04, kappa=2.0, theta=0.04, xi=0.3, rho=-0.7, n_steps=252)

    kappa_grid = [1.5, 2.0]
    theta_grid = [0.03, 0.04]
    xi_grid    = [0.2, 0.3]
    rho_grid   = [-0.5, -0.7]
    v0_grid    = [0.02, 0.04]

    param_grid = np.array(list(itertools.product(kappa_grid, theta_grid, xi_grid, rho_grid, v0_grid)),dtype=np.float32)
    market_surface = build_market_surface()

    best_params, best_error = calibration_gpu.calibrate(pricer, param_grid, market_surface)

    print("=" * 50)
    print("Heston IV Surface Calibration (RUN)")
    print("=" * 50)

    print("Best Params :", best_params)
    print("Best Error  :", best_error)

def run_cma_heston():
    pricer = Heston_GPU.GPUHestonOptionPricer(S0=100.0, K=100.0, r=0.05, T=1.0, v0=0.04, kappa=2.0, theta=0.04, xi=0.3, rho=-0.7, n_steps=252)
    best_params, best_error = cma_es_gpu_calibrate(pricer)

    print("=" * 60)
    print("CMA-ES GPU Heston Calibration (DESK RESULT)")
    print("=" * 60)

    print("BEST PARAMS :", best_params)
    print("BEST ERROR  :", best_error)

def run_full_cma_gpu():
    pricer = Heston_GPU.GPUHestonOptionPricer_for_gpu_opt(S0=100.0, K=100.0, r=0.05, T=1.0, v0=0.04, kappa=2.0, theta=0.04, xi=0.3, rho=-0.7, n_steps=252)
    optimizer = GPU_CMA_Heston(pricer)
    best = optimizer.optimize(iters=10)

    print("="*50)
    print("FINAL RESULT")
    print("="*50)
    print(best)

european()
asian()
barrier()
heston()
gpu_calibrate_heston()
full_gpu_cal_heston()
heston_iv_calibration()
run_cma_heston()
run_full_cma_gpu()