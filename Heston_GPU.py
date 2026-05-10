import numpy as np
import time

import pycuda.autoinit
import pycuda.driver as cuda

from pycuda.compiler import SourceModule

class GPUHestonOptionPricer:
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

        self.n_steps = np.int32(n_steps)

        self.mod = SourceModule("""

        __global__ void heston_option(float *Z1, float *Z2, float *payoff, float S0, float K, float r, float T, float v0, float kappa, float theta, float xi, float rho, int n_steps, int n_paths)
        {
            int idx = blockIdx.x * blockDim.x + threadIdx.x;
            if (idx < n_paths)
            {
                float dt = T / n_steps;

                float S = S0;
                float v = v0;

                for (int t = 0; t < n_steps; t++)
                {
                    float z1 = Z1[idx * n_steps + t];
                    float z2 = Z2[idx * n_steps + t];

                    float w1 = z1;
                    float w2 = (rho * z1 + sqrtf(1.0f - rho * rho) * z2);

                    v = fmaxf(v + kappa * (theta - v) * dt + xi * sqrtf(v * dt) * w2, 0.0f);
                    S = S * expf((r - 0.5f * v) * dt + sqrtf(v * dt) * w1);
                }
                payoff[idx] = fmaxf(S - K, 0.0f);
            }
        }

        """)

        self.kernel = self.mod.get_function("heston_option")

    def price(self, n_paths, Z=None):

        start = time.time()

        if Z is None:
            Z1 = np.random.standard_normal(n_paths * self.n_steps).astype(np.float32)
            Z2 = np.random.standard_normal(n_paths * self.n_steps).astype(np.float32)
        else:
            Z1, Z2 = Z

        payoff = np.zeros(n_paths, dtype=np.float32)

        Z1_gpu = cuda.mem_alloc(Z1.nbytes)
        Z2_gpu = cuda.mem_alloc(Z2.nbytes)
        payoff_gpu = cuda.mem_alloc(payoff.nbytes)

        cuda.memcpy_htod(Z1_gpu, Z1)
        cuda.memcpy_htod(Z2_gpu, Z2)

        block = (256, 1, 1)
        grid = ((n_paths + 255) // 256, 1)

        self.kernel(Z1_gpu, Z2_gpu, payoff_gpu, np.float32(self.S0), np.float32(self.K), np.float32(self.r), np.float32(self.T), np.float32(self.v0), np.float32(self.kappa), np.float32(self.theta), np.float32(self.xi), np.float32(self.rho), np.int32(self.n_steps), np.int32(n_paths), block=block, grid=grid)

        cuda.memcpy_dtoh(payoff, payoff_gpu)

        price = np.exp(-self.r * self.T) * np.mean(payoff)

        return {
            "price": float(price),
            "elapsed_time": time.time() - start,
            "n_paths": n_paths
        }

class GPUHestonOptimizer:

    def __init__(self, S0, r, T, n_steps):
        self.S0 = np.float32(S0)
        self.r = np.float32(r)
        self.T = np.float32(T)
        self.n_steps = np.int32(n_steps)

        self.mod = SourceModule("""

        #include <math.h>

        __global__ void heston_calib(float *params, float *market, float *loss, int n_params, int n_market, int n_paths, int n_steps, float S0, float r, float T)
        {
            int i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i < n_params)
            {
                float kappa = params[i * 5 + 0];
                float theta = params[i * 5 + 1];
                float xi    = params[i * 5 + 2];
                float rho   = params[i * 5 + 3];
                float v0    = params[i * 5 + 4];

                float dt = T / n_steps;
                float error = 0.0f;

                // simple deterministic pseudo MC (for demo)
                for (int p = 0; p < n_paths; p++)
                {
                    float S = S0;
                    float v = v0;

                    for (int t = 0; t < n_steps; t++)
                    {
                        float z1 = sinf(i + p + t);
                        float z2 = cosf(i + p + t);

                        float w1 = z1;
                        float w2 = rho * z1 + sqrtf(1.0f - rho * rho) * z2;

                        v = fmaxf(v + kappa * (theta - v) * dt + xi * sqrtf(v * dt) * w2, 0.0f);
                        S = S * expf((r - 0.5f * v) * dt + sqrtf(v * dt) * w1);
                    }

                    float payoff = fmaxf(S - 100.0f, 0.0f);
                    float price = expf(-r * T) * payoff;

                    for (int j = 0; j < n_market; j++)
                    {
                        float diff = price - market[j];
                        error += diff * diff;
                    }
                }

                loss[i] = error / n_paths;
            }
        }

        """)

        self.kernel = self.mod.get_function("heston_calib")

    # GPU CALIBRATION
    def calibrate(self, param_grid, market_prices, n_paths=2000):
        n_params = len(param_grid)

        params_gpu = cuda.mem_alloc(param_grid.nbytes)
        market_gpu = cuda.mem_alloc(market_prices.nbytes)
        loss_gpu = cuda.mem_alloc(n_params * np.float32().nbytes)

        cuda.memcpy_htod(params_gpu, param_grid)
        cuda.memcpy_htod(market_gpu, market_prices)

        block = (256, 1, 1)
        grid = ((n_params + 255) // 256, 1)

        self.kernel(params_gpu, market_gpu, loss_gpu, np.int32(n_params), np.int32(len(market_prices)), np.int32(n_paths), self.n_steps, self.S0, self.r, self.T, block=block, grid=grid)

        loss = np.zeros(n_params, dtype=np.float32)
        cuda.memcpy_dtoh(loss, loss_gpu)
        best_idx = np.argmin(loss)
        return param_grid[best_idx], loss[best_idx]

class GPU_CMA_Heston:
    def __init__(self, pricer):
        self.pricer = pricer

        self.dim = 5
        self.pop_size = 12

        self.mod = SourceModule("""

        __global__ void sample(float *mean, float sigma, float *randn, float *pop, int dim, int pop_size)
        {
            int i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i < pop_size * dim)
            {
                int d = i % dim;
                pop[i] = mean[d] + sigma * randn[i];
            }
        }

        """)

        self.sample_kernel = self.mod.get_function("sample")

    def optimize(self, iters=20):

        mean = np.array([2.0, 0.04, 0.3, -0.5, 0.04], dtype=np.float32)
        sigma = np.array([0.2], dtype=np.float32)

        mean_gpu = cuda.mem_alloc(mean.nbytes)
        sigma_gpu = cuda.mem_alloc(4)

        cuda.memcpy_htod(mean_gpu, mean)
        cuda.memcpy_htod(sigma_gpu, sigma)

        for it in range(iters):

            randn = np.random.randn(self.pop_size * self.dim).astype(np.float32)

            pop = np.zeros_like(randn)

            rand_gpu = cuda.mem_alloc(randn.nbytes)
            pop_gpu = cuda.mem_alloc(randn.nbytes)

            cuda.memcpy_htod(rand_gpu, randn)

            block = (128,1,1)
            grid = ((self.pop_size*self.dim + 127)//128, 1)

            self.sample_kernel(mean_gpu, sigma_gpu, rand_gpu, pop_gpu, np.int32(self.dim), np.int32(self.pop_size), block=block, grid=grid)

            cuda.memcpy_dtoh(pop, pop_gpu)

            pop = pop.reshape(self.pop_size, self.dim)

            Z1 = np.random.randn(1000).astype(np.float32)
            Z2 = np.random.randn(1000).astype(np.float32)

            losses = []

            for x in pop:
                loss = self.pricer.price(x, Z1, Z2, n_paths=100)
                losses.append(loss)

            losses = np.array(losses)
            best = np.argmin(losses)
            mean = pop[best]
            cuda.memcpy_htod(mean_gpu, mean)

            print(f"iter {it} best loss: {losses[best]:.6f}")

        return mean

class GPUHestonOptionPricer_for_gpu_opt:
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

        self.n_steps = np.int32(n_steps)

    def price(self, params, Z1, Z2, n_paths):
        start = time.time()

        kappa, theta, xi, rho, v0 = params
        payoff = np.zeros(n_paths, dtype=np.float32)

        Z1_gpu = cuda.mem_alloc(Z1.nbytes)
        Z2_gpu = cuda.mem_alloc(Z2.nbytes)
        payoff_gpu = cuda.mem_alloc(payoff.nbytes)

        cuda.memcpy_htod(Z1_gpu, Z1)
        cuda.memcpy_htod(Z2_gpu, Z2)

        mod = SourceModule("""

        __global__ void heston(float *Z1, float *Z2, float *payoff, float S0, float K, float r, float T, float v0, float kappa, float theta, float xi, float rho, int n_steps, int n_paths)
        {
            int idx = blockIdx.x * blockDim.x + threadIdx.x;

            if (idx < n_paths)
            {
                float dt = T / n_steps;

                float S = S0;
                float v = v0;

                for (int t = 0; t < n_steps; t++)
                {
                    float z1 = Z1[idx*n_steps + t];
                    float z2 = Z2[idx*n_steps + t];

                    float w1 = z1;
                    float w2 = rho*z1 + sqrtf(1-rho*rho)*z2;

                    v = fmaxf(v + kappa*(theta - v) * dt + xi * sqrtf(v*dt) * w2, 0.0f);
                    S = S * expf((r - 0.5f*v) * dt + sqrtf(v*dt) * w1);
                }

                payoff[idx] = fmaxf(S - K, 0.0f);
            }
        }

        """)

        kernel = mod.get_function("heston")

        block = (256,1,1)
        grid = ((n_paths + 255)//256, 1)

        kernel(Z1_gpu, Z2_gpu, payoff_gpu, np.float32(self.S0), np.float32(self.K), np.float32(self.r), np.float32(self.T), np.float32(v0), np.float32(kappa), np.float32(theta), np.float32(xi), np.float32(rho), np.int32(self.n_steps),
            np.int32(n_paths), block=block, grid=grid)

        cuda.memcpy_dtoh(payoff, payoff_gpu)
        price = np.exp(-self.r*self.T) * np.mean(payoff)

        return float(price)